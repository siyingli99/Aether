"""Scripted pedestrians: path, speed, start trigger and rendering.

Each walker follows a polyline in the road frame.  It waits at the first
waypoint until it starts — at a fixed time, or when the ego reaches a given
time-to-conflict or distance to the conflict point — then walks at a
constant speed and stops at the last waypoint.  Ego-state triggers make an
event equally hard for every planner, however fast it drives.

Rendering: each walker owns one slot of an
:class:`~aether.render.pedestrian_assets.ExternalPedestrianPool`; every step
it gets a root pose (heading from the path), a body pose from the walking
clip at the distance walked so far, and a translation that puts its feet on
the reconstructed ground.

Scenario section::

    pedestrians:
      assets: [data/assets/pedestrians/p0240_08]
      motion: procedural            # or a clip .npz, or a directory of clips
      walkers:
        - id: crossing
          path: [[30, -6], [30, 6]]   # road frame, metres
          speed: 1.4
          trigger: {ttc: 2.5}          # or {arrival_ttc: 1.5}, {distance: 25}, or omit (start: 0.0)

Triggers: ``ttc`` starts walking when the ego's time to the conflict point
(at its current speed) drops to the value; ``arrival_ttc`` starts early
enough that the pedestrian *reaches* the conflict point when the ego is that
many seconds from it (the timing convention of NCAP crossing tests), so the
value directly measures how much reaction time the planner gets;
``distance`` is the ego's distance to the conflict point.

Cyclists are walkers that ride: a walker with ``vehicle: k`` sits on
``pedestrians.vehicles[k]`` (a rigid Gaussian bicycle / scooter /
motorcycle asset, e.g. from ``tools/uco3d_vehicles``) in a procedural
pedalling pose, and the two move together along the path::

    pedestrians:
      assets: [data/assets/pedestrians/bedlam_03]
      vehicles: [data/assets/bikes/uco3d_bicycle_00]
      walkers:
        - {id: cyclist, path: [[0, 3], [60, 3]], speed: 5.0, vehicle: 0, trigger: {distance: 40}}
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..render.pedestrian_assets import (ExternalPedestrianPool, GaussianPedestrianAsset,
                                        PedestrianMotion, heading_of, procedural_walk, world_root)
from .model import AgentState

PED_LENGTH, PED_WIDTH, PED_HEIGHT = 0.6, 0.6, 1.75
SADDLE_HEIGHT = {"bicycle": 0.85, "scooter": 0.75, "motorcycle": 0.80}
CRANK_METRES = 4.5            # distance ridden per pedal revolution


def cycling_pose(phase: float, reach=(0.25, 0.75, 1.0)) -> np.ndarray:
    """(23, 4) wxyz SMPL body rotations of a rider pedalling at crank angle ``phase``.

    Hips flexed ~75 deg and knees ~85 deg with a +-20/25 deg pedal stroke in
    anti-phase, trunk leaning forward 42 deg, arms reaching forward-down to
    the handlebars (``reach`` = outward, down, forward in the body frame)."""
    from scipy.spatial.transform import Rotation as Rot
    e = {}
    s = math.sin(phase)
    e[1] = Rot.from_euler("x", -75 - 20 * s, degrees=True)
    e[2] = Rot.from_euler("x", -75 + 20 * s, degrees=True)
    e[4] = Rot.from_euler("x", 85 + 25 * s, degrees=True)
    e[5] = Rot.from_euler("x", 85 - 25 * s, degrees=True)
    e[7] = e[8] = Rot.from_euler("x", -10, degrees=True)
    for j in (3, 6, 9):
        e[j] = Rot.from_euler("x", 14, degrees=True)
    spine = e[3] * e[6] * e[9]
    for j, side in ((16, 1.0), (17, -1.0)):
        target = spine.inv().apply([side * reach[0], -reach[1], reach[2]])
        e[j] = Rot.align_vectors([target / np.linalg.norm(target)], [[side, 0.0, 0.0]])[0]
    q = np.zeros((23, 4))
    q[:, 0] = 1.0
    for j, r in e.items():
        x, y, z, w = r.as_quat()
        q[j - 1] = [w, x, y, z]
    return q


def load_motions(spec: str | None) -> list[PedestrianMotion]:
    if not spec or spec == "procedural":
        return [procedural_walk()]
    path = Path(spec)
    if path.is_dir():
        files = sorted(path.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"no motion clips in {path}")
        return [PedestrianMotion.load(f) for f in files]
    return [PedestrianMotion.load(path)]


def _segment_crossing(p0, p1, q0, q1):
    """Intersection point of segments p0p1 and q0q1, or None."""
    r, s = p1 - p0, q1 - q0
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return None
    t = ((q0[0] - p0[0]) * s[1] - (q0[1] - p0[1]) * s[0]) / den
    u = ((q0[0] - p0[0]) * r[1] - (q0[1] - p0[1]) * r[0]) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p0 + t * r
    return None


@dataclass
class Walker:
    id: str
    path: np.ndarray                 # (N, 2) road frame
    speed: float
    start_time: float | None
    trigger: dict[str, float] | None
    conflict: np.ndarray | None      # road-frame point the trigger measures to
    slot: int                        # SMPLNodes instance id
    motion: PedestrianMotion
    vehicle: int | None = None       # RigidNodes instance of the ridden bike (cyclists)
    vehicle_size: tuple | None = None
    vehicle_kind: str = "bicycle"
    started_at: float | None = None
    distance: float = 0.0
    trigger_state: dict[str, Any] | None = None
    waiting_sample: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        seg = np.diff(self.path, axis=0)
        self._len = np.linalg.norm(seg, axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(self._len)])
        self.length = float(self._cum[-1])
        self.to_conflict = self.arc_to(self.conflict) if self.conflict is not None else 0.0

    def arc_to(self, point) -> float:
        """Path distance from the start to the projection of ``point``."""
        p = np.asarray(point, float)[:2]
        best, best_d = 0.0, float("inf")
        for i, length in enumerate(self._len):
            a, v = self.path[i], self.path[i + 1] - self.path[i]
            t = float(np.clip(np.dot(p - a, v) / max(length ** 2, 1e-12), 0.0, 1.0))
            d = float(np.hypot(*(a + t * v - p)))
            if d < best_d:
                best, best_d = float(self._cum[i] + t * length), d
        return best

    def position(self) -> tuple[np.ndarray, float]:
        """(road xy, heading) at the current distance."""
        d = float(np.clip(self.distance, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self._cum, d, side="right") - 1, 0, len(self._len) - 1))
        t = (d - self._cum[i]) / max(self._len[i], 1e-9)
        p = self.path[i] + t * (self.path[i + 1] - self.path[i])
        v = self.path[i + 1] - self.path[i]
        return p, math.atan2(v[1], v[0])

    @property
    def walking(self) -> bool:
        return self.started_at is not None and self.distance < self.length


class PedestrianManager:
    def __init__(self, renderer, geometry, route_xy: np.ndarray, cfg: dict[str, Any]) -> None:
        self.geometry = geometry
        self.cfg = cfg
        from ..sim.route import Route
        self.trigger_route = Route(np.asarray(route_xy, dtype=float), 1.0)
        walkers = list(cfg.get("walkers") or [])
        assets_spec = list(cfg.get("assets") or [])
        if walkers and not assets_spec:
            raise ValueError("pedestrians.walkers need at least one entry in pedestrians.assets")
        assets = [GaussianPedestrianAsset.load(a) for a in assets_spec]
        slots = [assets[self._asset_index(w, len(assets))] for w in walkers]
        self.pool = ExternalPedestrianPool(renderer, slots, hide_originals=bool(cfg.get("hide_originals", False))) \
            if walkers else None
        motions = load_motions(cfg.get("motion"))
        bikes = self._bike_pool(renderer, walkers, cfg)
        self.up_scene = np.asarray(geometry.scene_from_road)[:3, 2]
        self.walkers: list[Walker] = []
        for k, w in enumerate(walkers):
            path = np.asarray(w["path"], float).reshape(-1, 2)
            if len(path) < 2:
                raise ValueError(f"walker {w.get('id')}: path needs >= 2 points")
            conflict = np.asarray(w["conflict"], float) if w.get("conflict") is not None \
                else self._conflict(path, route_xy)
            self.walkers.append(Walker(
                id=str(w.get("id", f"ped{k}")), path=path, speed=float(w.get("speed", 1.3)),
                start_time=None if w.get("trigger") else float(w.get("start", 0.0)),
                trigger=dict(w["trigger"]) if w.get("trigger") else None, conflict=conflict,
                slot=self.pool.instance_ids[k], motion=motions[k % len(motions)],
                **bikes.get(k, {})))
        self.time = 0.0

    @staticmethod
    def _bike_pool(renderer, walkers, cfg) -> dict[int, dict]:
        """Rigid bike instances for the walkers that ride (``vehicle: k``)."""
        riders = [(k, w) for k, w in enumerate(walkers) if w.get("vehicle") is not None]
        if not riders:
            return {}
        from ..render.external_assets import ExternalVehiclePool, GaussianVehicleAsset
        specs = list(cfg.get("vehicles") or [])
        assets, kinds = [], []
        for _, w in riders:
            path = Path(specs[int(w["vehicle"])])
            assets.append(GaussianVehicleAsset.load(path, max_gaussians=200_000))
            meta = path / "metadata.json"
            kind = "bicycle"
            if meta.is_file():
                import json
                kind = json.loads(meta.read_text()).get("kind", kind)
            kinds.append(kind)
        pool = ExternalVehiclePool(renderer, assets, capacity=len(assets),
                                   hide_original_rigid=False, hide_original_dynamic=False)
        return {k: {"vehicle": pool.instance_ids[i], "vehicle_size": assets[i].size_lwh,
                    "vehicle_kind": kinds[i]} for i, (k, _) in enumerate(riders)}

    @staticmethod
    def _asset_index(spec: dict, count: int) -> int:
        a = spec.get("asset", 0)
        if not isinstance(a, int) or not 0 <= a < count:
            raise ValueError(f"walker {spec.get('id')}: asset index {a!r} out of range (0..{count - 1})")
        return a

    @staticmethod
    def _conflict(path: np.ndarray, route: np.ndarray) -> np.ndarray | None:
        for i in range(len(path) - 1):
            for j in range(len(route) - 1):
                c = _segment_crossing(path[i], path[i + 1], route[j], route[j + 1])
                if c is not None:
                    return c
        return None

    # -------------------------------------------------------------- update
    def reset(self) -> None:
        self.time = 0.0
        for w in self.walkers:
            w.started_at, w.distance = None, 0.0
            w.trigger_state, w.waiting_sample = None, None

    def _trigger_measurement(self, w: Walker, ego: AgentState) -> dict:
        target = w.conflict if w.conflict is not None else w.path[0]
        dx, dy = float(target[0]-ego.x), float(target[1]-ego.y)
        ahead = dx*math.cos(ego.yaw)+dy*math.sin(ego.yaw)
        cfg = getattr(self, 'cfg', {})
        if cfg.get('trigger_metric', 'heading') == 'route':
            ahead = self.trigger_route.project(*target)[0]-self.trigger_route.project(ego.x, ego.y)[0]
        ttc = ahead/max(float(ego.speed), .1)
        walk_s = w.to_conflict/w.speed
        if w.start_time is not None:
            margin = w.start_time-self.time
        elif 'distance' in w.trigger:
            margin = math.hypot(dx,dy)-float(w.trigger['distance'])
        elif 'arrival_ttc' in w.trigger:
            margin = ttc-walk_s-float(w.trigger['arrival_ttc'])
        else:
            margin = ttc-float(w.trigger['ttc'])
        return dict(approach_m=float(ahead), approach_ttc_s=float(ttc),
                    pedestrian_to_conflict_s=float(walk_s),
                    arrival_margin_s=float(ttc-walk_s), threshold_margin=float(margin),
                    ego_speed_mps=float(ego.speed), metric=cfg.get('trigger_metric', 'heading'))

    def _triggered(self, w: Walker, ego: AgentState) -> bool:
        if getattr(self, 'cfg', {}).get('trigger_metric') == 'route':
            measure = self._trigger_measurement(w,ego)
            unconditional = w.start_time is not None or 'distance' in (w.trigger or {})
            return measure['threshold_margin'] <= 0 and (unconditional or measure['approach_m'] > 0)
        if w.start_time is not None:
            return self.time >= w.start_time - 1e-9
        target = w.conflict if w.conflict is not None else w.path[0]
        dist = math.hypot(target[0] - ego.x, target[1] - ego.y)
        ahead = (target[0] - ego.x) * math.cos(ego.yaw) + (target[1] - ego.y) * math.sin(ego.yaw)
        if "distance" in w.trigger and dist <= float(w.trigger["distance"]):
            return True
        if ahead > 0:
            ttc = ahead / max(ego.speed, 0.1)
            if "ttc" in w.trigger and ttc <= float(w.trigger["ttc"]):
                return True
            if "arrival_ttc" in w.trigger and ttc <= float(w.trigger["arrival_ttc"]) + w.to_conflict / w.speed:
                return True
        return False

    def advance(self, time: float, ego: AgentState) -> None:
        dt = max(0.0, time - self.time)
        self.time = time
        for w in self.walkers:
            if getattr(self, 'cfg', {}).get('trigger_interpolation', False) and w.started_at is None:
                measure = self._trigger_measurement(w, ego)
                margin = measure['threshold_margin']
                previous = w.waiting_sample
                ahead = measure['approach_m'] > 0
                bracketed = previous is not None and previous[1] > 0 and margin <= 0
                unconditional = w.start_time is not None or 'distance' in (w.trigger or {})
                if margin <= 0 and (ahead or bracketed or unconditional):
                    if w.start_time is not None:
                        start = max(0., float(w.start_time))
                    elif bracketed:
                        fraction = previous[1]/max(previous[1]-margin, 1e-12)
                        start = previous[0]+fraction*(time-previous[0])
                    else:
                        start = time
                    w.started_at = float(start)
                    w.distance = min(w.length, w.speed*max(0., time-start))
                    w.trigger_state = {**measure, 'observation_time_s':float(time),
                        'interpolated_start_s':float(start), 'bracketed':bool(bracketed),
                        'initially_late':previous is None and margin < -1e-6,
                        'nominal_trigger':dict(w.trigger or {})}
                else:
                    w.waiting_sample = (float(time),float(margin))
                continue
            if w.started_at is None and self._triggered(w, ego):
                w.started_at = time
                w.trigger_state = {**self._trigger_measurement(w,ego), 'observation_time_s':float(time),
                                   'interpolated_start_s':float(time), 'bracketed':False,
                                   'nominal_trigger':dict(w.trigger or {})}
            elif w.started_at is not None:
                w.distance = min(w.length, w.distance + w.speed * dt)

    def agents(self) -> list[AgentState]:
        out = []
        for w in self.walkers:
            p, h = w.position()
            if w.vehicle is not None:
                L, W_, H = w.vehicle_size
                out.append(AgentState(w.id, float(p[0]), float(p[1]), h, w.speed if w.walking else 0.0,
                                      float(L), max(float(W_), 0.6), max(float(H), PED_HEIGHT), 0.0, "cyclist"))
                continue
            out.append(AgentState(w.id, float(p[0]), float(p[1]), h, w.speed if w.walking else 0.0,
                                  PED_LENGTH, PED_WIDTH, PED_HEIGHT, 0.0, "pedestrian"))
        return out

    # -------------------------------------------------------------- render
    def render_poses(self) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """(slot, translation, root quat wxyz, body quats (23, 4)) in the scene frame."""
        out = []
        g = self.geometry
        for w in self.walkers:
            p, h_road = w.position()
            z = float(g.ground.height(np.array([p[0]]), np.array([p[1]]))[0])
            ground_scene = (g.scene_from_road @ np.array([p[0], p[1], z, 1.0]))[:3]
            d_road = np.array([math.cos(h_road), math.sin(h_road), 0.0])
            heading = heading_of(g.scene_from_road[:3, :3] @ d_road, self.up_scene)
            if w.vehicle is not None:
                out.extend(self._rider(w, p, h_road, z, heading))
                continue
            rel, body = w.motion.pose_at(w.distance) if w.started_at is not None else w.motion.pose_at(0.0)
            root = world_root(rel, heading, self.up_scene)
            trans = self.pool.place(w.slot, root, body, ground_scene, self.up_scene)
            for slot in self.pool.members.get(w.slot, [w.slot]):
                out.append((slot, trans, root, body))
        return out


    def _rider(self, w: Walker, p: np.ndarray, h_road: float, z: float, heading: float):
        """Rider poses; the bike pose goes to :meth:`vehicle_poses`."""
        g = self.geometry
        body = cycling_pose(2 * math.pi * w.distance / CRANK_METRES)
        upright, _ = w.motion.standing()               # upright, facing the direction of travel
        root = world_root(upright, heading, self.up_scene)
        L = float(w.vehicle_size[0])
        seat = p - 0.06 * L * np.array([math.cos(h_road), math.sin(h_road)])
        ground_scene = (g.scene_from_road @ np.array([seat[0], seat[1], z, 1.0]))[:3]
        trans = self.pool.place(w.slot, root, body, ground_scene, self.up_scene)
        lift = SADDLE_HEIGHT.get(w.vehicle_kind, 0.85) - self.pool.joint_height(w.slot, root, body, 0, self.up_scene)
        trans = trans + lift * self.up_scene
        return [(slot, trans, root, body) for slot in self.pool.members.get(w.slot, [w.slot])]

    def vehicle_poses(self) -> list[tuple[str, int, np.ndarray]]:
        """(class, instance, scene pose) of the ridden bikes."""
        out, g = [], self.geometry
        for w in self.walkers:
            if w.vehicle is None:
                continue
            p, h = w.position()
            L, W_, H = w.vehicle_size
            out.append(("RigidNodes", w.vehicle, g.to_scene(g.object_pose(p[0], p[1], h, L, W_, H))))
        return out


__all__ = ["PedestrianManager", "Walker", "load_motions", "cycling_pose"]
