"""Simulator binding: the VRU agents of :mod:`aether.vru` as a drop-in for
:class:`aether.traffic.pedestrians.PedestrianManager` (``pedestrians.model: aether``).

Scenario section::

    pedestrians:
      model: aether                      # scripted (default, AETHER v2 walker) | aether
      assets: [data/assets/pedestrians/bedlam_03]
      vehicles: [data/assets/bikes/uco3d_bicycle_02]
      gait_db: data/vru/gaitdb_cmu_v4.npz
      walkers:
        - id: crossing
          path: [[30, -9], [30, -5.5], [30, 6], [31, 10]]    # road frame
          kerb: [-4.5, 4.5]            # optional: lateral offsets (m, from the ego route) of the road edges;
                                       # default: where the path enters / leaves the drivable area
          speed: 1.3
          seed: 3
          behavior: {reaction: 0.6, attentive: true}
        - {id: cyclist, path: [[0, -30], [0, 30]], vehicle: 0, speed: 4.5}

Every simulation step the agents see the ego and the background vehicles as
they are *now*; there is no trigger and no access to the logged future.
Rendering: one SMPLNodes slot per walker / rider (posed every frame from the
agent's FK skeleton on the asset's own rest joints) and one RigidNodes
instance per ridden two-wheeler.
"""
from __future__ import annotations

import math
from pathlib import Path as FsPath
from typing import Any

import numpy as np

from ..render.pedestrian_assets import ExternalPedestrianPool, GaussianPedestrianAsset
from ..traffic.model import AgentState
from .agent import PedestrianAgent
from .behavior import Path, PedBehaviorParams, RiderBehaviorParams, Vehicle
from .gait import GaitDB, MotionMatcher
from .rider import BikeRig, RiderAgent

PED_LENGTH, PED_WIDTH, PED_HEIGHT = 0.6, 0.6, 1.75
_DB_CACHE: dict[str, Any] = {}


def _db(path: str):
    if path not in _DB_CACHE:
        db = GaitDB.load(path)
        mm = MotionMatcher(db)
        _DB_CACHE[path] = (db, mm.shared())
    return _DB_CACHE[path]


def _quat(R):
    from .smpl import mat_to_quat
    return mat_to_quat(np.asarray(R, float))


class VRUManager:
    def __init__(self, renderer, geometry, route_xy: np.ndarray, cfg: dict[str, Any], traffic=None) -> None:
        self.geometry = geometry
        self.cfg = cfg
        self.traffic = traffic
        self.route = Path(np.asarray(route_xy, float))
        walkers = list(cfg.get("walkers") or [])
        assets = [GaussianPedestrianAsset.load(a) for a in cfg.get("assets") or []]
        if walkers and not assets:
            raise ValueError("pedestrians.walkers need at least one entry in pedestrians.assets")
        slots = [assets[int(w.get("asset", 0))] for w in walkers]
        self.pool = ExternalPedestrianPool(renderer, slots, hide_originals=bool(cfg.get("hide_originals", False))) \
            if walkers else None
        self.rests = [np.asarray(a.template["J_canonical"], float).reshape(-1, 3)[:24] for a in slots]
        db_path = str(cfg.get("gait_db") or "data/vru/gaitdb_cmu_v4.npz")
        self.db, self.shared = _db(db_path) if walkers else (None, None)
        self.terrain = self._terrain()
        self.up_scene = np.asarray(geometry.scene_from_road)[:3, 2]
        bikes = self._bikes(renderer, walkers, cfg)
        self.specs = walkers
        self.agents_: list = []
        self.slots: list[int] = []
        self.bike_of: dict[int, tuple[int, BikeRig, tuple]] = {}
        for k, w in enumerate(walkers):
            path = Path(np.asarray(w["path"], float).reshape(-1, 2))
            s_in, s_out = self._kerbs(path, w)
            seed = int(w.get("seed", k))
            beh = self._beh(w)
            if k in bikes:
                inst, rig, size = bikes[k]
                bp = RiderBehaviorParams(speed=float(w.get("speed", 4.5)), **beh)
                ag = RiderAgent(str(w.get("id", f"rider{k}")), path, s_in, s_out, rig=rig, rest=self.rests[k],
                                terrain=self.terrain, behavior=bp, seed=seed,
                                start_moving=bool(w.get("start_moving", True)))
                self.bike_of[k] = (inst, rig, size)
            else:
                bp = PedBehaviorParams(speed=float(w.get("speed", 1.3)), **beh)
                ag = PedestrianAgent(str(w.get("id", f"ped{k}")), path, s_in, s_out,
                                     db=None if w.get("body") == "clip" else self.db, rest=self.rests[k],
                                     terrain=self.terrain, behavior=bp, seed=seed,
                                     start_mode=str(w.get("start_mode", "WALK")), matcher_shared=self.shared)
            self.agents_.append(ag)
            self.slots.append(self.pool.instance_ids[k])
        self.time = 0.0
        self._init = [(a.root.xy.copy(), getattr(a.root, "facing", 0.0)) for a in self.agents_]

    # -------------------------------------------------------------- setup
    @staticmethod
    def _beh(w) -> dict:
        """Behaviour overrides; a walker with a ``trigger`` (E6 stress tests) starts on the trigger
        instead of by gap acceptance and does not react mid-crossing (pedestrians and riders)."""
        beh = dict(w.get("behavior") or {})
        if w.get("trigger"):
            beh.setdefault("trigger", dict(w["trigger"]))
            beh.setdefault("reactive", False)
        return beh

    def _terrain(self):
        g = self.geometry.ground
        return lambda x, y: np.asarray(g.height(np.asarray(x, float).ravel(), np.asarray(y, float).ravel()), float)

    def _kerbs(self, path: Path, w) -> tuple[float | None, float | None]:
        """Arc lengths where the path enters / leaves the road (lateral offsets from the ego route)."""
        if w.get("kerb_s") is not None:
            return float(w["kerb_s"][0]), float(w["kerb_s"][1])
        lat = w.get("kerb")
        s_vals = np.arange(0.0, path.length, 0.1)
        offs = []
        for s in s_vals:
            p = path.point(s)
            a, d = self.route.project(p)
            h = self.route.heading(a)
            q = self.route.point(a)
            offs.append(-(p[0] - q[0]) * math.sin(h) + (p[1] - q[1]) * math.cos(h))
        offs = np.array(offs)
        if lat is None:
            hd = getattr(self.geometry, "hdmap", None)
            lat = [-4.5, 4.5]
        lo, hi = min(lat), max(lat)
        inside = (offs > lo) & (offs < hi)
        if not inside.any():
            return None, None
        idx = np.where(inside)[0]
        return float(s_vals[idx[0]]), float(s_vals[idx[-1]])

    @staticmethod
    def _bikes(renderer, walkers, cfg) -> dict[int, tuple]:
        riders = [(k, w) for k, w in enumerate(walkers) if w.get("vehicle") is not None]
        if not riders:
            return {}
        from ..render.external_assets import ExternalVehiclePool, GaussianVehicleAsset
        import json
        specs = list(cfg.get("vehicles") or [])
        assets, rigs = [], []
        for _, w in riders:
            path = FsPath(specs[int(w["vehicle"])])
            a = GaussianVehicleAsset.load(path, max_gaussians=200_000)
            kind = "bicycle"
            if (path / "metadata.json").is_file():
                kind = json.loads((path / "metadata.json").read_text()).get("kind", kind)
            L, W, H = a.size_lwh
            try:
                pts = np.asarray(a.gaussians["_means"].detach().cpu().numpy(), float)
                pts = pts - np.r_[0.0, 0.0, -H / 2]            # box centre -> ground origin
                rig = BikeRig.from_points(kind, pts)
            except Exception:
                rig = BikeRig.from_box(kind, L, W, H)
            assets.append(a)
            rigs.append(rig)
        pool = ExternalVehiclePool(renderer, assets, capacity=len(assets),
                                   hide_original_rigid=False, hide_original_dynamic=False)
        return {k: (pool.instance_ids[i], rigs[i], assets[i].size_lwh) for i, (k, _) in enumerate(riders)}

    # -------------------------------------------------------------- update
    def reset(self) -> None:
        # agents are rebuilt to their initial state (deterministic, seeded)
        self.__init_agents_again()
        self.time = 0.0

    def __init_agents_again(self):
        walkers = self.specs
        new = []
        for k, w in enumerate(walkers):
            path = Path(np.asarray(w["path"], float).reshape(-1, 2))
            s_in, s_out = self._kerbs(path, w)
            seed = int(w.get("seed", k))
            beh = self._beh(w)
            if k in self.bike_of:
                inst, rig, size = self.bike_of[k]
                new.append(RiderAgent(str(w.get("id", f"rider{k}")), path, s_in, s_out, rig=rig, rest=self.rests[k],
                                      terrain=self.terrain, behavior=RiderBehaviorParams(speed=float(w.get("speed", 4.5)), **beh),
                                      seed=seed, start_moving=bool(w.get("start_moving", True))))
            else:
                new.append(PedestrianAgent(str(w.get("id", f"ped{k}")), path, s_in, s_out,
                                           db=None if w.get("body") == "clip" else self.db,
                                           rest=self.rests[k], terrain=self.terrain,
                                           behavior=PedBehaviorParams(speed=float(w.get("speed", 1.3)), **beh),
                                           seed=seed, start_mode=str(w.get("start_mode", "WALK")),
                                           matcher_shared=self.shared))
        self.agents_ = new

    def _vehicles(self, ego: AgentState) -> list[Vehicle]:
        out = [Vehicle("ego", ego.x, ego.y, ego.yaw, ego.speed, getattr(ego, "accel", 0.0), ego.length, ego.width,
                       is_ego=True)]
        if self.traffic is not None:
            for a in self.traffic.agents():
                s = a.state
                if getattr(s, "type", "car") in ("pedestrian", "cyclist"):
                    continue
                out.append(Vehicle(str(s.id), s.x, s.y, s.yaw, s.speed, getattr(s, "accel", 0.0), s.length, s.width))
        return out

    def advance(self, time: float, ego: AgentState) -> None:
        dt = max(0.0, time - self.time)
        if dt <= 0:
            return
        vehs = self._vehicles(ego)
        for a in self.agents_:
            a.step(self.time, dt, vehs)
        self.time = time

    def agents(self) -> list[AgentState]:
        out = []
        for k, a in enumerate(self.agents_):
            st = a.state()
            if k in self.bike_of:
                L, W_, H = self.bike_of[k][2]
                out.append(AgentState(st["id"], st["x"], st["y"], st["yaw"], st["speed"], float(L), max(float(W_), 0.6),
                                      max(float(H), PED_HEIGHT), 0.0, "cyclist"))
            else:
                out.append(AgentState(st["id"], st["x"], st["y"], st["yaw"], st["speed"], PED_LENGTH, PED_WIDTH,
                                      PED_HEIGHT, 0.0, "pedestrian"))
        return out

    # -------------------------------------------------------------- render
    def render_poses(self):
        """(slot, translation, root quat wxyz, body quats (23, 4)) in the scene frame."""
        S = np.asarray(self.geometry.scene_from_road)
        out = []
        for k, a in enumerate(self.agents_):
            if k not in self.bike_of and self.specs[k].get("body") == "clip":
                out.extend(self._clip_pose(k, a))
                continue
            pose = a.last_pose if k not in self.bike_of else a.last
            if pose is None:
                continue
            root_road = pose["root_q"]
            from .smpl import quat_to_mat
            R_scene = S[:3, :3] @ quat_to_mat(np.asarray(root_road, float))
            root = _quat(R_scene)
            pelvis_scene = S[:3, :3] @ np.asarray(pose["pelvis"], float) + S[:3, 3]
            trans = pelvis_scene - self.rests[k][0]
            body = np.asarray(pose["body"], float)
            for slot in self.pool.members.get(self.slots[k], [self.slots[k]]):
                out.append((slot, trans, root, body))
        return out

    def _clip_pose(self, k, a):
        """AETHER v2 body on our root (matched-root isolation): walking clip at the distance walked,
        heading = walking direction, lowest vertex on the ground."""
        from ..render.pedestrian_assets import heading_of, world_root
        if not hasattr(self, "_clips"):
            from ..traffic.pedestrians import load_motions
            self._clips = load_motions(self.cfg.get("motion"))
        clip = self._clips[k % len(self._clips)]
        g = self.geometry
        st = a.state()
        moving = st["speed"] > 0.05
        rel, body = clip.pose_at(a.dist) if moving else clip.standing()
        h = st["heading"]
        z = float(g.ground.height(np.array([st["x"]]), np.array([st["y"]]))[0])
        ground_scene = (g.scene_from_road @ np.array([st["x"], st["y"], z, 1.0]))[:3]
        d_road = np.array([math.cos(h), math.sin(h), 0.0])
        heading = heading_of(g.scene_from_road[:3, :3] @ d_road, self.up_scene)
        root = world_root(rel, heading, self.up_scene)
        trans = self.pool.place(self.slots[k], root, body, ground_scene, self.up_scene)
        return [(slot, trans, root, body) for slot in self.pool.members.get(self.slots[k], [self.slots[k]])]

    def vehicle_poses(self):
        out = []
        S = np.asarray(self.geometry.scene_from_road)
        for k, (inst, rig, size) in self.bike_of.items():
            a = self.agents_[k]
            if a.last is None:
                continue
            T = a.last["bike_T"].copy()
            # asset origin is the box centre: lift by H/2 along the bike's up axis
            centre = T @ np.r_[0.0, 0.0, size[2] / 2, 1.0]
            P = T.copy()
            P[:3, 3] = centre[:3]
            out.append(("RigidNodes", inst, S @ P))
        return out

    @property
    def walkers(self):
        """Runner metadata (``vru_triggers``): when each agent first entered the road, plus its
        mode log and last decisions (there is no trigger in this model)."""
        from types import SimpleNamespace
        out = []
        for a in self.agents_:
            entered = next((t for t, m in a.beh.log if m in ("CROSS", "RUN", "RIDE", "START")), None)
            if entered is None and getattr(a.beh, "committed", False):
                entered = 0.0
            out.append(SimpleNamespace(id=a.id, started_at=entered,
                                       trigger_state=dict(model="aether.vru", log=a.beh.log,
                                                          decisions=a.beh.decisions[-20:])))
        return out

    def diagnostics(self) -> dict:
        return {a.id: dict(mode=a.beh.mode, log=a.beh.log, decisions=a.beh.decisions[-5:]) for a in self.agents_}


__all__ = ["VRUManager"]
