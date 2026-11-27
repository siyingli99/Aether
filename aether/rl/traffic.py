"""Reactive background traffic for closed-loop training.

The scene's own recorded vehicles stay in the scene and keep their own
reconstructed appearance, but they react to the ego: each follows its logged
path with its logged speed profile ("log replay") until something is in its
way -- the ego or another vehicle on its path -- and then an IDM car-follower
brakes for it.  Once the way is clear it accelerates back towards its logged
timeline.  Recorded pedestrians are replayed as recorded (not reactive).

When fewer than ``min_vehicles`` on-road vehicles are within ``radius`` m of
the ego, extra IDM vehicles are spawned on HD-map lanes around it (ahead,
behind and on neighbouring / oncoming lanes, out of the immediate field of
view) and rendered with the scene's vehicle asset.

Use through :func:`install`, which wires the model into an existing
:class:`~aether.sim.env.AetherEnv` (the recorded actors' road-frame tracks and
the Gaussian visibility of the originals live there).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..geometry.frames import pose_from_matrix
from ..traffic.model import AgentState, TrafficModel


# --------------------------------------------------------------------------- paths
@dataclass
class Path2D:
    xy: np.ndarray                      # (N, 2)
    cum: np.ndarray                     # (N,)

    @classmethod
    def from_points(cls, pts: np.ndarray) -> "Path2D":
        pts = np.asarray(pts, dtype=float)
        keep = [0]
        for i in range(1, len(pts)):
            if np.hypot(*(pts[i] - pts[keep[-1]])) > 0.05:
                keep.append(i)
        pts = pts[keep]
        if len(pts) == 1:
            pts = np.vstack([pts, pts + [1e-3, 0.0]])
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        return cls(pts, cum)

    @property
    def length(self) -> float:
        return float(self.cum[-1])

    def pose(self, s: float) -> tuple[float, float, float]:
        s = float(np.clip(s, 0.0, self.cum[-1]))
        i = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.xy) - 2))
        seg = self.xy[i + 1] - self.xy[i]
        span = max(self.cum[i + 1] - self.cum[i], 1e-9)
        p = self.xy[i] + seg * (s - self.cum[i]) / span
        return float(p[0]), float(p[1]), math.atan2(seg[1], seg[0])

    def project(self, x: float, y: float) -> tuple[float, float]:
        """(arc length, lateral distance) of the closest point."""
        a, d = self.xy[:-1], np.diff(self.xy, axis=0)
        L2 = np.maximum((d ** 2).sum(1), 1e-12)
        u = np.clip(((np.array([x, y]) - a) * d).sum(1) / L2, 0.0, 1.0)
        foot = a + u[:, None] * d
        dist = np.hypot(*(foot - (x, y)).T)
        i = int(np.argmin(dist))
        return float(self.cum[i] + u[i] * np.sqrt(L2[i])), float(dist[i])


@dataclass
class Vehicle:
    id: str
    path: Path2D
    s: float
    v: float
    size: tuple[float, float, float]
    v0: float = 10.0                    # desired speed (extras)
    a: float = 0.0
    yaw: float | None = None            # fixed heading for (nearly) static recorded cars
    # recorded vehicles: logged arc length / speed over time
    rec_t: np.ndarray | None = None
    rec_s: np.ndarray | None = None
    rec_v: np.ndarray | None = None
    rec_yaw: np.ndarray | None = None
    t_end: float = math.inf

    @property
    def recorded(self) -> bool:
        return self.rec_t is not None

    def state(self) -> AgentState:
        x, y, yaw = self.path.pose(self.s)
        if self.yaw is not None:
            yaw = self.yaw
        l, w, h = self.size
        return AgentState(self.id, x, y, yaw, self.v, l, w, h, self.a)


# --------------------------------------------------------------------------- model
class ReactiveTraffic(TrafficModel):
    def __init__(self, tracks: dict[str, dict], hdmap=None, min_vehicles: int = 5, radius: float = 40.0,
                 max_extra: int = 6, spawn_every_s: float = 2.0, extra_speed: tuple[float, float] = (6.0, 11.0),
                 time_headway: float = 1.2, min_gap: float = 2.5, max_accel: float = 2.0,
                 comfort_decel: float = 3.0, catch_up_gain: float = 0.5, extra_size=(4.5, 1.85, 1.5),
                 seed: int = 0, leader_velocity_mode: str = 'projected', preserve_recorded: bool = True,
                 preserve_source_pose: bool = False,
                 **params: Any) -> None:
        super().__init__(**params)
        self.tracks, self.map = tracks, hdmap
        self.min_vehicles, self.radius = int(min_vehicles), float(radius)
        self.max_extra, self.spawn_every = int(max_extra), float(spawn_every_s)
        self.extra_speed = extra_speed
        self.T, self.s0, self.amax, self.b = time_headway, min_gap, max_accel, comfort_decel
        self.k_catch = catch_up_gain
        self.extra_size = tuple(extra_size)
        self.seed = int(seed)
        self.preserve_recorded=bool(preserve_recorded)
        self.preserve_source_pose=bool(preserve_source_pose)
        if leader_velocity_mode not in ('projected', 'legacy_magnitude'):
            raise ValueError('leader_velocity_mode must be projected or legacy_magnitude')
        self.leader_velocity_mode = leader_velocity_mode
        self.t0 = 0.0                    # scene time of the episode start (set before reset)
        self.lanes = [l for l in (hdmap.lanes if hdmap else []) if l.kind == "lane"] or \
            list(hdmap.lanes if hdmap else [])
        self.stats = {"spawned": 0}

    # ------------------------------------------------------------------ helpers
    def _make_recorded(self, vid: str, tr: dict) -> Vehicle | None:
        t, xy, yaw = tr["t"], tr["xy"], tr["yaw"]
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]) if len(xy) > 1 else np.zeros(1)
        static = cum[-1] < 1.0
        # extend the path 40 m past the last pose so a delayed car can still drive on
        h = yaw[-1]
        ext = xy[-1] + np.outer(np.linspace(1.0, 40.0, 8), [math.cos(h), math.sin(h)])
        path = Path2D.from_points(np.vstack([xy, ext]))
        rec_s = np.array([path.project(*p)[0] for p in xy]) if not static else np.zeros(len(xy))
        rec_s = np.maximum.accumulate(rec_s)
        dt = np.maximum(np.diff(t), 1e-3) if len(t) > 1 else np.ones(1)
        v = np.concatenate([np.diff(rec_s) / dt, [0.0]]) if len(t) > 1 else np.zeros(1)
        if len(v) > 2:
            v[-1] = v[-2]
        v = np.convolve(v, np.ones(5) / 5, mode="same") if len(v) >= 5 else v
        return Vehicle(vid, path, 0.0, 0.0, tr["size"], yaw=float(np.median(yaw)) if static else None,
                       rec_t=t, rec_s=rec_s, rec_v=np.maximum(v, 0.0),
                       rec_yaw=np.unwrap(yaw) if self.preserve_source_pose else None,t_end=float(t[-1]))

    def _rec_target(self, veh: Vehicle, t: float) -> tuple[float, float]:
        return float(np.interp(t, veh.rec_t, veh.rec_s)), float(np.interp(t, veh.rec_t, veh.rec_v))

    def _source_heading(self,veh:Vehicle,t:float):
        if veh.rec_yaw is None:return
        reference_s,_=self._rec_target(veh,t)
        # Route tangents of almost-stationary, noisy tracks can turn by more
        # than90degrees between centimetre-sized segments. Body orientation
        # comes from the source annotation at the actor's actual progress.
        # At unchanged progress keep the exact time-aligned source heading.
        if abs(veh.s-reference_s)<1e-10 or veh.rec_s[-1]-veh.rec_s[0]<1e-10:
            veh.yaw=float(np.interp(t,veh.rec_t,veh.rec_yaw))
        else:
            veh.yaw=float(np.interp(veh.s,veh.rec_s,veh.rec_yaw))

    def _leader(self, veh: Vehicle, others: list[tuple], on_log: dict[str, bool]):
        """Nearest obstacle on ``veh``'s path ahead: (gap, speed) or None.

        others: (id, x, y, speed, length, width, x_pred, y_pred) -- the predicted
        position (1 s ahead) catches vehicles about to merge into the path.  A
        recorded vehicle that is on its logged timeline ignores other on-log
        recorded vehicles: their real interaction is already in the log (humans
        keep shorter gaps than IDM would)."""
        x, y, yaw = veh.path.pose(veh.s)
        c, s_ = math.cos(yaw), math.sin(yaw)
        best = None
        skip_log = veh.recorded and on_log.get(veh.id, False)
        for oid, ox, oy, ov, ol, ow, px, py in others:
            if oid == veh.id or (skip_log and on_log.get(oid, False)):
                continue
            for qx, qy in ((ox, oy), (px, py)):
                fwd = c * (qx - x) + s_ * (qy - y)
                if fwd <= 0 or fwd > 60:
                    continue
                so, lat = veh.path.project(qx, qy)
                if so <= veh.s or lat > 0.5 * (veh.size[1] + ow) + 0.4:
                    continue
                gap = so - veh.s - 0.5 * (veh.size[0] + ol)
                if best is None or gap < best[0]:
                    # IDM needs speed ALONG this path. A crossing car does
                    # not move forward at its full speed, and an oncoming
                    # car has negative longitudinal speed. px/py are the
                    # documented one-second constant-velocity prediction.
                    along = c * (px - ox) + s_ * (py - oy)
                    best = (gap, along if self.leader_velocity_mode == 'projected' else ov)
        return best

    def _idm(self, v: float, v0: float, leader) -> float:
        acc = self.amax * (1.0 - (v / max(v0, 0.5)) ** 4)
        if leader is not None:
            gap, vl = leader
            s_star = self.s0 + max(0.0, v * self.T + v * (v - vl) / (2 * math.sqrt(self.amax * self.b)))
            acc -= self.amax * (s_star / max(gap, 0.1)) ** 2
        return acc

    def _lane_path(self, lane, s0: float, rng) -> tuple[Path2D, float]:
        pts, cur = [lane.centerline], lane
        for _ in range(10):
            nxt = [o for o in cur.outgoing if o in self.map.by_id]
            if not nxt:
                break
            cur = self.map.by_id[nxt[int(rng.integers(len(nxt)))]]
            pts.append(cur.centerline[1:])
        path = Path2D.from_points(np.concatenate(pts))
        return path, s0

    def _on_road(self, x: float, y: float, yaw: float) -> bool:
        if self.map is None:
            return True
        m = self.map.match(x, y, yaw, max_distance=2.0)
        return m is not None and abs(m.d) < 1.8

    def _count_near(self, ego: AgentState) -> int:
        n = 0
        for veh in self.active.values():
            x, y, yaw = veh.path.pose(veh.s)
            if np.hypot(x - ego.x, y - ego.y) <= self.radius and (veh.v > 0.3 or not veh.recorded) \
                    and self._on_road(x, y, veh.yaw if veh.yaw is not None else yaw):
                n += 1
        return n

    def _spawn(self, ego: AgentState) -> bool:
        if not self.lanes:
            return False
        rng = self.rng
        occupied = [(v.path.pose(v.s)[:2]) for v in self.active.values()] + [(ego.x, ego.y)]
        cands = []
        for lane in self.lanes:
            s_e, d_e, h = lane.project(ego.x, ego.y)
            if abs(d_e) > 9.0:
                continue
            same = abs((h - ego.yaw + math.pi) % (2 * math.pi) - math.pi) < math.pi / 3
            for off in (rng.uniform(16, 40), -rng.uniform(12, 30)):
                s = s_e + off
                if not (0.0 <= s <= lane.length):
                    continue
                cands.append((lane, s, same))
        rng.shuffle(cands)
        for lane, s, same in cands:
            path, s = self._lane_path(lane, s, rng)
            x, y, _ = path.pose(s)
            if min(np.hypot(x - ox, y - oy) for ox, oy in occupied) < 10.0:
                continue
            if np.hypot(x - ego.x, y - ego.y) < 12.0:
                continue
            v0 = float(rng.uniform(*self.extra_speed))
            v = float(np.clip(ego.speed + rng.uniform(-1.5, 1.5), 0.0, v0)) if same else v0
            vid = f"add-{self.stats['spawned']}"
            self.stats["spawned"] += 1
            self.active[vid] = Vehicle(vid, path, s, v, self.extra_size, v0=v0)
            return True
        return False

    # ------------------------------------------------------------------ API
    def reset(self, scene) -> list[AgentState]:
        self.rng = np.random.default_rng(scene.seed + int(round(self.t0 * 10)))
        self.active: dict[str, Vehicle] = {}
        self.pending: dict[str, Vehicle] = {}
        t = self.t0
        for vid, tr in self.tracks.items():
            veh = self._make_recorded(vid, tr)
            if veh is None or veh.t_end < t:
                continue
            if veh.rec_t[0] <= t:
                veh.s, veh.v = self._rec_target(veh, t)
                self._source_heading(veh,t)
                self.active[vid] = veh
            else:
                self.pending[vid] = veh
        # Recorded observations are never silently removed to avoid a contact.
        # The legacy centre-distance filter also removed non-overlapping cars
        # in adjacent lanes. Keep it only as an explicit historical diagnostic.
        ego = scene.ego
        self.stats['legacy_suppressed_recorded']=0
        if not self.preserve_recorded:
            for vid in [k for k, v in self.active.items()
                        if np.hypot(*(np.array(v.path.pose(v.s)[:2]) - (ego.x, ego.y))) < 0.5 * (v.size[0] + ego.length)]:
                self.active.pop(vid)
                self.stats['legacy_suppressed_recorded']+=1
        self.t, self._last_spawn = t, -math.inf
        for _ in range(self.max_extra):
            if self._count_near(ego) >= self.min_vehicles or \
                    sum(not v.recorded for v in self.active.values()) >= self.max_extra or not self._spawn(ego):
                break
        self._last_spawn = t
        return [v.state() for v in self.active.values()]

    def step(self, t, dt, ego, vehicles) -> list[AgentState]:
        t = max(float(t), self.t)
        dt = float(min(max(t - self.t, 0.0), 0.5))
        self.t = t
        # activate recorded vehicles whose track starts now (if their spot is free)
        for vid in [k for k, v in self.pending.items() if v.rec_t[0] <= t]:
            veh = self.pending.pop(vid)
            veh.s, veh.v = self._rec_target(veh, t)
            self._source_heading(veh,t)
            x, y, _ = veh.path.pose(veh.s)
            if self.preserve_recorded or np.hypot(x - ego.x, y - ego.y) > 0.5 * (veh.size[0] + ego.length) + 1.0:
                self.active[vid] = veh
            else:
                self.stats['legacy_suppressed_recorded']+=1
        others = [("ego", ego.x, ego.y, ego.speed, ego.length, ego.width,
                   ego.x + ego.speed * math.cos(ego.yaw), ego.y + ego.speed * math.sin(ego.yaw))]
        on_log = {}
        for veh in self.active.values():
            x, y, yaw = veh.path.pose(veh.s)
            others.append((veh.id, x, y, veh.v, veh.size[0], veh.size[1],
                           x + veh.v * math.cos(yaw), y + veh.v * math.sin(yaw)))
            if veh.recorded and t <= veh.t_end:
                on_log[veh.id] = abs(self._rec_target(veh, t)[0] - veh.s) < 1.0
        for veh in list(self.active.values()):
            leader = self._leader(veh, others, on_log)
            if veh.recorded:
                s_ref, v_ref = self._rec_target(veh, t)
                if t > veh.t_end:                      # log over: keep its last speed
                    v_ref = float(veh.rec_v[-1])
                v_tgt = float(np.clip(v_ref + self.k_catch * (s_ref - veh.s), 0.0, v_ref + 3.0))
                acc = float(np.clip(1.5 * (v_tgt - veh.v), -6.0, self.amax))
                if leader is not None:
                    acc = min(acc, self._idm(veh.v, max(v_tgt, 1.0), leader))
            else:
                acc = self._idm(veh.v, veh.v0, leader)
            if leader is not None and leader[0] < 0.3:
                acc = -9.0
            acc = max(acc, -9.0)
            veh.v = max(0.0, veh.v + acc * dt)
            veh.s += veh.v * dt
            veh.a = acc
            self._source_heading(veh,t)
            x, y, _ = veh.path.pose(veh.s)
            far = np.hypot(x - ego.x, y - ego.y) > 60.0
            if veh.s >= veh.path.length - 0.5:              # end of its path: stop there
                veh.s, veh.v = veh.path.length - 0.5, 0.0
            gone = (veh.s >= veh.path.length - 0.5 and far) or (veh.recorded and t > veh.t_end + 8.0 and far) or \
                (not veh.recorded and np.hypot(x - ego.x, y - ego.y) > 90.0)
            if gone:
                self.active.pop(veh.id)
        if t - self._last_spawn >= self.spawn_every:
            self._last_spawn = t
            if self._count_near(ego) < self.min_vehicles and \
                    sum(not v.recorded for v in self.active.values()) < self.max_extra:
                self._spawn(ego)
        return [v.state() for v in self.active.values()]


# --------------------------------------------------------------------------- wiring
def recorded_tracks(env, classes=("RigidNodes",)) -> dict[str, dict]:
    """Road-frame tracks of the scene's recorded actors: id -> {key, t, xy, yaw, size}."""
    tm, geo, fdt = env.traffic, env.geometry, float(env.frame_dt)
    out = {}
    for (cls, idx), rec in tm.recorded.items():
        if cls not in classes:
            continue
        frames = np.asarray(rec["frames"], dtype=int)
        order = np.argsort(frames)
        poses = [pose_from_matrix(geo.to_road(rec["c2w"][i])) for i in order]
        xy = np.array([[p[0], p[1]] for p in poses], dtype=float)
        yaw = np.unwrap(np.array([p[2] for p in poses], dtype=float))
        out[f"rec:{cls}/{idx}"] = {"key": (cls, int(idx)), "t": frames[order] * fdt, "xy": xy, "yaw": yaw,
                                   "size": tuple(float(v) for v in rec["size"])}
    return out


def install(env, keep_pedestrians: bool = True, **params) -> ReactiveTraffic:
    """Replace ``env.traffic.model`` with :class:`ReactiveTraffic` on the scene's own
    recorded vehicles.  The scenario must configure a traffic model (any, e.g.
    ``{type: idm, count: 0}``), ``traffic.assets`` and ``max_vehicles`` so that the
    asset pool for the extra vehicles exists."""
    tm = env.traffic
    tracks = recorded_tracks(env)
    model = ReactiveTraffic(tracks, env.bundle.hdmap, seed=tm.seed, **params)
    tm.source_residual_originals=set(tracks) if model.preserve_source_pose else set()
    if tm.model is not None:
        tm.model.close()
    tm.model = model
    for vid, tr in tracks.items():
        tm.edited_originals[vid] = tr["key"]            # render with the original Gaussians
    keep = [k for k in tm.recorded if keep_pedestrians and k[0] != "RigidNodes"]
    tm.set_keep(keep)
    env._reactive = model
    env._reactive_keys = {vid: tr["key"] for vid, tr in tracks.items()}
    return model


def sync_visibility(env) -> None:
    """Show exactly the recorded vehicles the model currently drives (in every
    frame: their pose is overridden per render)."""
    import torch
    keys = getattr(env, "_reactive_keys", None)
    if not keys:
        return
    present = {a.state.id for a in env.traffic.agents()}
    models = env.traffic._models
    with torch.no_grad():
        for vid, (cls, idx) in keys.items():
            m = models.get(cls)
            if m is None or not hasattr(m, "instances_fv") or idx >= m.instances_fv.shape[1]:
                continue
            m.instances_fv[:, idx] = vid in present
