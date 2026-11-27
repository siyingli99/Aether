"""Online behaviour of pedestrians and riders: intent states coupled to root motion.

Every simulation step the agent perceives the *current* state of the ego and
the other vehicles (through a reaction delay and, optionally, an attention
model -- both scenario parameters), never their future.  Its state machine
then sets a speed / direction / facing command for the root layer and a gaze
target for the body layer:

Pedestrian::

    WALK -> APPROACH -> WAIT -(gap accepted)-> START -> CROSS -> DONE
              |  (gap accepted while walking: no stop) ^      |
              +----------------------------------------+      +-> HESITATE (stop before the conflict, resume)
                                                              +-> RUN (speed up to clear)
                                                              +-> RETREAT (back to the kerb) -> WAIT

Rider (bicycle / scooter / motorcycle)::

    RIDE -> YIELD (brake to a stop before the conflict) -> STOPPED (foot down) -> START -> RIDE
         -> BRAKE (threat while committed) / COAST

Gap acceptance at the kerb (or before a rider's conflict zone) is a
discrete-time hazard: the probability of starting within ``dt`` is
``1 - exp(-lambda dt)`` with ``log lambda`` linear in the perceived gap
(time-to-arrival of the most critical approaching vehicle), whether that
vehicle is yielding, and the waiting time; the coefficients are fitted on
nuScenes road-entry decisions (:mod:`aether.vru.calibrate`).  Each agent owns
a seeded random stream, so identical seeds and inputs give identical runs and
counterfactual ego interventions change only what the agent perceives.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from .body import wrap


@dataclass
class Vehicle:
    id: str
    x: float
    y: float
    yaw: float
    speed: float
    accel: float = 0.0
    length: float = 4.5
    width: float = 1.9
    is_ego: bool = False


@dataclass
class HazardModel:
    """Road-entry hazard (per second), complementary log-log in the current state:

    log lambda = b0 + b_gap*gap [+ b_novehicle if no approaching vehicle] + b_yield*yielding
                 + b_wait*min(waited, 10) + b_cw*crosswalk + b_dist*min(dist_to_kerb, 4) + b_speed*speed

    Defaults: maximum-likelihood fit on nuScenes train road entries (aether.vru.calibrate;
    7147 decision samples, 1138 crossings; scene-bootstrap 95 % CI of b_gap 0.10-0.30).
    ``b_yield`` is not identifiable in nuScenes (1.2 % of samples) and is a prior."""
    b0: float = -2.089
    b_gap: float = 0.197
    b_novehicle: float = 0.889
    b_yield: float = 2.0
    b_wait: float = 0.093
    b_cw: float = 0.621
    b_dist: float = -4.474
    b_speed: float = 2.024
    cap: float = 12.0
    source: str = "nuscenes-train-mle"

    def rate(self, gap: float, yielding: bool, waited: float, crosswalk: bool = True, dist: float = 0.0,
             speed: float = 0.0) -> float:
        nov = gap >= self.cap - 1e-6
        z = (self.b0 + (self.b_novehicle if nov else self.b_gap * min(gap, self.cap)) + self.b_yield * float(yielding)
             + self.b_wait * min(waited, 10.0) + self.b_cw * float(crosswalk)
             + self.b_dist * min(max(dist, 0.0), 4.0) + self.b_speed * min(speed, 2.5))
        return float(math.exp(min(z, 5.0)))


@dataclass
class PedBehaviorParams:
    speed: float = 1.3             # m/s preferred walking speed
    cross_factor: float = 1.08     # crossing speed / walking speed
    run_factor: float = 1.6
    comfort_decel: float = 0.8     # m/s^2 to stop at the kerb
    reaction: float = 0.6          # s perception delay
    obs_range: float = 60.0        # m
    attentive: bool = True         # False: perception refreshed only during glances (distraction)
    glance_period: float = 2.5     # s between glances when inattentive
    look_lead: float = 0.8         # s final look at the critical vehicle before stepping off
    safety_margin: float = 1.0     # s, mid-crossing threat margin
    abort_depth: float = 1.2       # m into the road below which a threatened pedestrian retreats
    min_gap_hard: float = 2.0      # s, no entry into shorter gaps (0/92 such entries in nuScenes)
    hazard: HazardModel = field(default_factory=HazardModel)
    # controlled stress tests (E6): start crossing when the ego meets a trigger instead of by gap
    # acceptance; ``reactive`` False also disables mid-crossing reactions (a fixed hazard)
    trigger: dict | None = None    # {arrival_ttc: s} | {ttc: s} | {distance: m}
    reactive: bool = True
    start_lag: float = 1.3         # s, extra time to reach the conflict from standing (root speed lag tau_v)


@dataclass
class RiderBehaviorParams:
    speed: float = 4.5
    a_max: float = 1.0
    brake: float = 2.5
    hard_brake: float = 4.5
    comfort_decel: float = 1.5
    reaction: float = 0.7
    obs_range: float = 80.0
    attentive: bool = True
    glance_period: float = 2.0
    look_lead: float = 0.6
    safety_margin: float = 1.2
    min_gap_hard: float = 2.0
    stop_margin: float = 2.2       # m between the bike centre and the road edge when stopped
    hazard: HazardModel = field(default_factory=lambda: HazardModel(b0=-2.6, b_gap=0.5, b_novehicle=3.4, b_yield=2.0, b_wait=0.08, b_cw=0.0, b_dist=0.0, b_speed=0.0,
        source="prior-rider (nuScenes has too few rider decisions to fit)"))
    # controlled stress tests (E6), as for pedestrians: the rider holds at the kerb until the ego
    # meets the trigger, then rides across; ``reactive`` False disables mid-crossing braking
    trigger: dict | None = None
    reactive: bool = True


class Path:
    """Polyline with arc-length lookup (road frame)."""

    def __init__(self, xy):
        self.xy = np.asarray(xy, float).reshape(-1, 2)
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.r_[0.0, np.cumsum(self.seg_len)]
        self.length = float(self.cum[-1])

    def point(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1))
        t = (s - self.cum[i]) / max(self.seg_len[i], 1e-9)
        return self.xy[i] + t * (self.xy[i + 1] - self.xy[i])

    def heading(self, s: float) -> float:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1))
        v = self.xy[i + 1] - self.xy[i]
        return math.atan2(v[1], v[0])

    def project(self, p) -> tuple[float, float]:
        """(arc length of the closest point, lateral distance)."""
        p = np.asarray(p, float)
        best, bd = 0.0, float("inf")
        for i, L in enumerate(self.seg_len):
            a, v = self.xy[i], self.xy[i + 1] - self.xy[i]
            t = float(np.clip(np.dot(p - a, v) / max(L * L, 1e-12), 0, 1))
            d = float(np.hypot(*(a + t * v - p)))
            if d < bd:
                best, bd = float(self.cum[i] + t * L), d
        return best, bd


def conflict_with(path: Path, s_from: float, s_to: float, v: Vehicle, lat_tol: float = 1.5,
                  max_ahead: float = 80.0):
    """Where vehicle ``v`` (moving along its heading) crosses the path between arcs
    ``s_from``..``s_to``: (arc on path, distance ahead of the vehicle) or None."""
    c, s_ = math.cos(v.yaw), math.sin(v.yaw)
    best = None
    s = s_from
    step = 0.5
    while s <= s_to + 1e-6:
        p = path.point(s)
        rel = p - np.array([v.x, v.y])
        ahead = rel[0] * c + rel[1] * s_
        lat = -rel[0] * s_ + rel[1] * c
        if 0.0 < ahead < max_ahead and abs(lat) < lat_tol + 0.5 * v.width:
            if best is None or abs(lat) < best[2]:
                best = (s, ahead - 0.5 * v.length, abs(lat))
        s += step
    return None if best is None else best[:2]


def is_yielding(v: Vehicle, dist: float) -> bool:
    """The vehicle is visibly braking to stop short of the conflict, or crawling close to it."""
    if v.speed < 1.0 and dist < 12.0:
        return True
    if v.accel < -0.8 and v.speed > 0.5:
        stop = v.speed * v.speed / (2 * -v.accel)
        return stop < dist - 1.0
    return False


class _Perception:
    """Delayed (and optionally glance-gated) view of the vehicles."""

    def __init__(self, reaction: float, attentive: bool, glance_period: float, obs_range: float, rng):
        self.reaction, self.attentive, self.glance_period, self.obs_range = reaction, attentive, glance_period, obs_range
        self.buf: deque = deque()
        self.snapshot: list[Vehicle] = []
        self.snapshot_t = 0.0
        self.now = 0.0
        self.next_glance = float(rng.uniform(0, glance_period)) if not attentive else 0.0
        self.rng = rng
        self.glancing = attentive

    def update(self, t: float, vehicles: list[Vehicle], me: np.ndarray) -> list[Vehicle]:
        self.now = t
        vis = [v for v in vehicles if math.hypot(v.x - me[0], v.y - me[1]) <= self.obs_range]
        self.buf.append((t, vis))
        cur = None
        while self.buf and self.buf[0][0] <= t - self.reaction + 1e-9:
            cur = self.buf.popleft()
        if cur is not None:
            self.buf.appendleft(cur)              # keep the latest delayed sample
            if self.attentive or t >= self.next_glance:
                self.snapshot = cur[1]
                self.snapshot_t = cur[0]
                if not self.attentive:
                    self.next_glance = t + self.glance_period * float(self.rng.uniform(0.6, 1.4))
                    self.glancing = True
            else:
                self.glancing = False
        return self.snapshot


@dataclass
class Command:
    speed: float
    direction: float | None
    facing: float | None
    gaze: np.ndarray | None          # world xy the head looks at (None: straight ahead)
    mode: str
    pedal: str = "pedal"             # riders: pedal / coast / brake / stopped


class PedestrianBehavior:
    """Pedestrian intent along a path with a road-crossing interval [s_enter, s_exit]."""

    def __init__(self, path, s_enter: float | None, s_exit: float | None, params: PedBehaviorParams | None = None,
                 seed: int = 0, crosswalk: bool = True, start_mode: str = "WALK"):
        self.path = path if isinstance(path, Path) else Path(path)
        self.s_enter = s_enter if s_enter is not None else -1.0
        self.s_exit = s_exit if s_exit is not None else -1.0
        self.p = params or PedBehaviorParams()
        self.rng = np.random.default_rng(seed)
        self.crosswalk = crosswalk
        self.mode = start_mode
        self.waited = 0.0
        self.t_mode = 0.0
        self.accepted_at = None
        self.look_until = None
        self.hold_s = None
        self.retreat_target = None
        self.log: list[tuple[float, str]] = []
        self.perc = _Perception(self.p.reaction, self.p.attentive, self.p.glance_period, self.p.obs_range, self.rng)
        self.decisions: list[dict] = []

    def _set(self, t, mode):
        if mode != self.mode:
            self.log.append((t, mode))
            self.mode = mode
            self.t_mode = t

    def _threat(self, seen, s_from, s_to):
        """Most critical perceived vehicle for the path interval: (tta, vehicle, arc, dist, yielding)."""
        best = None
        stopped_yielder = None
        for v in seen:
            if v.speed < 0.3:
                # a vehicle standing just before the crossing is yielding (it is not a threat)
                c = conflict_with(self.path, s_from, s_to, v)
                if c is not None and c[1] < 15.0:
                    stopped_yielder = (self.p.hazard.cap, v, c[0], c[1], True)
                continue
            c = conflict_with(self.path, s_from, s_to, v)
            if c is None:
                continue
            s_c, dist = c
            # the percept is ``age`` seconds old: extrapolate the vehicle at constant acceleration
            age = max(self.perc.now - self.perc.snapshot_t, 0.0)
            a = v.accel
            if a < 0 and v.speed + a * age < 0:
                age_eff = v.speed / -a
            else:
                age_eff = age
            dist = dist - (v.speed * age_eff + 0.5 * a * age_eff * age_eff)
            from dataclasses import replace as _rep
            v = _rep(v, speed=max(v.speed + a * age_eff, 0.0))
            tta = max(dist, 0.0) / max(v.speed, 0.1)
            y = is_yielding(v, dist)
            if best is None or tta < best[0]:
                best = (tta, v, s_c, dist, y)
        return best if best is not None else stopped_yielder

    def step(self, t: float, dt: float, s: float, speed: float, xy: np.ndarray, vehicles: list[Vehicle]) -> Command:
        self._speed_now = speed
        p = self.p
        self._vehicles_now = vehicles
        seen = self.perc.update(t, vehicles, xy)
        has_cross = self.s_exit > self.s_enter >= 0
        look_ahead = self.path.point(min(s + 1.2, self.path.length))
        d = look_ahead - xy
        direction = math.atan2(d[1], d[0]) if np.hypot(*d) > 0.05 else self.path.heading(s)
        cross_dir = self.path.heading(self.s_enter + 0.5) if has_cross else direction
        gaze = None
        v_walk = p.speed
        if has_cross and self.mode == "WALK" and s < self.s_enter:
            thr = self._threat(seen, self.s_enter, self.s_exit)
            gaze = None if thr is None else np.array([thr[1].x, thr[1].y])
            to_kerb = self.s_enter - s
            # distance needed to stop at the kerb, including the body's slowing-down lag
            stop_d = speed * speed / (2 * p.comfort_decel) + 0.35 + 0.5 * speed
            if to_kerb < 4.0:
                # within 4 m of the kerb the entry hazard runs every step (the fitted state includes
                # the distance and the walking speed); not entered by the stopping point -> stop at the kerb
                if self._accept(t, dt, thr, rolling=False, dist=to_kerb, speed=speed):
                    self._set(t, "CROSS")
                elif to_kerb < stop_d + 0.2:
                    self._set(t, "APPROACH")
            if self.mode == "WALK":
                return Command(v_walk, direction, None, gaze, self.mode)
        if has_cross and self.mode == "APPROACH":
            thr = self._threat(seen, self.s_enter, self.s_exit)
            gaze = None if thr is None else np.array([thr[1].x, thr[1].y])
            to_kerb = self.s_enter - s
            v_cmd = min(v_walk, math.sqrt(max(0.0, 2 * p.comfort_decel * max(to_kerb - 0.35, 0.0))))
            if speed < 0.15 and to_kerb < 0.8:
                self._set(t, "WAIT")
            else:
                return Command(v_cmd, direction if v_cmd > 0 else None, cross_dir, gaze, self.mode)
        if self.mode == "WAIT" or self.mode == "START":
            thr = self._threat(seen, self.s_enter, self.s_exit)
            if self.mode == "WAIT":
                self.waited += dt
                # scan: look at the critical vehicle, else alternate sides of the crossing
                if thr is not None:
                    gaze = np.array([thr[1].x, thr[1].y])
                else:
                    side = 1.0 if int(t / 1.5) % 2 == 0 else -1.0
                    g = cross_dir + side * math.pi / 2
                    gaze = xy + 15.0 * np.array([math.cos(g), math.sin(g)])
                if self._accept(t, dt, thr, rolling=False):
                    self._set(t, "START")
                    self.look_until = t + (0.0 if p.trigger is not None else float(self.rng.uniform(0.5, 1.5)) * p.look_lead)
                return Command(0.0, None, cross_dir, gaze, self.mode)
            # START: final look at the critical side, then step off
            if thr is not None:
                gaze = np.array([thr[1].x, thr[1].y])
            if t < self.look_until:
                return Command(0.0, None, cross_dir, gaze, self.mode)
            self._set(t, "CROSS")
        if self.mode in ("CROSS", "RUN", "HESITATE") and has_cross:
            if s >= self.s_exit:
                self._set(t, "DONE")
            else:
                thr = self._threat(seen, max(s, self.s_enter), self.s_exit) if p.reactive else None
                v_cross = v_walk * p.cross_factor
                if thr is not None and not thr[4]:
                    tta, veh, s_c, dist, _ = thr
                    my_t = max(s_c - s + 1.0, 0.0) / max(v_cross, 0.3)
                    danger = tta < my_t + p.safety_margin and tta < 5.0
                    if danger and s_c > s + 0.3:
                        depth = s - self.s_enter
                        clear_run = max(s_c - s + 1.5, 0.0) / (v_walk * p.run_factor)
                        if depth < p.abort_depth and tta < clear_run + 0.5:
                            self._set(t, "RETREAT")
                            self.retreat_target = self.s_enter - 0.6
                        elif tta > clear_run + 0.3:
                            self._set(t, "RUN")
                        else:
                            self._set(t, "HESITATE")
                            self.hold_s = max(s, s_c - 1.6)
                    elif self.mode != "CROSS" and not danger:
                        self._set(t, "CROSS")
                    gaze = np.array([veh.x, veh.y])
                elif self.mode != "CROSS":
                    self._set(t, "CROSS")
                if self.mode == "RUN":
                    return Command(v_walk * p.run_factor, direction, None, gaze, self.mode)
                if self.mode == "HESITATE":
                    v_cmd = min(v_cross, math.sqrt(max(0.0, 2 * 2.0 * max(self.hold_s - s, 0.0))))
                    return Command(v_cmd, direction, None, gaze, self.mode)
                if self.mode == "CROSS":
                    return Command(v_cross, direction, None, gaze, self.mode)
        if self.mode == "RETREAT":
            tgt = self.path.point(self.retreat_target)
            d = tgt - xy
            if np.hypot(*d) < 0.3 or s <= self.retreat_target + 0.1:
                self._set(t, "WAIT")
                self.waited = 0.0
                return Command(0.0, None, cross_dir, gaze, self.mode)
            return Command(v_walk, math.atan2(d[1], d[0]), None, gaze, self.mode)
        # DONE / no crossing: walk to the end of the path and stop
        rem = self.path.length - s
        v_cmd = min(v_walk, math.sqrt(max(0.0, 2 * p.comfort_decel * max(rem - 0.2, 0.0))))
        if self.mode not in ("DONE", "WALK"):
            self._set(t, "DONE")
        return Command(v_cmd, direction if rem > 0.3 else None, None, None, self.mode)

    def _triggered(self, vehicles) -> bool:
        """Controlled start: the (true, current) ego state meets ``params.trigger`` w.r.t. the
        conflict point where the path crosses the ego's heading line."""
        tr = self.p.trigger
        ego = next((v for v in vehicles if v.is_ego), None)
        if ego is None:
            return False
        c = conflict_with(self.path, self.s_enter, self.s_exit, ego, max_ahead=300.0)
        if c is None:
            return "distance" in tr and False
        s_c, dist = c
        if "distance" in tr:
            return dist <= float(tr["distance"])
        ttc = max(dist, 0.0) / max(ego.speed, 0.1)
        if "ttc" in tr:
            return ttc <= float(tr["ttc"])
        if hasattr(self, "_travel_time"):          # riders: from where they are, at their current speed
            walk = self._travel_time(max(s_c - self._s_now, 0.0), self._speed_now)
        else:
            walk = max(s_c - self.s_enter, 0.0) / max(self.p.speed * self.p.cross_factor, 0.3)
            if getattr(self, "_speed_now", 0.0) < 0.2:
                walk += self.p.start_lag      # arrival_ttc refers to the actual arrival, start-up included
        return ttc <= float(tr["arrival_ttc"]) + walk

    def _accept(self, t, dt, thr, rolling: bool, dist: float = 0.0, speed: float = 0.0) -> bool:
        p = self.p
        if p.trigger is not None:
            ok = self._triggered(self._vehicles_now)
            self.decisions.append(dict(t=t, trigger=True, accept=ok))
            return ok
        if thr is None:
            gap, yielding = p.hazard.cap, False
        else:
            gap, yielding = thr[0], thr[4]
        if gap < p.min_gap_hard and not yielding:
            ok = False
        else:
            lam = p.hazard.rate(gap, yielding, self.waited, self.crosswalk, dist=dist, speed=speed)
            prob = 1.0 - math.exp(-lam * dt)
            ok = bool(self.rng.random() < prob)
        self.decisions.append(dict(t=t, gap=float(gap), yielding=bool(yielding), waited=self.waited,
                                   rolling=rolling, accept=ok))
        return ok


class RiderBehavior:
    """A rider along a path that crosses traffic in [s_enter, s_exit] (may be empty: plain riding)."""

    def __init__(self, path, s_enter: float | None, s_exit: float | None, params: RiderBehaviorParams | None = None,
                 seed: int = 0):
        self.path = path if isinstance(path, Path) else Path(path)
        self.s_enter = s_enter if s_enter is not None else -1.0
        self.s_exit = s_exit if s_exit is not None else -1.0
        self.p = params or RiderBehaviorParams()
        self.rng = np.random.default_rng(seed)
        self.mode = "RIDE"
        self.waited = 0.0
        self.t_mode = 0.0
        self.look_until = None
        self.log: list[tuple[float, str]] = []
        self.decisions: list[dict] = []
        self.perc = _Perception(self.p.reaction, self.p.attentive, self.p.glance_period, self.p.obs_range, self.rng)
        self.committed = False

    def _set(self, t, mode):
        if mode != self.mode:
            self.log.append((t, mode))
            self.mode = mode
            self.t_mode = t

    _threat = PedestrianBehavior._threat

    _triggered = PedestrianBehavior._triggered

    def _travel_time(self, d: float, v: float) -> float:
        """Time to ride ``d`` metres from speed ``v`` (accelerating at a_max up to the cruise speed,
        plus the final look when starting from rest)."""
        p = self.p
        a, vm = max(p.a_max, 0.1), max(p.speed, 0.5)
        t0 = p.look_lead if v < 0.1 else 0.0
        v = min(v, vm)
        t1 = (vm - v) / a
        d1 = 0.5 * (v + vm) * t1
        if d <= d1:
            return t0 + (-v + math.sqrt(v * v + 2 * a * d)) / a
        return t0 + t1 + (d - d1) / vm

    def step(self, t, dt, s, speed, xy, vehicles) -> Command:
        p = self.p
        self._vehicles_now, self._s_now, self._speed_now = vehicles, s, speed
        seen = self.perc.update(t, vehicles, xy)
        has_cross = self.s_exit > self.s_enter >= 0
        la = self.path.point(min(s + max(2.0, speed * 0.8), self.path.length))
        d = la - xy
        direction = math.atan2(d[1], d[0]) if np.hypot(*d) > 0.05 else self.path.heading(s)
        gaze = None
        if has_cross and not self.committed and (s < self.s_enter or self.mode in ("YIELD", "STOPPED", "START")):
            thr = self._threat(seen, self.s_enter, self.s_exit)
            gaze = None if thr is None else np.array([thr[1].x, thr[1].y])
            to_c = self.s_enter - s
            stop_d = speed * speed / (2 * p.comfort_decel) + 1.0
            if self.mode == "RIDE" and to_c < 1.4 * stop_d + 3.0:
                if self._accept(t, dt, thr, rolling=True):
                    self.committed = True
                else:
                    self._set(t, "YIELD")
            if self.mode == "YIELD" and p.trigger is not None and self._accept(t, dt, thr, rolling=True):
                self.committed = True          # rolling start: the trigger fired while slowing down
                self._set(t, "RIDE")
            elif self.mode == "YIELD":
                # stop with the front wheel ~1 m before the road edge (path point = bike centre)
                v_cmd = math.sqrt(max(0.0, 2 * p.comfort_decel * max(to_c - p.stop_margin, 0.0)))
                if speed < 0.1:
                    self._set(t, "STOPPED")
                return Command(min(v_cmd, p.speed), direction, None, gaze, self.mode,
                               pedal="brake" if v_cmd < speed - 0.3 else "coast")
            if self.mode == "STOPPED":
                self.waited += dt
                if self._accept(t, dt, thr, rolling=False):
                    self._set(t, "START")
                    self.look_until = t + p.look_lead
                return Command(0.0, None, None, gaze, self.mode, pedal="stopped")
            if self.mode == "START":
                if t < self.look_until:
                    return Command(0.0, None, None, gaze, self.mode, pedal="stopped")
                self.committed = True
                self._set(t, "RIDE")
        if has_cross and self.committed and self.s_enter - 3 <= s < self.s_exit:
            thr = self._threat(seen, max(s, self.s_enter), self.s_exit) if p.reactive else None
            if thr is not None and not thr[4]:
                tta, veh, s_c, dist, _ = thr
                my_t = max(s_c - s + 2.0, 0.0) / max(speed, 0.5)
                gaze = np.array([veh.x, veh.y])
                if tta < my_t + p.safety_margin and s_c > s + 1.0 and tta < 4.0:
                    stop_needed = speed * speed / (2 * p.hard_brake)
                    if stop_needed < s_c - s - 1.0:
                        self._set(t, "BRAKE")
                        return Command(0.0, direction, None, gaze, self.mode, pedal="brake")
            if self.mode == "BRAKE":
                self._set(t, "RIDE")
        rem = self.path.length - s
        v_cmd = min(p.speed, math.sqrt(max(0.0, 2 * p.comfort_decel * max(rem - 1.0, 0.0))))
        pedal = "pedal" if v_cmd >= speed - 0.2 else ("coast" if v_cmd > speed - 1.0 else "brake")
        if speed < 0.05 and v_cmd < 0.05:
            pedal = "stopped"
        return Command(v_cmd, direction if rem > 0.5 else None, None, gaze, self.mode, pedal=pedal)

    def _accept(self, t, dt, thr, rolling):
        p = self.p
        if p.trigger is not None:
            ok = self._triggered(self._vehicles_now)
            self.decisions.append(dict(t=t, trigger=True, accept=ok, rolling=rolling))
            return ok
        gap, yielding = (p.hazard.cap, False) if thr is None else (thr[0], thr[4])
        if gap < p.min_gap_hard and not yielding:
            ok = False
        else:
            lam = p.hazard.rate(gap, yielding, self.waited, False)
            prob = 1.0 - math.exp(-lam * (0.5 if rolling else dt))
            ok = bool(self.rng.random() < prob)
        self.decisions.append(dict(t=t, gap=float(gap), yielding=bool(yielding), waited=self.waited,
                                   rolling=rolling, accept=ok))
        return ok
