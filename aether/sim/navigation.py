"""Navigation commands that match how the planners were trained.

nuScenes-trained planners (UniAD, VAD, ...) receive a command derived from
the ego's *own* future: the lateral offset of where the ego actually is
``lookahead_s`` (3 s) later, in its current heading frame, with a 2 m
threshold.  In closed loop the ego's future is unknown, so two rules are
offered:

``logged_frames`` (legacy)
    Look ``lookahead_s`` ahead along the *logged timeline*.  When the
    simulated ego is slower than the recording (queued behind a car, waiting
    to turn) the command announces a turn the ego will not reach for a long
    time, which never happens in the training labels.

``aligned`` (default)
    Look ahead along the route by the distance the ego covers in
    ``lookahead_s`` at its current speed.  A stopped or crawling ego gets
    ``STRAIGHT`` exactly as in the training labels.

Both pass through a hysteresis filter: a new command must persist for
``confirm_s`` before it is issued, and a turn command is held for at least
``hold_s`` so it does not flicker as the ego moves through a curve.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .route import LEFT, RIGHT, STRAIGHT, Route


@dataclass
class NavigationParams:
    mode: str = "aligned"              # "aligned" | "logged_frames"
    lookahead_s: float = 3.0
    lateral_threshold: float = 2.0
    min_speed: float = 0.0             # below this the aligned rule sees no motion
    confirm_s: float = 0.0             # a new command must persist this long
    hold_s: float = 1.0                # a turn command is kept at least this long


def command_from_lateral(lateral: float, threshold: float) -> int:
    if lateral >= threshold:
        return LEFT
    if lateral <= -threshold:
        return RIGHT
    return STRAIGHT


def aligned_command(route: Route, x: float, y: float, yaw: float, speed: float,
                    lookahead_s: float = 3.0, threshold: float = 2.0,
                    min_speed: float = 0.0) -> tuple[int, float]:
    """(command, lateral offset) for the point ``speed·lookahead_s`` ahead on the route."""
    s0, _, _ = route.project(x, y)
    distance = max(0.0, speed if speed > min_speed else 0.0) * lookahead_s
    if distance <= 1e-6:
        return STRAIGHT, 0.0
    px, py = route.point_at(s0 + distance)
    dx, dy = px - x, py - y
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy           # left positive
    return command_from_lateral(lateral, threshold), float(lateral)


def logged_frame_command(route: Route, x: float, y: float, yaw: float,
                         lookahead_s: float = 3.0, threshold: float = 2.0) -> tuple[int, float]:
    _, frame, _ = route.project(x, y)
    ahead = min(len(route.xy) - 1, frame + max(1, int(round(lookahead_s / route.frame_dt))))
    dx, dy = route.xy[ahead] - (x, y)
    lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return command_from_lateral(lateral, threshold), float(lateral)


class Navigator:
    """Stateful command source for one episode (call :meth:`reset` first)."""

    def __init__(self, route: Route, params: NavigationParams | None = None) -> None:
        self.route = route
        self.params = params or NavigationParams()
        if self.params.mode not in ("aligned", "logged_frames"):
            raise ValueError(f"unknown navigation mode {self.params.mode!r}")
        self.reset()

    def reset(self) -> None:
        self.issued = STRAIGHT
        self.raw = STRAIGHT
        self.lateral = 0.0
        self._issued_at = -math.inf
        self._candidate = None
        self._candidate_since = 0.0
        self._last_time: float | None = None
        self.switches = 0

    def raw_command(self, x: float, y: float, yaw: float, speed: float) -> tuple[int, float]:
        p = self.params
        if p.mode == "aligned":
            return aligned_command(self.route, x, y, yaw, speed, p.lookahead_s,
                                   p.lateral_threshold, p.min_speed)
        return logged_frame_command(self.route, x, y, yaw, p.lookahead_s, p.lateral_threshold)

    def update(self, time: float, x: float, y: float, yaw: float, speed: float) -> int:
        """Command at ``time``; repeated calls at the same time return the cached value."""
        if self._last_time is not None and abs(time - self._last_time) < 1e-9:
            return self.issued
        first = self._last_time is None
        self._last_time = time
        self.raw, self.lateral = self.raw_command(x, y, yaw, speed)
        p = self.params
        if first:
            self.issued, self._issued_at = self.raw, time
            return self.issued
        if self.raw == self.issued:
            self._candidate = None
            return self.issued
        if self._candidate != self.raw:
            self._candidate, self._candidate_since = self.raw, time
        confirmed = time - self._candidate_since >= p.confirm_s - 1e-9
        held = self.issued == STRAIGHT or time - self._issued_at >= p.hold_s - 1e-9
        if confirmed and held:
            self.issued, self._issued_at = self.raw, time
            self._candidate = None
            self.switches += 1
        return self.issued


def flips(commands: list[int], window: int = 4) -> int:
    """Count A→B→A reversals within ``window`` steps (command flicker)."""
    count = 0
    changes = [i for i in range(1, len(commands)) if commands[i] != commands[i - 1]]
    for a, b in zip(changes, changes[1:]):
        if b - a <= window and commands[b] == commands[a - 1]:
            count += 1
    return count


__all__ = ["NavigationParams", "Navigator", "aligned_command", "logged_frame_command",
           "command_from_lateral", "flips", "LEFT", "RIGHT", "STRAIGHT"]
