"""Body pitch / roll response to the ground under the vehicle."""
from __future__ import annotations

import math


class Suspension:
    """Critically damped second-order filter of the body's pitch and roll.

    The ground plane under the footprint (``GroundModel.attitude``) is the
    input; the body follows it with natural frequency ``omega`` (rad/s; cars
    are about 1-1.5 Hz, i.e. 6-9 rad/s).  This removes the frame-to-frame
    shake that reconstructed-ground noise would otherwise put on every
    camera, while a constant grade or cross-fall is reached without bias.
    ``omega <= 0`` passes the input through.
    """

    def __init__(self, omega: float = 9.0) -> None:
        self.omega = float(omega)
        self.angles = (0.0, 0.0)
        self.rates = (0.0, 0.0)

    def reset(self, pitch: float, roll: float) -> None:
        self.angles, self.rates = (pitch, roll), (0.0, 0.0)

    def step(self, pitch: float, roll: float, dt: float) -> tuple[float, float]:
        if self.omega <= 0:
            self.angles = (pitch, roll)
            return self.angles
        w = self.omega
        n = max(1, math.ceil(dt * w / 0.2))          # stable sub-steps
        h = dt / n
        (a, b), (va, vb) = self.angles, self.rates
        for _ in range(n):
            va += (w * w * (pitch - a) - 2 * w * va) * h
            vb += (w * w * (roll - b) - 2 * w * vb) * h
            a += va * h
            b += vb * h
        self.angles, self.rates = (a, b), (va, vb)
        return self.angles
