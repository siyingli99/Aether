"""Kinematic / contact-consistency metrics of simulated VRU bodies.

All metrics are computed on the posed neutral-SMPL mesh (no pose blend
shapes) against the *same* terrain the simulator uses; they measure
kinematic and contact consistency, not physical correctness (no forces).

* ``skate_speed``: mean horizontal speed (cm/s) of the *support* foot: of the
  feet whose sole is within 2 cm of the terrain, the one moving least.
* ``skate_ratio``: fraction of 20-Hz frames in which the support foot slides
  more than 2.5 cm (the GMD/OmniControl threshold, applied to the support foot).
* ``penetration``: mean depth (cm) of the lowest sole vertex below terrain.
* ``float``: mean height (cm) of the *lower* foot above terrain while the
  body is supported (no foot within 2 cm) -- a floating body.
* ``support_err``: mean |height| of the lower foot (cm).
* ``pelvis_jerk``: RMS vertical jerk of the pelvis (m/s^3): jitter from
  per-frame re-grounding shows up here.
* ``pose_jump``: 99th percentile of per-frame joint-angle change (deg) --
  discontinuities.
* ``facing_err``: mean |facing - velocity heading| (deg) while moving > 0.5 m/s.
* ``phantom_gait``: fraction of frames with root speed < 0.1 m/s whose
  feet move > 0.3 m/s (legs walking in place), and the converse
  ``frozen_gait``: root speed > 0.6 m/s with both feet static.
"""
from __future__ import annotations

import math

import numpy as np

from .smpl import SMPLMesh


def sole_heights(mesh: SMPLMesh, P, G, terrain):
    """(T, 2) lowest sole height above terrain per foot, (T, 2, 3) per-foot sole centroid."""
    V = mesh.skin(P, G, mesh.sole)                      # (T, S, 3)
    tz = terrain(V[..., 0].ravel(), V[..., 1].ravel()).reshape(V.shape[:2])
    h = V[..., 2] - tz
    out_h = np.zeros((len(P), 2))
    cen = np.zeros((len(P), 2, 3))
    for s in (0, 1):
        m = mesh.sole_side == s
        out_h[:, s] = h[:, m].min(1)
        cen[:, s] = V[:, m].mean(1)
    return out_h, cen


def body_metrics(mesh: SMPLMesh, P, G, root_xy, facing, terrain, hz: float, body_q=None) -> dict:
    P, G = np.asarray(P), np.asarray(G)
    h, cen = sole_heights(mesh, P, G, terrain)
    dt = 1.0 / hz
    # support foot: among feet whose sole is within 2 cm of the terrain in both frames, the one
    # moving least (a planted foot should not move; the swing foot may brush the ground)
    sp_f = np.linalg.norm(cen[1:, :, :2] - cen[:-1, :, :2], axis=-1) / dt       # (T-1, 2)
    on = (h[1:] < 0.02) & (h[:-1] < 0.02)
    sp_m = np.where(on, sp_f, np.inf)
    slide = sp_m.min(1)
    ok = np.isfinite(slide)
    skate_speed = float(slide[ok].mean() * 100) if ok.any() else 0.0
    step = max(1, int(round(hz / 20)))
    s20 = np.where(ok, slide, 0.0)[::step] / 20.0          # metres per 1/20 s
    skate_ratio = float(np.mean(s20 > 0.025))
    pen = np.maximum(0.0, -h)
    low = h.min(1)
    flo = np.maximum(0.0, low - 0.02)
    pz = P[:, 0, 2]
    jerk = np.diff(pz, 3) / dt ** 3 if len(pz) > 3 else np.zeros(1)
    # pose continuity
    if body_q is not None:
        bq = np.asarray(body_q)
        d = np.abs(np.sum(bq[1:] * bq[:-1], -1)).clip(0, 1)
        ang = np.degrees(2 * np.arccos(d))
        pose_jump = float(np.percentile(ang.max(1), 99))
    else:
        pose_jump = float("nan")
    rxy = np.asarray(root_xy)
    v = np.diff(rxy, axis=0) / dt
    spd = np.linalg.norm(v, axis=1)
    hv = np.arctan2(v[:, 1], v[:, 0])
    fac = np.asarray(facing)[1:]
    mv = spd > 0.5
    ferr = np.degrees(np.abs((fac - hv + np.pi) % (2 * np.pi) - np.pi))
    foot_sp = np.linalg.norm(np.diff(P[:, [7, 8], :2], axis=0), axis=-1) / dt
    phantom = (spd < 0.1) & (foot_sp.max(1) > 0.3)
    frozen = (spd > 0.6) & (foot_sp.max(1) < 0.05)
    return dict(skate_ratio=skate_ratio, skate_speed_cms=skate_speed,
                penetration_cm=float(pen.mean() * 100), penetration_max_cm=float(pen.max() * 100),
                float_cm=float(flo.mean() * 100), support_err_cm=float(np.abs(low).mean() * 100),
                pelvis_jerk=float(np.sqrt(np.mean(jerk ** 2))), pose_jump_deg_p99=pose_jump,
                facing_err_deg=float(ferr[mv].mean()) if mv.any() else float("nan"),
                phantom_gait=float(phantom.mean()), frozen_gait=float(frozen.mean()))


def root_metrics(root_xy, hz: float) -> dict:
    rxy = np.asarray(root_xy)
    dt = 1.0 / hz
    v = np.diff(rxy, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    return dict(acc_max=float(np.linalg.norm(a, axis=1).max()) if len(a) else 0.0,
                jerk_rms=float(np.sqrt(np.mean(np.sum(j ** 2, 1)))) if len(j) else 0.0)
