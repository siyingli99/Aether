"""Fit the VRU model's free parameters on nuScenes *train* scenes and report held-out (*val*) fit.

    python -m aether.vru.calibrate --vru data/vru/nuscenes_vru.npz --cross data/vru/crossing_samples.npz \
        --out data/vru/calibration.json

1. Preferred speeds: per-track cruise speed (median speed over >= 1.5 s moving
   stretches) -> quantiles for per-agent sampling (pedestrians, cyclists,
   motorcyclists).
2. Start-up dynamics: time from rest (< 0.25 m/s) to >= 1.0 m/s, measured on
   the 2-Hz keyframes; the root model (tau_v, a_max) is simulated, sampled at
   2 Hz the same way, and fitted by minimising the 1-D Wasserstein distance.
3. Gap acceptance: complementary-log-log hazard of road entry within the next
   0.5 s given (gap, yielding vehicle, waiting time, crosswalk), maximum
   likelihood; held-out log-likelihood / AUC against a traffic-agnostic
   constant hazard (the scripted / timed-start baseline) and the
   social-force assumption (always proceed).
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def _speeds(t, xy):
    v = np.zeros(len(t))
    if len(t) < 3:
        return v
    v[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=1) / np.maximum(t[2:] - t[:-2], 1e-3)
    v[0], v[-1] = v[1], v[-2]
    return v


def cruise_speeds(d, cls, split):
    out = []
    names = dict(zip(d["ego_names"], d["split"]))
    for i in range(len(d["cls"])):
        if d["cls"][i] != cls or names[d["scene"][i]] != split:
            continue
        t, xy = d["t"][i], d["xy"][i]
        if len(t) < 4 or np.any(np.diff(t) > 0.7):
            continue
        v = _speeds(t, xy)
        mv = v > (0.5 if cls == "pedestrian" else 1.5)
        # stretches of >= 3 samples
        run, best = [], []
        for k, m in enumerate(list(mv) + [False]):
            if m:
                run.append(k)
            else:
                if len(run) >= 3:
                    best.append(np.median(v[run]))
                run = []
        if best:
            out.append(float(np.median(best)))
    return np.array(out)


def start_times(d, split):
    names = dict(zip(d["ego_names"], d["split"]))
    out, cruise = [], []
    for i in range(len(d["cls"])):
        if d["cls"][i] != "pedestrian" or names[d["scene"][i]] != split:
            continue
        t, xy = d["t"][i], d["xy"][i]
        if len(t) < 6 or np.any(np.diff(t) > 0.7):
            continue
        v = _speeds(t, xy)
        for k in range(2, len(t) - 2):
            if v[k - 1] < 0.25 and v[k - 2] < 0.25 and v[k] >= 0.25:
                for m in range(k, min(len(t), k + 8)):
                    if v[m] >= 1.0:
                        out.append(t[m] - t[k - 1])
                        cruise.append(float(np.max(v[m:m + 4])))
                        break
    return np.array(out), np.array(cruise)


def sim_start_times(tau, a_max, cruise, rng, dt=1 / 15):
    from .body import PedRoot, RootParams
    res = []
    for vc in cruise:
        r = PedRoot(np.zeros(2), 0.0, RootParams(tau_v=tau, a_max=a_max))
        phase = rng.uniform(0, 0.5)                    # keyframe phase relative to the start
        T = np.arange(0, 6, dt)
        xs = []
        for k, tt in enumerate(T):
            r.step(dt, vc if tt >= 1.0 else 0.0, 0.0)
            xs.append(r.xy[0])
        xs = np.array(xs)
        kt = np.arange(phase, 6 - 0.5, 0.5)
        kx = np.interp(kt, T, xs)
        xy = np.c_[kx, np.zeros_like(kx)]
        v = _speeds(kt, xy)
        st = None
        for k in range(2, len(kt) - 2):
            if v[k - 1] < 0.25 and v[k - 2] < 0.25 and v[k] >= 0.25:
                for m in range(k, min(len(kt), k + 8)):
                    if v[m] >= 1.0:
                        st = kt[m] - kt[k - 1]
                        break
                break
        if st is not None:
            res.append(st)
    return np.array(res)


def wasserstein(a, b):
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b))


def onset_alignment(d, split):
    """Misaligned starts (body yaw > 45 deg off the departure direction at rest): time from the
    motion onset to body alignment (< 30 deg), negative = aligned before moving.  Returns
    (lags, misalignments_deg, cruise)."""
    names = dict(zip(d["ego_names"], d["split"]))
    lags, mis, cru = [], [], []
    for i in range(len(d["cls"])):
        if d["cls"][i] != "pedestrian" or names[d["scene"][i]] != split:
            continue
        t, xy, yw = d["t"][i], d["xy"][i], np.unwrap(d["yaw"][i])
        if len(t) < 8 or np.any(np.diff(t) > 0.7):
            continue
        v = _speeds(t, xy)
        for k in range(2, len(t) - 2):
            if v[k - 1] < 0.25 and v[k - 2] < 0.25 and v[k] >= 0.25:
                m = next((m for m in range(k, min(len(t), k + 8)) if v[m] >= 1.0), None)
                if m is None:
                    break
                fin = xy[min(m + 2, len(t) - 1)] - xy[k - 1]
                hf = math.atan2(fin[1], fin[0])
                err = np.degrees(np.abs((yw - hf + np.pi) % (2 * np.pi) - np.pi))
                if err[k - 1] <= 45:
                    break
                al = next((q for q in range(k - 1, len(t)) if err[q] < 30), None)
                if al is None:
                    break
                onset = 0.5 * (t[k - 1] + t[k])
                lags.append(t[al] - onset)
                mis.append(err[k - 1])
                cru.append(float(np.max(v[m:m + 4])))
                break
    return np.array(lags), np.array(mis), np.array(cru)


def sim_onset_alignment(mis, cru, params, rng, mode="ours", dt=1 / 15):
    from .body import PedRoot
    out = []
    for m0, vc in zip(mis, cru):
        r = PedRoot(np.zeros(2), math.radians(m0), params)
        phase = rng.uniform(0, 0.5)
        T = np.arange(0, 6, dt)
        fac = []
        for tt in T:
            go = tt >= 1.0
            if mode == "ours":
                r.step(dt, vc if go else 0.0, 0.0 if go else None, None)
                fac.append(r.facing)
            else:                                   # scripted / social force: body yaw = path / velocity at once
                fac.append(0.0 if go else math.radians(m0))
        kt = np.arange(phase, 6, 0.5)
        f = np.interp(kt, T, fac)
        on = 1.0
        # keyframe-quantised onset as in the real measurement
        k1 = int(np.searchsorted(kt, on))
        onset = 0.5 * (kt[max(k1 - 1, 0)] + kt[min(k1, len(kt) - 1)])
        al = next((q for q in range(max(k1 - 1, 0), len(kt)) if abs(math.degrees(f[q])) < 30), None)
        if al is not None:
            out.append(kt[al] - onset)
    return np.array(out)


# ----------------------------------------------------------------------------- hazard
FEATS = ("gap", "yield", "waited", "crosswalk")


def design(c, cap=12.0):
    yielding = ((c["veh_decel"] > 0.8) & (c["veh_speed"] ** 2 / (2 * np.maximum(c["veh_decel"], 1e-3)) < c["gap_dist"] - 1.0)) \
        | ((c["veh_speed"] < 1.0) & (c["gap_dist"] < 12))
    nov = (c["gap"] >= cap - 1e-6).astype(float)
    X = np.c_[np.ones(len(c["gap"])), np.minimum(c["gap"], cap) * (1 - nov), nov, yielding.astype(float),
              np.minimum(c["waited"], 10.0), c["crosswalk"].astype(float), np.minimum(c["dist_curb"], 4.0),
              np.minimum(c["ped_speed"], 2.5)]
    return X


NAMES = ("b0", "b_gap", "b_novehicle", "b_yield", "b_wait", "b_cw", "b_dist", "b_speed")
KIN = [0, 6, 7]


def cloglog_nll(beta, X, y, w=0.5):
    z = np.clip(X @ beta, -20, 5)
    lam = np.exp(z)
    p = 1 - np.exp(-lam * w)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_hazard(X, y, l2=1e-2):
    from scipy.optimize import minimize
    f = lambda b: cloglog_nll(b, X, y) + l2 * float(np.sum(b[1:] ** 2))
    r = minimize(f, np.zeros(X.shape[1]), method="L-BFGS-B")
    return r.x


def auc(score, y):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vru", required=True)
    ap.add_argument("--cross", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    z = np.load(a.vru, allow_pickle=True)
    d = {k: z[k] for k in z.files}                 # materialise once (npz members decompress on every access)
    rng = np.random.default_rng(0)
    res = {"source": "nuScenes v1.0-trainval, official train/val split"}
    q = np.linspace(0, 1, 21)
    for cls in ("pedestrian", "bicycle", "motorcycle"):
        tr, va = cruise_speeds(d, cls, "train"), cruise_speeds(d, cls, "val")
        res[f"speed_{cls}"] = dict(quantiles=np.quantile(tr, q).round(3).tolist() if len(tr) else [],
                                   n_train=len(tr), n_val=len(va),
                                   median_train=float(np.median(tr)) if len(tr) else None,
                                   median_val=float(np.median(va)) if len(va) else None)
    st_tr, cr_tr = start_times(d, "train")
    st_va, cr_va = start_times(d, "val")
    best = None
    grid = []
    for tau in (0.45, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5):
        for amax in (0.6, 0.8, 1.0, 1.3, 1.8):
            sim = sim_start_times(tau, amax, cr_tr[:120], rng)
            w = wasserstein(sim, st_tr)
            grid.append((tau, amax, w))
            if best is None or w < best[2]:
                best = (tau, amax, w)
    tau, amax, _ = best
    sim_va = sim_start_times(tau, amax, cr_va, rng)
    default = sim_start_times(0.55, 1.3, cr_va, rng)
    res["startup"] = dict(tau_v=tau, a_max=amax, n_train=len(st_tr), n_val=len(st_va),
                          w1_val_fitted=wasserstein(sim_va, st_va), w1_val_default=wasserstein(default, st_va),
                          w1_val_instant=wasserstein(np.full(len(st_va), 0.5), st_va),
                          real_val_quantiles=np.quantile(st_va, [0.1, 0.5, 0.9]).round(2).tolist(),
                          sim_val_quantiles=np.quantile(sim_va, [0.1, 0.5, 0.9]).round(2).tolist(),
                          grid=[list(map(float, g)) for g in grid])
    lg_tr, mi_tr, cr_tr2 = onset_alignment(d, "train")
    lg_va, mi_va, cr_va2 = onset_alignment(d, "val")
    from .body import RootParams
    best_r = None
    for rate in (45, 60, 90, 120, 180):
        p = RootParams(tau_v=tau, a_max=amax, start_face_rate=math.radians(rate))
        w = wasserstein(sim_onset_alignment(mi_tr, cr_tr2, p, rng), lg_tr)
        if best_r is None or w < best_r[1]:
            best_r = (rate, w)
    p = RootParams(tau_v=tau, a_max=amax, start_face_rate=math.radians(best_r[0]))
    sim_va = sim_onset_alignment(mi_va, cr_va2, p, rng)
    snap = sim_onset_alignment(mi_va, cr_va2, p, rng, mode="snap")
    res["onset_alignment"] = dict(start_face_rate_deg=best_r[0], n_train=len(lg_tr), n_val=len(lg_va),
                                  real_val_median=float(np.median(lg_va)) if len(lg_va) else None,
                                  real_val_frac_after_onset=float(np.mean(lg_va > 0)) if len(lg_va) else None,
                                  sim_val_median=float(np.median(sim_va)) if len(sim_va) else None,
                                  w1_val_ours=wasserstein(sim_va, lg_va) if len(lg_va) else None,
                                  w1_val_snap=wasserstein(snap, lg_va) if len(lg_va) else None)
    if a.cross:
        c = np.load(a.cross, allow_pickle=True)
        X, y = design(c), c["label"].astype(float)
        tr, va = c["split"] == "train", c["split"] == "val"
        beta = fit_hazard(X[tr], y[tr])
        const = fit_hazard(X[tr][:, :1], y[tr])
        kin = fit_hazard(X[tr][:, KIN], y[tr])
        # scene-level bootstrap CIs
        sc = c["scene"][tr]
        us = np.unique(sc)
        idx_tr = np.where(tr)[0]
        brng = np.random.default_rng(0)
        boot = []
        for _ in range(100):
            pick = brng.choice(us, len(us))
            ii = np.concatenate([idx_tr[sc == u] for u in pick])
            boot.append(fit_hazard(X[ii], y[ii]))
        boot = np.array(boot)
        nll = lambda b, XX, yy: cloglog_nll(b, XX, yy) / len(yy)
        p_full = 1 - np.exp(-np.exp(X[va] @ beta) * 0.5)
        p_kin = 1 - np.exp(-np.exp(X[va][:, KIN] @ kin) * 0.5)
        res["hazard"] = dict(beta=dict(zip(NAMES, map(float, beta))),
                             ci95={n: np.percentile(boot[:, i], [2.5, 97.5]).round(3).tolist() for i, n in enumerate(NAMES)},
                             nll_val_kinematic_only=nll(kin, X[va][:, KIN], y[va]), auc_val_kinematic_only=auc(p_kin, y[va]),
                             n_train=int(tr.sum()), n_val=int(va.sum()), entries_train=int(y[tr].sum()),
                             entries_val=int(y[va].sum()),
                             nll_val=nll(beta, X[va], y[va]), nll_val_constant=nll(const, X[va][:, :1], y[va]),
                             auc_val=auc(p_full, y[va]),
                             auc_val_gap_only=auc(np.minimum(c["gap"][va], 12), y[va]),
                             brier_val=float(np.mean((p_full - y[va]) ** 2)),
                             brier_val_constant=float(np.mean((1 - np.exp(-np.exp(const[0]) * 0.5) - y[va]) ** 2)),
                             brier_val_always_go=float(np.mean((1.0 - y[va]) ** 2)))
        # scene-grouped 5-fold cross-validation over all scenes (val alone has few vehicle gaps)
        scenes = np.unique(c["scene"])
        frng = np.random.default_rng(1)
        fold = dict(zip(scenes, frng.integers(0, 5, len(scenes))))
        f_of = np.array([fold[x] for x in c["scene"]])
        cv = {"full": [], "kinematic": [], "constant": [], "y": [], "gap": []}
        for k in range(5):
            trk, tek = f_of != k, f_of == k
            b_f = fit_hazard(X[trk], y[trk]); b_k = fit_hazard(X[trk][:, KIN], y[trk]); b_c = fit_hazard(X[trk][:, :1], y[trk])
            cv["full"].append(1 - np.exp(-np.exp(X[tek] @ b_f) * 0.5))
            cv["kinematic"].append(1 - np.exp(-np.exp(X[tek][:, KIN] @ b_k) * 0.5))
            cv["constant"].append(np.full(tek.sum(), 1 - np.exp(-np.exp(b_c[0]) * 0.5)))
            cv["y"].append(y[tek]); cv["gap"].append(c["gap"][tek])
        yy = np.concatenate(cv["y"]); gg = np.concatenate(cv["gap"])
        ll = lambda p: float(-np.mean(yy * np.log(np.clip(p, 1e-9, 1)) + (1 - yy) * np.log(np.clip(1 - p, 1e-9, 1))))
        veh = gg < 11.99
        res["hazard"]["cv5"] = {m: dict(nll=ll(np.concatenate(cv[m])), auc=auc(np.concatenate(cv[m]), yy),
                                        auc_vehicle_present=auc(np.concatenate(cv[m])[veh], yy[veh]),
                                        nll_vehicle_present=float(-np.mean(yy[veh] * np.log(np.clip(np.concatenate(cv[m])[veh], 1e-9, 1))
                                                                  + (1 - yy[veh]) * np.log(np.clip(1 - np.concatenate(cv[m])[veh], 1e-9, 1)))))
                                for m in ("full", "kinematic", "constant")}
        res["hazard"]["cv5"]["always_go"] = dict(nll=float("inf"), auc=0.5,
                                                  brier=float(np.mean((1 - yy) ** 2)))
        # calibration by gap bins on val
        bins = [0, 2, 4, 6, 8, 12.1]
        cal = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = va & (c["gap"] >= lo) & (c["gap"] < hi)
            if m.sum():
                cal.append(dict(gap=[lo, hi], n=int(m.sum()), real=float(y[m].mean()),
                                pred=float(np.mean(1 - np.exp(-np.exp(X[m] @ beta) * 0.5)))))
        res["hazard"]["calibration_val"] = cal
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: (v if k != "startup" else {kk: vv for kk, vv in v.items() if kk != "grid"})
                      for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
