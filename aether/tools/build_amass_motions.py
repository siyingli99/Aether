"""Walking clips from AMASS (SMPL+H) for inserted pedestrians.

    python -m aether.tools.build_amass_motions data/amass/CMU --out data/assets/pedestrians/motions_amass

AMASS stores, per sequence, ``poses`` (N, 156) axis-angle (root, 21 body
joints, hands), ``trans`` (N, 3) in a z-up world and ``mocap_framerate``.
SMPL's first 22 joints match SMPL+H's; SMPL's two hand joints are set to
identity.  Each sequence is resampled to ``--hz``, and every stretch of
steady walking (speed in [--min-speed, --max-speed], at least --min-seconds,
heading changing less than --max-turn degrees per second) becomes a clip,
expressed relative to the walking direction and looped where a clean loop
point exists.  ``index.json`` lists the clips.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def rotvec_to_wxyz(rv: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_rotvec(rv.reshape(-1, 3)).as_quat()           # xyzw
    return np.concatenate([q[:, 3:], q[:, :3]], 1).reshape(*rv.shape[:-1], 4)


def walking_segments(trans: np.ndarray, dt: float, min_speed: float, max_speed: float,
                     min_seconds: float, max_turn_deg: float) -> list[tuple[int, int]]:
    xy = trans[:, :2]
    w = max(1, int(round(0.5 / dt)))                # 1 s centred window
    n = len(xy)
    speed = np.zeros(n)
    head = np.zeros(n)
    for k in range(n):
        a, b = max(0, k - w), min(n - 1, k + w)
        v = xy[b] - xy[a]
        span = (b - a) * dt
        speed[k] = np.linalg.norm(v) / span if span > 0 else 0.0
        head[k] = math.atan2(v[1], v[0])
    turn = np.abs(np.degrees(np.diff(np.unwrap(head)))) / dt
    turn = np.concatenate([turn[:1], turn])
    ok = (speed >= min_speed) & (speed <= max_speed) & (turn <= max_turn_deg)
    segs, start = [], None
    for i, v in enumerate(list(ok) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if (i - start) * dt >= min_seconds:
                segs.append((start, i))
            start = None
    return segs


def main(argv=None) -> None:
    from aether.render.pedestrian_assets import motion_from_track

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", help="AMASS folder (e.g. data/amass/CMU)")
    p.add_argument("--out", default="data/assets/pedestrians/motions_amass")
    p.add_argument("--hz", type=float, default=20.0)
    p.add_argument("--min-speed", type=float, default=0.7)
    p.add_argument("--max-speed", type=float, default=2.0)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--max-turn", type=float, default=30.0, help="deg/s")
    p.add_argument("--loop-tolerance", type=float, default=0.03)
    p.add_argument("--cyclic-only", action="store_true")
    p.add_argument("--max-clips", type=int, default=300)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.root).rglob("*_poses.npz"))
    dt = 1.0 / a.hz
    index = []
    for f in files:
        try:
            d = np.load(f)
            poses, trans, fps = d["poses"], d["trans"], float(d["mocap_framerate"])
        except Exception as exc:                       # some AMASS files are shape-only
            continue
        if len(poses) < fps * a.min_seconds:
            continue
        step = max(1, int(round(fps / a.hz)))
        poses, trans = poses[::step], trans[::step]
        cdt = step / fps
        for s, e in walking_segments(trans, cdt, a.min_speed, a.max_speed, a.min_seconds, a.max_turn):
            root = rotvec_to_wxyz(poses[s:e, 0:3])
            body = np.tile([1.0, 0, 0, 0], (e - s, 23, 1))
            body[:, :21] = rotvec_to_wxyz(poses[s:e, 3:66].reshape(-1, 21, 3))
            clip = motion_from_track(root, body, trans[s:e], cdt, UP, min_length=2.0,
                                     loop_tolerance=a.loop_tolerance,
                                     source=f"AMASS:{f.relative_to(Path(a.root).parent)}:{s}-{e}")
            if clip is None or (a.cyclic_only and not clip.cyclic):
                continue
            name = f"{f.stem.replace('_poses', '')}_{s:05d}.npz"
            clip.save(out / name)
            index.append({"file": name, "source": clip.source, "speed": round(clip.speed, 3),
                          "length": round(clip.length, 3), "seconds": round((len(clip.arc) - 1) * cdt, 2),
                          "cyclic": clip.cyclic})
            if len(index) >= a.max_clips:
                break
        if len(index) >= a.max_clips:
            break
    (out / "index.json").write_text(json.dumps(index, indent=1))
    cyc = sum(c["cyclic"] for c in index)
    speeds = [c["speed"] for c in index]
    print(f"{len(files)} files -> {len(index)} clips ({cyc} looped), "
          f"speed {min(speeds, default=0):.2f}-{max(speeds, default=0):.2f} m/s -> {out}")


if __name__ == "__main__":
    main()
