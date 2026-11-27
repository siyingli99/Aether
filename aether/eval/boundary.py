"""Safety-boundary test families: sweep one hazard parameter, find where a planner fails.

    python -m aether.eval.boundary configs/scenarios/nuscenes-0654-replay.yaml \
        --agent uniad --arrival-ttc 0.5 1.0 1.5 2.0 3.0 --at 45 \
        --asset data/assets/pedestrians/nuscenes-0383_00 --motion data/assets/pedestrians/motions_amass \
        --steps 60 --out outputs/boundary/0654-uniad

Each value of the swept parameter (``--arrival-ttc``: the ego's time to the
conflict point when the pedestrian gets there; ``--ttc``: the same when it
steps out; or ``--distance``) becomes one generated
scenario (``aether.tools.make_ped_scenario``) and one closed-loop run.  The
family is summarised by

``boundary``   the smallest value from which the planner stays collision-free
               for every larger value (None if it never does), i.e. how late a
               hazard may appear and still be handled;
``safe_auc``   the fraction of the swept range (trapezoidal, over the sorted
               values) on which the run was collision-free, 1 = always safe;
``mean_ds``    the mean Bench2Drive-style driving score over the family;
``min_gap``    the closest pedestrian approach over collision-free runs.

``summary.json`` and ``summary.csv`` are written to ``--out``; runs are kept
under ``--out/runs``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def is_safe(metrics: dict) -> bool:
    """Collision-free with respect to vulnerable road users and vehicles."""
    if metrics.get("pedestrian_collisions", 0):
        return False
    if metrics.get('collisions',0) or metrics.get('static_collisions',0):
        return False
    if metrics.get("at_fault_collisions", 0):
        return False
    return "collision" not in str(metrics.get("terminated_by", ""))


def summarise(results: list[dict]) -> dict:
    """``results``: [{"value": float, "metrics": {...}}, ...] for one family."""
    rows = sorted(results, key=lambda r: r["value"])
    values = [float(r["value"]) for r in rows]
    safe = [is_safe(r["metrics"]) for r in rows]
    boundary = None
    for i in range(len(rows) - 1, -1, -1):
        if not safe[i]:
            break
        boundary = values[i]
    if len(values) >= 2 and values[-1] > values[0]:
        area = sum(0.5 * (safe[i] + safe[i + 1]) * (values[i + 1] - values[i])
                   for i in range(len(values) - 1))
        safe_auc = area / (values[-1] - values[0])
    else:
        safe_auc = float(all(safe)) if safe else 0.0
    ds = [r["metrics"].get("driving_score") for r in rows if r["metrics"].get("driving_score") is not None]
    gaps = [r["metrics"].get("min_pedestrian_distance_m") for r, ok in zip(rows, safe)
            if ok and r["metrics"].get("min_pedestrian_distance_m") is not None]
    return {"values": values, "safe": safe, "boundary": boundary, "safe_auc": round(safe_auc, 4),
            "mean_ds": round(sum(ds) / len(ds), 4) if ds else None,
            "min_gap": round(min(gaps), 3) if gaps else None, "runs": len(rows)}


def _run(cmd: list[str], log: Path) -> str | None:
    with log.open("w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=os.environ.copy())
    text = log.read_text(errors="replace")
    found = re.findall(r"\[aether\][^\n]*→ (\S+)", text)
    if proc.returncode != 0 or not found:
        return None
    return found[-1]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("base", help="scenario YAML the family is built on")
    p.add_argument("--agent", required=True)
    sweep = p.add_mutually_exclusive_group(required=True)
    sweep.add_argument("--arrival-ttc", type=float, nargs="+",
                       help="ego time to the conflict point when the pedestrian gets there (recommended)")
    sweep.add_argument("--ttc", type=float, nargs="+", help="ego time to the conflict point at the pedestrian's start")
    sweep.add_argument("--distance", type=float, nargs="+")
    p.add_argument("--at", type=float, default=40.0)
    p.add_argument("--from-side", choices=["right", "left"], default="right")
    p.add_argument("--speed", type=float, default=1.4)
    p.add_argument("--asset", action="append", required=True)
    p.add_argument("--motion", default="procedural")
    p.add_argument("--vehicle", default=None, help="bike asset: the crossing VRU is a cyclist")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--set", action="append", default=[], help="extra overrides for every run")
    p.add_argument("--no-refine", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    from aether.tools.make_ped_scenario import main as make_scenario
    kind = "arrival_ttc" if a.arrival_ttc else ("ttc" if a.ttc else "distance")
    values = a.arrival_ttc or a.ttc or a.distance
    out = Path(a.out).resolve()
    (out / "scenarios").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    results = []
    for value in values:
        tag = f"{kind}{value:g}"
        scenario = out / "scenarios" / f"{tag}.yaml"
        args = [a.base, "--at", str(a.at), "--from-side", a.from_side, "--speed", str(a.speed),
                f"--{kind.replace('_', '-')}", str(value), "--motion", a.motion, "--out", str(scenario)]
        for asset in a.asset:
            args += ["--asset", asset]
        if a.steps:
            args += ["--steps", str(a.steps)]
        if a.vehicle:
            args += ["--vehicle", a.vehicle]
        make_scenario(args)
        cmd = [sys.executable, "-m", "aether", "run", str(scenario), "--agent", a.agent,
               "--set", f"output.root={out / 'runs'}", "--set", f"name={tag}"]
        for item in a.set:
            cmd += ["--set", item]
        if a.no_refine:
            cmd.append("--no-refine")
        prev = sorted((out / "runs").glob(f"{tag}-*/metrics.json"))
        if prev:                                   # resumable: keep a finished run
            run_dir = str(prev[-1].parent)
        else:
            run_dir = _run(cmd, out / "logs" / f"{tag}.log")
        if run_dir is None or not (Path(run_dir) / "metrics.json").is_file():
            print(f"{tag}: run failed, see {out / 'logs' / (tag + '.log')}")
            continue
        metrics = json.loads((Path(run_dir) / "metrics.json").read_text())
        results.append({"value": value, "run": run_dir, "metrics": metrics})
        print(f"{tag}: safe={is_safe(metrics)} ds={metrics.get('driving_score')} "
              f"ped_coll={metrics.get('pedestrian_collisions')} gap={metrics.get('min_pedestrian_distance_m')}",
              flush=True)

    summary = {"base": a.base, "agent": a.agent, "parameter": kind, **summarise(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with (out / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([kind, "safe", "driving_score", "pedestrian_collisions", "min_pedestrian_distance_m",
                    "terminated_by", "run"])
        for r in sorted(results, key=lambda r: r["value"]):
            m = r["metrics"]
            w.writerow([r["value"], is_safe(m), m.get("driving_score"), m.get("pedestrian_collisions"),
                        m.get("min_pedestrian_distance_m"), m.get("terminated_by"), r["run"]])
    print(json.dumps({k: summary[k] for k in ("boundary", "safe_auc", "mean_ds", "min_gap", "runs")}))


if __name__ == "__main__":
    main()
