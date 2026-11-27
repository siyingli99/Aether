"""Studio run worker: one closed-loop episode with live frames.

``python -m aether.studio.worker <job.json>``; the job file holds the
scenario dict, agent and GPU.  Live state goes to ``<job dir>/live/``:
``bev.jpg``, ``camera.jpg`` (latest frames) and ``state.json``.

A job with a ``family`` entry is a safety-boundary test family: the walker
``family.walker`` gets ``trigger = {family.parameter: v}`` for every value
``v`` in turn, each one a full closed-loop run; progress and the summary
(``aether.eval.boundary.summarise``) go to ``<job dir>/family.json``.
"""
from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import sys
import time


def main(job_file: str) -> None:
    import signal
    # Stop in Studio sends SIGTERM: exit through the normal path so the
    # episode's ``finally`` blocks shut the planner, LimSim and Difix down
    # (they run in their own sessions and would otherwise be orphaned).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    job = json.loads(Path(job_file).read_text())
    live = Path(job_file).parent / "live"
    live.mkdir(exist_ok=True)
    from PIL import Image
    from ..config import scenario_from_dict
    from ..sim.runner import run_episode

    last_write = {"bev": 0.0, "camera": 0.0}
    extra: dict = {}

    def publish(event: dict) -> None:
        kind = event["kind"]
        now = time.monotonic()
        if kind == "bev" and now - last_write["bev"] < 0.08:      # ≤ ~12 fps to disk
            return
        last_write[kind] = now
        buf = io.BytesIO()
        image = Image.fromarray(event["image"])
        if kind == "camera" and image.width > 1600:
            image = image.resize((1600, int(image.height * 1600 / image.width)))
        image.save(buf, "JPEG", quality=82)
        tmp = live / f".{kind}.jpg"
        tmp.write_bytes(buf.getvalue())
        os.replace(tmp, live / f"{kind}.jpg")
        state = {"kind": kind, "time": event["time"], "updated": time.time(), **extra}
        (live / ".state.json").write_text(json.dumps(state))
        os.replace(live / ".state.json", live / "state.json")

    if job.get("family"):
        run_family(job, Path(job_file).parent, publish, extra)
        return
    scenario = scenario_from_dict(job["scenario"])
    result = run_episode(scenario, job["agent"], output_root=job.get("output_root"),
                         cuda=str(job.get("cuda", "0")), listener=publish)
    (Path(job_file).parent / "result.json").write_text(json.dumps(
        {"run": str(result.path), "metrics": result.metrics, "terminated_by": result.terminated_by}))


def run_family(job: dict, directory: Path, publish, extra: dict) -> None:
    from ..config import scenario_from_dict
    from ..eval.boundary import is_safe, summarise
    from ..sim.runner import run_episode
    fam = job["family"]
    base = job["scenario"]
    name = fam.get("name") or f"{base['scene']}-{fam['walker']}"
    rows: list[dict] = []
    path = directory / "family.json"

    def save(status: str, current=None) -> None:
        doc = {"name": name, "scene": base["scene"], "agent": job["agent"], "walker": fam["walker"],
               "parameter": fam["parameter"], "values": fam["values"], "status": status,
               "current": current, "runs": rows, "summary": summarise(rows) if rows else None}
        tmp = directory / ".family.json"
        tmp.write_text(json.dumps(doc, indent=1, default=str))
        os.replace(tmp, path)

    for k, value in enumerate(fam["values"]):
        sc = copy.deepcopy(base)
        for walker in sc["pedestrians"]["walkers"]:
            if walker.get("id") == fam["walker"]:
                walker["trigger"] = {fam["parameter"]: float(value)}
        sc["name"] = f"{name}-{fam['parameter']}{float(value):g}"
        extra.update(family_index=k, family_total=len(fam["values"]), family_value=float(value),
                     family_parameter=fam["parameter"])
        save("running", float(value))
        result = run_episode(scenario_from_dict(sc), job["agent"], output_root=job.get("output_root"),
                             cuda=str(job.get("cuda", "0")), listener=publish)
        rows.append({"value": float(value), "run": result.path.name, "metrics": result.metrics,
                     "safe": is_safe(result.metrics)})
        print(f"[family] {fam['parameter']}={value:g}: safe={rows[-1]['safe']} "
              f"ds={result.metrics.get('driving_score')}", flush=True)
    save("done")
    (directory / "result.json").write_text(json.dumps({"run": str(directory), "family": True}))


if __name__ == "__main__":
    main(sys.argv[1])
