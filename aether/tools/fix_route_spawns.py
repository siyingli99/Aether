"""Re-anchor LimSim spawn positions of existing scene networks on the ego.

    python -m aether.tools.fix_route_spawns            # every bundle with map/routes.rou.xml
    python -m aether.tools.fix_route_spawns nuscenes-0654 --dry-run

Networks exported before the fix in ``aether.scene.sumo_export`` placed the
ego and the background cars (12 / 27 / 43 m ahead) relative to the *start* of
the first matched lane rather than to the ego, so in scenes whose first lane
begins far behind the first logged pose the background cars spawned beside
or behind the ego.  This rewrites only the ``route``/``vehicle`` entries of
``map/routes.rou.xml`` (the original is kept as ``routes.rou.xml.orig``),
using the lane centrelines of the export-time map (``hdmap.v1.json`` when the
bundle was upgraded, else ``hdmap.json``).
"""
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from aether.scene.sumo_export import _arc_position, _edge_id, _polyline_length

SPECS = (("ego", 0.0, 2.0), ("bg-001", 12.0, 4.5), ("bg-002", 27.0, 5.0), ("bg-003", 43.0, 5.5))


def placements(route_edges: list[str], centerlines: dict[str, list], start) -> list[tuple]:
    """[(vehicle_id, edges, departPos, speed)] with offsets measured from ``start``."""
    lengths = [_polyline_length(centerlines[e]) for e in route_edges]
    ego_s = _arc_position(centerlines[route_edges[0]], start)
    out = []
    for vehicle_id, offset, speed in SPECS:
        offset += ego_s
        cumulative, k = 0.0, 0
        while k + 1 < len(lengths) and cumulative + lengths[k] <= offset:
            cumulative += lengths[k]
            k += 1
        out.append((vehicle_id, route_edges[k:], max(0.0, offset - cumulative), speed))
    return out


def fix(map_dir: Path, dry_run: bool = False) -> str:
    rou = map_dir / "routes.rou.xml"
    source = map_dir / "hdmap.v1.json" if (map_dir / "hdmap.v1.json").is_file() else map_dir / "hdmap.json"
    data = json.loads(source.read_text())
    centerlines = {_edge_id(lane["token"]): lane["centerline"] for lane in data.get("map_lanes", [])}
    original = map_dir / "routes.rou.xml.orig"
    tree = ET.parse(original if original.is_file() else rou)
    root = tree.getroot()
    ego_route = next((r for r in root.findall("route") if r.get("id") == "route_ego"), None)
    if ego_route is None:
        return "no route_ego"
    edges = ego_route.get("edges", "").split()
    if not edges or any(e not in centerlines for e in edges):
        return "route edges not in the map, skipped"
    start = data["traffic_link"]["centerline"][0]
    plan = placements(edges, centerlines, start)
    for element in [e for e in root if e.tag in ("route", "vehicle")]:
        root.remove(element)
    for vehicle_id, route_edges, pos, speed in plan:
        ET.SubElement(root, "route", id=f"route_{vehicle_id}", edges=" ".join(route_edges))
        ET.SubElement(root, "vehicle", id=vehicle_id, type="aether_car", depart="0", departLane="0",
                      departPos=f"{pos:.3f}", departSpeed=str(speed), route=f"route_{vehicle_id}")
    summary = ", ".join(f"{v} {len(e)} edges @ {p:.1f} m" for v, e, p, _ in plan)
    if not dry_run:
        if not original.is_file():
            shutil.copy2(rou, original)
        ET.indent(tree, space="  ")
        tree.write(rou, encoding="utf-8", xml_declaration=True)
    return summary


def main(argv=None) -> None:
    from aether.scene.bundle import SceneBundle
    from aether.paths import SCENES_ROOT
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scenes", nargs="*")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    scenes = a.scenes or sorted(d.name for d in Path(SCENES_ROOT).iterdir()
                                if (d / "map" / "routes.rou.xml").is_file())
    for sid in scenes:
        map_dir = SceneBundle.load(sid).root / "map"
        print(f"{sid}: {fix(map_dir, a.dry_run)}")


if __name__ == "__main__":
    main()
