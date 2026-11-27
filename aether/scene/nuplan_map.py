"""HD map + SUMO network for a nuPlan scene bundle.

``python -m aether map <scene> --nuplan-maps <root> --location us-nv-las-vegas-strip``
queries the nuPlan GeoPackage maps along the logged route and writes
``map/hdmap.json``, ``map/network.net.xml`` and ``map/routes.rou.xml`` into
the bundle, in the scene's road frame (origin at the first logged ego pose,
x forward, y left), the same frame the trajectories are recorded in.
Requires ``nuplan-devkit`` and SUMO ``netconvert``.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import numpy as np

from .sumo_export import _deduplicate, _load_4x4, _to_local, export


def extract_hd_map(map_root: Path, processed_scene: Path, map_name: str,
                   radius_m: float = 45.0) -> dict:
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB

    pose_paths = sorted((processed_scene / "ego_pose").glob("*.txt"))
    if len(pose_paths) < 2:
        raise FileNotFoundError(f"nuPlan scene has no ego trajectory: {processed_scene}")
    anchor = _load_4x4(pose_paths[0])
    global_to_local = np.linalg.inv(anchor)
    route_global = np.stack([_load_4x4(path)[:3, 3] for path in pose_paths])
    route_local = _deduplicate(_to_local(route_global, global_to_local))
    from scipy.spatial import cKDTree
    route_tree = cKDTree(route_global[:, :2])

    def lift(xy) -> np.ndarray:
        # Map geometry is 2-D; give it the height of the nearest logged ego
        # pose before the 3-D global->local transform.  With z = 0 the
        # anchor's pitch/roll would turn the ~600 m UTM height of the ego
        # into a horizontal shift of metres.
        xy = np.asarray(xy, dtype=np.float64)[:, :2]
        _, nearest = route_tree.query(xy)
        return np.column_stack([xy, route_global[nearest, 2]])

    maps_db = GPKGMapsDB(map_version="nuplan-maps-v1.0", map_root=str(map_root))
    nuplan_map = NuPlanMapFactory(maps_db).build_map_from_name(map_name)
    layers = (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR)
    objects = {}
    # Query along the whole route so long clips keep the lanes at their far end.
    for point in route_global[::5]:
        nearby = nuplan_map.get_proximal_map_objects(
            Point2D(float(point[0]), float(point[1])), float(radius_m), list(layers))
        for layer in layers:
            for obj in nearby[layer]:
                objects[str(obj.id)] = obj

    records = []
    for token, obj in objects.items():
        discrete = obj.baseline_path.discrete_path
        if len(discrete) < 2:
            continue
        points = lift([[p.x, p.y] for p in discrete])
        local = _deduplicate(_to_local(points, global_to_local))
        if len(local) < 2:
            continue
        kind = "lane_connector" if type(obj).__name__.lower().endswith("connector") else "lane"
        polygon = None
        try:                                     # real lane outline (drivable-area check)
            ring = np.asarray(obj.polygon.exterior.coords, dtype=np.float64)
            ring = lift(ring)
            polygon = _to_local(ring, global_to_local)[:, :2].round(4).tolist()
        except Exception:
            pass
        record = {
            "token": token, "kind": kind,
            "centerline": local[:, :2].round(4).tolist(),
            "incoming": [str(edge.id) for edge in obj.incoming_edges],
            "outgoing": [str(edge.id) for edge in obj.outgoing_edges],
            "lane_width_m": 3.5,
            "speed_limit_mps": float(obj.speed_limit_mps or 11.2),
        }
        if polygon and len(polygon) >= 4:
            record["polygon"] = polygon
        records.append(record)
    # Drivable area: the road surface around the lanes (roadblocks cover the
    # shoulders, roadblock connectors and intersections the junction box,
    # car parks the lots), plus the lane outlines themselves.
    drivable = [{"exterior": r["polygon"]} for r in records if r.get("polygon")]
    area_layers = [getattr(SemanticMapLayer, name) for name in
                   ("ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA")
                   if hasattr(SemanticMapLayer, name)]
    areas = {}
    for point in route_global[::5]:
        nearby = nuplan_map.get_proximal_map_objects(
            Point2D(float(point[0]), float(point[1])), float(radius_m), area_layers)
        for layer in area_layers:
            for obj in nearby[layer]:
                areas[(layer.name, str(obj.id))] = obj
    for obj in areas.values():
        try:
            geometry = obj.polygon
        except Exception:
            continue
        for part in getattr(geometry, "geoms", [geometry]):
            ring = lambda coords: _to_local(lift(coords), global_to_local)[:, :2].round(4).tolist()
            if len(part.exterior.coords) >= 4:
                drivable.append({"exterior": ring(part.exterior.coords),
                                 "holes": [ring(h.coords) for h in part.interiors if len(h.coords) >= 4]})
    kept = {record["token"] for record in records}
    for record in records:
        record["incoming"] = [t for t in record["incoming"] if t in kept]
        record["outgoing"] = [t for t in record["outgoing"] if t in kept]
    return {
        "schema": "aether.hd_map.v1", "scene_index": processed_scene.name,
        "location": map_name, "units": "metres",
        "axes": {"x": "forward", "y": "left", "z": "up"},
        "crop_radius_m": float(radius_m),
        "local_to_global": anchor.round(10).tolist(),
        "global_to_local": global_to_local.round(10).tolist(),
        "traffic_link": {"name": f"nuPlan-{processed_scene.name}-ego-corridor",
                         "centerline": route_local[:, :2].round(4).tolist()},
        "map_lanes": sorted(records, key=lambda item: item["token"]),
        "drivable_area": drivable,
    }


def build_nuplan_map(scene: str, map_root: str | Path, location: str,
                     processed: str | Path | None = None, netconvert: str = "netconvert",
                     radius_m: float = 45.0) -> Path:
    from .bundle import SceneBundle
    bundle = SceneBundle.load(scene)
    processed = Path(processed or bundle.manifest.get("processed") or "")
    if not (processed / "ego_pose").is_dir():
        raise FileNotFoundError("pass --processed <DriveStudio processed nuPlan scene dir>")
    payload = extract_hd_map(Path(map_root).expanduser(), processed, location, radius_m)
    payload["scene_name"] = bundle.id
    map_dir = bundle.root / "map"
    map_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        export(payload, Path(tmp), netconvert, prefix="scene")
        shutil.copy2(Path(tmp) / "scene.net.xml", map_dir / "network.net.xml")
        shutil.copy2(Path(tmp) / "scene.rou.xml", map_dir / "routes.rou.xml")
        shutil.copy2(Path(tmp) / "scene.map.json", map_dir / "hdmap.json")
    return map_dir / "hdmap.json"
