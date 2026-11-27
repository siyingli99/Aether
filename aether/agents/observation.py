"""Build agent observations from the environment state.

Two encodings exist:

* :class:`~aether.agents.base.Observation` – the canonical in-process form;
* :func:`tuple_payload` – AETHER pipe protocol ``tuple``: a pickled
  ``(sensors, info)`` pair, read by the supplied adapter scripts (UniAD_SIM,
  VAD_SIM, NAVSIM LTF, Impromptu-VLA, GaussianFusion).  Its conventions are
  fixed because those adapters depend on them:
  ``ego_pos = [right, 0, forward]``, ``ego_rot = [0, yaw_cw, 0]``, steering
  right-positive, ``cam_params[name] = {intrinsic{fovx,fovy,cx,cy,H,W},
  v2c, l2c}`` (vehicle/LiDAR → OpenCV camera).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import Observation


def _resize(image: np.ndarray, size: tuple[int, int] | None) -> tuple[np.ndarray, float, float]:
    if size is None:
        return image, 1.0, 1.0
    w, h = int(size[0]), int(size[1])
    H, W = image.shape[:2]
    if (W, H) == (w, h):
        return image, 1.0, 1.0
    from PIL import Image
    out = np.asarray(Image.fromarray(image).resize((w, h), Image.BICUBIC))
    return out, w / W, h / H


def build_observation(env, rendered: dict[str, Any], info: dict[str, Any],
                      cameras: list[str] | None = None,
                      image_size: tuple[int, int] | None = None,
                      lidar: np.ndarray | None = None) -> Observation:
    names = cameras or list(rendered["rgb"])
    images, cams = {}, {}
    use_rig = getattr(getattr(env.scenario, "agent", None), "extrinsics", "rig") == "rig"
    for name in names:
        image, sx, sy = _resize(rendered["rgb"][name], image_size)
        K = np.array(env.cameras[name].K, dtype=np.float64)
        K[0] *= sx
        K[1] *= sy
        images[name] = image
        cams[name] = {"K": K, "width": image.shape[1], "height": image.shape[0],
                      "mount": np.asarray(env.cameras[name].mount if use_rig and env.cameras[name].mount is not None
                                          else env.geometry.camera_mounts[name], dtype=np.float64)}
    ego = info["ego"]
    return Observation(time=info["time"], step=info["step"], images=images, cameras=cams,
                       ego=dict(ego), command=int(info["command"]), info=info, lidar=lidar,
                       lidar_mount=env.agent_lidar_mount() if lidar is not None else None)


def _tuple_box(entry: dict[str, Any]) -> list[float]:
    return [float(entry["x"]), float(entry["y"]), 0.0, float(entry["width"]),
            float(entry["length"]), float(entry["height"]), float(entry["yaw"])]


def tuple_payload(obs: Observation, lidar_mount: np.ndarray,
                  image_color_order: str = "RGB", lidar_reference: str = 'physical',
                  model_reference_height_m: float | None = None) -> tuple[dict, dict]:
    """``(sensors, info)`` for the ``tuple`` pipe protocol (see module docstring)."""
    image_color_order = image_color_order.upper()
    if image_color_order not in ("RGB", "BGR"):
        raise ValueError("image_color_order must be RGB or BGR")
    if lidar_reference not in ('physical','body_rfu'):
        raise ValueError('lidar_reference must be physical or body_rfu')
    if model_reference_height_m is not None and (
            lidar_reference != 'body_rfu' or not np.isfinite(model_reference_height_m)):
        raise ValueError('A finite model reference height requires body_rfu')
    physical_mount=np.asarray(lidar_mount,dtype=np.float64)
    if lidar_reference=='body_rfu':
        # An explicit model reference at the physical sensor origin. It is a
        # coordinate basis change, never a change to rendered sensor geometry.
        lidar_mount=physical_mount.copy()
        lidar_mount[:3,:3]=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        if model_reference_height_m is not None:
            # Optional training-domain coordinate origin, not a physical
            # sensor move. Horizontal origin and vehicle motion are unchanged.
            lidar_mount[2,3]=float(model_reference_height_m)
    ego = obs.ego
    x, y = ego["rear_axle"]
    cam_params = {}
    for name, cam in obs.cameras.items():
        K, W, H = cam["K"], cam["width"], cam["height"]
        v2c = np.linalg.inv(cam["mount"])
        cam_params[name] = {
            "intrinsic": {"fovx": 2.0 * math.atan(W / (2.0 * K[0, 0])),
                          "fovy": 2.0 * math.atan(H / (2.0 * K[1, 1])),
                          "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                          "cx": float(K[0, 2]), "cy": float(K[1, 2]), "H": int(H), "W": int(W)},
            "v2c": v2c.astype(np.float32),
            "l2c": (v2c @ lidar_mount).astype(np.float32),
        }
    agents = obs.info.get("agents", [])
    info = {
        "ego_pos": [-float(y), 0.0, float(x)],
        "ego_rot": [0.0, -float(ego["yaw"]), 0.0],
        "ego_velo": float(ego["speed"]),
        "ego_steer": -float(ego["steer"]),
        "accelerate": float(ego["accel"]),
        "steer_rate": -float(ego["steer_rate"]),
        "timestamp": float(obs.time),
        "command": int(obs.command),
        "ego_box": [float(ego["x"]), float(ego["y"]), 0.0, float(ego["width"]),
                    float(ego["length"]), float(ego["height"]), float(ego["yaw"])],
        "obj_boxes": [_tuple_box(a) for a in agents],
        "cam_params": cam_params,
        "image_color_order": image_color_order,
        "aether": obs.info,                 # canonical road-frame info
    }
    # The canonical Observation stays RGB. Some legacy model parsers expect
    # OpenCV BGR and do not convert it themselves (VAD_SIM); UniAD_SIM already
    # converts RGB internally, so it must keep the default RGB contract.
    images = (obs.images if image_color_order == "RGB" else
              {name: np.ascontiguousarray(im[..., ::-1]) for name, im in obs.images.items()})
    payload = {"rgb": images}
    if obs.lidar is not None:
        if lidar_reference=='body_rfu':
            transform=np.linalg.inv(lidar_mount)@physical_mount
            points=obs.lidar.copy()
            points[:,:3]=points[:,:3]@transform[:3,:3].T+transform[:3,3]
            payload['lidar']=points
        else:
            payload["lidar"] = obs.lidar
    if lidar_reference=='body_rfu':
        info['model_lidar_mount']=lidar_mount.tolist()
        info['model_lidar_reference']=lidar_reference
    return payload, info
