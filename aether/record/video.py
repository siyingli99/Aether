"""Streaming MP4 writer and frame composition helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SURROUND = (["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"],
            ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"])


class VideoWriter:
    """Append frames to an MP4 (H.264, yuv420p) without keeping them in RAM."""

    def __init__(self, path: str | Path, fps: float) -> None:
        self.path, self.fps = str(path), float(fps)
        self.frames = 0
        self._writer = None
        self._size = None

    def write(self, frame: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        size = (int(frame.shape[1]) // 2 * 2, int(frame.shape[0]) // 2 * 2)
        if self._writer is None:
            from moviepy.video.io.ffmpeg_writer import FFMPEG_VideoWriter
            self._size = size
            self._writer = FFMPEG_VideoWriter(self.path, size, self.fps, codec="libx264",
                                              ffmpeg_params=["-pix_fmt", "yuv420p"])
        if (frame.shape[1], frame.shape[0]) != self._size:
            frame = np.asarray(Image.fromarray(frame).resize(self._size, Image.Resampling.LANCZOS))
        self._writer.write_frame(frame)
        self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def camera_azimuth(mount: np.ndarray) -> float:
    """Viewing azimuth (deg, +left) of an OpenCV camera mounted at ``mount``
    (vehicle_from_camera, vehicle x forward / y left)."""
    forward = np.asarray(mount, dtype=np.float64)[:3, 2]
    return float(np.degrees(np.arctan2(forward[1], forward[0])))


def surround_order(azimuths: dict[str, float]) -> list[list[str]]:
    """Rows of camera names in the usual surround-view layout.

    Top row: the (up to) three most forward-facing cameras, left to right
    (FRONT_LEFT, FRONT, FRONT_RIGHT).  Bottom row: the others, again left to
    right as seen when facing forward (BACK_LEFT, BACK, BACK_RIGHT; side
    cameras at the ends).
    """
    names = sorted(azimuths, key=lambda c: abs(azimuths[c]))
    if len(names) <= 3:
        return [sorted(names, key=lambda c: -azimuths[c])]
    front = sorted(names[:3], key=lambda c: -azimuths[c])
    back = sorted(names[3:], key=lambda c: azimuths[c] % 360.0)
    return [front, back]


def _tag(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    f = font(max(11, frame.shape[0] // 28))
    box = draw.textbbox((0, 0), text, font=f)
    x, y = frame.shape[1] - box[2] - 14, frame.shape[0] - box[3] - 12
    draw.rounded_rectangle((x - 6, y - 4, x + box[2] + 6, y + box[3] + 4), radius=4, fill=(15, 18, 24))
    draw.text((x, y), text, font=f, fill=(225, 230, 236))
    return np.asarray(image)


def _short(name: str) -> str:
    n = name.upper()
    for prefix in ("CAM_", "CAMERA_"):
        if n.startswith(prefix):
            n = n[len(prefix):]
    return n.replace("_CAMERA", "")


def camera_grid(images: dict[str, np.ndarray], mounts: dict[str, np.ndarray] | None = None,
                tags: bool = True) -> np.ndarray:
    """Surround-view mosaic.

    With ``mounts`` (vehicle_from_camera per camera) the layout follows each
    camera's viewing direction (see :func:`surround_order`), so nuScenes,
    PandaSet and nuPlan rigs all read the same way; without, nuScenes names
    are used and other rigs fall back to a strip.  Rows are scaled to a
    common width; each tile is tagged with its camera name.
    """
    if mounts and all(c in mounts for c in images):
        rows = surround_order({c: camera_azimuth(mounts[c]) for c in images})
    elif all(c in images for row in SURROUND for c in row):
        rows = [list(r) for r in SURROUND]
    else:
        rows = [list(images)]
    h = next(iter(images.values())).shape[0]
    strips = []
    for row in rows:
        tiles = [resize_height(images[c], h) for c in row]
        if tags:
            tiles = [_tag(t, _short(c)) for t, c in zip(tiles, row)]
        strips.append(np.concatenate(tiles, axis=1))
    # Rows share the first row's width.  A wider row (e.g. nuPlan's five rear
    # cameras) is scaled down; a narrower one (a single rear camera) keeps
    # the tile size and is centred – never blown up to the full width.
    width = strips[0].shape[1]
    out = []
    for s in strips:
        if s.shape[1] > width:
            s = np.asarray(Image.fromarray(s).resize((width, int(round(s.shape[0] * width / s.shape[1]))),
                                                     Image.Resampling.LANCZOS))
        elif s.shape[1] < width:
            pad = width - s.shape[1]
            s = np.pad(s, ((0, 0), (pad // 2, pad - pad // 2), (0, 0)), constant_values=12)
        out.append(s)
    return np.concatenate(out, axis=0)


def resize_height(frame: np.ndarray, height: int) -> np.ndarray:
    if frame.shape[0] == height:
        return frame
    width = max(2, int(round(frame.shape[1] * height / frame.shape[0])))
    return np.asarray(Image.fromarray(frame).resize((width, int(height)), Image.Resampling.LANCZOS))


def font(size: int = 14):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label(frame: np.ndarray, text: str, size: int = 16) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    f = font(size)
    box = draw.textbbox((0, 0), text, font=f)
    draw.rounded_rectangle((10, 10, 26 + box[2], 22 + box[3]), radius=6, fill=(15, 18, 24))
    draw.text((18, 15), text, font=f, fill=(235, 238, 242))
    return np.asarray(image)
