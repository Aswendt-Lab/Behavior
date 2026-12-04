"""Original CylinderTest landmark visualization functions."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd


PART_COLORS = {
    "forepaw_left": (0, 230, 255),       # yellow
    "forepaw_right": (230, 70, 230),     # magenta
    "hindpaw_left": (30, 180, 255),
    "hindpaw_right": (255, 120, 40),
    "ankle_left": (40, 220, 160),
    "ankle_right": (200, 120, 255),
    "snout": (0, 120, 255),
    "tail_base": (255, 230, 40),
    "tail_tip": (255, 150, 20),
}

CYLINDER_COLOR = (60, 220, 80)

FALLBACK_COLORS = (
    (255, 100, 100),
    (100, 255, 100),
    (100, 100, 255),
    (255, 255, 100),
    (255, 100, 255),
    (100, 255, 255),
)

def require_file(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} nicht gefunden: {path}")
    return path

def find_h5_column(
    frame: pd.DataFrame,
    bodypart: str,
    coordinate: str,
) -> tuple:
    if not isinstance(frame.columns, pd.MultiIndex):
        raise RuntimeError("Die DLC-H5 besitzt keine MultiIndex-Spalten.")
    names = list(frame.columns.names)
    if "bodyparts" not in names or "coords" not in names:
        raise RuntimeError(f"Unerwartete H5-Spaltenebenen: {names}")
    bodypart_level = names.index("bodyparts")
    coordinate_level = names.index("coords")
    matches = [
        column
        for column in frame.columns
        if str(column[bodypart_level]) == bodypart
        and str(column[coordinate_level]) == coordinate
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"{bodypart}/{coordinate}: {len(matches)} H5-Spalten gefunden."
        )
    return matches[0]

def load_pose(path: Path) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
    raw = pd.read_hdf(require_file(path, "DLC-H5"))
    if not isinstance(raw.columns, pd.MultiIndex):
        raise RuntimeError(f"{path.name}: keine DLC-MultiIndex-Spalten.")
    names = list(raw.columns.names)
    if "bodyparts" not in names:
        raise RuntimeError(f"{path.name}: Ebene 'bodyparts' fehlt: {names}")
    bodypart_level = names.index("bodyparts")
    bodyparts = list(
        dict.fromkeys(str(column[bodypart_level]) for column in raw.columns)
    )
    pose: dict[str, dict[str, np.ndarray]] = {}
    for bodypart in bodyparts:
        pose[bodypart] = {}
        for coordinate in ("x", "y", "likelihood"):
            column = find_h5_column(raw, bodypart, coordinate)
            pose[bodypart][coordinate] = pd.to_numeric(
                raw[column], errors="coerce"
            ).to_numpy(dtype=float)
    return pose, bodyparts

def part_color(bodypart: str, index: int) -> tuple[int, int, int]:
    if bodypart in PART_COLORS:
        return PART_COLORS[bodypart]
    if bodypart.startswith("cyl_"):
        return CYLINDER_COLOR
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]

def resize_geometry(
    frame: np.ndarray,
    target_width: int,
) -> tuple[np.ndarray, float, float]:
    source_height, source_width = frame.shape[:2]
    scale = target_width / float(source_width)
    target_height = max(2, int(round(source_height * scale)))
    if target_height % 2:
        target_height += 1
    resized = cv2.resize(
        frame,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    return resized, target_width / source_width, target_height / source_height

def draw_dots(
    image: np.ndarray,
    pose: dict[str, dict[str, np.ndarray]],
    bodyparts: list[str],
    frame_index: int,
    pcutoff: float,
    radius: int,
    scale_x: float,
    scale_y: float,
) -> int:
    visible = 0
    for part_index, bodypart in enumerate(bodyparts):
        values = pose[bodypart]
        if frame_index >= len(values["likelihood"]):
            continue
        x = values["x"][frame_index]
        y = values["y"][frame_index]
        likelihood = values["likelihood"][frame_index]
        if not np.isfinite([x, y, likelihood]).all() or likelihood < pcutoff:
            continue
        center = (int(round(x * scale_x)), int(round(y * scale_y)))
        if not (0 <= center[0] < image.shape[1] and 0 <= center[1] < image.shape[0]):
            continue
        color = part_color(bodypart, part_index)
        # One small filled circle only: no X marker and no dark outline.
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        visible += 1
    return visible

def put_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.58,
) -> None:
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )

def pad_height(image: np.ndarray, target_height: int) -> np.ndarray:
    if image.shape[0] == target_height:
        return image
    canvas = np.zeros((target_height, image.shape[1], 3), dtype=np.uint8)
    offset = (target_height - image.shape[0]) // 2
    canvas[offset : offset + image.shape[0]] = image
    return canvas
