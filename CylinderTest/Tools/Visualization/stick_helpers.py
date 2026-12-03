"""Original CylinderTest posture visualization functions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


MOUSE_PARTS = [
    "snout",
    "tail_base",
    "tail_tip",
    "forepaw_left",
    "forepaw_right",
    "ankle_left",
    "ankle_right",
    "hindpaw_left",
    "hindpaw_right",
]

CYLINDER_PARTS = [
    "cyl_top_front",
    "cyl_top_left",
    "cyl_top_back",
    "cyl_top_right",
    "cyl_bottom_front",
    "cyl_bottom_left",
    "cyl_bottom_back",
    "cyl_bottom_right",
]

SKELETON_EDGES = [
    # part A, part B, line style, relative length limit
    ("snout", "tail_base", "solid", 0.90),
    ("tail_base", "tail_tip", "solid", 1.00),
    ("hip_virtual", "ankle_left", "dashed", 0.70),
    ("ankle_left", "hindpaw_left", "solid", 0.42),
    ("hip_virtual", "ankle_right", "dashed", 0.70),
    ("ankle_right", "hindpaw_right", "solid", 0.42),
    ("shoulder_virtual", "forepaw_left", "dashed", 0.72),
    ("shoulder_virtual", "forepaw_right", "dashed", 0.72),
]

POINT_COLOURS = {
    "snout": "#355CDE",
    "tail_base": "#EF6C57",
    "tail_tip": "#8B5CF6",
    "forepaw_left": "#F59E0B",
    "forepaw_right": "#D946EF",
    "ankle_left": "#14B8A6",
    "ankle_right": "#06B6D4",
    "hindpaw_left": "#84CC16",
    "hindpaw_right": "#22C55E",
}

TOUCH_VERDICTS = {"left_touch", "right_touch", "both_touch"}

@dataclass(frozen=True)
class CylinderGeometry:
    left: float
    right: float
    top: float
    bottom: float
    landmarks: dict[str, tuple[float, float]]

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def normalise(self, x: float, y: float) -> tuple[float, float]:
        """Return x across the cylinder and y upward from its bottom."""
        return (
            (x - self.left) / self.width,
            (self.bottom - y) / self.height,
        )

    def denormalise(self, x: float, height: float) -> tuple[float, float]:
        """Transform cylinder-normalised coordinates back to image pixels."""
        return (
            self.left + x * self.width,
            self.bottom - height * self.height,
        )

def require_file(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} fehlt: {path}")
    return path

def available_bodyparts(data: pd.DataFrame) -> set[str]:
    if not isinstance(data.columns, pd.MultiIndex):
        return set()
    names = list(data.columns.names)
    if "bodyparts" in names:
        level = names.index("bodyparts")
    elif data.columns.nlevels >= 2:
        level = data.columns.nlevels - 2
    else:
        return set()
    return {str(column[level]) for column in data.columns}

def find_column(data: pd.DataFrame, bodypart: str, coord: str):
    if not isinstance(data.columns, pd.MultiIndex):
        raise RuntimeError("Die DLC-Daten besitzen keine MultiIndex-Spalten.")
    names = list(data.columns.names)
    bp_level = names.index("bodyparts") if "bodyparts" in names else data.columns.nlevels - 2
    coord_level = names.index("coords") if "coords" in names else data.columns.nlevels - 1
    matches = [
        column
        for column in data.columns
        if str(column[bp_level]) == bodypart and str(column[coord_level]) == coord
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"DLC-Spalte {bodypart}/{coord}: erwartet 1, gefunden {len(matches)}."
        )
    return matches[0]

def read_dlc_pose(path: Path) -> pd.DataFrame:
    """Read a DLC H5 (preferred) or a three-header-row DLC CSV."""
    path = require_file(path, "DLC-Posedatei")
    if path.suffix.lower() in {".h5", ".hdf", ".hdf5"}:
        raw = pd.read_hdf(path)
    elif path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    else:
        raise RuntimeError(f"Nicht unterstütztes DLC-Format: {path.suffix}")

    available = available_bodyparts(raw)
    required = {"snout", "tail_base", "forepaw_left", "forepaw_right"}
    missing = sorted(required - available)
    if missing:
        raise RuntimeError(f"{path.name}: notwendige Körperpunkte fehlen: {missing}")

    selected = [part for part in MOUSE_PARTS + CYLINDER_PARTS if part in available]
    output: dict[str, np.ndarray] = {}
    for part in selected:
        for coord in ("x", "y", "likelihood"):
            column = find_column(raw, part, coord)
            output[f"{part}_{coord}"] = pd.to_numeric(
                raw[column], errors="coerce"
            ).to_numpy(dtype=float)
    pose = pd.DataFrame(output)
    pose.attrs["source"] = str(path)
    pose.attrs["available_parts"] = selected
    return pose

def robust_landmarks(pose: pd.DataFrame, pcutoff: float) -> dict[str, tuple[float, float]]:
    landmarks: dict[str, tuple[float, float]] = {}
    for part in CYLINDER_PARTS:
        columns = [f"{part}_{item}" for item in ("x", "y", "likelihood")]
        if not all(column in pose.columns for column in columns):
            continue
        likelihood = pose[f"{part}_likelihood"]
        valid = likelihood.ge(max(0.20, min(pcutoff, 0.60)))
        if int(valid.sum()) < 25:
            valid = likelihood.ge(0.20)
        if int(valid.sum()) < 5:
            continue
        x = float(pose.loc[valid, f"{part}_x"].median())
        y = float(pose.loc[valid, f"{part}_y"].median())
        if np.isfinite([x, y]).all():
            landmarks[part] = (x, y)
    return landmarks

def cylinder_geometry(pose: pd.DataFrame, pcutoff: float) -> CylinderGeometry:
    landmarks = robust_landmarks(pose, pcutoff)
    if len(landmarks) < 4:
        raise RuntimeError(
            "Zu wenige zuverlässige Cylinderpunkte. Verwendbar: "
            f"{sorted(landmarks)}"
        )
    points = np.asarray(list(landmarks.values()), dtype=float)
    left = float(np.nanmin(points[:, 0]))
    right = float(np.nanmax(points[:, 0]))
    top = float(np.nanmin(points[:, 1]))
    bottom = float(np.nanmax(points[:, 1]))
    if right - left < 20 or bottom - top < 20:
        raise RuntimeError(
            "Unplausible Cylindergröße: "
            f"Breite={right-left:.1f}, Höhe={bottom-top:.1f} Pixel."
        )
    return CylinderGeometry(left, right, top, bottom, landmarks)

def rearing_polygon(geometry: CylinderGeometry) -> np.ndarray | None:
    names = (
        "cyl_top_right",
        "cyl_top_left",
        "cyl_bottom_left",
        "cyl_bottom_right",
    )
    if not all(name in geometry.landmarks for name in names):
        return None
    right_top, left_top, left_bottom, right_bottom = [
        np.asarray(geometry.landmarks[name], dtype=float) for name in names
    ]
    top_fraction = 0.25
    bottom_fraction = 0.75
    return np.asarray(
        [
            (1.0 - top_fraction) * right_top + top_fraction * right_bottom,
            (1.0 - top_fraction) * left_top + top_fraction * left_bottom,
            (1.0 - bottom_fraction) * left_top + bottom_fraction * left_bottom,
            (1.0 - bottom_fraction) * right_top + bottom_fraction * right_bottom,
        ],
        dtype=float,
    )

def clean_verdict(value: object) -> str:
    return str(value).strip().lower()

def finite_int(value: object) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return int(round(number))

def event_interval(row: pd.Series) -> tuple[int, int]:
    start = finite_int(row.get("manual_start_frame"))
    end = finite_int(row.get("manual_end_frame_exclusive"))
    if start is None:
        start = finite_int(row.get("start_frame"))
    if end is None:
        end = finite_int(row.get("end_frame_exclusive"))
    if start is None or end is None or end <= start:
        raise RuntimeError(
            f"review_id={row.get('review_id')}: ungültiges Frameintervall {start}:{end}."
        )
    return start, end

def choose_event(
    review: pd.DataFrame,
    review_id: int | None,
) -> pd.Series:
    if review_id is not None:
        selected = review.loc[
            pd.to_numeric(review["review_id"], errors="coerce").eq(review_id)
        ]
        if selected.empty:
            raise RuntimeError(f"review_id={review_id} wurde nicht gefunden.")
        row = selected.iloc[0]
        verdict = clean_verdict(row.get("manual_verdict", ""))
        if verdict not in TOUCH_VERDICTS:
            raise RuntimeError(
                f"review_id={review_id} ist als '{verdict or 'offen'}' gelabelt, "
                "nicht als Touch. Wähle eine ID aus --list-events."
            )
        return row

    verdicts = review["manual_verdict"].map(clean_verdict)
    selected = review.loc[verdicts.isin(TOUCH_VERDICTS)]
    if selected.empty:
        raise RuntimeError("Im Review wurde kein bestätigter Touch gefunden.")
    return selected.iloc[0]

def clean_normalised_pose(
    pose: pd.DataFrame,
    geometry: CylinderGeometry,
    pcutoff: float,
    median_window: int,
    max_outlier_distance: float,
) -> pd.DataFrame:
    """Normalise, smooth and reject isolated DLC coordinate jumps.

    A point must pass the requested likelihood threshold, lie close to the
    cylinder field of view, and stay close to its local temporal median.  No
    missing or low-confidence coordinate is interpolated into the figure.
    """
    output = pd.DataFrame(index=pose.index)
    for part in MOUSE_PARTS:
        columns = [f"{part}_{item}" for item in ("x", "y", "likelihood")]
        if not all(column in pose.columns for column in columns):
            continue
        x_px = pd.to_numeric(pose[f"{part}_x"], errors="coerce")
        y_px = pd.to_numeric(pose[f"{part}_y"], errors="coerce")
        likelihood = pd.to_numeric(pose[f"{part}_likelihood"], errors="coerce")
        x = (x_px - geometry.left) / geometry.width
        height = (geometry.bottom - y_px) / geometry.height
        initial = (
            likelihood.ge(pcutoff)
            & np.isfinite(x)
            & np.isfinite(height)
            & x.between(-0.12, 1.12)
            & height.between(-0.12, 1.12)
        )

        candidate_x = x.where(initial)
        candidate_height = height.where(initial)
        median_x = candidate_x.rolling(
            median_window,
            center=True,
            min_periods=1,
        ).median()
        median_height = candidate_height.rolling(
            median_window,
            center=True,
            min_periods=1,
        ).median()
        residual = np.sqrt(
            (candidate_x - median_x) ** 2
            + (candidate_height - median_height) ** 2
        )
        accepted = initial & (
            residual.le(max_outlier_distance)
            | residual.isna()
        )

        # A short median pass reduces jitter but keeps only frames that really
        # passed pcutoff and the outlier tests.
        smooth_x = x.where(accepted).rolling(3, center=True, min_periods=1).median()
        smooth_height = (
            height.where(accepted).rolling(3, center=True, min_periods=1).median()
        )
        output[f"{part}_x"] = smooth_x.where(accepted)
        output[f"{part}_height"] = smooth_height.where(accepted)
        output[f"{part}_likelihood"] = likelihood
        output[f"{part}_accepted"] = accepted.astype(bool)
    return output

def normalised_points_at(
    clean_pose: pd.DataFrame,
    frame: int,
) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    if frame < 0 or frame >= len(clean_pose):
        return result
    for part in MOUSE_PARTS:
        columns = (f"{part}_x", f"{part}_height", f"{part}_accepted")
        if not all(column in clean_pose.columns for column in columns):
            continue
        if not bool(clean_pose.at[frame, f"{part}_accepted"]):
            continue
        x = float(clean_pose.at[frame, f"{part}_x"])
        height = float(clean_pose.at[frame, f"{part}_height"])
        if np.isfinite([x, height]).all():
            result[part] = (x, height)
    return result

def add_virtual_joints(
    tracked_points: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    points = dict(tracked_points)
    if "snout" in points and "tail_base" in points:
        snout = np.asarray(points["snout"], dtype=float)
        tail_base = np.asarray(points["tail_base"], dtype=float)
        points["shoulder_virtual"] = tuple(0.68 * snout + 0.32 * tail_base)
        points["hip_virtual"] = tuple(0.15 * snout + 0.85 * tail_base)
    return points

def plausible_skeleton(
    tracked_points: dict[str, tuple[float, float]],
    max_segment_length: float,
) -> tuple[
    dict[str, tuple[float, float]],
    list[tuple[str, str, str]],
]:
    """Return only points belonging to at least one plausible connection."""
    points = add_virtual_joints(tracked_points)
    edges: list[tuple[str, str, str]] = []
    used: set[str] = set()
    body_axis_plausible = False
    if "snout" in points and "tail_base" in points:
        body_axis_plausible = (
            float(
                np.linalg.norm(
                    np.asarray(points["snout"]) - np.asarray(points["tail_base"])
                )
            )
            <= max_segment_length * 0.90
        )
    for part_a, part_b, style, length_factor in SKELETON_EDGES:
        if part_a not in points or part_b not in points:
            continue
        if (part_a.endswith("_virtual") or part_b.endswith("_virtual")) and not body_axis_plausible:
            continue
        a = np.asarray(points[part_a], dtype=float)
        b = np.asarray(points[part_b], dtype=float)
        length = float(np.linalg.norm(a - b))
        if not np.isfinite(length) or length > max_segment_length * length_factor:
            continue
        edges.append((part_a, part_b, style))
        used.update((part_a, part_b))
        if part_a.endswith("_virtual") or part_b.endswith("_virtual"):
            used.update(("snout", "tail_base"))

    displayed = {
        part: point
        for part, point in points.items()
        if part in used and not part.endswith("_virtual")
    }
    return displayed, edges

def frame_quality(
    clean_pose: pd.DataFrame,
    frame: int,
    max_segment_length: float,
) -> float:
    tracked = normalised_points_at(clean_pose, frame)
    displayed, edges = plausible_skeleton(tracked, max_segment_length)
    # Valid connections count more than isolated visible detections.
    return float(len(displayed) + 1.5 * len(edges))

def camera_quality(
    clean_pose: pd.DataFrame,
    start: int,
    end: int,
    max_segment_length: float,
) -> float:
    if end <= start:
        return 0.0
    values = [
        frame_quality(clean_pose, frame, max_segment_length)
        for frame in range(start, end)
    ]
    return float(np.mean(values)) if values else 0.0

def choose_sampled_frames(
    clean_poses: dict[str, pd.DataFrame],
    labels: list[str],
    start: int,
    end: int,
    samples: int,
    max_segment_length: float,
    min_drawn_points: int,
) -> np.ndarray:
    """Distribute samples across frames containing complete stick poses."""
    eligible: list[int] = []
    for frame in range(start, end):
        complete_in_all_views = True
        for label in labels:
            tracked = normalised_points_at(clean_poses[label], frame)
            displayed, _ = plausible_skeleton(tracked, max_segment_length)
            if len(displayed) < min_drawn_points:
                complete_in_all_views = False
                break
        if complete_in_all_views:
            eligible.append(frame)

    if eligible:
        count = min(samples, len(eligible))
        positions = np.rint(np.linspace(0, len(eligible) - 1, count)).astype(int)
        return np.asarray([eligible[index] for index in np.unique(positions)], dtype=int)

    # Retain one best frame so the output still explains why the event could
    # not produce a multi-pose overlay at the requested strictness.
    frames = np.arange(start, end, dtype=int)
    scores = np.asarray(
        [
            sum(
                frame_quality(clean_poses[label], frame, max_segment_length)
                for label in labels
            )
            for frame in frames
        ],
        dtype=float,
    )
    return np.asarray([int(frames[int(np.argmax(scores))])], dtype=int)

def best_representative_frame(
    clean_poses: dict[str, pd.DataFrame],
    labels: list[str],
    start: int,
    end: int,
    max_segment_length: float,
) -> int:
    frames = np.arange(start, end, dtype=int)
    scores = np.asarray(
        [
            sum(
                frame_quality(clean_poses[label], frame, max_segment_length)
                for label in labels
            )
            for frame in frames
        ],
        dtype=float,
    )
    midpoint = (start + end - 1) / 2.0
    best = frames[scores == float(np.max(scores))]
    return int(best[np.argmin(np.abs(best - midpoint))])

def draw_skeleton(
    axis,
    tracked_points: dict[str, tuple[float, float]],
    colour: str,
    line_width: float,
    alpha: float,
    marker_size: float,
    max_segment_length: float,
) -> dict[str, tuple[float, float]]:
    displayed, edges = plausible_skeleton(
        tracked_points,
        max_segment_length=max_segment_length,
    )
    points = add_virtual_joints(displayed)
    for part_a, part_b, style in edges:
        a = points[part_a]
        b = points[part_b]
        axis.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=colour,
            linewidth=line_width,
            linestyle="--" if style == "dashed" else "-",
            alpha=alpha,
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=3,
        )
    if displayed:
        xy = np.asarray(list(displayed.values()), dtype=float)
        axis.scatter(
            xy[:, 0],
            xy[:, 1],
            s=marker_size,
            color=colour,
            edgecolors="none",
            alpha=alpha,
            zorder=4,
        )
    return displayed

def draw_video_panel(
    axis,
    frame_image: np.ndarray,
    clean_pose: pd.DataFrame,
    geometry: CylinderGeometry,
    frame_index: int,
    point_size: float,
    line_width: float,
    max_segment_length: float,
    label: str,
    crop_margin: float,
    show_cylinder: bool,
) -> None:
    axis.imshow(frame_image)
    tracked_norm = normalised_points_at(clean_pose, frame_index)
    displayed_norm, edges = plausible_skeleton(
        tracked_norm,
        max_segment_length,
    )
    all_norm = add_virtual_joints(displayed_norm)
    points = {
        part: geometry.denormalise(point[0], point[1])
        for part, point in all_norm.items()
    }

    for part_a, part_b, style in edges:
        a, b = points[part_a], points[part_b]
        axis.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color="white",
            linewidth=max(0.8, line_width),
            linestyle="--" if style == "dashed" else "-",
            alpha=0.85,
            zorder=3,
        )

    for part in displayed_norm:
        x, y = points[part]
        axis.scatter(
            [x],
            [y],
            s=point_size,
            c=POINT_COLOURS.get(part, "white"),
            edgecolors="none",
            zorder=4,
        )

    polygon = rearing_polygon(geometry)
    if show_cylinder and polygon is not None:
        closed = np.vstack([polygon, polygon[0]])
        axis.plot(
            closed[:, 0],
            closed[:, 1],
            color="#22C55E",
            linewidth=1.2,
            alpha=0.85,
            zorder=2,
        )

    margin_x = crop_margin * geometry.width
    margin_y = crop_margin * geometry.height
    height, width = frame_image.shape[:2]
    axis.set_xlim(max(0, geometry.left - margin_x), min(width, geometry.right + margin_x))
    axis.set_ylim(min(height, geometry.bottom + margin_y), max(0, geometry.top - margin_y))
    axis.set_title(f"{label} · representative frame {frame_index}", loc="left", fontsize=10)
    axis.axis("off")

def draw_normalised_panel(
    axis,
    clean_pose: pd.DataFrame,
    geometry: CylinderGeometry,
    sampled_frames: np.ndarray,
    event_start: int,
    fps: float,
    line_width: float,
    max_segment_length: float,
    min_drawn_points: int,
    cmap,
    norm,
    label: str,
    show_cylinder: bool,
    alignment: str,
) -> list[dict]:
    exported_rows: list[dict] = []
    plotted_xy: list[tuple[float, float]] = []

    alignment_target: np.ndarray | None = None
    if alignment == "tail_base":
        anchors = []
        for frame_index in sampled_frames:
            candidate = normalised_points_at(clean_pose, int(frame_index))
            preview, _ = plausible_skeleton(candidate, max_segment_length)
            if len(preview) >= min_drawn_points and "tail_base" in preview:
                anchors.append(preview["tail_base"])
        if anchors:
            alignment_target = np.nanmedian(np.asarray(anchors, dtype=float), axis=0)

    # A simple floor reference matches the compact scientific stick-diagram
    # style.  The full cylinder and green gate are optional because they add
    # substantial clutter when the aim is to compare posture.
    axis.plot([0, 1], [0, 0], color="black", linewidth=1.3, zorder=1)
    if show_cylinder:
        axis.plot([0, 0], [0, 1], color="0.45", linewidth=0.7, linestyle=":", zorder=1)
        axis.plot([1, 1], [0, 1], color="0.45", linewidth=0.7, linestyle=":", zorder=1)
        axis.plot([0, 1], [1, 1], color="0.45", linewidth=0.7, linestyle=":", zorder=1)

    polygon = rearing_polygon(geometry)
    if show_cylinder and polygon is not None:
        polygon_norm = np.asarray([geometry.normalise(x, y) for x, y in polygon])
        closed = np.vstack([polygon_norm, polygon_norm[0]])
        axis.fill(
            closed[:, 0],
            closed[:, 1],
            facecolor="#22C55E",
            edgecolor="#16A34A",
            linewidth=0.8,
            alpha=0.08,
            zorder=0,
        )
        axis.plot(
            closed[:, 0],
            closed[:, 1],
            color="#16A34A",
            linewidth=0.8,
            alpha=0.55,
            zorder=1,
        )

    for frame_index in sampled_frames:
        elapsed_s = (int(frame_index) - event_start) / fps
        colour = cmap(norm(elapsed_s))
        source_normalised = normalised_points_at(clean_pose, int(frame_index))
        normalised = dict(source_normalised)
        if alignment_target is not None and "tail_base" in normalised:
            shift = alignment_target - np.asarray(normalised["tail_base"], dtype=float)
            normalised = {
                part: tuple(np.asarray(point, dtype=float) + shift)
                for part, point in normalised.items()
            }
        preview, _ = plausible_skeleton(normalised, max_segment_length)
        pose_drawn = len(preview) >= min_drawn_points
        if pose_drawn:
            displayed = draw_skeleton(
                axis,
                normalised,
                colour=colour,
                line_width=line_width,
                alpha=0.72,
                marker_size=6.5,
                max_segment_length=max_segment_length,
            )
        else:
            displayed = {}
        plotted_xy.extend(displayed.values())
        for part in MOUSE_PARTS:
            point = source_normalised.get(part)
            displayed_point = displayed.get(part)
            raw = (
                geometry.denormalise(point[0], point[1])
                if point is not None
                else None
            )
            likelihood_column = f"{part}_likelihood"
            likelihood = (
                float(clean_pose.at[int(frame_index), likelihood_column])
                if likelihood_column in clean_pose.columns
                else np.nan
            )
            exported_rows.append(
                {
                    "camera": label.lower().replace(" ", ""),
                    "frame": int(frame_index),
                    "time_from_event_start_s": elapsed_s,
                    "bodypart": part,
                    "x_px": raw[0] if raw is not None else np.nan,
                    "y_px": raw[1] if raw is not None else np.nan,
                    "x_cylinder_norm": point[0] if point is not None else np.nan,
                    "height_cylinder_norm": point[1] if point is not None else np.nan,
                    "x_display_aligned": (
                        displayed_point[0] if displayed_point is not None else np.nan
                    ),
                    "height_display_aligned": (
                        displayed_point[1] if displayed_point is not None else np.nan
                    ),
                    "likelihood": likelihood,
                    "passes_coordinate_filter": bool(point is not None),
                    "drawn_in_stick": bool(displayed_point is not None),
                    "complete_pose_drawn": pose_drawn,
                }
            )

    axis.set_aspect("equal", adjustable="box")
    if show_cylinder or not plotted_xy:
        axis.set_xlim(-0.10, 1.10)
        axis.set_ylim(-0.10, 1.10)
    else:
        xy = np.asarray(plotted_xy, dtype=float)
        x_min = min(float(np.min(xy[:, 0])) - 0.09, -0.02)
        x_max = max(float(np.max(xy[:, 0])) + 0.09, 1.02)
        y_max = max(float(np.max(xy[:, 1])) + 0.10, 0.35)
        axis.set_xlim(x_min, x_max)
        axis.set_ylim(-0.06, min(1.12, y_max))
    axis.set_xlabel("horizontal position / cylinder width")
    axis.set_ylabel("height / cylinder height")
    alignment_text = " · tail-base aligned" if alignment == "tail_base" else ""
    axis.set_title(
        f"{label} · filtered posture sequence{alignment_text}",
        loc="left",
        fontsize=10,
    )
    axis.grid(False)
    axis.spines[["top", "right"]].set_visible(False)
    return exported_rows
