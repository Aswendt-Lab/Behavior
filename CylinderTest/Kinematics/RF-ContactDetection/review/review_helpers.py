from __future__ import annotations


import argparse


import json


import math


import time


from pathlib import Path


from typing import Iterable


import cv2


import numpy as np


import pandas as pd


SNAPSHOT = 4200


PCUTOFF = 0.60


PAW_PARTS = {"left": "forepaw_left", "right": "forepaw_right"}


MOUSE_PARTS = [
    "forepaw_left",
    "forepaw_right",
    "snout",
    "tail_base",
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


REARING_ZONE = {
    # These are the same fractions used by cylinderreviewall8.py for the
    # green REARING quadrilateral.
    "top_fraction": 0.25,
    "bottom_fraction": 0.75,
    # A visible paw just outside the drawn line can still represent the same
    # biological position because the DLC point marks the paw centre only
    # approximately.  The hard gate therefore uses a small spatial buffer.
    "default_margin_px": 20.0,
}


def clean_json(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    # pandas.to_dict() can return ordinary Python floats as well as NumPy
    # scalars.  Convert NaN/Inf from either representation to JSON null.
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(clean_json(data), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def require_file(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} fehlt: {path}")
    return path


def find_h5_column(data: pd.DataFrame, bodypart: str, coord: str):
    if not isinstance(data.columns, pd.MultiIndex):
        raise RuntimeError("Die DLC-H5 besitzt keine MultiIndex-Spalten.")
    names = list(data.columns.names)
    if "bodyparts" not in names or "coords" not in names:
        raise RuntimeError(f"Unerwartete DLC-Spaltenebenen: {names}")
    bp_level = names.index("bodyparts")
    coord_level = names.index("coords")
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


def available_bodyparts(data: pd.DataFrame) -> set[str]:
    if not isinstance(data.columns, pd.MultiIndex):
        return set()
    names = list(data.columns.names)
    if "bodyparts" not in names:
        return set()
    level = names.index("bodyparts")
    return {str(column[level]) for column in data.columns}


def h5_scorers(data: pd.DataFrame) -> list[str]:
    if not isinstance(data.columns, pd.MultiIndex):
        return []
    names = list(data.columns.names)
    if "scorer" in names:
        level = names.index("scorer")
    else:
        level = 0
    return sorted({str(column[level]) for column in data.columns})


def load_pose(path: Path, expected_snapshot: int | None = SNAPSHOT) -> pd.DataFrame:
    path = require_file(path, "DLC-H5")
    raw = pd.read_hdf(path)
    parts = available_bodyparts(raw)
    required = set(MOUSE_PARTS)
    missing = sorted(required - parts)
    if missing:
        raise RuntimeError(f"{path.name}: fehlende Körperpunkte: {missing}")

    selected_parts = MOUSE_PARTS + [p for p in CYLINDER_PARTS if p in parts]
    output: dict[str, np.ndarray] = {}
    for bodypart in selected_parts:
        for coord in ("x", "y", "likelihood"):
            column = find_h5_column(raw, bodypart, coord)
            output[f"{bodypart}_{coord}"] = pd.to_numeric(
                raw[column], errors="coerce"
            ).to_numpy(dtype=float)
    pose = pd.DataFrame(output)
    pose.attrs["source_h5"] = str(path)
    pose.attrs["scorers"] = h5_scorers(raw)

    if expected_snapshot is not None:
        marker = f"snapshot_{expected_snapshot}"
        combined = " ".join([path.name, *pose.attrs["scorers"]]).lower()
        if marker.lower() not in combined:
            raise RuntimeError(
                f"{path.name} wurde nicht eindeutig mit {marker} erzeugt. "
                f"Scorer: {pose.attrs['scorers']}"
            )
    return pose


def estimate_cylinder_landmarks(
    pose: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    """Return robust, recording-wide image coordinates for cylinder points."""
    medians: dict[str, tuple[float, float]] = {}
    for part in CYLINDER_PARTS:
        required = [f"{part}_{c}" for c in ("x", "y", "likelihood")]
        if not all(column in pose for column in required):
            continue
        likelihood = pose[f"{part}_likelihood"]
        valid = likelihood.ge(PCUTOFF)
        if int(valid.sum()) < 25:
            valid = likelihood.ge(0.20)
        if int(valid.sum()) < 5:
            continue
        x = float(pose.loc[valid, f"{part}_x"].median())
        y = float(pose.loc[valid, f"{part}_y"].median())
        if np.isfinite([x, y]).all():
            medians[part] = (x, y)

    return medians


def rearing_zone_polygon(
    landmarks: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Recreate the green REARING quadrilateral from cylinderreviewall8.py."""
    names = (
        "cyl_top_right",
        "cyl_top_left",
        "cyl_bottom_left",
        "cyl_bottom_right",
    )
    missing = [name for name in names if name not in landmarks]
    if missing:
        raise RuntimeError(
            "Das Rearing-Rechteck benötigt vier Cylinderpunkte; fehlend: "
            f"{missing}"
        )
    right_top, left_top, left_bottom, right_bottom = [
        np.asarray(landmarks[name], dtype=float) for name in names
    ]
    top_fraction = float(REARING_ZONE["top_fraction"])
    bottom_fraction = float(REARING_ZONE["bottom_fraction"])
    polygon = np.array(
        [
            (1.0 - top_fraction) * right_top + top_fraction * right_bottom,
            (1.0 - top_fraction) * left_top + top_fraction * left_bottom,
            (1.0 - bottom_fraction) * left_top + bottom_fraction * left_bottom,
            (1.0 - bottom_fraction) * right_top + bottom_fraction * right_bottom,
        ],
        dtype=float,
    )
    if not np.isfinite(polygon).all():
        raise RuntimeError("Das berechnete Rearing-Rechteck ist nicht endlich.")
    if abs(float(cv2.contourArea(polygon.astype(np.float32)))) < 100.0:
        raise RuntimeError("Das berechnete Rearing-Rechteck ist unplausibel klein.")
    return polygon


def part_polygon_signed_distance(
    pose: pd.DataFrame,
    part: str,
    polygon: np.ndarray,
) -> pd.Series:
    """Signed pixel distance to a polygon; NaN when DLC is uncertain.

    Positive values lie inside the polygon, zero is on its border, and
    negative values lie outside it.
    """
    x = pd.to_numeric(pose[f"{part}_x"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pose[f"{part}_y"], errors="coerce").to_numpy(dtype=float)
    likelihood = pd.to_numeric(
        pose[f"{part}_likelihood"], errors="coerce"
    ).to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(likelihood)
    valid &= likelihood >= PCUTOFF
    result = np.full(len(pose), np.nan, dtype=float)
    contour = np.asarray(polygon, dtype=np.float32)
    for index in np.flatnonzero(valid):
        result[index] = float(
            cv2.pointPolygonTest(
                contour,
                (float(x[index]), float(y[index])),
                True,
            )
        )
    return pd.Series(result, index=pose.index, dtype=float)


def state_runs(values: np.ndarray) -> list[tuple[int, int, bool]]:
    values = np.asarray(values, dtype=bool)
    if len(values) == 0:
        return []
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    return [(int(start), int(end), bool(values[start])) for start, end in zip(starts, ends)]


def video_metadata(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Video konnte nicht geöffnet werden: {path}")
    try:
        return {
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def interval_overlaps(start: int, end: int, rows: Iterable[dict], margin: int = 0) -> bool:
    for row in rows:
        if start < int(row["end_frame_exclusive"]) + margin and end > int(row["start_frame"]) - margin:
            return True
    return False


def build_review_candidates(frames: pd.DataFrame, fps: float, args: argparse.Namespace) -> pd.DataFrame:
    left = frames["predicted_left"].to_numpy(dtype=bool)
    right = frames["predicted_right"].to_numpy(dtype=bool)
    both = left & right
    any_touch = left | right

    # Extract joint states without duplicating BOTH frames as separate paw events.
    candidates: list[dict] = []
    sequence = 0
    for start, end, state in state_runs(any_touch):
        if not state:
            continue
        sequence += 1
        block_left = left[start:end]
        block_right = right[start:end]
        block_both = both[start:end]
        if block_both.any():
            predicted_state = "both"
        elif block_left.sum() >= block_right.sum():
            predicted_state = "left"
        else:
            predicted_state = "right"
        candidates.append(
            {
                "event_id": f"predicted_{sequence:04d}",
                "event_type": "predicted_touch",
                "predicted_state": predicted_state,
                "start_frame": start,
                "end_frame_exclusive": end,
                "start_s": start / fps,
                "end_s": end / fps,
                "duration_frames": end - start,
            }
        )

    occupied = list(candidates)
    uncertainty = np.minimum(
        np.abs(frames["probability_left"].to_numpy() - 0.5),
        np.abs(frames["probability_right"].to_numpy() - 0.5),
    )
    uncertain_order = np.argsort(uncertainty)
    radius = max(2, int(round(args.candidate_half_window_s * fps)))
    uncertain_added = 0
    for center in uncertain_order:
        if uncertain_added >= args.uncertain_candidates:
            break
        start = max(0, int(center) - radius)
        end = min(len(frames), int(center) + radius + 1)
        if interval_overlaps(start, end, occupied, margin=radius // 2):
            continue
        row = {
            "event_id": f"uncertain_{uncertain_added + 1:04d}",
            "event_type": "uncertain",
            "predicted_state": "uncertain",
            "start_frame": start,
            "end_frame_exclusive": end,
            "start_s": start / fps,
            "end_s": end / fps,
            "duration_frames": end - start,
        }
        candidates.append(row)
        occupied.append(row)
        uncertain_added += 1

    # Likely rearing without a predicted touch: long body axis in the vertical
    # direction.  These controls are specifically useful for detecting misses.
    rear = (
        frames["rearing_score"].to_numpy(dtype=float) >= args.rearing_threshold
    ) & ~any_touch
    rear_runs = [
        (start, end)
        for start, end, state in state_runs(rear)
        if state and end - start >= args.minimum_rearing_frames
    ]
    rear_runs.sort(key=lambda pair: pair[1] - pair[0], reverse=True)
    rear_added = 0
    for run_start, run_end in rear_runs:
        if rear_added >= args.rearing_candidates:
            break
        center = (run_start + run_end) // 2
        start = max(0, center - radius)
        end = min(len(frames), center + radius + 1)
        if interval_overlaps(start, end, occupied, margin=radius // 2):
            continue
        row = {
            "event_id": f"rearing_{rear_added + 1:04d}",
            "event_type": "rearing_without_predicted_touch",
            "predicted_state": "none",
            "start_frame": start,
            "end_frame_exclusive": end,
            "start_s": start / fps,
            "end_s": end / fps,
            "duration_frames": end - start,
        }
        candidates.append(row)
        occupied.append(row)
        rear_added += 1

    rng = np.random.default_rng(42)
    random_added = 0
    for center in rng.permutation(len(frames)):
        if random_added >= args.random_controls:
            break
        start = max(0, int(center) - radius)
        end = min(len(frames), int(center) + radius + 1)
        if interval_overlaps(start, end, occupied, margin=radius // 2):
            continue
        row = {
            "event_id": f"control_{random_added + 1:04d}",
            "event_type": "random_control",
            "predicted_state": "none",
            "start_frame": start,
            "end_frame_exclusive": end,
            "start_s": start / fps,
            "end_s": end / fps,
            "duration_frames": end - start,
        }
        candidates.append(row)
        occupied.append(row)
        random_added += 1

    result = pd.DataFrame(candidates)
    result = result.sort_values(["start_frame", "event_type"], kind="stable").reset_index(drop=True)
    result.insert(0, "review_id", np.arange(1, len(result) + 1))
    result["manual_verdict"] = ""
    result["manual_start_frame"] = np.nan
    result["manual_end_frame_exclusive"] = np.nan
    result["notes"] = ""
    return result


def put_text(
    image: np.ndarray,
    value: str,
    position: tuple[int, int],
    scale: float = 0.58,
    color: tuple[int, int, int] = (235, 235, 235),
    thickness: int = 1,
) -> None:
    cv2.putText(
        image, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
        (0, 0, 0), thickness + 3, cv2.LINE_AA,
    )
    cv2.putText(
        image, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
        color, thickness, cv2.LINE_AA,
    )


class VideoReader:
    def __init__(self, path: Path):
        self.path = path
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Video nicht lesbar: {path}")
        self.next_frame = 0

    def read(self, frame: int) -> np.ndarray:
        frame = int(frame)
        if self.next_frame != frame:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = self.capture.read()
        if not ok:
            raise RuntimeError(f"{self.path.name}: Frame {frame} nicht lesbar.")
        self.next_frame = frame + 1
        return image

    def close(self) -> None:
        self.capture.release()


class EventReviewer:
    VERDICTS = {
        ord("b"): "both_touch",
        ord("l"): "left_touch",
        ord("r"): "right_touch",
        ord("n"): "no_touch",
        ord("u"): "unclear",
    }
    # OpenCV uses BGR rather than RGB.  The same colors are used in the
    # progress bar and its legend so that every saved decision is visible at
    # a glance.  Empty strings are candidates that have not been reviewed yet.
    VERDICT_COLORS = {
        "both_touch": (65, 200, 65),
        "left_touch": (0, 215, 255),
        "right_touch": (230, 70, 220),
        "no_touch": (70, 90, 230),
        "unclear": (0, 165, 255),
        "": (55, 55, 55),
    }
    VERDICT_LEGEND = (
        ("both_touch", "beide"),
        ("left_touch", "links"),
        ("right_touch", "rechts"),
        ("no_touch", "kein Touch"),
        ("unclear", "unklar"),
        ("", "offen"),
    )

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        self.review_path = run_dir / "touch_review.csv"
        self.review = pd.read_csv(self.review_path, keep_default_na=False)
        self.frames = pd.read_csv(run_dir / "touch_frame_predictions.csv")
        self.pose1 = load_pose(Path(self.metadata["h5_camera1"]), expected_snapshot=int(self.metadata["snapshot"]))
        self.pose2 = load_pose(Path(self.metadata["h5_camera2"]), expected_snapshot=int(self.metadata["snapshot"]))
        self.rearing_margin_px = float(
            self.metadata.get("rearing_gate", {}).get("spatial_margin_px", 0.0)
        )
        self.rearing_polygons = []
        self.rearing_distance: dict[tuple[str, int], np.ndarray] = {}
        for camera_index, pose in enumerate((self.pose1, self.pose2), start=1):
            landmarks = estimate_cylinder_landmarks(pose)
            polygon = rearing_zone_polygon(landmarks)
            self.rearing_polygons.append(polygon)
            for side, paw in PAW_PARTS.items():
                self.rearing_distance[(side, camera_index)] = (
                    part_polygon_signed_distance(
                        pose,
                        paw,
                        polygon,
                    ).to_numpy(dtype=float)
                )
        self.readers = [
            VideoReader(Path(self.metadata["camera1_video"])),
            VideoReader(Path(self.metadata["camera2_video"])),
        ]
        undecided = self.review["manual_verdict"].eq("")
        self.index = int(np.flatnonzero(undecided)[0]) if undecided.any() else 0
        self.frame = int(self.current["start_frame"])
        self.selection_start: int | None = None
        self.selection_end: int | None = None
        self.playing = False
        self.last_tick = time.monotonic()
        self.fps = float(self.metadata["video_metadata_camera1"]["fps"])
        self.context_frames = int(round(0.5 * self.fps))
        self.toast = "S/E Grenzen setzen; B/L/R/N/U Entscheidung; gespeichert wird sofort."

    @property
    def current(self) -> pd.Series:
        return self.review.iloc[self.index]

    @property
    def bounds(self) -> tuple[int, int]:
        start = max(0, int(self.current["start_frame"]) - self.context_frames)
        end = min(len(self.frames), int(self.current["end_frame_exclusive"]) + self.context_frames)
        return start, end

    def save(self) -> None:
        temporary = self.review_path.with_suffix(".tmp")
        self.review.to_csv(temporary, index=False)
        temporary.replace(self.review_path)
        self.write_summary()

    def write_summary(self) -> None:
        decided = self.review.loc[self.review["manual_verdict"].ne("")]
        counts = decided["manual_verdict"].value_counts().to_dict()
        accepted = decided.loc[
            decided["manual_verdict"].isin(
                ["both_touch", "left_touch", "right_touch"]
            )
        ].copy()
        accepted.to_csv(self.run_dir / "reviewed_touch_events.csv", index=False)

        left_only = int(counts.get("left_touch", 0))
        right_only = int(counts.get("right_touch", 0))
        both = int(counts.get("both_touch", 0))
        total = left_only + right_only + both
        touch_counts = pd.DataFrame(
            [
                {
                    "left_only_events": left_only,
                    "right_only_events": right_only,
                    "both_events": both,
                    "total_touch_events": total,
                    "left_including_both": left_only + both,
                    "right_including_both": right_only + both,
                    "left_weighted_percent": (
                        100.0 * (left_only + 0.5 * both) / total
                        if total
                        else np.nan
                    ),
                    "right_weighted_percent": (
                        100.0 * (right_only + 0.5 * both) / total
                        if total
                        else np.nan
                    ),
                }
            ]
        )
        touch_counts.to_csv(self.run_dir / "reviewed_touch_counts.csv", index=False)
        write_json(
            self.run_dir / "review_summary.json",
            {
                "schema_version": 1,
                "updated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "total_candidates": int(len(self.review)),
                "reviewed_candidates": int(len(decided)),
                "pending_candidates": int(len(self.review) - len(decided)),
                "verdict_counts": counts,
                "touch_counts": touch_counts.iloc[0].to_dict(),
                "important_note": (
                    "These are reviewed candidates, not yet an independent full-video "
                    "sensitivity validation."
                ),
            },
        )

    def switch(self, change: int) -> None:
        self.index = int(np.clip(self.index + change, 0, len(self.review) - 1))
        self.frame = int(self.current["start_frame"])
        self.selection_start = self.selection_end = None
        self.playing = False

    def decide(self, verdict: str) -> None:
        self.review.loc[self.index, "manual_verdict"] = verdict
        if verdict in {"both_touch", "left_touch", "right_touch"}:
            start = self.selection_start
            end = self.selection_end
            if start is None:
                start = int(self.current["start_frame"])
            if end is None:
                end = int(self.current["end_frame_exclusive"]) - 1
            lo, hi = sorted((int(start), int(end)))
            self.review.loc[self.index, "manual_start_frame"] = lo
            self.review.loc[self.index, "manual_end_frame_exclusive"] = hi + 1
        else:
            self.review.loc[self.index, "manual_start_frame"] = ""
            self.review.loc[self.index, "manual_end_frame_exclusive"] = ""
        self.save()
        self.toast = f"Review {self.index + 1}: {verdict} gespeichert."
        if self.index + 1 < len(self.review):
            self.switch(1)

    def draw_point(self, image: np.ndarray, pose: pd.DataFrame, part: str, frame: int, color) -> None:
        if frame >= len(pose):
            return
        x = pose.at[frame, f"{part}_x"]
        y = pose.at[frame, f"{part}_y"]
        p = pose.at[frame, f"{part}_likelihood"]
        if np.isfinite([x, y, p]).all() and p >= PCUTOFF:
            location = (int(round(x)), int(round(y)))
            cv2.circle(image, location, 10, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.circle(image, location, 7, color, -1, cv2.LINE_AA)

    def draw_rearing_zone(self, image: np.ndarray, polygon: np.ndarray) -> None:
        points = np.rint(polygon).astype(np.int32)
        if self.rearing_margin_px > 0:
            margin_overlay = image.copy()
            cv2.polylines(
                margin_overlay,
                [points],
                True,
                (60, 200, 95),
                max(3, int(round(2.0 * self.rearing_margin_px + 1.0))),
                cv2.LINE_AA,
            )
            cv2.addWeighted(
                margin_overlay,
                0.10,
                image,
                0.90,
                0.0,
                dst=image,
            )
        overlay = image.copy()
        cv2.fillPoly(overlay, [points], (0, 220, 40))
        cv2.addWeighted(overlay, 0.07, image, 0.93, 0.0, dst=image)
        cv2.polylines(image, [points], True, (0, 230, 55), 3, cv2.LINE_AA)
        center = np.rint(polygon.mean(axis=0)).astype(int)
        put_text(
            image,
            f"REARING-ROI (+{self.rearing_margin_px:g}px)",
            (int(center[0]) - 60, int(center[1])),
            0.52,
            (0, 240, 70),
            1,
        )

    def rearing_status_text(self, side: str) -> str:
        labels = []
        for camera in (1, 2):
            distances = self.rearing_distance[(side, camera)]
            distance = (
                distances[self.frame]
                if self.frame < len(distances)
                else np.nan
            )
            if not np.isfinite(distance):
                label = "?"
            elif distance >= 0.0:
                label = "IN"
            elif distance >= -self.rearing_margin_px:
                label = "NEAR"
            else:
                label = "OUT"
            labels.append(f"C{camera}={label}")
        return "/".join(labels)

    def rearing_gate_status_text(self) -> str:
        """The gate is open when any forepaw is IN/NEAR in either camera."""
        allowed = False
        for side in ("left", "right"):
            for camera in (1, 2):
                distances = self.rearing_distance[(side, camera)]
                distance = (
                    distances[self.frame]
                    if self.frame < len(distances)
                    else np.nan
                )
                if (
                    np.isfinite(distance)
                    and distance >= -self.rearing_margin_px
                ):
                    allowed = True
                    break
            if allowed:
                break
        return "JA" if allowed else "NEIN"

    def draw_progress_bar(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> None:
        """Draw one color-coded segment per review candidate."""
        verdicts = (
            self.review["manual_verdict"]
            .fillna("")
            .astype(str)
            .to_numpy()
        )
        total = len(verdicts)
        if total == 0:
            return

        reviewed = int(np.count_nonzero(verdicts != ""))
        percent = 100.0 * reviewed / total
        put_text(
            canvas,
            f"Fortschritt: {reviewed}/{total} geprueft ({percent:.1f} %) | "
            "weisser Rahmen = aktuelles Ereignis",
            (x, y - 7),
            0.48,
        )

        # Rounding the boundaries instead of assigning a fixed segment width
        # keeps the bar aligned even when the number of candidates changes.
        for candidate_index, verdict in enumerate(verdicts):
            segment_start = x + int(round(candidate_index * width / total))
            segment_end = x + int(round((candidate_index + 1) * width / total))
            segment_end = max(segment_start + 1, segment_end)
            color = self.VERDICT_COLORS.get(verdict, self.VERDICT_COLORS[""])
            cv2.rectangle(
                canvas,
                (segment_start, y),
                (min(x + width - 1, segment_end - 1), y + height - 1),
                color,
                -1,
            )

        current_start = x + int(round(self.index * width / total))
        current_end = x + int(round((self.index + 1) * width / total))
        current_end = max(current_start + 1, current_end)
        if current_end - current_start >= 4:
            cv2.rectangle(
                canvas,
                (current_start, y - 2),
                (min(x + width - 1, current_end - 1), y + height + 1),
                (255, 255, 255),
                2,
            )
        else:
            current_x = min(x + width - 1, (current_start + current_end) // 2)
            cv2.line(
                canvas,
                (current_x, y - 3),
                (current_x, y + height + 2),
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.rectangle(
            canvas,
            (x - 1, y - 1),
            (x + width, y + height),
            (180, 180, 180),
            1,
        )

        counts = pd.Series(verdicts).value_counts().to_dict()
        legend_x = x
        legend_y = y + height + 19
        for verdict, label in self.VERDICT_LEGEND:
            color = self.VERDICT_COLORS[verdict]
            cv2.rectangle(
                canvas,
                (legend_x, legend_y - 11),
                (legend_x + 12, legend_y + 1),
                color,
                -1,
            )
            cv2.rectangle(
                canvas,
                (legend_x, legend_y - 11),
                (legend_x + 12, legend_y + 1),
                (190, 190, 190),
                1,
            )
            legend_text = f"{label}: {int(counts.get(verdict, 0))}"
            put_text(canvas, legend_text, (legend_x + 18, legend_y), 0.40)
            text_width = cv2.getTextSize(
                legend_text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                1,
            )[0][0]
            legend_x += text_width + 42

    def draw_clip_progress_bar(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> None:
        """Draw the playback and annotation timeline of the current clip."""
        clip_start, clip_end = self.bounds
        clip_frames = max(1, clip_end - clip_start)
        current_offset = int(np.clip(self.frame - clip_start, 0, clip_frames - 1))
        percent = 100.0 * (current_offset + 1) / clip_frames
        event = self.current

        put_text(
            canvas,
            f"Aktueller Clip: Frame {current_offset + 1}/{clip_frames} "
            f"({percent:.1f} %) | grau = Modellvorschlag | Farbe = dein Label | "
            "weiss = aktueller Frame",
            (x, y - 7),
            0.48,
        )

        cv2.rectangle(
            canvas,
            (x, y),
            (x + width - 1, y + height - 1),
            (35, 35, 35),
            -1,
        )

        def interval_pixels(start_frame: int, end_frame: int) -> tuple[int, int] | None:
            start_frame = max(clip_start, int(start_frame))
            end_frame = min(clip_end, int(end_frame))
            if end_frame <= start_frame:
                return None
            left = x + int(math.floor((start_frame - clip_start) * width / clip_frames))
            right = x + int(math.ceil((end_frame - clip_start) * width / clip_frames)) - 1
            return (
                int(np.clip(left, x, x + width - 1)),
                int(np.clip(max(left, right), x, x + width - 1)),
            )

        def stored_frame(value: object) -> int | None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not np.isfinite(number):
                return None
            return int(round(number))

        # The classifier-proposed part of the clip is shown in light gray;
        # the darker ends are the additional context used during review.
        proposed = interval_pixels(
            int(event["start_frame"]),
            int(event["end_frame_exclusive"]),
        )
        if proposed is not None:
            cv2.rectangle(
                canvas,
                (proposed[0], y),
                (proposed[1], y + height - 1),
                (105, 105, 105),
                -1,
            )

        verdict = str(event["manual_verdict"] or "")
        if verdict:
            if verdict in {"both_touch", "left_touch", "right_touch"}:
                label_start = stored_frame(event["manual_start_frame"])
                label_end = stored_frame(event["manual_end_frame_exclusive"])
            else:
                # No-touch and unclear are decisions about the complete
                # proposed candidate rather than a manually bounded contact.
                label_start = int(event["start_frame"])
                label_end = int(event["end_frame_exclusive"])
            if label_start is not None and label_end is not None:
                labeled = interval_pixels(label_start, label_end)
                if labeled is not None:
                    cv2.rectangle(
                        canvas,
                        (labeled[0], y),
                        (labeled[1], y + height - 1),
                        self.VERDICT_COLORS.get(verdict, self.VERDICT_COLORS[""]),
                        -1,
                    )

        # While S/E are being adjusted, outline the provisional selection in
        # cyan.  It becomes the verdict color as soon as B/L/R is pressed.
        if self.selection_start is not None:
            provisional_end = (
                self.selection_end
                if self.selection_end is not None
                else self.frame
            )
            lo, hi = sorted((int(self.selection_start), int(provisional_end)))
            provisional = interval_pixels(lo, hi + 1)
            if provisional is not None:
                cv2.rectangle(
                    canvas,
                    (provisional[0], y - 2),
                    (provisional[1], y + height + 1),
                    (255, 255, 0),
                    2,
                )

        current_x = x + int(
            round((current_offset + 0.5) * width / clip_frames)
        )
        current_x = int(np.clip(current_x, x, x + width - 1))
        cv2.line(
            canvas,
            (current_x, y - 4),
            (current_x, y + height + 3),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas,
            (x - 1, y - 1),
            (x + width, y + height),
            (180, 180, 180),
            1,
        )

    def render(self) -> np.ndarray:
        images = [reader.read(self.frame) for reader in self.readers]
        self.draw_rearing_zone(images[0], self.rearing_polygons[0])
        self.draw_rearing_zone(images[1], self.rearing_polygons[1])
        self.draw_point(images[0], self.pose1, "forepaw_left", self.frame, (0, 255, 255))
        self.draw_point(images[0], self.pose1, "forepaw_right", self.frame, (255, 0, 255))
        self.draw_point(images[1], self.pose2, "forepaw_left", self.frame, (0, 255, 255))
        self.draw_point(images[1], self.pose2, "forepaw_right", self.frame, (255, 0, 255))

        target_height = 620
        resized = []
        for image in images:
            width = int(round(image.shape[1] * target_height / image.shape[0]))
            resized.append(cv2.resize(image, (width, target_height), interpolation=cv2.INTER_AREA))
        view_width = max(image.shape[1] for image in resized)
        header_height = 260
        footer_height = 35
        canvas = np.zeros(
            (header_height + target_height + footer_height, view_width * 2, 3),
            dtype=np.uint8,
        )
        for camera, image in enumerate(resized):
            canvas[
                header_height:header_height + target_height,
                camera * view_width:camera * view_width + image.shape[1],
            ] = image

        row = self.frames.iloc[self.frame]
        event = self.current
        put_text(
            canvas,
            f"Review {self.index + 1}/{len(self.review)} | {event['event_type']} | "
            f"Vorschlag: {event['predicted_state']} | Frame {self.frame} | {self.frame / self.fps:.3f} s",
            (15, 28), 0.66,
        )
        put_text(
            canvas,
            f"p links={float(row['probability_left']):.2f} | p rechts={float(row['probability_right']):.2f} | "
            f"gespeichert: {event['manual_verdict'] or 'OFFEN'}",
            (15, 58), 0.58,
        )
        selection = (
            f"Auswahl: {self.selection_start} bis {self.selection_end}"
            if self.selection_start is not None
            else "Auswahl: Vorschlagsgrenzen; mit S/E bei Bedarf korrigieren"
        )
        put_text(canvas, selection, (15, 86), 0.54)
        put_text(
            canvas,
            f"Gruene Rearing-ROI +{self.rearing_margin_px:g}px | "
            f"links: {self.rearing_status_text('left')} | "
            f"rechts: {self.rearing_status_text('right')} | "
            f"Gate: {self.rearing_gate_status_text()}",
            (15, 113),
            0.50,
            (90, 235, 110),
        )
        self.draw_progress_bar(
            canvas,
            x=15,
            y=148,
            width=canvas.shape[1] - 30,
            height=18,
        )
        self.draw_clip_progress_bar(
            canvas,
            x=15,
            y=226,
            width=canvas.shape[1] - 30,
            height=20,
        )
        put_text(canvas, "CAMERA 1", (15, header_height + 25), 0.62)
        put_text(canvas, "CAMERA 2", (view_width + 15, header_height + 25), 0.62)
        put_text(
            canvas,
            "A/D Frame | Leertaste Play | J/K Event | S/E Grenzen | B beide | L links | R rechts | N kein | U unklar | X loeschen | Q Ende",
            (15, canvas.shape[0] - 10), 0.48,
        )
        return canvas

    def run(self) -> None:
        title = f"Cylinder Touch Review | Snapshot {self.metadata['snapshot']}"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        try:
            while True:
                cv2.imshow(title, self.render())
                key = cv2.waitKeyEx(10)
                if key != -1:
                    key = key & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord(" "):
                        self.playing = not self.playing
                    elif key == ord("a"):
                        self.playing = False
                        self.frame = max(self.bounds[0], self.frame - 1)
                    elif key == ord("d"):
                        self.playing = False
                        self.frame = min(self.bounds[1] - 1, self.frame + 1)
                    elif key == ord("j"):
                        self.switch(-1)
                    elif key == ord("k"):
                        self.switch(1)
                    elif key == ord("s"):
                        self.selection_start = self.frame
                        self.selection_end = None
                        self.playing = False
                    elif key == ord("e"):
                        self.selection_end = self.frame
                        self.playing = False
                    elif key in self.VERDICTS:
                        self.decide(self.VERDICTS[key])
                    elif key == ord("x"):
                        self.review.loc[self.index, [
                            "manual_verdict", "manual_start_frame",
                            "manual_end_frame_exclusive", "notes",
                        ]] = ["", "", "", ""]
                        self.save()
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if self.playing and time.monotonic() - self.last_tick >= 1.0 / self.fps:
                    self.last_tick = time.monotonic()
                    if self.frame + 1 < self.bounds[1]:
                        self.frame += 1
                    else:
                        self.playing = False
        finally:
            self.save()
            for reader in self.readers:
                reader.close()
            cv2.destroyAllWindows()

