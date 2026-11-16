
"""
Author: Franziska Ziolkowski, Motahare Mousavi
Rotating beam analysis pipeline for DeepLabCut CSV files.

Folder structure:
input_root/
    sham_stroke/
        *.csv
    tDCS_stroke/
        *.csv

Expected filename example:
12_617_4_60.0_cropDLC_resnet50_RotatingBeam3.1Jul12shuffle7_175000.csv

Parsed metadata:
- timepoint_day = 12
- mouse_id = 617
- trial = 4
- fps = 60.0

"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import argrelextrema, savgol_filter


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

VIDEO_HEIGHT_PX = 1080
DEFAULT_BEAM_LENGTH_CM = 120.0
LIKELIHOOD_THRESHOLD = 0.90
INTERPOLATION_LIMIT = 5
STEP_MIN_EXTREMA_ORDER = 20
STANCE_TOLERANCE_CM = 0.06
STANCE_SEARCH_HALF_WINDOW = 10
BEAM_END_CM = 115.0
DROP_Y_THRESHOLD_CM = -1.3
MOUSE_DROP_Y_THRESHOLD_CM = -2.3
NEAR_SLIP_Y_THRESHOLD_CM = -0.6
MAX_TRIAL_DURATION_SEC = 60.0
STOP_WINDOW_SEC = 10.0
STOP_PROGRESS_TOLERANCE_CM = 0.3
DISAPPEAR_WINDOW_SEC = 10.0
PAUSE_SPEED_THRESHOLD_CM_S = 1.0
PAUSE_MIN_DURATION_SEC = 0.5
SMOOTH_WINDOW = 7
SMOOTH_POLYORDER = 2


# --------------------------------------------------------------------------------------
# Bodypart names expected in the DLC CSV
# --------------------------------------------------------------------------------------

BODY_PARTS = [
    "snout",
    "neck",
    "upper_back",
    "middle_back",
    "tailbase",
    "shoulder_right",
    "elbow_right",
    "wrist_right",
    "forepaw_right",
    "forepaw_left",
    "hip_right",
    "knee_right",
    "ankle_right",
    "hindpaw_right",
    "hindpaw_left",
    "beam_left_top",
    "beam_left_bottom",
    "beam_right_top",
    "beam_right_bottom",
]

REQUIRED_COLUMNS = []
for bp in BODY_PARTS:
    REQUIRED_COLUMNS.extend([f"{bp}.x", f"{bp}.y", f"{bp}.likelihood"])


# --------------------------------------------------------------------------------------
# Small data containers
# --------------------------------------------------------------------------------------

@dataclass
class TrialMeta:
    file_name: str
    group: str
    timepoint_day: int
    mouse_id: str
    trial: int
    fps: float


# --------------------------------------------------------------------------------------
# Safe summary helpers
# --------------------------------------------------------------------------------------

def _to_float_array(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr


def _safe_nan_reduce(values, reducer, *args, **kwargs):
    arr = np.asarray(values, dtype=float)
    with np.errstate(all="ignore"):
        try:
            result = reducer(arr, *args, **kwargs)
        except (ValueError, ZeroDivisionError, TypeError):
            axis = kwargs.get("axis", None)
            if axis is None and len(args) > 0:
                axis = args[0]
            if axis is None:
                return float("nan")
            shape = list(arr.shape)
            if isinstance(axis, tuple):
                axis_tuple = tuple(sorted([ax if ax >= 0 else arr.ndim + ax for ax in axis], reverse=True))
                for ax in axis_tuple:
                    if 0 <= ax < len(shape):
                        shape.pop(ax)
            else:
                ax = axis if axis >= 0 else arr.ndim + axis
                if 0 <= ax < len(shape):
                    shape.pop(ax)
            if len(shape) == 0:
                return float("nan")
            return np.full(shape, np.nan, dtype=float)
    if np.isscalar(result):
        try:
            return float(result)
        except (TypeError, ValueError):
            return float("nan")
    return np.asarray(result, dtype=float)


def safe_nanmin(values, *args, **kwargs):
    return _safe_nan_reduce(values, np.nanmin, *args, **kwargs)


def safe_nanmax(values, *args, **kwargs):
    return _safe_nan_reduce(values, np.nanmax, *args, **kwargs)


def safe_nanmean(values, *args, **kwargs):
    return _safe_nan_reduce(values, np.nanmean, *args, **kwargs)


def safe_nanmedian(values, *args, **kwargs):
    return _safe_nan_reduce(values, np.nanmedian, *args, **kwargs)


def safe_nanstd(values, *args, **kwargs):
    return _safe_nan_reduce(values, np.nanstd, *args, **kwargs)

@dataclass
class PrepResult:
    df_full_cm: pd.DataFrame
    df_valid_cm: pd.DataFrame
    frames_mask: np.ndarray
    start_frame: int
    end_frame: int
    end_reason: str
    time_to_cross: float
    distance_cm: float
    mean_speed_cm_s: float


@dataclass
class CycleResult:
    step_count: int
    cycle_duration_sec: float
    stance_duration_sec: float
    swing_duration_sec: float
    swing_stance_ratio: float
    stride_length_cm: float
    stance_begin: List[int]
    swing_begin: List[int]
    minima_frames: List[int]
    stance_mask: List[bool]
    step_lengths: List[float]


# --------------------------------------------------------------------------------------
# Filename parsing
# --------------------------------------------------------------------------------------

def parse_filename(file_path: Path, group_name: str) -> TrialMeta:
    """
    Parse timepoint, mouse_id, trial, and fps from the filename.

    Example:
    12_617_4_60.0_cropDLC_resnet50_RotatingBeam3.1Jul12shuffle7_175000.csv
    """
    stem = file_path.stem
    match = re.match(r"^(?P<day>\d+)_(?P<mouse>[^_]+)_(?P<trial>\d+)_(?P<fps>\d+(?:\.\d+)?)_crop", stem)
    if not match:
        raise ValueError(
            f"Filename does not match expected pattern: {file_path.name}\n"
            f"Expected something like: 12_617_4_60.0_cropDLC_resnet50_..."
        )

    return TrialMeta(
        file_name=file_path.name,
        group=group_name,
        timepoint_day=int(match.group("day")),
        mouse_id=match.group("mouse"),
        trial=int(match.group("trial")),
        fps=float(match.group("fps")),
    )


# --------------------------------------------------------------------------------------
# DLC CSV loading and column normalization
# --------------------------------------------------------------------------------------

def load_dlc_csv(csv_path: Path) -> pd.DataFrame:
    """
    Load the DLC CSV and convert the two header rows into flat column names.
    """
    raw = pd.read_csv(csv_path, header=None)

    scorer_row = raw.iloc[0, :].astype(str).tolist()
    bodyparts_row = raw.iloc[1, :].astype(str).tolist()
    coords_row = raw.iloc[2, :].astype(str).tolist()

    # Build flat column names using body part + coordinate name.
    new_columns = []
    for bp, coord in zip(bodyparts_row, coords_row):
        if bp == "bodyparts" and coord == "coords":
            new_columns.append("frame")
        else:
            new_columns.append(f"{bp}.{coord}")

    df = raw.iloc[3:, :].copy()
    df.columns = new_columns
    df = df.drop(columns=["frame"], errors="ignore")
    df = df.apply(pd.to_numeric, errors="coerce")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in {csv_path.name}: {missing}"
        )

    return df


# --------------------------------------------------------------------------------------
# Coordinate conversion and beam geometry
# --------------------------------------------------------------------------------------

def invert_y_coordinates(df: pd.DataFrame, video_height_px: int = VIDEO_HEIGHT_PX) -> pd.DataFrame:
    """
    Convert image coordinates from top-down image convention to bottom-up convention.
    """
    out = df.copy()
    for col in out.columns:
        if col.endswith(".y"):
            out[col] = video_height_px - out[col]
    return out


def beam_points(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    top_left = np.array([
        safe_nanmedian(df["beam_left_top.x"]),
        safe_nanmedian(df["beam_left_top.y"]),
    ], dtype=float)
    top_right = np.array([
        safe_nanmedian(df["beam_right_top.x"]),
        safe_nanmedian(df["beam_right_top.y"]),
    ], dtype=float)
    return top_left, top_right


def beam_points_bottom(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    bottom_left = np.array([
        safe_nanmedian(df["beam_left_bottom.x"]),
        safe_nanmedian(df["beam_left_bottom.y"]),
    ], dtype=float)
    bottom_right = np.array([
        safe_nanmedian(df["beam_right_bottom.x"]),
        safe_nanmedian(df["beam_right_bottom.y"]),
    ], dtype=float)
    return bottom_left, bottom_right


def beam_y_at_x(x: float, left: np.ndarray, right: np.ndarray) -> float:
    """
    Return the y-value of the top beam line at a given x.
    """
    m = (left[1] - right[1]) / (left[0] - right[0])
    b = left[1] - m * left[0]
    return m * x + b


def recalc_y_relative_to_beam(df: pd.DataFrame, top_left: np.ndarray, top_right: np.ndarray) -> pd.DataFrame:
    """
    Recalculate all y-values relative to the top beam edge.
    """
    out = df.copy()
    x_cols = [c for c in out.columns if c.endswith(".x")]
    for x_col in x_cols:
        y_col = x_col[:-2] + ".y"
        x_vals = out[x_col].to_numpy(dtype=float)
        y_vals = out[y_col].to_numpy(dtype=float)
        new_y = np.full_like(y_vals, np.nan, dtype=float)
        valid = ~np.isnan(x_vals) & ~np.isnan(y_vals)
        new_y[valid] = y_vals[valid] - np.array([beam_y_at_x(x, top_left, top_right) for x in x_vals[valid]])
        out[y_col] = new_y
    return out


def recalc_x_relative_to_beam_start(df: pd.DataFrame, top_left: np.ndarray) -> pd.DataFrame:
    """
    Recalculate all x-values relative to the beam start.
    """
    out = df.copy()
    for col in out.columns:
        if col.endswith(".x"):
            out[col] = out[col] - top_left[0]
    return out


def pixels_to_cm(df: pd.DataFrame, beam_length_cm: float = DEFAULT_BEAM_LENGTH_CM) -> Tuple[pd.DataFrame, float]:
    """
    Convert all x- and y-values from pixels to centimeters using the top beam length.
    """
    out = df.copy()
    tl, tr = beam_points(out)
    beam_length_px = np.sqrt((tr[0] - tl[0]) ** 2 + (tr[1] - tl[1]) ** 2)
    cm_per_pixel = beam_length_cm / beam_length_px

    for col in out.columns:
        if col.endswith(".x") or col.endswith(".y"):
            out[col] = out[col] * cm_per_pixel

    return out, cm_per_pixel


def apply_likelihood_filter(df: pd.DataFrame, threshold: float = LIKELIHOOD_THRESHOLD) -> pd.DataFrame:
    """
    Replace x/y values by NaN when the corresponding DLC likelihood is too low.
    """
    out = df.copy()
    for bp in BODY_PARTS:
        l_col = f"{bp}.likelihood"
        x_col = f"{bp}.x"
        y_col = f"{bp}.y"
        low = out[l_col] < threshold
        out.loc[low, [x_col, y_col]] = np.nan
    return out


def interpolate_short_gaps(df: pd.DataFrame, limit: int = INTERPOLATION_LIMIT) -> pd.DataFrame:
    """
    Interpolate short NaN gaps in x/y coordinates.
    """
    out = df.copy()
    for col in out.columns:
        if col.endswith(".x") or col.endswith(".y"):
            out[col] = out[col].interpolate(method="linear", limit=limit, limit_direction="both")
    return out


def smooth_series(values: np.ndarray, window: int = SMOOTH_WINDOW, polyorder: int = SMOOTH_POLYORDER) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing to a one-dimensional signal.
    """
    if len(values) < max(window, polyorder + 2):
        return values.copy()

    if window % 2 == 0:
        window += 1
    if window >= len(values):
        window = len(values) - 1 if len(values) % 2 == 0 else len(values)
    if window < 3:
        return values.copy()
    if window <= polyorder:
        window = polyorder + 3
        if window % 2 == 0:
            window += 1
        if window >= len(values):
            return values.copy()

    try:
        return savgol_filter(values, window_length=window, polyorder=polyorder, mode="interp")
    except Exception:
        return values.copy()


def smooth_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Smooth all x/y coordinate columns.
    """
    out = df.copy()
    for col in out.columns:
        if col.endswith(".x") or col.endswith(".y"):
            vals = out[col].to_numpy(dtype=float)
            if np.isnan(vals).all():
                continue
            mask = ~np.isnan(vals)
            if mask.sum() < 5:
                continue
            filled = pd.Series(vals).interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
            smoothed = smooth_series(filled)
            smoothed[~mask] = np.nan
            out[col] = smoothed
    return out


# --------------------------------------------------------------------------------------
# Trial cropping and start/end detection
# --------------------------------------------------------------------------------------

def start_frame_index(df: pd.DataFrame) -> int:
    """
    Find the first frame where right forepaw and right hindpaw appear to be on the beam.
    """
    for row in range(len(df)):
        fp_x = df.at[row, "forepaw_right.x"]
        fp_y = df.at[row, "forepaw_right.y"]
        hp_x = df.at[row, "hindpaw_right.x"]
        hp_y = df.at[row, "hindpaw_right.y"]

        valid = not any(np.isnan([fp_x, fp_y, hp_x, hp_y]))
        if valid and (DROP_Y_THRESHOLD_CM <= fp_y <= 0.5) and (DROP_Y_THRESHOLD_CM <= hp_y <= 0.5):
            return row
    return 0


def detect_turn(df: pd.DataFrame, row: int) -> bool:
    snout_x = df.at[row, "snout.x"]
    tail_x = df.at[row, "tailbase.x"]
    if np.isnan(snout_x) or np.isnan(tail_x):
        return False
    return snout_x < tail_x


def detect_mouse_drop(df: pd.DataFrame, row: int) -> bool:
    snout_y = df.at[row, "snout.y"]
    tail_y = df.at[row, "tailbase.y"]
    if np.isnan(snout_y) or np.isnan(tail_y):
        return False
    return snout_y <= MOUSE_DROP_Y_THRESHOLD_CM and tail_y <= MOUSE_DROP_Y_THRESHOLD_CM


def detect_end_of_beam(df: pd.DataFrame, row: int) -> bool:
    fp_x = df.at[row, "forepaw_right.x"]
    hp_x = df.at[row, "hindpaw_right.x"]
    return (
        (not np.isnan(fp_x) and fp_x >= BEAM_END_CM)
        or (not np.isnan(hp_x) and hp_x >= BEAM_END_CM)
    )


def detect_stop(df: pd.DataFrame, row: int, start_frame: int, fps: float) -> bool:
    """
    Detect prolonged lack of progress on the beam.
    """
    window = int(round(STOP_WINDOW_SEC * fps))
    if row < start_frame or row <= window:
        return False

    fp_now = df.at[row, "forepaw_right.x"]
    fp_prev = df.at[row - window, "forepaw_right.x"]
    hp_now = df.at[row, "hindpaw_right.x"]
    hp_prev = df.at[row - window, "hindpaw_right.x"]

    if any(np.isnan([fp_now, fp_prev, hp_now, hp_prev])):
        return False

    fp_static = fp_prev - STOP_PROGRESS_TOLERANCE_CM <= fp_now <= fp_prev + STOP_PROGRESS_TOLERANCE_CM
    hp_static = hp_prev - STOP_PROGRESS_TOLERANCE_CM <= hp_now <= hp_prev + STOP_PROGRESS_TOLERANCE_CM
    return fp_static and hp_static


def detect_timeout(row: int, fps: float, start_frame: int) -> bool:
    elapsed_sec = (row - start_frame) / fps
    return elapsed_sec >= MAX_TRIAL_DURATION_SEC


def detect_mouse_disappear(df: pd.DataFrame, row: int, fps: float, start_frame: int) -> bool:
    """
    Detect long disappearance of the snout point.
    """
    window = int(round(DISAPPEAR_WINDOW_SEC * fps))
    if row - start_frame < window:
        return False
    if not np.isnan(df.at[row, "snout.x"]):
        return False

    visibility = []
    for rr in range(row, row - window, -1):
        visibility.append(not np.isnan(df.at[rr, "snout.x"]))
    return not any(visibility)


def calculate_distance_and_time(df: pd.DataFrame, start_frame: int, end_frame: int, fps: float) -> Tuple[float, float]:
    """
    Calculate distance and time using snout.x if available.
    """
    start_candidates = list(range(start_frame, min(start_frame + 10, len(df))))
    end_candidates = list(range(end_frame, max(end_frame - 30, -1), -1))

    start_valid = next((i for i in start_candidates if not np.isnan(df.at[i, "snout.x"])), None)
    end_valid = next((i for i in end_candidates if not np.isnan(df.at[i, "snout.x"])), None)

    if start_valid is None or end_valid is None or end_valid <= start_valid:
        return float("nan"), float("nan")

    distance = df.at[end_valid, "snout.x"] - df.at[start_valid, "snout.x"]
    time = (end_valid - start_valid) / fps
    return float(distance), float(time)


def frames_to_keep(df: pd.DataFrame, fps: float) -> Tuple[np.ndarray, int, int, str, float, float]:
    """
    Determine the valid analysis window and return:
    frames_mask, start_frame, end_frame, end_reason, time_to_cross, distance_cm
    """
    n = len(df)
    mask = np.ones(n, dtype=bool)
    start = start_frame_index(df)
    end_frame = None
    end_reason = "not_specified"

    for row in range(n):
        if row < start:
            mask[row] = False
            continue

        if row > start:
            conditions = [
                ("turn", detect_turn(df, row)),
                ("drop", detect_mouse_drop(df, row)),
                ("end_of_beam", detect_end_of_beam(df, row)),
                ("stop", detect_stop(df, row, start, fps)),
                ("time_over", detect_timeout(row, fps, start)),
                ("disappear", detect_mouse_disappear(df, row, fps, start)),
            ]
            triggered = [name for name, state in conditions if state]
            if triggered:
                end_reason = triggered[-1]
                end_frame = row
                if end_reason == "disappear":
                    end_frame = max(start, row - int(round(DISAPPEAR_WINDOW_SEC * fps)))
                mask[end_frame:] = False
                break

    if end_frame is None:
        end_frame = n - 1

    distance, time_to_cross = calculate_distance_and_time(df, start, end_frame, fps)
    return mask, start, end_frame, end_reason, time_to_cross, distance


def preprocess_trial(df_raw: pd.DataFrame, fps: float, beam_length_cm: float) -> PrepResult:
    """
    Preprocess one DLC file and produce the valid cropped DataFrame.
    """
    df = invert_y_coordinates(df_raw)
    tl, tr = beam_points(df)
    df = recalc_y_relative_to_beam(df, tl, tr)
    df = recalc_x_relative_to_beam_start(df, tl)
    df, _ = pixels_to_cm(df, beam_length_cm=beam_length_cm)
    df = apply_likelihood_filter(df)
    df = interpolate_short_gaps(df)
    df = smooth_dataframe(df)
    df = df.reset_index(drop=True)

    frames_mask, start_frame, end_frame, end_reason, time_to_cross, distance_cm = frames_to_keep(df, fps)
    df_valid = df.loc[frames_mask].reset_index(drop=True)

    mean_speed = float(distance_cm / time_to_cross) if pd.notna(distance_cm) and pd.notna(time_to_cross) and time_to_cross > 0 else float("nan")

    return PrepResult(
        df_full_cm=df.reset_index(drop=True),
        df_valid_cm=df_valid,
        frames_mask=frames_mask,
        start_frame=start_frame,
        end_frame=end_frame,
        end_reason=end_reason,
        time_to_cross=float(time_to_cross) if pd.notna(time_to_cross) else float("nan"),
        distance_cm=float(distance_cm) if pd.notna(distance_cm) else float("nan"),
        mean_speed_cm_s=mean_speed,
    )


# --------------------------------------------------------------------------------------
# Cycle detection
# --------------------------------------------------------------------------------------

def _series_with_gap_fill(values: Sequence[float]) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    for i in range(len(out)):
        if np.isnan(out[i]):
            out[i] = out[i - 1] if i > 0 else np.nan
    if np.isnan(out).all():
        return out
    return pd.Series(out).interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)


def _interpolated_minima_indices(y: np.ndarray, order: int = STEP_MIN_EXTREMA_ORDER) -> List[int]:
    idx = np.arange(len(y), dtype=float)
    if len(y) < 5:
        return []

    y_filled = _series_with_gap_fill(y)
    if np.isnan(y_filled).all():
        return []

    x_dense = np.linspace(0, len(y) - 1, num=max(1000, len(y) * 10), endpoint=True)
    kind = "cubic" if len(y) >= 4 else "linear"
    try:
        f = interp1d(idx, y_filled, kind=kind)
        y_dense = f(x_dense)
    except Exception:
        f = interp1d(idx, y_filled, kind="linear")
        y_dense = f(x_dense)

    minima_dense = argrelextrema(y_dense, np.less, mode="clip", order=order)[0]
    minima = sorted(set(int(round(x_dense[m])) for m in minima_dense))
    return [m for m in minima if 0 <= m < len(y)]


def detect_cycles_from_paw(df: pd.DataFrame, paw_prefix: str, fps: float) -> CycleResult:
    """
    Detect step cycles from the vertical trajectory of a paw.

    This follows the logic of the original notebook:
    local minima in paw height approximate stance/contact moments.
    """
    x_col = f"{paw_prefix}.x"
    y_col = f"{paw_prefix}.y"

    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)

    minima_frames = _interpolated_minima_indices(y)
    stance = [False] * len(df)

    for i in minima_frames:
        y0 = y[i]
        if np.isnan(y0):
            continue
        for j in range(i, i - STANCE_SEARCH_HALF_WINDOW, -1):
            if j >= 0:
                if not np.isnan(y[j]) and (y0 - STANCE_TOLERANCE_CM <= y[j] <= y0 + STANCE_TOLERANCE_CM):
                    stance[j] = True
                else:
                    break
        for j in range(i, i + STANCE_SEARCH_HALF_WINDOW):
            if j < len(df):
                if not np.isnan(y[j]) and (y0 - STANCE_TOLERANCE_CM <= y[j] <= y0 + STANCE_TOLERANCE_CM):
                    stance[j] = True
                else:
                    break

    step_count = -1
    st_count = 0
    sw_count = 0
    cycle_dur: List[float] = []
    stance_dur: List[float] = []
    swing_dur: List[float] = []
    stance_begin: List[int] = []
    swing_begin: List[int] = []

    for idx in range(1, len(stance)):
        val = stance[idx]
        prev = stance[idx - 1]

        if val and not prev:
            step_count += 1
            if len(stance_begin) > 0:
                stance_dur.append(st_count / fps)
                swing_dur.append(sw_count / fps)
                cycle_dur.append((st_count + sw_count) / fps)
            st_count = 1
            stance_begin.append(idx)
        elif val and prev:
            st_count += 1
        elif (not val) and prev:
            sw_count = 1
            swing_begin.append(idx)
        elif (not val) and (not prev):
            sw_count += 1

    ratios = []
    for st, sw in zip(stance_dur, swing_dur):
        ratios.append(sw / st if st > 0 else np.nan)

    step_lengths = []
    for i in range(1, len(stance_begin)):
        x_prev = x[stance_begin[i - 1]]
        x_curr = x[stance_begin[i]]
        if not any(np.isnan([x_prev, x_curr])):
            step_lengths.append(float(x_curr - x_prev))

    return CycleResult(
        step_count=max(step_count, 0),
        cycle_duration_sec=float(safe_nanmedian(cycle_dur)) if len(cycle_dur) else float("nan"),
        stance_duration_sec=float(safe_nanmedian(stance_dur)) if len(stance_dur) else float("nan"),
        swing_duration_sec=float(safe_nanmedian(swing_dur)) if len(swing_dur) else float("nan"),
        swing_stance_ratio=float(safe_nanmedian(ratios)) if len(ratios) else float("nan"),
        stride_length_cm=float(safe_nanmedian(step_lengths)) if len(step_lengths) else float("nan"),
        stance_begin=stance_begin,
        swing_begin=swing_begin,
        minima_frames=minima_frames,
        stance_mask=stance,
        step_lengths=step_lengths,
    )


# --------------------------------------------------------------------------------------
# Original notebook features
# --------------------------------------------------------------------------------------

def paw_distance_features(df: pd.DataFrame) -> Dict[str, float]:
    vals = df["forepaw_right.x"] - df["hindpaw_right.x"]
    return {
        "paw_dist_min": float(safe_nanmin(vals)),
        "paw_dist_max": float(safe_nanmax(vals)),
        "paw_dist_mean": float(safe_nanmean(vals)),
        "paw_dist_std": float(safe_nanstd(vals)),
    }


def paw_velocity_features(df: pd.DataFrame, fps: float) -> Dict[str, float]:
    def velocity_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        v = []
        for i in range(len(x) - 1):
            if any(np.isnan([x[i], x[i + 1], y[i], y[i + 1]])):
                v.append(np.nan)
            else:
                d = np.sqrt((x[i + 1] - x[i]) ** 2 + (y[i + 1] - y[i]) ** 2)
                v.append(d * fps)
        return np.asarray(v, dtype=float)

    v_fore = velocity_xy(df["forepaw_right.x"].to_numpy(dtype=float), df["forepaw_right.y"].to_numpy(dtype=float))
    v_hind = velocity_xy(df["hindpaw_right.x"].to_numpy(dtype=float), df["hindpaw_right.y"].to_numpy(dtype=float))

    return {
        "fp_vel_min": float(safe_nanmin(v_fore)),
        "fp_vel_max": float(safe_nanmax(v_fore)),
        "fp_vel_mean": float(safe_nanmean(v_fore)),
        "fp_vel_std": float(safe_nanstd(v_fore)),
        "hp_vel_min": float(safe_nanmin(v_hind)),
        "hp_vel_max": float(safe_nanmax(v_hind)),
        "hp_vel_mean": float(safe_nanmean(v_hind)),
        "hp_vel_std": float(safe_nanstd(v_hind)),
    }


def trunk_tilt_features(df: pd.DataFrame) -> Dict[str, float]:
    tilt_up = (df["upper_back.y"] - df["middle_back.y"]) / (df["upper_back.x"] - df["middle_back.x"])
    tilt_low = (df["tailbase.y"] - df["middle_back.y"]) / (df["tailbase.x"] - df["middle_back.x"])
    return {
        "tilt_up_min": float(safe_nanmin(tilt_up)),
        "tilt_up_max": float(safe_nanmax(tilt_up)),
        "tilt_up_mean": float(safe_nanmean(tilt_up)),
        "tilt_up_std": float(safe_nanstd(tilt_up)),
        "tilt_low_min": float(safe_nanmin(tilt_low)),
        "tilt_low_max": float(safe_nanmax(tilt_low)),
        "tilt_low_mean": float(safe_nanmean(tilt_low)),
        "tilt_low_std": float(safe_nanstd(tilt_low)),
    }


def paw_contact_features(
    n_frames: int,
    stance_fp: List[int],
    swing_fp: List[int],
    stance_hp: List[int],
    swing_hp: List[int],
) -> Dict[str, float]:
    double = 0
    single = 0
    zero = 0

    if len(stance_fp) > 0 and len(stance_hp) > 0:
        begin = max(stance_fp[0], stance_hp[0])
        end = min(stance_fp[-1], stance_hp[-1])

        if len(stance_fp) > len(swing_fp):
            stance_fp = stance_fp[:-1]
        if len(stance_hp) > len(swing_hp):
            stance_hp = stance_hp[:-1]

        fp = [False] * n_frames
        hp = [False] * n_frames

        for i in range(min(len(stance_fp), len(swing_fp))):
            for j in range(stance_fp[i], min(swing_fp[i], n_frames)):
                fp[j] = True

        for i in range(min(len(stance_hp), len(swing_hp))):
            for j in range(stance_hp[i], min(swing_hp[i], n_frames)):
                hp[j] = True

        contact = []
        for i in range(n_frames):
            if not fp[i] and not hp[i]:
                contact.append(0)
            elif fp[i] ^ hp[i]:
                contact.append(1)
            else:
                contact.append(2)

        segment = contact[begin:end] if end > begin else []
        for c in segment:
            if c == 0:
                zero += 1
            elif c == 1:
                single += 1
            elif c == 2:
                double += 1

        denom = len(segment)
        if denom > 0:
            zero /= denom
            single /= denom
            double /= denom
        else:
            zero, single, double = 0.0, 0.0, 1.0

    return {
        "no_paw_contact": float(zero),
        "single_paw_contact": float(single),
        "double_paw_contact": float(double),
    }


def under_beam_fraction(df: pd.DataFrame) -> float:
    over = np.sum(df["snout.y"] > 0)
    return float((len(df) - over) / len(df)) if len(df) > 0 else float("nan")


# --------------------------------------------------------------------------------------
# Angle features from the original notebook
# --------------------------------------------------------------------------------------

def euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((p1 - p2) ** 2, axis=1))


def angle_from_three_points(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    a = euclidean_distance(p1, p2)
    b = euclidean_distance(p2, p3)
    c = euclidean_distance(p1, p3)

    out = np.full(len(a), np.nan, dtype=float)
    valid = (a > 0) & (b > 0) & ~np.isnan(a) & ~np.isnan(b) & ~np.isnan(c)
    cos_val = np.full(len(a), np.nan, dtype=float)
    cos_val[valid] = (a[valid] ** 2 + b[valid] ** 2 - c[valid] ** 2) / (2 * a[valid] * b[valid])
    cos_val = np.clip(cos_val, -1.0, 1.0)
    out[valid] = np.degrees(np.arccos(cos_val[valid]))
    return out


def angular_velocity(angles: np.ndarray, fps: float) -> np.ndarray:
    v = np.full(max(len(angles) - 1, 0), np.nan, dtype=float)
    for i in range(len(angles) - 1):
        if not any(np.isnan([angles[i], angles[i + 1]])):
            v[i] = (angles[i + 1] - angles[i]) * fps
    return v


def angle_cycle_summary(angles: np.ndarray, stance_begin: List[int], swing_begin: List[int], prefix: str) -> Dict[str, float]:
    init_angle = [angles[i] for i in stance_begin if i < len(angles)]
    presw_angle = [angles[i] for i in swing_begin if i < len(angles)]

    def stats(vals: Sequence[float], root: str) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        if len(arr) == 0 or np.isnan(arr).all():
            return {
                f"{root}_min": float("nan"),
                f"{root}_max": float("nan"),
                f"{root}_mean": float("nan"),
                f"{root}_median": float("nan"),
                f"{root}_std": float("nan"),
            }
        return {
            f"{root}_min": float(safe_nanmin(arr)),
            f"{root}_max": float(safe_nanmax(arr)),
            f"{root}_mean": float(safe_nanmean(arr)),
            f"{root}_median": float(safe_nanmedian(arr)),
            f"{root}_std": float(safe_nanstd(arr)),
        }

    out = {}
    out.update(stats(init_angle, f"{prefix}_anginit"))
    out.update(stats(presw_angle, f"{prefix}_angpsw"))
    return out


def calculate_joint_features(
    df: pd.DataFrame,
    joint_name: str,
    stance_begin: List[int],
    swing_begin: List[int],
    fps: float,
) -> Dict[str, float]:
    """
    Reproduce the main logic of the original notebook for right-side joints.
    """
    if joint_name == "ankle":
        p1 = df[["knee_right.x", "knee_right.y"]].to_numpy(dtype=float)
        p2 = df[["ankle_right.x", "ankle_right.y"]].to_numpy(dtype=float)
        p3 = df[["hindpaw_right.x", "hindpaw_right.y"]].to_numpy(dtype=float)
        ref_x = df["middle_back.x"].to_numpy(dtype=float)
        point_height = df["ankle_right.y"].to_numpy(dtype=float)
        prefix = "ank"
    elif joint_name == "knee":
        p1 = df[["hip_right.x", "hip_right.y"]].to_numpy(dtype=float)
        p2 = df[["knee_right.x", "knee_right.y"]].to_numpy(dtype=float)
        p3 = df[["ankle_right.x", "ankle_right.y"]].to_numpy(dtype=float)
        ref_x = df["middle_back.x"].to_numpy(dtype=float)
        point_height = df["knee_right.y"].to_numpy(dtype=float)
        prefix = "kn"
    elif joint_name == "hip":
        p1 = df[["middle_back.x", "middle_back.y"]].to_numpy(dtype=float)
        p2 = df[["hip_right.x", "hip_right.y"]].to_numpy(dtype=float)
        p3 = df[["knee_right.x", "knee_right.y"]].to_numpy(dtype=float)
        ref_x = df["middle_back.x"].to_numpy(dtype=float)
        point_height = df["hip_right.y"].to_numpy(dtype=float)
        prefix = "hip"
    elif joint_name == "wrist":
        p1 = df[["elbow_right.x", "elbow_right.y"]].to_numpy(dtype=float)
        p2 = df[["wrist_right.x", "wrist_right.y"]].to_numpy(dtype=float)
        p3 = df[["forepaw_right.x", "forepaw_right.y"]].to_numpy(dtype=float)
        ref_x = df["upper_back.x"].to_numpy(dtype=float)
        point_height = df["wrist_right.y"].to_numpy(dtype=float)
        prefix = "wr"
    elif joint_name == "elbow":
        p1 = df[["shoulder_right.x", "shoulder_right.y"]].to_numpy(dtype=float)
        p2 = df[["elbow_right.x", "elbow_right.y"]].to_numpy(dtype=float)
        p3 = df[["wrist_right.x", "wrist_right.y"]].to_numpy(dtype=float)
        ref_x = df["upper_back.x"].to_numpy(dtype=float)
        point_height = df["elbow_right.y"].to_numpy(dtype=float)
        prefix = "el"
    elif joint_name == "shoulder":
        p1 = df[["upper_back.x", "upper_back.y"]].to_numpy(dtype=float)
        p2 = df[["shoulder_right.x", "shoulder_right.y"]].to_numpy(dtype=float)
        p3 = df[["elbow_right.x", "elbow_right.y"]].to_numpy(dtype=float)
        ref_x = df["upper_back.x"].to_numpy(dtype=float)
        point_height = df["shoulder_right.y"].to_numpy(dtype=float)
        prefix = "sh"
    else:
        raise ValueError(f"Unsupported joint_name: {joint_name}")

    angles = angle_from_three_points(p1, p2, p3)

    velocities = angular_velocity(angles, fps)
    positions = p2[:, 0] - ref_x

    out = {
        f"{prefix}_h_min": float(safe_nanmin(point_height)),
        f"{prefix}_h_max": float(safe_nanmax(point_height)),
        f"{prefix}_h_mean": float(safe_nanmean(point_height)),
        f"{prefix}_h_median": float(safe_nanmedian(point_height)),
        f"{prefix}_h_std": float(safe_nanstd(point_height)),
        f"{prefix}_ang_min": float(safe_nanmin(angles)),
        f"{prefix}_ang_max": float(safe_nanmax(angles)),
        f"{prefix}_ang_mean": float(safe_nanmean(angles)),
        f"{prefix}_ang_median": float(safe_nanmedian(angles)),
        f"{prefix}_ang_ROM": float(safe_nanmax(angles) - safe_nanmin(angles)),
        f"{prefix}_ang_std": float(safe_nanstd(angles)),
        f"{prefix}_angv_min": float(safe_nanmin(velocities)),
        f"{prefix}_angv_max": float(safe_nanmax(velocities)),
        f"{prefix}_angv_mean": float(safe_nanmean(velocities)),
        f"{prefix}_angv_std": float(safe_nanstd(velocities)),
        f"{prefix}_pos_min": float(safe_nanmin(positions)),
        f"{prefix}_pos_max": float(safe_nanmax(positions)),
        f"{prefix}_pos_mean": float(safe_nanmean(positions)),
        f"{prefix}_pos_std": float(safe_nanstd(positions)),
    }
    out.update(angle_cycle_summary(angles, stance_begin, swing_begin, prefix))
    return out


def all_angle_features(
    df: pd.DataFrame,
    fp_cycle: CycleResult,
    hp_cycle: CycleResult,
    fps: float,
) -> Dict[str, float]:
    out = {}
    for name in ["ankle", "knee", "hip"]:
        out.update(calculate_joint_features(df, name, hp_cycle.stance_begin, hp_cycle.swing_begin, fps))
    for name in ["wrist", "elbow", "shoulder"]:
        out.update(calculate_joint_features(df, name, fp_cycle.stance_begin, fp_cycle.swing_begin, fps))
    return out


# --------------------------------------------------------------------------------------
# Hindlimb drops from the original notebook
# --------------------------------------------------------------------------------------

def hindlimb_drop_features(df: pd.DataFrame, distance_cm: float, minima_hp: List[int]) -> Dict[str, float]:
    drop = [False] * len(df)
    for row, yval in enumerate(df["hindpaw_right.y"].to_numpy(dtype=float)):
        if not np.isnan(yval) and yval < DROP_Y_THRESHOLD_CM and row >= 10:
            drop[row] = True

    drop_count = 0
    drop_frames = []
    for i, val in enumerate(drop):
        if val and (i == 0 or not drop[i - 1]):
            drop_count += 1
            drop_frames.append(i)

    paw_h = []
    ank_ang = []
    knee_ang = []
    hip_ang = []
    tilt_low = []
    tilt_up = []
    midb_h = []
    tb_h = []

    for frame in drop_frames:
        minimum = None
        for i in range(frame, min(frame + 10, len(df))):
            if i in minima_hp:
                minimum = i
                break

        if minimum is None:
            continue

        paw_h.append(df.at[minimum, "hindpaw_right.y"])
        midb_h.append(df.at[minimum, "middle_back.y"])
        tb_h.append(df.at[minimum, "tailbase.y"])

        paw = np.array([[df.at[minimum, "hindpaw_right.x"], df.at[minimum, "hindpaw_right.y"]]], dtype=float)
        ankle = np.array([[df.at[minimum, "ankle_right.x"], df.at[minimum, "ankle_right.y"]]], dtype=float)
        knee = np.array([[df.at[minimum, "knee_right.x"], df.at[minimum, "knee_right.y"]]], dtype=float)
        hip = np.array([[df.at[minimum, "hip_right.x"], df.at[minimum, "hip_right.y"]]], dtype=float)
        midb = np.array([[df.at[minimum, "middle_back.x"], df.at[minimum, "middle_back.y"]]], dtype=float)

        if not np.isnan(np.concatenate([paw, ankle, knee])).any():
            ank_ang.append(float(angle_from_three_points(knee, ankle, paw)[0]))
        if not np.isnan(np.concatenate([ankle, knee, hip])).any():
            knee_ang.append(float(angle_from_three_points(hip, knee, ankle)[0]))
        if not np.isnan(np.concatenate([knee, hip, midb])).any():
            hip_ang.append(float(angle_from_three_points(midb, hip, knee)[0]))

        if not any(np.isnan([
            df.at[minimum, "upper_back.y"], df.at[minimum, "middle_back.y"],
            df.at[minimum, "upper_back.x"], df.at[minimum, "middle_back.x"],
        ])):
            tilt_up.append(
                (df.at[minimum, "upper_back.y"] - df.at[minimum, "middle_back.y"]) /
                (df.at[minimum, "upper_back.x"] - df.at[minimum, "middle_back.x"])
            )

        if not any(np.isnan([
            df.at[minimum, "tailbase.y"], df.at[minimum, "middle_back.y"],
            df.at[minimum, "tailbase.x"], df.at[minimum, "middle_back.x"],
        ])):
            tilt_low.append(
                (df.at[minimum, "tailbase.y"] - df.at[minimum, "middle_back.y"]) /
                (df.at[minimum, "tailbase.x"] - df.at[minimum, "middle_back.x"])
            )

    hdrop_rel = float(drop_count / distance_cm * 100.0) if pd.notna(distance_cm) and distance_cm > 0 else (0.0 if drop_count == 0 else float("nan"))

    return {
        "hdrop_num_abs": float(drop_count),
        "hdrop_num_rel": hdrop_rel,
        "hdrop_pawh_mean": float(safe_nanmean(paw_h)) if len(paw_h) else float("nan"),
        "hdrop_ank_ang_mean": float(safe_nanmean(ank_ang)) if len(ank_ang) else float("nan"),
        "hdrop_kn_ang_mean": float(safe_nanmean(knee_ang)) if len(knee_ang) else float("nan"),
        "hdrop_hip_ang_mean": float(safe_nanmean(hip_ang)) if len(hip_ang) else float("nan"),
        "hdrop_tilt_up_mean": float(safe_nanmean(tilt_up)) if len(tilt_up) else float("nan"),
        "hdrop_tilt_low_mean": float(safe_nanmean(tilt_low)) if len(tilt_low) else float("nan"),
        "hdrop_midb_h_mean": float(safe_nanmean(midb_h)) if len(midb_h) else float("nan"),
        "hdrop_tb_h_mean": float(safe_nanmean(tb_h)) if len(tb_h) else float("nan"),
    }


# --------------------------------------------------------------------------------------
# * NEW FEATURE block
# --------------------------------------------------------------------------------------

def vector_angle_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    out = np.full(len(v1), np.nan, dtype=float)
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 0) & (n2 > 0) & ~np.isnan(n1) & ~np.isnan(n2)
    cosv = np.full(len(v1), np.nan, dtype=float)
    cosv[valid] = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
    cosv = np.clip(cosv, -1.0, 1.0)
    out[valid] = np.degrees(np.arccos(cosv[valid]))
    return out


# * NEW FEATURE
def head_neck_angle_features(df: pd.DataFrame) -> Dict[str, float]:
    snout = df[["snout.x", "snout.y"]].to_numpy(dtype=float)
    neck = df[["neck.x", "neck.y"]].to_numpy(dtype=float)
    upper_back = df[["upper_back.x", "upper_back.y"]].to_numpy(dtype=float)
    v1 = snout - neck
    v2 = upper_back - neck
    angles = vector_angle_deg(v1, v2)
    return {
        "*head_neck_angle_mean": float(safe_nanmean(angles)),
        "*head_neck_angle_std": float(safe_nanstd(angles)),
        "*head_neck_angle_min": float(safe_nanmin(angles)),
        "*head_neck_angle_max": float(safe_nanmax(angles)),
    }


# * NEW FEATURE
def foot_slip_features(
    df: pd.DataFrame,
    hp_cycle: CycleResult,
    fp_cycle: CycleResult,
    time_to_cross: float,
) -> Dict[str, float]:
    def count_events(mask: np.ndarray) -> int:
        count = 0
        for i, val in enumerate(mask):
            if val and (i == 0 or not mask[i - 1]):
                count += 1
        return count

    hp_r = df["hindpaw_right.y"].to_numpy(dtype=float)
    hp_l = df["hindpaw_left.y"].to_numpy(dtype=float)
    fp_r = df["forepaw_right.y"].to_numpy(dtype=float)
    fp_l = df["forepaw_left.y"].to_numpy(dtype=float)

    hind_slip_mask = ((hp_r < DROP_Y_THRESHOLD_CM) | (hp_l < DROP_Y_THRESHOLD_CM)) & ~np.isnan(hp_r)
    fore_slip_mask = ((fp_r < DROP_Y_THRESHOLD_CM) | (fp_l < DROP_Y_THRESHOLD_CM)) & ~np.isnan(fp_r)
    any_slip_mask = hind_slip_mask | fore_slip_mask

    slip_count = count_events(any_slip_mask)
    total_steps = max(hp_cycle.step_count + fp_cycle.step_count, 1)
    slip_per_second = float(slip_count / time_to_cross) if pd.notna(time_to_cross) and time_to_cross > 0 else float("nan")
    slip_per_step = float(slip_count / total_steps)

    return {
        "*foot_slips_count": float(slip_count),
        "*slip_rate_per_second": slip_per_second,
        "*slip_rate_per_step": slip_per_step,
    }


# * NEW FEATURE
def stop_and_pause_features(df: pd.DataFrame, fps: float) -> Dict[str, float]:
    snout_x = df["snout.x"].to_numpy(dtype=float)
    snout_y = df["snout.y"].to_numpy(dtype=float)
    speed = np.full(max(len(df) - 1, 0), np.nan, dtype=float)

    for i in range(len(df) - 1):
        if not any(np.isnan([snout_x[i], snout_x[i + 1], snout_y[i], snout_y[i + 1]])):
            d = np.sqrt((snout_x[i + 1] - snout_x[i]) ** 2 + (snout_y[i + 1] - snout_y[i]) ** 2)
            speed[i] = d * fps

    pause_mask = speed < PAUSE_SPEED_THRESHOLD_CM_S
    min_frames = max(1, int(round(PAUSE_MIN_DURATION_SEC * fps)))

    pause_count = 0
    stop_count = 0
    pause_durations = []
    current = 0

    for i, val in enumerate(pause_mask):
        if val and not np.isnan(val):
            current += 1
        else:
            if current >= min_frames:
                pause_count += 1
                stop_count += 1
                pause_durations.append(current / fps)
            current = 0
    if current >= min_frames:
        pause_count += 1
        stop_count += 1
        pause_durations.append(current / fps)

    return {
        "*stop_count": float(stop_count),
        "*pause_count": float(pause_count),
        "*pause_duration_mean_sec": float(safe_nanmean(pause_durations)) if pause_durations else 0.0,
        "*pause_duration_total_sec": float(np.nansum(pause_durations)) if pause_durations else 0.0,
    }


# * NEW FEATURE
def step_length_features(fp_cycle: CycleResult, hp_cycle: CycleResult) -> Dict[str, float]:
    fp_steps = np.asarray(fp_cycle.step_lengths, dtype=float)
    hp_steps = np.asarray(hp_cycle.step_lengths, dtype=float)

    return {
        "*forepaw_step_length_mean_cm": float(safe_nanmean(fp_steps)) if len(fp_steps) else float("nan"),
        "*hindpaw_step_length_mean_cm": float(safe_nanmean(hp_steps)) if len(hp_steps) else float("nan"),
        "*step_frequency_forepaw_hz": float(fp_cycle.step_count / np.nansum([fp_cycle.cycle_duration_sec] * max(fp_cycle.step_count, 1))) if pd.notna(fp_cycle.cycle_duration_sec) and fp_cycle.cycle_duration_sec > 0 and fp_cycle.step_count > 0 else float("nan"),
        "*step_frequency_hindpaw_hz": float(hp_cycle.step_count / np.nansum([hp_cycle.cycle_duration_sec] * max(hp_cycle.step_count, 1))) if pd.notna(hp_cycle.cycle_duration_sec) and hp_cycle.cycle_duration_sec > 0 and hp_cycle.step_count > 0 else float("nan"),
        "*duty_factor_forepaw": float(fp_cycle.stance_duration_sec / fp_cycle.cycle_duration_sec) if pd.notna(fp_cycle.stance_duration_sec) and pd.notna(fp_cycle.cycle_duration_sec) and fp_cycle.cycle_duration_sec > 0 else float("nan"),
        "*duty_factor_hindpaw": float(hp_cycle.stance_duration_sec / hp_cycle.cycle_duration_sec) if pd.notna(hp_cycle.stance_duration_sec) and pd.notna(hp_cycle.cycle_duration_sec) and hp_cycle.cycle_duration_sec > 0 else float("nan"),
    }


# * NEW FEATURE
def symmetry_features(df: pd.DataFrame, fp_cycle: CycleResult, hp_cycle: CycleResult) -> Dict[str, float]:
    def sym(a: float, b: float) -> float:
        if pd.isna(a) or pd.isna(b) or (a + b) == 0:
            return float("nan")
        return float((a - b) / (a + b))

    left_fp = df["forepaw_left.x"].to_numpy(dtype=float)
    right_fp = df["forepaw_right.x"].to_numpy(dtype=float)
    left_hp = df["hindpaw_left.x"].to_numpy(dtype=float)
    right_hp = df["hindpaw_right.x"].to_numpy(dtype=float)

    fp_offset = np.abs(left_fp - right_fp)
    hp_offset = np.abs(left_hp - right_hp)

    duty_fp = fp_cycle.stance_duration_sec / fp_cycle.cycle_duration_sec if pd.notna(fp_cycle.stance_duration_sec) and pd.notna(fp_cycle.cycle_duration_sec) and fp_cycle.cycle_duration_sec > 0 else float("nan")
    duty_hp = hp_cycle.stance_duration_sec / hp_cycle.cycle_duration_sec if pd.notna(hp_cycle.stance_duration_sec) and pd.notna(hp_cycle.cycle_duration_sec) and hp_cycle.cycle_duration_sec > 0 else float("nan")

    # This script has full cycle detection only on the right side.
    # We therefore approximate left-right spatial symmetry from paw position mismatch,
    # and fore-hind temporal symmetry from right forepaw versus right hindpaw cycle timing.
    temporal_sym = sym(fp_cycle.cycle_duration_sec, hp_cycle.cycle_duration_sec)
    duty_sym = sym(duty_fp, duty_hp)

    return {
        "*forepaw_left_right_offset_mean_cm": float(safe_nanmean(fp_offset)),
        "*hindpaw_left_right_offset_mean_cm": float(safe_nanmean(hp_offset)),
        "*symmetry_spatial_mean_cm": float(safe_nanmean([safe_nanmean(fp_offset), safe_nanmean(hp_offset)])),
        "*temporal_symmetry_index": temporal_sym,
        "*duty_factor_symmetry_index": duty_sym,
        "*step_asymmetry_index": sym(fp_cycle.stride_length_cm, hp_cycle.stride_length_cm),
    }


# * NEW FEATURE
def coordination_features(fp_cycle: CycleResult, hp_cycle: CycleResult, fps: float) -> Dict[str, float]:
    pairs = min(len(fp_cycle.stance_begin), len(hp_cycle.stance_begin))
    lags = []
    for i in range(pairs):
        lags.append((fp_cycle.stance_begin[i] - hp_cycle.stance_begin[i]) / fps)

    return {
        "*forelimb_hindlimb_coordination_lag_mean_sec": float(safe_nanmean(lags)) if lags else float("nan"),
        "*forelimb_hindlimb_coordination_lag_std_sec": float(safe_nanstd(lags)) if lags else float("nan"),
    }


# * NEW FEATURE
def posture_features(df: pd.DataFrame) -> Dict[str, float]:
    snout_y = df["snout.y"].to_numpy(dtype=float)
    neck_y = df["neck.y"].to_numpy(dtype=float)
    upper_y = df["upper_back.y"].to_numpy(dtype=float)
    middle_y = df["middle_back.y"].to_numpy(dtype=float)
    tail_y = df["tailbase.y"].to_numpy(dtype=float)

    mean_body_height = np.nanmean(np.vstack([neck_y, upper_y, middle_y, tail_y]), axis=0)
    nose_sway = snout_y - safe_nanmedian(snout_y)

    snout = df[["snout.x", "snout.y"]].to_numpy(dtype=float)
    neck = df[["neck.x", "neck.y"]].to_numpy(dtype=float)
    middle = df[["middle_back.x", "middle_back.y"]].to_numpy(dtype=float)
    tail = df[["tailbase.x", "tailbase.y"]].to_numpy(dtype=float)

    body_curvature = angle_from_three_points(snout, neck, middle) + angle_from_three_points(neck, middle, tail)

    return {
        "*mean_body_height_relative_to_beam_cm": float(safe_nanmean(mean_body_height)),
        "*mean_body_height_std_cm": float(safe_nanstd(mean_body_height)),
        "*nose_sway_mean_cm": float(safe_nanmean(np.abs(nose_sway))),
        "*nose_sway_std_cm": float(safe_nanstd(nose_sway)),
        "*body_curvature_mean_deg": float(safe_nanmean(body_curvature)),
        "*body_curvature_std_deg": float(safe_nanstd(body_curvature)),
    }


# * NEW FEATURE
def near_slip_features(df: pd.DataFrame, hp_cycle: CycleResult, fp_cycle: CycleResult) -> Dict[str, float]:
    def event_count(mask: np.ndarray) -> int:
        n = 0
        for i, val in enumerate(mask):
            if val and (i == 0 or not mask[i - 1]):
                n += 1
        return n

    paw_y = np.vstack([
        df["hindpaw_right.y"].to_numpy(dtype=float),
        df["hindpaw_left.y"].to_numpy(dtype=float),
        df["forepaw_right.y"].to_numpy(dtype=float),
        df["forepaw_left.y"].to_numpy(dtype=float),
    ])
    min_paw_y = safe_nanmin(paw_y, axis=0)

    near_slip_mask = (min_paw_y < NEAR_SLIP_Y_THRESHOLD_CM) & (min_paw_y >= DROP_Y_THRESHOLD_CM)
    near_slip_count = event_count(near_slip_mask)
    total_steps = max(hp_cycle.step_count + fp_cycle.step_count, 1)

    return {
        "*near_slip_count": float(near_slip_count),
        "*near_slip_frequency_per_step": float(near_slip_count / total_steps),
    }


# * NEW FEATURE
def beam_performance_index(
    features: Dict[str, float],
    df: pd.DataFrame,
    trunk_tilt: Dict[str, float],
) -> Dict[str, float]:
    """
    Create a composite beam performance index from:
    - time to cross
    - slip rate
    - step asymmetry
    - trunk sway
    - paw variability
    """
    fp_var = float(safe_nanstd(df["forepaw_right.y"]))
    hp_var = float(safe_nanstd(df["hindpaw_right.y"]))
    paw_variability = float(safe_nanmean([fp_var, hp_var]))
    trunk_sway = float(safe_nanmean([
        abs(trunk_tilt["tilt_up_mean"]),
        abs(trunk_tilt["tilt_low_mean"]),
    ]))

    components = {
        "time_to_cross": features.get("__time_to_cross_sec", np.nan),
        "slip_rate": features.get("*slip_rate_per_step", np.nan),
        "step_asymmetry": abs(features.get("*step_asymmetry_index", np.nan)),
        "trunk_sway": trunk_sway,
        "paw_variability": paw_variability,
    }

    valid_vals = [v for v in components.values() if pd.notna(v)]
    score = float(safe_nanmean(valid_vals)) if valid_vals else float("nan")

    out = {
        "*trunk_sway_proxy": trunk_sway,
        "*paw_variability_proxy": paw_variability,
        "*beam_performance_index": score,
    }
    for k, v in components.items():
        out[f"*beam_perf_component_{k}"] = float(v) if pd.notna(v) else float("nan")
    return out


# --------------------------------------------------------------------------------------
# Per-file feature extraction
# --------------------------------------------------------------------------------------

def extract_features_for_trial(meta: TrialMeta, prep: PrepResult) -> Dict[str, float]:
    df = prep.df_valid_cm
    out: Dict[str, float] = {
        "file_name": meta.file_name,
        "group": meta.group,
        "timepoint_day": meta.timepoint_day,
        "mouse_id": meta.mouse_id,
        "trial": meta.trial,
        "fps": meta.fps,
        "reason_end": prep.end_reason,
        "time": prep.time_to_cross,
        "distance": prep.distance_cm,
        "average_speed": prep.mean_speed_cm_s,
        "__time_to_cross_sec": prep.time_to_cross,
        "__mean_speed_on_beam_cm_s": prep.mean_speed_cm_s,
    }

    fp_cycle = detect_cycles_from_paw(df, "forepaw_right", meta.fps) if len(df) > 3 else CycleResult(0, np.nan, np.nan, np.nan, np.nan, np.nan, [], [], [], [], [])
    hp_cycle = detect_cycles_from_paw(df, "hindpaw_right", meta.fps) if len(df) > 3 else CycleResult(0, np.nan, np.nan, np.nan, np.nan, np.nan, [], [], [], [], [])

    out.update({
        "fp_cycle_dur_median": fp_cycle.cycle_duration_sec,
        "fp_stance_dur_median": fp_cycle.stance_duration_sec,
        "fp_swing_dur_median": fp_cycle.swing_duration_sec,
        "fp_sw_st_ratio_median": fp_cycle.swing_stance_ratio,
        "fp_stride_len_median": fp_cycle.stride_length_cm,
        "hp_cycle_dur_median": hp_cycle.cycle_duration_sec,
        "hp_stance_dur_median": hp_cycle.stance_duration_sec,
        "hp_swing_dur_median": hp_cycle.swing_duration_sec,
        "hp_sw_st_ratio_median": hp_cycle.swing_stance_ratio,
        "hp_stride_len_median": hp_cycle.stride_length_cm,
    })

    out.update(paw_distance_features(df))
    out.update(paw_velocity_features(df, meta.fps))
    trunk_tilt = trunk_tilt_features(df)
    out.update(trunk_tilt)

    out.update({
        "snout_h_min": float(safe_nanmin(df["snout.y"])),
        "snout_h_max": float(safe_nanmax(df["snout.y"])),
        "snout_h_mean": float(safe_nanmean(df["snout.y"])),
        "snout_h_std": float(safe_nanstd(df["snout.y"])),
        "midb_h_min": float(safe_nanmin(df["middle_back.y"])),
        "midb_h_max": float(safe_nanmax(df["middle_back.y"])),
        "midb_h_mean": float(safe_nanmean(df["middle_back.y"])),
        "midb_h_std": float(safe_nanstd(df["middle_back.y"])),
    })

    out.update(paw_contact_features(
        len(df),
        fp_cycle.stance_begin,
        fp_cycle.swing_begin,
        hp_cycle.stance_begin,
        hp_cycle.swing_begin,
    ))
    out.update(all_angle_features(df, fp_cycle, hp_cycle, meta.fps))
    out.update(hindlimb_drop_features(df, prep.distance_cm, hp_cycle.minima_frames))
    out["under_beam"] = under_beam_fraction(df)

    # * NEW FEATURE
    out.update(head_neck_angle_features(df))
    # * NEW FEATURE
    out.update(foot_slip_features(df, hp_cycle, fp_cycle, prep.time_to_cross))
    # * NEW FEATURE
    out.update(stop_and_pause_features(df, meta.fps))
    # * NEW FEATURE
    out.update(step_length_features(fp_cycle, hp_cycle))
    # * NEW FEATURE
    out.update(symmetry_features(df, fp_cycle, hp_cycle))
    # * NEW FEATURE
    out.update(coordination_features(fp_cycle, hp_cycle, meta.fps))
    # * NEW FEATURE
    out.update(posture_features(df))
    # * NEW FEATURE
    out.update(near_slip_features(df, hp_cycle, fp_cycle))
    # * NEW FEATURE
    out.update(beam_performance_index(out, df, trunk_tilt))

    return out


# --------------------------------------------------------------------------------------
# Batch runner
# --------------------------------------------------------------------------------------

def collect_csv_files(input_root: Path) -> List[Tuple[Path, str]]:
    """
    Return all CSV files together with group labels from the required subfolders.
    """
    groups = ["sham_stroke", "tDCS_stroke"]
    files: List[Tuple[Path, str]] = []
    for group in groups:
        folder = input_root / group
        if not folder.exists():
            continue
        for csv_path in sorted(folder.glob("*.csv")):
            files.append((csv_path, group))
    return files


def save_processed_trial(df: pd.DataFrame, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"{stem}_preprocessed_valid.csv", index=False)


def build_feature_definitions_table() -> pd.DataFrame:
    defs = [
        {"feature_name": "file_name", "feature_definition": "Original CSV file name.", "formula": "Parsed from input file name."},
        {"feature_name": "group", "feature_definition": "Experimental group label.", "formula": "Folder name: sham_stroke or tDCS_stroke."},
        {"feature_name": "timepoint_day", "feature_definition": "Day after stroke.", "formula": "First token in file name."},
        {"feature_name": "mouse_id", "feature_definition": "Mouse identifier.", "formula": "Second token in file name."},
        {"feature_name": "trial", "feature_definition": "Trial number.", "formula": "Third token in file name."},
        {"feature_name": "fps", "feature_definition": "Video frame rate.", "formula": "Fourth token in file name."},
        {"feature_name": "reason_end", "feature_definition": "Reason the valid trial window ended.", "formula": "Detected as turn, drop, end_of_beam, stop, time_over, disappear, or not_specified."},
        {"feature_name": "time", "feature_definition": "Crossing time over the kept valid segment.", "formula": "(end_frame - start_frame) / fps."},
        {"feature_name": "distance", "feature_definition": "Forward displacement along the beam in cm.", "formula": "snout.x(end_valid) - snout.x(start_valid)."},
        {"feature_name": "average_speed", "feature_definition": "Mean forward speed over the valid segment.", "formula": "distance / time."},
        {"feature_name": "fp_cycle_dur_median", "feature_definition": "Median right forepaw cycle duration.", "formula": "Median of forepaw cycle durations from stance-to-next-stance."},
        {"feature_name": "fp_stance_dur_median", "feature_definition": "Median right forepaw stance duration.", "formula": "Median time forepaw stays near beam contact level."},
        {"feature_name": "fp_swing_dur_median", "feature_definition": "Median right forepaw swing duration.", "formula": "Median time between forepaw stance phases."},
        {"feature_name": "fp_sw_st_ratio_median", "feature_definition": "Median right forepaw swing/stance ratio.", "formula": "Median(forepaw swing duration / forepaw stance duration)."},
        {"feature_name": "fp_stride_len_median", "feature_definition": "Median right forepaw stride length.", "formula": "Median forward displacement between consecutive forepaw stance onsets."},
        {"feature_name": "hp_cycle_dur_median", "feature_definition": "Median right hindpaw cycle duration.", "formula": "Median of hindpaw cycle durations from stance-to-next-stance."},
        {"feature_name": "hp_stance_dur_median", "feature_definition": "Median right hindpaw stance duration.", "formula": "Median time hindpaw stays near beam contact level."},
        {"feature_name": "hp_swing_dur_median", "feature_definition": "Median right hindpaw swing duration.", "formula": "Median time between hindpaw stance phases."},
        {"feature_name": "hp_sw_st_ratio_median", "feature_definition": "Median right hindpaw swing/stance ratio.", "formula": "Median(hindpaw swing duration / hindpaw stance duration)."},
        {"feature_name": "hp_stride_len_median", "feature_definition": "Median right hindpaw stride length.", "formula": "Median forward displacement between consecutive hindpaw stance onsets."},
        {"feature_name": "paw_dist_mean", "feature_definition": "Mean forepaw-right to hindpaw-right longitudinal distance.", "formula": "Mean(forepaw_right.x - hindpaw_right.x)."},
        {"feature_name": "fp_vel_mean", "feature_definition": "Mean right forepaw 2D speed.", "formula": "Mean(Euclidean frame-to-frame forepaw displacement × fps)."},
        {"feature_name": "hp_vel_mean", "feature_definition": "Mean right hindpaw 2D speed.", "formula": "Mean(Euclidean frame-to-frame hindpaw displacement × fps)."},
        {"feature_name": "tilt_up_mean", "feature_definition": "Mean upper trunk tilt.", "formula": "Mean((upper_back.y - middle_back.y) / (upper_back.x - middle_back.x))."},
        {"feature_name": "tilt_low_mean", "feature_definition": "Mean lower trunk tilt.", "formula": "Mean((tailbase.y - middle_back.y) / (tailbase.x - middle_back.x))."},
        {"feature_name": "snout_h_mean", "feature_definition": "Mean snout height relative to beam.", "formula": "Mean(snout.y)."},
        {"feature_name": "midb_h_mean", "feature_definition": "Mean middle back height relative to beam.", "formula": "Mean(middle_back.y)."},
        {"feature_name": "no_paw_contact", "feature_definition": "Fraction of frames with neither right forepaw nor right hindpaw in stance.", "formula": "count(contact==0) / analyzed contact frames."},
        {"feature_name": "single_paw_contact", "feature_definition": "Fraction of frames with exactly one right paw in stance.", "formula": "count(contact==1) / analyzed contact frames."},
        {"feature_name": "double_paw_contact", "feature_definition": "Fraction of frames with both right forepaw and right hindpaw in stance.", "formula": "count(contact==2) / analyzed contact frames."},
        {"feature_name": "hdrop_num_abs", "feature_definition": "Absolute number of hindlimb drop events.", "formula": "Count of transitions where hindpaw_right.y drops below drop threshold."},
        {"feature_name": "hdrop_num_rel", "feature_definition": "Relative hindlimb drop rate per 100 cm.", "formula": "100 × hdrop_num_abs / distance_cm."},
        {"feature_name": "under_beam", "feature_definition": "Fraction of analyzed frames spent below the beam reference line.", "formula": "count(snout.y <= 0) / total analyzed frames."},
        {"feature_name": "*head_neck_angle_mean", "feature_definition": "Mean angle between snout-neck axis and neck-upper_back axis.", "formula": "Mean(angle(snout, neck, upper_back))."},
        {"feature_name": "*head_neck_angle_std", "feature_definition": "Standard deviation of head-neck angle.", "formula": "Std(angle(snout, neck, upper_back))."},
        {"feature_name": "*foot_slips_count", "feature_definition": "Number of detected foot slip events.", "formula": "Count of hindpaw/forepaw events falling below slip threshold after event merging."},
        {"feature_name": "*slip_rate_per_second", "feature_definition": "Slip events per second.", "formula": "foot_slips_count / time."},
        {"feature_name": "*slip_rate_per_step", "feature_definition": "Slip events per step.", "formula": "foot_slips_count / total detected steps."},
        {"feature_name": "*stop_count", "feature_definition": "Number of pauses/stops above minimum duration threshold.", "formula": "Count of contiguous low-speed epochs with duration >= pause_min_duration_sec."},
        {"feature_name": "*pause_count", "feature_definition": "Number of detected pauses.", "formula": "Count of contiguous low-speed epochs with duration >= pause_min_duration_sec."},
        {"feature_name": "*pause_duration_mean_sec", "feature_definition": "Mean duration of pauses.", "formula": "Mean(duration of all detected pauses)."},
        {"feature_name": "*pause_duration_total_sec", "feature_definition": "Total pause duration.", "formula": "Sum(duration of all detected pauses)."},
        {"feature_name": "*forepaw_step_length_mean_cm", "feature_definition": "Mean right forepaw step length.", "formula": "Mean forward displacement between consecutive right forepaw stance onsets."},
        {"feature_name": "*hindpaw_step_length_mean_cm", "feature_definition": "Mean right hindpaw step length.", "formula": "Mean forward displacement between consecutive right hindpaw stance onsets."},
        {"feature_name": "*step_frequency_forepaw_hz", "feature_definition": "Right forepaw step frequency.", "formula": "Number of right forepaw cycles / analyzed time."},
        {"feature_name": "*step_frequency_hindpaw_hz", "feature_definition": "Right hindpaw step frequency.", "formula": "Number of right hindpaw cycles / analyzed time."},
        {"feature_name": "*duty_factor_forepaw", "feature_definition": "Right forepaw duty factor.", "formula": "forepaw stance duration / forepaw cycle duration."},
        {"feature_name": "*duty_factor_hindpaw", "feature_definition": "Right hindpaw duty factor.", "formula": "hindpaw stance duration / hindpaw cycle duration."},
        {"feature_name": "*symmetry_spatial_mean_cm", "feature_definition": "Mean spatial symmetry proxy between left and right paws.", "formula": "Mean of available left-right paw longitudinal offsets."},
        {"feature_name": "*temporal_symmetry_index", "feature_definition": "Temporal symmetry between forepaw and hindpaw step timing.", "formula": "Mean absolute lag between matched stance onsets, normalized by cycle timing when available."},
        {"feature_name": "*duty_factor_symmetry_index", "feature_definition": "Difference between forepaw and hindpaw duty factors.", "formula": "duty_factor_forepaw - duty_factor_hindpaw."},
        {"feature_name": "*step_asymmetry_index", "feature_definition": "Asymmetry proxy based on left-right paw offsets.", "formula": "(left_right_offset difference) / (sum of absolute offsets), when available."},
        {"feature_name": "*forelimb_hindlimb_coordination_lag_mean_sec", "feature_definition": "Mean lag between forepaw and hindpaw stance timing.", "formula": "Mean(hindpaw stance onset - nearest forepaw stance onset) / fps."},
        {"feature_name": "*forelimb_hindlimb_coordination_lag_std_sec", "feature_definition": "Standard deviation of forelimb-hindlimb coordination lag.", "formula": "Std(hindpaw stance onset - nearest forepaw stance onset) / fps."},
        {"feature_name": "*mean_body_height_relative_to_beam_cm", "feature_definition": "Mean body height relative to beam.", "formula": "Mean across neck.y, upper_back.y, middle_back.y, and tailbase.y over frames."},
        {"feature_name": "*mean_body_height_std_cm", "feature_definition": "Frame-wise variability of mean body height.", "formula": "Std(mean of neck.y, upper_back.y, middle_back.y, tailbase.y per frame)."},
        {"feature_name": "*nose_sway_mean_cm", "feature_definition": "Mean lateral or vertical sway proxy of the nose relative to the beam/path.", "formula": "Mean absolute residual of snout trajectory after smoothing/reference subtraction."},
        {"feature_name": "*nose_sway_std_cm", "feature_definition": "Variability of nose sway.", "formula": "Std of nose sway residuals."},
        {"feature_name": "*body_curvature_mean_deg", "feature_definition": "Mean body curvature from snout-neck-back-tailbase chain.", "formula": "Mean of summed internal angles along snout-neck-upper_back-middle_back-tailbase chain."},
        {"feature_name": "*body_curvature_std_deg", "feature_definition": "Variability of body curvature.", "formula": "Std of summed internal angles along snout-neck-upper_back-middle_back-tailbase chain."},
        {"feature_name": "*near_slip_count", "feature_definition": "Number of near-slip events.", "formula": "Count of paw excursions below near-slip threshold but above full slip threshold after event merging."},
        {"feature_name": "*near_slip_frequency_per_step", "feature_definition": "Near-slip events per step.", "formula": "near_slip_count / total detected steps."},
        {"feature_name": "*trunk_sway_proxy", "feature_definition": "Proxy measure of trunk sway based on trunk tilt means.", "formula": "Mean(abs(tilt_up_mean), abs(tilt_low_mean))."},
        {"feature_name": "*paw_variability_proxy", "feature_definition": "Proxy measure of paw vertical variability.", "formula": "Mean(std(forepaw_right.y), std(hindpaw_right.y))."},
        {"feature_name": "*beam_performance_index", "feature_definition": "Composite beam performance score.", "formula": "Mean of valid components: time_to_cross, slip_rate_per_step, abs(step_asymmetry_index), trunk_sway_proxy, paw_variability_proxy."},
        {"feature_name": "*beam_perf_component_time_to_cross", "feature_definition": "Time-to-cross component used internally in beam performance index.", "formula": "Internal crossing time value."},
        {"feature_name": "*beam_perf_component_slip_rate", "feature_definition": "Slip-rate component used in beam performance index.", "formula": "slip_rate_per_step."},
        {"feature_name": "*beam_perf_component_step_asymmetry", "feature_definition": "Step asymmetry component used in beam performance index.", "formula": "abs(step_asymmetry_index)."},
        {"feature_name": "*beam_perf_component_trunk_sway", "feature_definition": "Trunk sway component used in beam performance index.", "formula": "trunk_sway_proxy."},
        {"feature_name": "*beam_perf_component_paw_variability", "feature_definition": "Paw variability component used in beam performance index.", "formula": "paw_variability_proxy."},
    ]
    return pd.DataFrame(defs)


def run_pipeline(input_root: Path, output_root: Path, beam_length_cm: float, save_processed: bool) -> pd.DataFrame:
    all_files = collect_csv_files(input_root)
    if not all_files:
        raise FileNotFoundError(
            f"No CSV files found under {input_root}. "
            f"Expected subfolders 'sham_stroke' and/or 'tDCS_stroke'."
        )

    rows: List[Dict[str, float]] = []
    qc_rows: List[Dict[str, float]] = []

    for idx, (csv_path, group_name) in enumerate(all_files, start=1):
        print(f"[{idx}/{len(all_files)}] Processing {csv_path.name}")

        meta = parse_filename(csv_path, group_name)
        raw = load_dlc_csv(csv_path)
        prep = preprocess_trial(raw, meta.fps, beam_length_cm=beam_length_cm)
        if pd.notna(prep.distance_cm) and prep.distance_cm < 0:
            print(f"  -> Skipping {csv_path.name}: negative distance_cm ({prep.distance_cm:.4f})")
            continue
        features = extract_features_for_trial(meta, prep)
        rows.append(features)

        if save_processed:
            group_out = output_root / group_name
            save_processed_trial(prep.df_valid_cm, group_out, csv_path.stem)

        qc_rows.append({
            "file_name": meta.file_name,
            "group": meta.group,
            "timepoint_day": meta.timepoint_day,
            "mouse_id": meta.mouse_id,
            "trial": meta.trial,
            "fps": meta.fps,
            "start_frame": prep.start_frame,
            "end_frame": prep.end_frame,
            "frames_kept": len(prep.df_valid_cm),
            "end_reason": prep.end_reason,
            "time_to_cross_sec": prep.time_to_cross,
            "distance_cm": prep.distance_cm,
        })

    results = pd.DataFrame(rows)
    qc_table = pd.DataFrame(qc_rows)

    for hidden_col in ["__time_to_cross_sec", "__mean_speed_on_beam_cm_s", "*time_to_cross_sec", "*mean_speed_on_beam_cm_s"]:
        if hidden_col in results.columns:
            results = results.drop(columns=[hidden_col])

    output_root.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_root / "rotating_beam_features.csv", index=False)
    qc_table.to_csv(output_root / "rotating_beam_qc.csv", index=False)
    build_feature_definitions_table().to_csv(output_root / "rotating_beam_feature_definitions.csv", index=False)

    config = {
        "beam_length_cm": beam_length_cm,
        "likelihood_threshold": LIKELIHOOD_THRESHOLD,
        "interpolation_limit": INTERPOLATION_LIMIT,
        "drop_y_threshold_cm": DROP_Y_THRESHOLD_CM,
        "near_slip_y_threshold_cm": NEAR_SLIP_Y_THRESHOLD_CM,
        "pause_speed_threshold_cm_s": PAUSE_SPEED_THRESHOLD_CM_S,
        "pause_min_duration_sec": PAUSE_MIN_DURATION_SEC,
    }
    with open(output_root / "analysis_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    return results


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze rotating beam DeepLabCut CSV files from sham_stroke and tDCS_stroke folders."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        type=Path,
        help="Root folder that contains the sham_stroke and tDCS_stroke subfolders.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Output folder for results and optional processed CSV files.",
    )
    parser.add_argument(
        "--beam-length-cm",
        default=DEFAULT_BEAM_LENGTH_CM,
        type=float,
        help=f"Physical beam length in cm. Default: {DEFAULT_BEAM_LENGTH_CM}",
    )
    parser.add_argument(
        "--save-processed",
        action="store_true",
        help="Save per-file preprocessed valid CSV files.",
    )
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    results = run_pipeline(
        input_root=args.input_root,
        output_root=args.output_root,
        beam_length_cm=args.beam_length_cm,
        save_processed=args.save_processed,
    )

    print("\nAnalysis finished.")
    print(f"Number of processed files: {len(results)}")
    print(f"Saved feature table to: {args.output_root / 'rotating_beam_features.csv'}")
    print(f"Saved QC table to: {args.output_root / 'rotating_beam_qc.csv'}")


if __name__ == "__main__":
    main()
