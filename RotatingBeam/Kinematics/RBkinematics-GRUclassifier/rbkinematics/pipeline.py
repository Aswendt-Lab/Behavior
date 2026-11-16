"""Named-landmark kinematics. SPDX-License-Identifier: CC-BY-NC-SA-4.0."""
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

from . import __version__

BODY = ("snout", "neck", "upper_back", "middle_back", "tailbase",
        "shoulder_right", "elbow_right", "wrist_right", "forepaw_right", "forepaw_left",
        "hip_right", "knee_right", "ankle_right", "hindpaw_right", "hindpaw_left")
BEAM = ("beam_left_top", "beam_left_bottom", "beam_right_top", "beam_right_bottom")
PARTS = BODY + BEAM
FEATURES = json.loads(Path(__file__).with_name("feature_names.json").read_text())
JOINTS = {
    "ank": ("knee_right", "ankle_right", "hindpaw_right", "middle_back", "hp"),
    "kn": ("hip_right", "knee_right", "ankle_right", "middle_back", "hp"),
    "hip": ("middle_back", "hip_right", "knee_right", "middle_back", "hp"),
    "wr": ("elbow_right", "wrist_right", "forepaw_right", "upper_back", "fp"),
    "el": ("shoulder_right", "elbow_right", "wrist_right", "upper_back", "fp"),
    "sh": ("upper_back", "shoulder_right", "elbow_right", "upper_back", "fp"),
}


@dataclass
class Settings:
    beam_length_cm: float = 120.0
    finish_cm: float = 115.0
    direction: str = "left_to_right"
    likelihood_cutoff: float = 0.9
    beam_likelihood_cutoff: float = 0.9
    min_beam_observations: int = 3
    start_height_min_cm: float = -1.3
    start_height_max_cm: float = 0.5
    fall_height_cm: float = -2.3
    fall_duration_s: float = 0.1
    stop_duration_s: float = 10.0
    stop_tolerance_cm: float = 0.3
    disappear_duration_s: float = 10.0
    max_duration_s: float = 60.0
    drop_height_cm: float = -1.3
    drop_min_duration_s: float = 0.05
    max_interpolation_gap_s: float = 0.1
    cycle_resample_hz: float = 100.0
    cycle_min_interval_s: float = 0.15
    cycle_min_prominence_cm: float = 0.03
    stance_height_tolerance_cm: float = 0.06
    stance_max_radius_s: float = 0.3
    select_traversal: bool = True

    def validate(self):
        positive = ("beam_length_cm", "finish_cm", "min_beam_observations", "fall_duration_s",
                    "stop_duration_s", "disappear_duration_s", "max_duration_s",
                    "cycle_resample_hz", "cycle_min_interval_s", "stance_max_radius_s")
        nonnegative = ("stop_tolerance_cm", "drop_min_duration_s", "max_interpolation_gap_s",
                       "cycle_min_prominence_cm", "stance_height_tolerance_cm")
        for name, value in asdict(self).items():
            if name in ("direction", "select_traversal"):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in nonnegative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("likelihood_cutoff", "beam_likelihood_cutoff"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.finish_cm > self.beam_length_cm:
            raise ValueError("finish_cm exceeds beam_length_cm")
        if self.start_height_min_cm >= self.start_height_max_cm:
            raise ValueError("start height interval is empty")
        if self.direction not in ("left_to_right", "right_to_left"):
            raise ValueError("direction must be left_to_right or right_to_left")
        if not isinstance(self.select_traversal, bool):
            raise ValueError("select_traversal must be boolean")
        if int(self.min_beam_observations) != self.min_beam_observations:
            raise ValueError("min_beam_observations must be an integer")
        return self


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_settings(path=None):
    if path is None:
        return Settings().validate()
    values = json.loads(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(values) - set(asdict(Settings()))
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    return Settings(**values).validate()


def manifest(path):
    path = Path(path).resolve()
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"video_id", "dlc_file", "fps", "animal_id"}
    if not required.issubset(data):
        raise ValueError(f"Manifest requires {sorted(required)}")
    if data.empty or data.video_id.duplicated().any():
        raise ValueError("Manifest must be nonempty with unique video_id values")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", s) for s in data.video_id):
        raise ValueError("video_id must contain only letters, numbers, dots, underscores, hyphens")
    if (data.animal_id.str.strip() == "").any():
        raise ValueError("Every recording needs an animal_id")
    data["fps"] = pd.to_numeric(data.fps, errors="raise")
    if not np.isfinite(data.fps).all() or (data.fps <= 0).any():
        raise ValueError("Every FPS must be finite and positive")
    data["dlc_file"] = [str((path.parent / s).resolve()) for s in data.dlc_file]
    if any(not Path(s).is_file() for s in data.dlc_file):
        raise FileNotFoundError("One or more dlc_file paths do not exist (relative to the manifest)")
    if data.dlc_file.duplicated().any():
        raise ValueError("Each prediction file must appear once; do not list both its CSV and HDF5")
    for name in ("group", "timepoint", "split", "scorer"):
        if name not in data:
            data[name] = ""
    return data


def read_pose(path, scorer=""):
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        df = pd.read_hdf(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, header=[0, 1, 2], index_col=0)
    else:
        raise ValueError("DLC input must be a standard three-header-row CSV or HDF5 table")
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 3:
        raise ValueError("Expected single-animal DLC scorer/bodyparts/coords columns")
    scorers = df.columns.get_level_values(0).unique()
    if scorer:
        if scorer not in scorers:
            raise ValueError(f"Unknown scorer {scorer}; available: {list(scorers)}")
    elif len(scorers) != 1:
        raise ValueError("Multiple scorers; select one in the manifest scorer column")
    else:
        scorer = scorers[0]
    df = df.xs(scorer, axis=1, level=0).copy()
    expected = pd.MultiIndex.from_product([PARTS, ("x", "y", "likelihood")])
    if df.columns.duplicated().any() or not expected.isin(df.columns).all():
        raise ValueError("Missing or duplicate named landmarks/x/y/likelihood columns")
    df = df.reindex(columns=expected).apply(pd.to_numeric, errors="raise")
    index = pd.to_numeric(df.index, errors="raise").to_numpy(dtype=float)
    if len(df) < 2 or not np.isfinite(index).all() or not np.equal(index, np.floor(index)).all() or not np.equal(np.diff(index), 1).all():
        raise ValueError("At least two consecutive integer frame indices are required")
    df.index = index.astype(int)
    likelihood = df.xs("likelihood", axis=1, level=1).to_numpy()
    if np.isinf(df.to_numpy()).any() or ((likelihood < 0) | (likelihood > 1)).any():
        raise ValueError("Infinite coordinates or likelihood outside [0, 1]")
    return df, str(scorer)


def normalize(df, cfg):
    endpoints = {}
    for name in BEAM:
        block = df[name]
        good = (block.likelihood >= cfg.beam_likelihood_cutoff) & block[["x", "y"]].notna().all(axis=1)
        if good.sum() < cfg.min_beam_observations:
            raise ValueError(f"Insufficient confident beam observations: {name} ({int(good.sum())})")
        endpoints[name] = np.median(block.loc[good, ["x", "y"]], axis=0)
    left, right = endpoints[BEAM[0]], endpoints[BEAM[2]]
    delta = right - left
    length = np.linalg.norm(delta)
    if length < 1 or delta[0] <= 0:
        raise ValueError("Invalid left/right beam geometry")
    tangent = delta / length
    up = np.array([tangent[1], -tangent[0]])
    scale = cfg.beam_length_cm / length
    if any(np.dot(endpoints[n] - endpoints[t], up) >= 0 for n, t in
           ((BEAM[1], BEAM[0]), (BEAM[3], BEAM[2]))):
        raise ValueError("Beam bottom must lie below beam top")
    out = df.copy()
    for name in PARTS:
        xy = df[name][["x", "y"]].to_numpy() - left
        out[(name, "x")] = xy @ tangent * scale
        out[(name, "y")] = xy @ up * scale
        if cfg.direction == "right_to_left":
            out[(name, "x")] = cfg.beam_length_cm - out[(name, "x")]
    return out, {"cm_per_pixel": float(scale), "beam_endpoints_px": {k: v.tolist() for k, v in endpoints.items()}}


def filtered(df, cfg):
    out = df.copy()
    for name in PARTS:
        good = out[(name, "likelihood")] >= cfg.likelihood_cutoff
        out.loc[~good, [(name, "x"), (name, "y")]] = np.nan
    return out


def segments(mask):
    """Half-open runs of True, without joining across missing samples."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def traversal(df, fps, cfg):
    if not cfg.select_traversal:
        return 0, len(df) - 1, "full_video"
    fp, hp = df["forepaw_right"], df["hindpaw_right"]
    starts = (fp.y.between(cfg.start_height_min_cm, cfg.start_height_max_cm) &
              hp.y.between(cfg.start_height_min_cm, cfg.start_height_max_cm) &
              fp.x.between(0, cfg.beam_length_cm) & hp.x.between(0, cfg.beam_length_cm))
    possible = np.flatnonzero(starts)
    if not len(possible):
        raise ValueError("No valid traversal start; check tracking, geometry, or start thresholds")
    start = int(possible[0])
    fall_count = 0
    missing_count = 0
    stop_n = max(1, int(np.ceil(cfg.stop_duration_s * fps)))
    for i in range(start + 1, len(df)):
        nose, tail = df["snout"].iloc[i], df["tailbase"].iloc[i]
        fall_count = fall_count + 1 if nose.y <= cfg.fall_height_cm and tail.y <= cfg.fall_height_cm else 0
        missing_count = missing_count + 1 if not np.isfinite(nose.x) else 0
        if fp.x.iloc[i] >= cfg.finish_cm or hp.x.iloc[i] >= cfg.finish_cm:
            return start, i, "finish"
        if nose.x < tail.x:
            return start, i, "turn"
        if fall_count >= np.ceil(cfg.fall_duration_s * fps):
            return start, i, "fall"
        if missing_count >= np.ceil(cfg.disappear_duration_s * fps):
            return start, i, "disappear"
        if i - start >= stop_n:
            window = np.column_stack([fp.x.iloc[i-stop_n:i+1], hp.x.iloc[i-stop_n:i+1]])
            if np.isfinite(window).all() and (np.ptp(window, axis=0) <= cfg.stop_tolerance_cm).all():
                return start, i - stop_n, "stop"
        if (i - start) / fps >= cfg.max_duration_s:
            return start, i, "timeout"
    return start, len(df) - 1, "video_end"


def inner_angle(a, b, c):
    """Unsigned internal joint angle in degrees [0, 180]; degenerate vectors are NaN."""
    u, v = np.asarray(a) - b, np.asarray(c) - b
    denominator = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    cosine = np.divide(np.sum(u * v, axis=-1), denominator,
                       out=np.full_like(denominator, np.nan, dtype=float), where=denominator > 1e-12)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def summaries(values, names=("min", "max", "mean", "std")):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {name: np.nan for name in names}
    functions = {"min": np.min, "max": np.max, "mean": np.mean, "std": np.std, "median": np.median}
    return {name: float(functions[name](finite)) for name in names}


def step_cycles(x, y, fps, cfg):
    """Interpolate short internal gaps only; detect stance around paw-height minima."""
    y = np.asarray(y, dtype=float).copy()
    for lo, hi in segments(~np.isfinite(y)):
        if lo > 0 and hi < len(y) and (hi - lo) / fps <= cfg.max_interpolation_gap_s:
            y[lo:hi] = np.interp(np.arange(lo, hi), [lo-1, hi], [y[lo-1], y[hi]])
    phase = np.full(len(y), np.nan)
    phase[np.isfinite(y)] = 0
    radius = max(1, int(round(cfg.stance_max_radius_s * fps)))
    for lo, hi in segments(np.isfinite(y)):
        if hi - lo < 3:
            continue
        t = np.arange(lo, hi) / fps
        grid = np.linspace(t[0], t[-1], max(3, int(np.ceil((t[-1]-t[0]) * cfg.cycle_resample_hz)) + 1))
        interpolated = PchipInterpolator(t, y[lo:hi])(grid)
        peaks, _ = find_peaks(-interpolated,
                             distance=max(1, int(cfg.cycle_min_interval_s * cfg.cycle_resample_hz)),
                             prominence=cfg.cycle_min_prominence_cm)
        for peak in np.unique(np.rint(grid[peaks] * fps).astype(int)):
            phase[peak] = 1
            for sign in (-1, 1):
                for offset in range(1, radius + 1):
                    k = peak + sign * offset
                    if k < lo or k >= hi or abs(y[k] - y[peak]) > cfg.stance_height_tolerance_cm:
                        break
                    phase[k] = 1
    starts = [lo for lo, hi in segments(phase == 1) if lo > 0 and np.isfinite(phase[lo-1])]
    rows = []
    for start, end in zip(starts, starts[1:]):
        swing = np.flatnonzero(phase[start:end] == 0)
        if not len(swing) or not np.isfinite(phase[start:end+1]).all():
            continue
        swing = start + int(swing[0])
        rows.append({"start": start, "swing": swing, "end": end,
                     "cycle_dur": (end-start)/fps, "stance_dur": (swing-start)/fps,
                     "swing_dur": (end-swing)/fps, "sw_st_ratio": (end-swing)/(swing-start),
                     "stride_len": float(np.asarray(x)[end] - np.asarray(x)[start])})
    return phase, rows


def extract_features(df, fps, cfg):
    values = {name: np.nan for name in FEATURES}
    values["time"] = (len(df) - 1) / fps
    nose = df["snout"].x.dropna()
    values["distance"] = float(nose.iloc[-1] - nose.iloc[0]) if len(nose) >= 2 else np.nan
    values["average_speed"] = values["distance"] / values["time"] if values["time"] > 0 else np.nan
    phases, cycles = {}, {}
    for limb, part in (("fp", "forepaw_right"), ("hp", "hindpaw_right")):
        phases[limb], cycles[limb] = step_cycles(df[part].x, df[part].y, fps, cfg)
        for name in ("cycle_dur", "stance_dur", "swing_dur", "sw_st_ratio", "stride_len"):
            values[f"{limb}_{name}_median"] = summaries([r[name] for r in cycles[limb]], ("median",))["median"]
        xy = df[part][["x", "y"]].to_numpy()
        velocity = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps
        values.update({f"{limb}_vel_{k}": v for k, v in summaries(velocity).items()})
    values.update({f"paw_dist_{k}": v for k, v in summaries(df["forepaw_right"].x - df["hindpaw_right"].x).items()})
    for label, a, b in (("tilt_up", "upper_back", "middle_back"), ("tilt_low", "tailbase", "middle_back")):
        dx = (df[a].x - df[b].x).to_numpy()
        slope = np.divide((df[a].y - df[b].y).to_numpy(), dx,
                          out=np.full(len(df), np.nan), where=np.abs(dx) > 1e-12)
        values.update({f"{label}_{k}": v for k, v in summaries(slope).items()})
    for label, part in (("snout", "snout"), ("midb", "middle_back")):
        values.update({f"{label}_h_{k}": v for k, v in summaries(df[part].y).items()})
    valid = np.isfinite(phases["fp"]) & np.isfinite(phases["hp"])
    contacts = phases["fp"][valid] + phases["hp"][valid]
    for count, name in enumerate(("no_paw_contact", "single_paw_contact", "double_paw_contact")):
        values[name] = float(np.mean(contacts == count)) if len(contacts) else np.nan
    angles = pd.DataFrame(index=df.index)
    for prefix, (a, b, c, reference, limb) in JOINTS.items():
        xy = lambda part: df[part][["x", "y"]].to_numpy()
        angle = inner_angle(xy(a), xy(b), xy(c))
        angles[prefix + "_angle_deg"] = angle
        quantities = {"h": (df[b].y, ("min", "max", "mean", "median", "std")),
                      "ang": (angle, ("min", "max", "mean", "median", "std")),
                      "angv": (np.diff(angle) * fps, ("min", "max", "mean", "std")),
                      "pos": (df[b].x - df[reference].x, ("min", "max", "mean", "std")),
                      "anginit": ([angle[r["start"]] for r in cycles[limb]], ("min", "max", "mean", "median", "std")),
                      "angpsw": ([angle[r["swing"]] for r in cycles[limb]], ("min", "max", "mean", "median", "std"))}
        for suffix, (data, stats) in quantities.items():
            values.update({f"{prefix}_{suffix}_{k}": v for k, v in summaries(data, stats).items()})
        values[f"{prefix}_ang_ROM"] = values[f"{prefix}_ang_max"] - values[f"{prefix}_ang_min"]
    drops = [(lo, hi) for lo, hi in segments(df["hindpaw_right"].y < cfg.drop_height_cm)
             if (hi-lo)/fps >= cfg.drop_min_duration_s]
    values["hdrop_num_abs"] = len(drops)
    values["hdrop_num_rel"] = len(drops) / values["distance"] * 100 if values["distance"] > 0 else np.nan
    snout_height = df["snout"].y.dropna()
    values["under_beam"] = float((snout_height <= 0).mean()) if len(snout_height) else np.nan
    if set(values) != set(FEATURES):
        raise AssertionError("Feature schema mismatch")
    return values, angles, phases, cycles, drops


def flat(df):
    out = df.copy()
    out.columns = [f"{a}.{b}" for a, b in out.columns]
    out.index.name = "frame"
    return out


def run_extraction(manifest_path, config_path, output):
    cfg = load_settings(config_path)
    recordings = manifest(manifest_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; use a new output directory")
    output.mkdir(parents=True)
    provenance = {"version": __version__, "source_doi": "10.12751/g-node.0ql8po",
                  "manifest_sha256": checksum(manifest_path), "settings": asdict(cfg),
                  "packages": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy")},
                  "recordings": []}
    results, qc = [], []
    for row in recordings.to_dict("records"):
        video_id = row["video_id"]
        entry = {**row, "input_sha256": checksum(row["dlc_file"])}
        try:
            pose, scorer = read_pose(row["dlc_file"], row["scorer"])
            pose_hash = hashlib.sha256(np.round(pose.to_numpy(dtype=float), 9).tobytes() + pose.index.to_numpy().tobytes()).hexdigest()
            entry["pose_fingerprint"] = pose_hash
            normalized, geometry = normalize(pose, cfg)
            masked = filtered(normalized, cfg)
            lo, hi, reason = traversal(masked, row["fps"], cfg)
            selected = masked.iloc[lo:hi+1]
            features, angles, phases, cycles, drops = extract_features(selected, row["fps"], cfg)
            target = output / video_id
            target.mkdir()
            flat(normalized.iloc[lo:hi+1]).to_csv(target / "preprocessed_crop.csv")
            flat(selected).to_csv(target / "preprocessed_nan_crop.csv")
            angles.to_csv(target / "angles.csv", index_label="frame")
            steps = [{"limb": limb, **r, "start_frame": int(selected.index[r["start"]]),
                      "swing_frame": int(selected.index[r["swing"]]), "end_frame": int(selected.index[r["end"]])}
                     for limb in cycles for r in cycles[limb]]
            pd.DataFrame(steps, columns=["limb", "start", "swing", "end", "cycle_dur", "stance_dur", "swing_dur", "sw_st_ratio", "stride_len", "start_frame", "swing_frame", "end_frame"]).to_csv(target / "steps.csv", index=False)
            quality = pose.iloc[lo:hi+1].xs("likelihood", axis=1, level=1)
            for part in PARTS:
                qc.append({"video_id": video_id, "landmark": part,
                           "fraction_likelihood_accepted": float((quality[part] >= cfg.likelihood_cutoff).mean()),
                           "fraction_coordinates_missing": float(selected[part][["x", "y"]].isna().any(axis=1).mean())})
            entry.update(status="ok", scorer=scorer, geometry=geometry,
                         start_frame=int(selected.index[0]), end_frame=int(selected.index[-1]),
                         reason_end=reason, drop_events=[{"start_frame": int(selected.index[a]), "end_frame": int(selected.index[b-1])} for a, b in drops])
            (target / "events.json").write_text(json.dumps(entry, indent=2) + "\n")
            results.append({**row, "status": "ok", "schema_version": __version__,
                            "pose_fingerprint": pose_hash, "reason_end": reason, **features})
            print(f"{video_id}: {len(selected)} frames, {reason}", flush=True)
        except (ValueError, KeyError, OSError) as exc:
            entry.update(status="failed", error=str(exc))
            results.append({**row, "status": "failed", "schema_version": __version__,
                            "error": str(exc), **dict.fromkeys(FEATURES, np.nan)})
            print(f"{video_id}: FAILED: {exc}", flush=True)
        provenance["recordings"].append(entry)
    pd.DataFrame(results).to_csv(output / "features.csv", index=False)
    pd.DataFrame(qc, columns=["video_id", "landmark", "fraction_likelihood_accepted", "fraction_coordinates_missing"]).to_csv(output / "quality.csv", index=False)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    (output / "feature_names.json").write_text(json.dumps(FEATURES, indent=2) + "\n")
    return any(r["status"] != "ok" for r in results)
