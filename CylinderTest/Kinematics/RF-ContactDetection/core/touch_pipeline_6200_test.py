"""Inference helpers extracted from the original CylinderTest RF pipeline."""

from __future__ import annotations


import hashlib


import json


from dataclasses import dataclass


from pathlib import Path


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


@dataclass(frozen=True)
class CylinderGeometry:
    left: float
    right: float
    top: float
    bottom: float
    source_parts: tuple[str, ...]

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def as_dict(self) -> dict:
        return {
            "left": self.left,
            "right": self.right,
            "top": self.top,
            "bottom": self.bottom,
            "width": self.width,
            "height": self.height,
            "source_parts": list(self.source_parts),
        }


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


def estimate_cylinder_geometry(
    pose: pd.DataFrame,
    landmarks: dict[str, tuple[float, float]] | None = None,
) -> CylinderGeometry:
    if landmarks is None:
        landmarks = estimate_cylinder_landmarks(pose)

    if len(landmarks) < 4:
        raise RuntimeError(
            "Zu wenige zuverlässige Cylinderpunkte in der H5. "
            f"Verwendbar: {sorted(landmarks)}"
        )

    x_values = np.array([point[0] for point in landmarks.values()], dtype=float)
    y_values = np.array([point[1] for point in landmarks.values()], dtype=float)
    left = float(np.min(x_values))
    right = float(np.max(x_values))
    top = float(np.min(y_values))
    bottom = float(np.max(y_values))
    if right - left < 100 or bottom - top < 100:
        raise RuntimeError(
            "Unplausible Cylindergeometrie: "
            f"left={left:.1f}, right={right:.1f}, top={top:.1f}, bottom={bottom:.1f}"
        )
    return CylinderGeometry(left, right, top, bottom, tuple(sorted(landmarks)))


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


def part_in_polygon(
    pose: pd.DataFrame,
    part: str,
    polygon: np.ndarray,
    margin_px: float = 0.0,
) -> pd.Series:
    """1/0 for a visible point inside or near a polygon.

    A point up to ``margin_px`` outside the polygon is accepted.  Uncertain
    DLC coordinates remain NaN and therefore do not count as evidence that a
    paw lies in this camera's ROI.
    """
    margin_px = float(margin_px)
    if not np.isfinite(margin_px) or margin_px < 0:
        raise ValueError("Der räumliche Rearing-ROI-Rand muss endlich und >= 0 sein.")
    distance = part_polygon_signed_distance(pose, part, polygon)
    return distance.ge(-margin_px).astype(float).where(distance.notna())


def rearing_gate_memberships(
    pose1: pd.DataFrame,
    pose2: pd.DataFrame,
    geometry_info: dict[str, dict],
    margin_px: float,
) -> dict[str, pd.Series]:
    """Return any-forepaw ROI evidence separately for both cameras.

    The gate confirms rearing rather than the identity of a particular paw:
    left OR right forepaw is sufficient within a camera, and camera 1 OR
    camera 2 is sufficient downstream.  If both forepaws are uncertain or
    outside in a camera, that camera contributes no positive evidence.
    """
    length = min(len(pose1), len(pose2))
    poses = {
        "cam1": pose1.iloc[:length].reset_index(drop=True),
        "cam2": pose2.iloc[:length].reset_index(drop=True),
    }
    memberships: dict[str, pd.Series] = {}
    for camera, pose in poses.items():
        if camera not in geometry_info:
            raise RuntimeError(f"Rearing-Geometrie fehlt für {camera}.")
        polygon = np.asarray(
            geometry_info[camera]["rearing_polygon_xy"],
            dtype=float,
        )
        paw_memberships = pd.concat(
            [
                part_in_polygon(
                    pose,
                    paw,
                    polygon,
                    margin_px=margin_px,
                ).reset_index(drop=True)
                for paw in PAW_PARTS.values()
            ],
            axis=1,
        )
        # NaN means that DLC could not provide positive evidence.  The hard
        # gate therefore stays closed if neither forepaw is visible/near.
        memberships[camera] = paw_memberships.fillna(0.0).max(axis=1)
    return memberships


def normalized_part(
    pose: pd.DataFrame,
    part: str,
    geometry: CylinderGeometry,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    likelihood = pd.to_numeric(pose[f"{part}_likelihood"], errors="coerce")
    x = (pd.to_numeric(pose[f"{part}_x"], errors="coerce") - geometry.left) / geometry.width
    y = (pd.to_numeric(pose[f"{part}_y"], errors="coerce") - geometry.top) / geometry.height
    valid = likelihood.ge(PCUTOFF)
    return x.where(valid), y.where(valid), likelihood


def build_features(
    pose1: pd.DataFrame,
    pose2: pd.DataFrame,
    side: str,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    if side not in PAW_PARTS:
        raise ValueError(f"Unbekannte Pfote: {side}")
    length = min(len(pose1), len(pose2))
    if length < 2:
        raise RuntimeError("Zu wenige gemeinsame DLC-Frames.")
    poses = {"cam1": pose1.iloc[:length].reset_index(drop=True),
             "cam2": pose2.iloc[:length].reset_index(drop=True)}
    landmarks = {
        camera: estimate_cylinder_landmarks(pose) for camera, pose in poses.items()
    }
    geometries = {
        camera: estimate_cylinder_geometry(pose, landmarks[camera])
        for camera, pose in poses.items()
    }
    rearing_polygons = {
        camera: rearing_zone_polygon(landmarks[camera]) for camera in poses
    }
    paw = PAW_PARTS[side]
    features: dict[str, pd.Series | np.ndarray] = {}
    normalized: dict[str, dict[str, tuple[pd.Series, pd.Series, pd.Series]]] = {}
    paw_in_rearing_zone: dict[str, pd.Series] = {}

    for camera, pose in poses.items():
        geometry = geometries[camera]
        values: dict[str, tuple[pd.Series, pd.Series, pd.Series]] = {}
        for part in (paw, "snout", "tail_base"):
            x, y, likelihood = normalized_part(pose, part, geometry)
            values[part] = (x, y, likelihood)
            features[f"{camera}_{part}_x"] = x
            features[f"{camera}_{part}_y"] = y
            features[f"{camera}_{part}_visible"] = likelihood.ge(PCUTOFF).astype(float)

        paw_x, paw_y, _ = values[paw]
        for reference in ("snout", "tail_base"):
            ref_x, ref_y, _ = values[reference]
            dx = paw_x - ref_x
            dy = paw_y - ref_y
            features[f"{camera}_paw_to_{reference}_dx"] = dx
            features[f"{camera}_paw_to_{reference}_dy"] = dy
            features[f"{camera}_paw_to_{reference}_distance"] = np.sqrt(dx**2 + dy**2)

        # A wall contact is more likely when the paw is far from the projected
        # cylinder centre.  The two camera values are combined below.
        features[f"{camera}_paw_centered_x"] = (paw_x - 0.5) * 2.0
        features[f"{camera}_paw_height"] = paw_y
        snout_x, snout_y, _ = values["snout"]
        tail_x, tail_y, _ = values["tail_base"]
        features[f"{camera}_body_vertical_span"] = tail_y - snout_y
        features[f"{camera}_body_axis_dx"] = snout_x - tail_x
        features[f"{camera}_body_axis_dy"] = snout_y - tail_y
        membership = part_in_polygon(pose, paw, rearing_polygons[camera])
        features[f"{camera}_{paw}_in_rearing_zone"] = membership
        paw_in_rearing_zone[camera] = membership
        normalized[camera] = values

    c1x, c1y, _ = normalized["cam1"][paw]
    c2x, c2y, _ = normalized["cam2"][paw]
    features["cross_paw_radial_proxy"] = np.sqrt(
        ((c1x - 0.5) * 2.0) ** 2 + ((c2x - 0.5) * 2.0) ** 2
    )
    features["cross_paw_height_mean"] = pd.concat([c1y, c2y], axis=1).mean(axis=1)

    memberships = pd.concat(
        [paw_in_rearing_zone["cam1"], paw_in_rearing_zone["cam2"]],
        axis=1,
    )
    membership_available = memberships.notna().any(axis=1)
    features["cross_paw_in_rearing_zone_any"] = (
        memberships.fillna(0.0).max(axis=1).where(membership_available)
    )

    c1_snout_y = normalized["cam1"]["snout"][1]
    c1_tail_y = normalized["cam1"]["tail_base"][1]
    c2_snout_y = normalized["cam2"]["snout"][1]
    c2_tail_y = normalized["cam2"]["tail_base"][1]
    features["cross_rearing_score"] = pd.concat(
        [c1_tail_y - c1_snout_y, c2_tail_y - c2_snout_y], axis=1
    ).median(axis=1)

    table = pd.DataFrame(features, index=np.arange(length))

    # Offline temporal information.  Centred differences are allowed because
    # the complete recording is available before event scoring.
    for camera in ("cam1", "cam2"):
        x_column = f"{camera}_{paw}_x"
        y_column = f"{camera}_{paw}_y"
        dx = table[x_column].shift(-1) - table[x_column].shift(1)
        dy = table[y_column].shift(-1) - table[y_column].shift(1)
        table[f"{camera}_paw_speed_centered"] = np.sqrt(dx**2 + dy**2) / 2.0
        table[f"{camera}_paw_x_rolling_std5"] = table[x_column].rolling(
            5, center=True, min_periods=2
        ).std()
        table[f"{camera}_paw_y_rolling_std5"] = table[y_column].rolling(
            5, center=True, min_periods=2
        ).std()

    geometry_info = {}
    for camera, geometry in geometries.items():
        geometry_info[camera] = {
            **geometry.as_dict(),
            "cylinder_landmarks_xy": {
                name: [float(point[0]), float(point[1])]
                for name, point in landmarks[camera].items()
            },
            "rearing_polygon_xy": rearing_polygons[camera].tolist(),
            "rearing_zone_fractions_from_top": [
                REARING_ZONE["top_fraction"],
                REARING_ZONE["bottom_fraction"],
            ],
        }
    return table, geometry_info


def state_runs(values: np.ndarray) -> list[tuple[int, int, bool]]:
    values = np.asarray(values, dtype=bool)
    if len(values) == 0:
        return []
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    return [(int(start), int(end), bool(values[start])) for start, end in zip(starts, ends)]


def clean_boolean_states(
    values: np.ndarray,
    parameters: dict,
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    """Fill short gaps and remove short events without crossing a constraint."""
    states = np.asarray(values, dtype=bool).copy()
    if allowed is None:
        allowed_mask = np.ones(len(states), dtype=bool)
    else:
        allowed_mask = np.asarray(allowed, dtype=bool)
        if len(allowed_mask) != len(states):
            raise ValueError("Constraint und Status besitzen unterschiedliche Längen.")
        states &= allowed_mask

    max_gap = int(parameters["fill_gap_frames"])
    for start, end, state in state_runs(states):
        if (
            not state
            and start > 0
            and end < len(states)
            and states[start - 1]
            and states[end]
            and end - start <= max_gap
            and bool(allowed_mask[start:end].all())
        ):
            states[start:end] = True
    states &= allowed_mask

    minimum = int(parameters["minimum_contact_frames"])
    for start, end, state in state_runs(states):
        if state and end - start < minimum:
            states[start:end] = False
    return states


def process_states(probability: np.ndarray, parameters: dict) -> tuple[np.ndarray, np.ndarray]:
    series = pd.Series(probability)
    smooth = series.rolling(
        int(parameters["median_window_frames"]), center=True, min_periods=1
    ).median().to_numpy(dtype=float)
    states = smooth >= float(parameters["probability_threshold"])
    states = clean_boolean_states(states, parameters)
    return smooth, states


def apply_rearing_zone_gate(
    model_states: np.ndarray,
    camera_memberships: dict[str, pd.Series],
    tolerance_frames: int,
    parameters: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Require any forepaw inside/near the green ROI in at least one camera.

    Left OR right forepaw and camera 1 OR camera 2 are sufficient.  Only frames
    without positive spatial evidence from all four combinations are rejected.
    A small temporal dilation tolerates brief occlusion; postprocessing may
    only fill gaps that remain inside this dilated mask.
    """
    if tolerance_frames < 0:
        raise ValueError("Die Rearing-ROI-Toleranz darf nicht negativ sein.")
    missing_cameras = [
        camera for camera in ("cam1", "cam2")
        if camera not in camera_memberships
    ]
    if missing_cameras:
        raise RuntimeError(
            f"Rearing-ROI-Zugehörigkeit fehlt für {missing_cameras}."
        )
    memberships = pd.concat(
        [
            pd.to_numeric(camera_memberships["cam1"], errors="coerce")
            .reset_index(drop=True),
            pd.to_numeric(camera_memberships["cam2"], errors="coerce")
            .reset_index(drop=True),
        ],
        axis=1,
    )
    if len(memberships) != len(model_states):
        raise ValueError(
            "Rearing-ROI-Zugehörigkeit und Modellstatus besitzen "
            "unterschiedliche Längen."
        )
    # Each camera membership already represents left OR right forepaw.  This
    # second maximum implements camera 1 OR camera 2.
    raw = memberships.fillna(0.0).max(axis=1).ge(0.5)
    raw_mask = raw.to_numpy(dtype=bool)
    if tolerance_frames:
        window = 2 * int(tolerance_frames) + 1
        allowed_mask = (
            raw.astype(np.int8)
            .rolling(window, center=True, min_periods=1)
            .max()
            .ge(1)
            .to_numpy(dtype=bool)
        )
    else:
        allowed_mask = raw_mask.copy()
    gated = clean_boolean_states(
        np.asarray(model_states, dtype=bool) & allowed_mask,
        parameters,
        allowed=allowed_mask,
    )
    return raw_mask, allowed_mask, gated


def predict_fixed_classifier(poses, bundle, fps, margin, tolerance):
    length = len(poses[0])
    output = pd.DataFrame({'frame1': np.arange(length), 'frame2': np.arange(length),
                           'time_s': np.arange(length) / fps})
    geometries, rearing = {}, []
    for side in ('left', 'right'):
        features, geom = build_features(*poses, side)
        columns = bundle['feature_columns'][side]
        if set(columns) - set(features.columns):
            raise ValueError(f'Merkmale passen nicht zum Touch-Modell ({side}).')
        model = bundle['models'][side]
        classes = np.asarray(model.classes_)
        positive = np.flatnonzero(classes == 1)
        if len(positive) != 1:
            raise ValueError(f'Keine eindeutige Kontaktklasse 1: {classes}')
        probability = model.predict_proba(features[columns])[:, positive[0]]
        if not np.isfinite(probability).all():
            raise ValueError('Nicht-endliche Kontaktwahrscheinlichkeiten.')
        smooth, states = process_states(probability, bundle['postprocess'])
        memberships = rearing_gate_memberships(*poses, geom, margin)
        raw, allowed, gated = apply_rearing_zone_gate(states, memberships, tolerance,
                                                     bundle['postprocess'])
        output[f'probability_{side}'] = probability
        output[f'smoothed_probability_{side}'] = smooth
        output[f'predicted_{side}_model'] = states
        output[f'rearing_roi_{side}_raw'] = raw
        output[f'rearing_roi_{side}_allowed'] = allowed
        output[f'predicted_{side}_rearing_gated'] = gated
        output[f'predicted_{side}'] = gated
        rearing.append(features['cross_rearing_score'].to_numpy())
        geometries[side] = geom
    for suffix in ('', '_model', '_rearing_gated'):
        output[f'predicted_both{suffix}'] = (output[f'predicted_left{suffix}']
                                            & output[f'predicted_right{suffix}'])
    output['rearing_score'] = np.nanmedian(np.vstack(rearing), axis=0)
    return output, geometries

