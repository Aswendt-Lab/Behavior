"""Validate exported pose tables against a frozen TensorFlow CPU baseline.

SPDX-License-Identifier: LGPL-3.0-only. See NOTICE.md.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def read(path):
    path = Path(path)
    data = pd.read_hdf(path) if path.suffix.lower() in (".h5", ".hdf5") else pd.read_csv(path, header=[0, 1, 2], index_col=0)
    if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels != 3 or len(data.columns.get_level_values(0).unique()) != 1:
        raise ValueError("Expected one single-animal DLC scorer/bodyparts/coords table")
    return data.droplevel(0, axis=1)


def compare(reference, candidate, cutoff=0.9, max_px=0.1, max_score_error=1e-4):
    a, b = read(reference), read(candidate)
    if not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError("Frame indices or named landmark/coordinate order differ")
    if not np.isfinite(a.to_numpy()).all() or not np.isfinite(b.to_numpy()).all():
        raise ValueError("Nonfinite raw predictions cannot pass numerical parity")
    rows, all_distances, accepted_distances = [], [], []
    maximum_score_error = 0.0
    for part in a.columns.get_level_values(0).unique():
        accepted = (a[part].likelihood >= cutoff) & (b[part].likelihood >= cutoff)
        delta = np.hypot(a[part].x - b[part].x, a[part].y - b[part].y)
        error = float(np.max(np.abs(a[part].likelihood - b[part].likelihood)))
        maximum_score_error = max(maximum_score_error, error)
        all_distances.extend(delta.tolist())
        accepted_distances.extend(delta[accepted].tolist())
        rows.append({"landmark": part, "confident_pairs": int(accepted.sum()),
                     "reference_median_likelihood": float(a[part].likelihood.median()),
                     "candidate_median_likelihood": float(b[part].likelihood.median()),
                     "max_score_error": error,
                     "max_confident_coordinate_error_px": float(delta[accepted].max()) if accepted.any() else None})
    if not accepted_distances:
        raise ValueError("No jointly confident predictions to validate")
    maximum_coordinate_error = float(np.max(accepted_distances))
    return {"reference": str(Path(reference).resolve()), "candidate": str(Path(candidate).resolve()),
            "frames": len(a), "confident_pairs": len(accepted_distances),
            "likelihood_cutoff": cutoff, "max_allowed_px": max_px, "max_allowed_score_error": max_score_error,
            "median_confident_coordinate_error_px": float(np.median(accepted_distances)),
            "max_confident_coordinate_error_px": maximum_coordinate_error,
            "max_all_coordinate_error_px": float(np.max(all_distances)),
            "max_score_error": maximum_score_error, "landmarks": rows,
            "passed": maximum_coordinate_error <= max_px and maximum_score_error <= max_score_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--cutoff", type=float, default=0.9)
    parser.add_argument("--max-px", type=float, default=0.1)
    parser.add_argument("--max-score-error", type=float, default=1e-4)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report already exists; use a new path")
    if not 0 <= args.cutoff <= 1 or args.max_px < 0 or args.max_score_error < 0:
        parser.error("Invalid comparison tolerances")
    result = compare(args.reference, args.candidate, args.cutoff, args.max_px, args.max_score_error)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "landmarks"}, indent=2))
    sys.exit(0 if result["passed"] else 1)
