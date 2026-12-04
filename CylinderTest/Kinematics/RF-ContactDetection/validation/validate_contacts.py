#!/usr/bin/env python3
"""Validate RF contact predictions against manual timestamps."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from matching import analyze_video, by_batch
from timestamps import detection_at_timestamp

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "core"))

from compare_excel_markers_rf_v4 import load_pose_prediction


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact_class(touch, drag):

    paws = set()

    for label in (touch, drag):

        if label in ("", "none"):
            continue

        if label == "both":
            paws.update(("left", "right"))

        elif label in ("left", "right"):
            paws.add(label)

        else:
            raise ValueError(f"Unknown contact label: {label}")

    if len(paws) == 2:
        return "both"

    if len(paws) == 1:
        return next(iter(paws))

    raise ValueError("Manual marker has no contact label.")


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1.0)

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    if not 0 <= args.tolerance <= 10:
        raise ValueError("Invalid matching tolerance.")

    manifest = json.loads(args.manifest.read_text())
    records = manifest["recordings"]

    if not records:
        raise ValueError("No validation recordings specified.")

    ids = [r["video_id"] for r in records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording identifiers.")

    manual = pd.read_csv(
        args.annotations,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    required = {
        "video_id", "sheet", "annotation_id",
        "excel_row", "time_sec",
        "touch_label", "drag_label",
        "annotation_status"
    }

    if required - set(manual.columns):
        raise ValueError(
            f"Missing columns: {required - set(manual.columns)}"
        )

    if not manual.annotation_id.is_unique:
        raise ValueError("Duplicate annotation identifiers.")

    if set(manual.video_id) != set(ids):
        raise ValueError(
            "Annotation recordings and manifest must agree."
        )

    manual["time_sec"] = pd.to_numeric(
        manual.time_sec, errors="raise"
    )

    if not np.isfinite(manual.time_sec).all():
        raise ValueError("Non-finite manual timestamps.")

    manual["excel_row"] = pd.to_numeric(
        manual.excel_row, errors="raise"
    ).astype(int)

    manual["expected_paws"] = [
        contact_class(t, d)
        for t, d in zip(
            manual.touch_label,
            manual.drag_label
        )
    ]

    video_stats = []
    manual_assignments = []
    rf_assignments = []
    window_rows = []

    input_hashes = []
    model_hashes = set()

    for record in sorted(
        records, key=lambda x: x["video_id"]
    ):

        video = record["video_id"]

        run = (
            args.manifest.resolve().parent
            / record["run_dir"]
        ).resolve()

        meta_path = run / "run_metadata.json"
        predictions = run / "touch_frame_predictions.csv"

        meta = json.loads(meta_path.read_text())

        fps = float(
            meta["fps"] if "fps" in meta
            else meta["video_metadata_camera1"]["fps"]
        )

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {video}")

        model_hash = meta["touch_model_sha256"]

        if not model_hash:
            raise ValueError(f"Missing model hash: {video}")

        model_hashes.add(model_hash)

        numbers, left, right, _, episodes = load_pose_prediction(
            run, min_frames=3, max_gap=2
        )

        if not np.array_equal(
            numbers, np.arange(len(numbers))
        ):
            raise ValueError(
                f"Non-consecutive frames: {video}"
            )

        if len(numbers) != int(meta["frames_analyzed"]):
            raise ValueError(
                f"Prediction length mismatch: {video}"
            )

        markers = manual.loc[
            manual.video_id.eq(video)
        ].to_dict("records")

        for marker in markers:

            t = marker["time_sec"]

            if t < 0 or not 0 <= round(t * fps) < len(numbers):
                raise ValueError(
                    f"Timestamp outside recording: {video}, {t}"
                )

        # Original one-to-one matching and censoring logic.
        stats, assignments, events = analyze_video(
            markers,
            episodes,
            args.tolerance,
            {video: fps}
        )

        video_stats.append(stats)
        manual_assignments.extend(assignments)
        rf_assignments.extend(events)

        # Independent timestamp coverage.
        # These queries do not enforce one-to-one assignments.
        for marker in markers:

            for kind in ("touch", "drag"):

                if marker[f"{kind}_label"] in ("", "none"):
                    continue

                for window in (0.0, 0.25, 0.5, 1.0, 2.0):

                    if window == 0.25:

                        # Historical quarter-second rule:
                        # seven frames at 30 FPS.
                        target = int(round(marker["time_sec"] * fps))
                        radius = int(np.floor(window * fps))

                        within = (
                            (numbers >= target - radius)
                            & (numbers <= target + radius)
                        )

                        found = bool(
                            ((left | right) & within).any()
                        )

                    else:

                        hit = detection_at_timestamp(
                            marker["time_sec"],
                            fps,
                            numbers,
                            left,
                            right,
                            window,
                            0.0
                        )

                        found = hit["found_any"]

                    window_rows.append({
                        "video_id": video,
                        "annotation_id": marker["annotation_id"],
                        "contact_type": kind,
                        "window_s": window,
                        "found": found
                    })

        input_hashes.append({
            "video_id": video,
            "metadata_sha256": sha256(meta_path),
            "predictions_sha256": sha256(predictions),
            "fps": fps
        })

    if len(model_hashes) != 1:
        raise ValueError(
            "Validation recordings use different RF models."
        )

    stats = pd.DataFrame(video_stats)
    assignments = pd.DataFrame(manual_assignments)

    assignments["rf_prediction"] = assignments.rf_class.where(
        assignments.status.eq("matched"),
        "unmatched"
    )

    matrix = pd.crosstab(
        assignments.expected_paws,
        assignments.rf_prediction
    ).reindex(
        index=["left", "right", "both"],
        columns=["left", "right", "both", "unmatched"],
        fill_value=0
    )

    windows = pd.DataFrame(window_rows)

    coverage = windows.groupby(
        ["contact_type", "window_s"]
    ).found.agg(
        matched="sum",
        total="count"
    ).reset_index()

    coverage["percent"] = (
        100 * coverage.matched / coverage.total
    )

    args.output.mkdir(parents=True, exist_ok=False)

    stats.to_csv(
        args.output / "event_match_by_video.csv",
        index=False
    )

    pd.DataFrame(by_batch(video_stats)).to_csv(
        args.output / "event_match_by_batch.csv",
        index=False
    )

    assignments.drop(columns="rf_prediction").to_csv(
        args.output / "manual_marker_event_assignments.csv",
        index=False
    )

    event_columns = [
        "sheet", "video_id", "prediction_id",
        "rf_start_s", "rf_end_s", "predicted_class",
        "matched_annotation_id", "status",
        "annotation_cutoff_s"
    ]

    pd.DataFrame(
        rf_assignments, columns=event_columns
    ).to_csv(
        args.output / "rf_event_assignments.csv",
        index=False
    )

    matrix.to_csv(args.output / "confusion_matrix.csv")

    matrix.div(
        matrix.sum(axis=1).replace(0, np.nan),
        axis=0
    ).mul(100).to_csv(
        args.output / "confusion_matrix_percent.csv"
    )

    coverage.to_csv(
        args.output / "temporal_coverage.csv",
        index=False
    )

    windows.to_csv(
        args.output / "timestamp_coverage_details.csv",
        index=False
    )

    total = len(assignments)
    matched = int(assignments.status.eq("matched").sum())

    report = {
        "videos": len(stats),
        "manual_markers": total,
        "matched": matched,
        "unmatched": total - matched,
        "matching_percent": 100 * matched / total,
        "matching_tolerance_s": args.tolerance,
        "rf_model_sha256": next(iter(model_hashes)),
        "annotations_sha256": sha256(args.annotations),
        "manifest_sha256": sha256(args.manifest),
        "inputs": input_hashes,
        "limitations": [
            "Sparse manual timestamps are not exhaustive ground truth.",
            "Unassigned RF episodes are not confirmed false positives.",
            "Recording and animal independence must be established separately."
        ]
    }

    (args.output / "validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("Recordings:", len(stats))
    print("Manual markers:", total)
    print("Matched:", matched)
    print("Unmatched:", total - matched)
    print("Matching percentage:", 100 * matched / total)

    print("\nConfusion matrix:")
    print(matrix)

    print("\nTemporal coverage:")
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
