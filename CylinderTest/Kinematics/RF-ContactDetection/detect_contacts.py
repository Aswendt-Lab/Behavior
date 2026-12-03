#!/usr/bin/env python3
"""Detect forepaw contacts from paired DLC6200 predictions."""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "core"

sys.path.insert(0, str(CORE))

import touch_next_video_6200 as original
import compare_excel_markers_rf_v4 as events


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--camera1", type=Path, required=True)
    parser.add_argument("--camera2", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)

    parser.add_argument(
        "--video-name",
        required=True,
        help="Original recording filename"
    )

    parser.add_argument(
        "--expected-frames",
        type=int,
        nargs=2,
        required=True,
        metavar=("CAM1", "CAM2")
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models/touch_classifier_snapshot_6200.joblib"
    )

    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    if args.fps <= 0 or not np.isfinite(args.fps):
        raise ValueError("Invalid frame rate.")

    if args.output.exists():
        raise FileExistsError(args.output)

    if args.camera1.resolve() == args.camera2.resolve():
        raise ValueError("Two different camera files required.")

    if abs(args.expected_frames[0] - args.expected_frames[1]) > 1:
        raise ValueError("Camera lengths differ. Check synchronization.")

    helper = original.load_module(
        "portable_rf_helpers",
        CORE / "touch_pipeline_6200_test.py"
    )

    roi = original.load_module(
        "portable_rf_roi",
        CORE / "compare_roi_pcutoff_6200.py"
    )

    # Only load trusted model files.
    bundle = joblib.load(args.model)

    if bundle.get("schema_version") != 4:
        raise ValueError("RF model schema 4 required.")

    if (
        int(bundle.get("snapshot", -1)) != 6200
        or int(bundle.get("dlc_iteration", -1)) != 16
        or float(bundle.get("pcutoff", -1)) != 0.6
    ):
        raise ValueError("Incompatible CylinderTest RF model.")

    if float(helper.PCUTOFF) != 0.6:
        raise ValueError("Unexpected feature pcutoff.")

    # Use original H5 loading and validation logic
    paths = [args.camera1, args.camera2]

    poses = [
        original.load_pose(path, count, helper)
        for path, count in zip(paths, args.expected_frames)
    ]

    n = min(map(len, poses))

    if n < 2:
        raise ValueError("Insufficient common frames.")

    poses = [
        pose.iloc[:n].reset_index(drop=True)
        for pose in poses
    ]

    print("Shared frames:", n)

    # Original RF prediction function, unchanged
    frames, geometry, polygons = original.predict(
        poses, bundle, args.fps, helper, roi
    )

    args.output.mkdir(parents=True, exist_ok=False)

    frames.to_csv(
        args.output / "touch_frame_predictions.csv",
        index=False
    )

    # Original event-level processing
    _, _, _, _, clusters = events.load_pose_prediction(
        args.output,
        min_frames=3,
        max_gap=2
    )

    event_table = pd.DataFrame(
        clusters,
        columns=[
            "prediction_id",
            "start_frame",
            "end_frame_exclusive",
            "predicted_class",
            "raw_segments_merged",
            "active_frames"
        ]
    )

    event_table["start_time_s"] = (
        event_table["start_frame"] / args.fps
    )

    event_table["end_time_s"] = (
        event_table["end_frame_exclusive"] / args.fps
    )

    event_table.to_csv(
        args.output / "contact_events.csv",
        index=False
    )

    helper.write_json(
        args.output / "run_metadata.json",
        {
            "video_name": args.video_name,
            "snapshot": 6200,
            "dlc_iteration": 16,
            "fps": args.fps,
            "frames_analyzed": n,
            "pose_sha256": [
                helper.sha256(path) for path in paths
            ],
            "touch_model_sha256": helper.sha256(args.model),
            "feature_pcutoff": 0.6,
            "rearing_gate": {
                "mode": "strict",
                "pcutoff": 0.5,
                "spatial_margin_px": 20.0,
                "temporal_tolerance_frames": 2
            },
            "postprocess": bundle["postprocess"],
            "geometry": geometry,
            "roi_polygons": [
                polygon.tolist() for polygon in polygons
            ],
            "assumed_camera_offset_frames": 0
        }
    )

    print("Contact events:", len(event_table))
    print(event_table["predicted_class"].value_counts())
    print("Results:", args.output)


if __name__ == "__main__":
    main()
