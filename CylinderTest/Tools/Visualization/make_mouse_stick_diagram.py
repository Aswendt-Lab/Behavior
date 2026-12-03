"""Visualize filtered two-dimensional mouse posture sequences."""

import argparse
import json
import math
from pathlib import Path
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt

from make_dlc_dot_video import require, sha256, inspect_pose

from stick_helpers import (
    read_dlc_pose,
    cylinder_geometry,
    clean_normalised_pose,
    choose_event,
    event_interval,
    camera_quality,
    choose_sampled_frames,
    best_representative_frame,
    draw_video_panel,
    draw_normalised_panel
)


def read_frame(path, index):

    cap = cv2.VideoCapture(str(path))

    try:
        require(cap.isOpened(), "Cannot open video")

        for _ in range(index + 1):
            ok, frame = cap.read()
            require(ok and frame is not None,
                    "Unexpected video end")

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    finally:
        cap.release()


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    for name in [
        "camera1", "camera2", "h5-camera1", "h5-camera2",
        "video-check", "output"
    ]:
        parser.add_argument(
            "--" + name, type=Path, required=True
        )

    parser.add_argument("--snapshot", type=int, default=6200)

    selection = parser.add_mutually_exclusive_group(required=True)

    selection.add_argument("--start-frame", type=int)
    selection.add_argument("--review-csv", type=Path)

    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--review-id", type=int)

    parser.add_argument("--pcutoff", type=float, default=0.60)
    parser.add_argument("--samples", type=int, default=7)

    parser.add_argument(
        "--camera", choices=["auto", "1", "2", "both"],
        default="both"
    )

    parser.add_argument(
        "--median-window", type=int, default=5
    )

    parser.add_argument(
        "--max-outlier-distance", type=float, default=0.12
    )

    parser.add_argument(
        "--max-segment-length", type=float, default=0.72
    )

    parser.add_argument(
        "--min-drawn-points", type=int, default=5
    )

    parser.add_argument("--show-cylinder", action="store_true")
    parser.add_argument("--confirm-pair", action="store_true")

    args = parser.parse_args()

    require(args.confirm_pair, "Confirm camera/pose correspondence")
    require(0 <= args.pcutoff <= 1, "Invalid pcutoff")
    require(args.samples >= 2, "At least two samples required")

    require(
        args.median_window > 0
        and args.median_window % 2 == 1,
        "Expected positive odd median window"
    )

    require(2 <= args.min_drawn_points <= 9,
            "Invalid minimum point count")

    for value in [
        args.max_outlier_distance,
        args.max_segment_length
    ]:
        require(math.isfinite(value) and value > 0,
                "Invalid filtering threshold")

    labels = ["Camera 1", "Camera 2"]

    videos = dict(zip(labels, [
        args.camera1.resolve(),
        args.camera2.resolve()
    ]))

    h5_files = dict(zip(labels, [
        args.h5_camera1.resolve(),
        args.h5_camera2.resolve()
    ]))

    inputs = list(videos.values()) + list(h5_files.values())

    require(len(set(inputs)) == 4, "Duplicate input paths")

    hashes = {
        str(path): sha256(path) for path in inputs
    }

    require(len(set(hashes.values())) == 4,
            "Duplicate input contents")

    qc = json.loads(args.video_check.read_text())

    require(qc["technical_checks_passed"],
            "Video quality control did not pass")

    counts = []
    rates = []

    for index, label in enumerate(labels, start=1):

        info = qc["cameras"][str(index)]
        video = videos[label]

        require(Path(info["path"]).resolve() == video,
                "Unexpected video path")

        require(info["sha256"] == hashes[str(video)],
                "Video differs from QC report")

        counts.append(info["decoded_frames"])
        rates.append(info["fps"])

    require(counts[0] == counts[1] and counts[0] > 1,
            "Different camera frame counts")

    require(
        rates[0] > 0
        and math.isclose(rates[0], rates[1], rel_tol=1e-6),
        "Different or invalid FPS"
    )

    fps = rates[0]
    count = counts[0]

    scorers = [
        inspect_pose(path, count, args.snapshot)
        for path in h5_files.values()
    ]

    require(scorers[0] == scorers[1],
            "Different pose scorers")

    if args.review_csv is not None:

        require(args.review_id is not None,
                "Specify a review ID")

        require(args.end_frame is None,
                "Do not combine review and explicit interval")

        review = pd.read_csv(args.review_csv)

        selected = review.loc[
            pd.to_numeric(
                review["review_id"], errors="coerce"
            ).eq(args.review_id)
        ]

        require(len(selected) == 1,
                "Review ID missing or duplicated")

        row = choose_event(review, args.review_id)
        start, end = event_interval(row)

        event = {
            "type": "manual_review",
            "review_id": args.review_id,
            "verdict": str(row["manual_verdict"]),
            "review_sha256": sha256(args.review_csv)
        }

    else:

        require(args.review_id is None,
                "Review ID requires review CSV")

        start = args.start_frame
        end = args.end_frame

        event = {"type": "explicit_interval"}

    require(
        end is not None and 0 <= start < end <= count,
        "Invalid frame interval"
    )

    poses = {
        label: read_dlc_pose(h5_files[label])
        for label in labels
    }

    geometries = {
        label: cylinder_geometry(poses[label], args.pcutoff)
        for label in labels
    }

    cleaned = {
        label: clean_normalised_pose(
            poses[label],
            geometries[label],
            args.pcutoff,
            args.median_window,
            args.max_outlier_distance
        )
        for label in labels
    }

    quality = {
        label: camera_quality(
            cleaned[label], start, end,
            args.max_segment_length
        )
        for label in labels
    }

    if args.camera == "auto":
        selected_labels = [max(quality, key=quality.get)]
    elif args.camera == "both":
        selected_labels = labels
    else:
        selected_labels = [f"Camera {args.camera}"]

    sampled = choose_sampled_frames(
        cleaned, selected_labels, start, end,
        args.samples, args.max_segment_length,
        args.min_drawn_points
    )

    require(len(sampled) >= 2,
            "Not enough eligible poses for a sequence")

    representative = best_representative_frame(
        cleaned, selected_labels, start, end,
        args.max_segment_length
    )

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "savefig.facecolor": "white"
    })

    n = len(selected_labels)

    figure, axes = plt.subplots(
        2, n,
        figsize=(6.3 * n, 8.6),
        squeeze=False,
        constrained_layout=True
    )

    times = (sampled - start) / fps

    cmap = mpl.colormaps["tab10"]

    norm = mpl.colors.Normalize(
        vmin=float(times.min()),
        vmax=float(times.max())
    )

    rows = []

    for index, label in enumerate(selected_labels):

        image = read_frame(videos[label], representative)

        draw_video_panel(
            axes[0, index],
            image,
            cleaned[label],
            geometries[label],
            representative,
            12.0, 1.6,
            args.max_segment_length,
            label, 0.18,
            args.show_cylinder
        )

        rows.extend(draw_normalised_panel(
            axes[1, index],
            cleaned[label],
            geometries[label],
            sampled,
            start,
            fps,
            1.6,
            args.max_segment_length,
            args.min_drawn_points,
            cmap, norm,
            label,
            args.show_cylinder,
            "none"
        ))

    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

    figure.colorbar(
        scalar,
        ax=list(axes[1]),
        orientation="horizontal",
        fraction=0.05,
        pad=0.08
    ).set_label("Time from selected interval onset (s)")

    figure.suptitle(
        f"Mouse posture sequence | Snapshot {args.snapshot} "
        f"| pcutoff {args.pcutoff:.2f}\n"
        "Filtered 2D projections; dashed limb links are schematic",
        fontsize=12
    )

    table = pd.DataFrame(rows).rename(columns={
        "x_px": "filtered_x_px",
        "y_px": "filtered_y_px",
        "time_from_event_start_s":
            "time_from_interval_start_s"
    })

    raw_x = []
    raw_y = []

    for row in table.itertuples():

        label = "Camera 1" if row.camera == "camera1" else "Camera 2"

        raw_x.append(
            poses[label].loc[
                row.frame, f"{row.bodypart}_x"
            ]
        )

        raw_y.append(
            poses[label].loc[
                row.frame, f"{row.bodypart}_y"
            ]
        )

    table["raw_x_px"] = raw_x
    table["raw_y_px"] = raw_y

    require(table["complete_pose_drawn"].all(),
            "Incomplete sampled posture")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    figure.savefig(output / "stick_diagram.png", dpi=400)
    figure.savefig(output / "stick_diagram.pdf")
    figure.savefig(output / "stick_diagram.svg")

    plt.close(figure)

    table.to_csv(
        output / "sampled_points.csv",
        index=False
    )

    for path in inputs:
        require(sha256(path) == hashes[str(path)],
                "Input changed during visualization")

    report = {
        "snapshot": args.snapshot,
        "pcutoff": args.pcutoff,
        "fps": fps,
        "start_frame": start,
        "end_frame_exclusive": end,
        "event": event,
        "sampled_frames": sampled.tolist(),
        "representative_frame": representative,
        "selected_cameras": selected_labels,
        "camera_quality_scores": quality,
        "exported_point_rows": len(table),
        "drawn_points": int(table["drawn_in_stick"].sum()),
        "median_window": args.median_window,
        "max_outlier_distance": args.max_outlier_distance,
        "max_segment_length": args.max_segment_length,
        "min_drawn_points": args.min_drawn_points,
        "cylinder_geometry": {
            label: asdict(geometries[label])
            for label in selected_labels
        },
        "inputs_unchanged": True,
        "temporal_synchronization_verified": False,
        "three_dimensional_reconstruction": False,
        "schematic_virtual_joints": True
    }

    (output / "stick_diagram_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("STICK DIAGRAM CREATED")


if __name__ == "__main__":
    main()
