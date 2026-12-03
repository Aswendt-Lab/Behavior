"""Create paired camera videos with DLC landmark overlays."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dot_helpers import (
    load_pose,
    resize_geometry,
    draw_dots,
    put_text,
    pad_height
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def inspect_pose(path, count, snapshot):

    table = pd.read_hdf(path)

    require(len(table) == count,
            f"Pose/video frame count mismatch: {path.name}")

    require(
        np.array_equal(table.index.to_numpy(), np.arange(count)),
        "Expected consecutive zero-based frame indices"
    )

    require(
        isinstance(table.columns, pd.MultiIndex)
        and table.columns.is_unique
        and table.columns.nlevels == 3,
        "Expected single-animal DLC prediction table"
    )

    scorers = table.columns.get_level_values("scorer").unique()

    require(len(scorers) == 1, "Multiple scorers")

    scorer = str(scorers[0])

    match = re.search(
        r"snapshot[_-](?:best[_-])?(\d+)$", scorer
    )

    require(
        match is not None and int(match[1]) == snapshot,
        f"Unexpected snapshot in scorer: {scorer}"
    )

    values = table.to_numpy(dtype=float)

    require(not np.isinf(values).any(),
            "Infinite pose values")

    likelihood = table.xs(
        "likelihood", axis=1, level="coords"
    ).to_numpy(dtype=float)

    finite = likelihood[np.isfinite(likelihood)]

    require(
        finite.size > 0
        and ((finite >= 0) & (finite <= 1)).all(),
        "Invalid likelihood values"
    )

    return scorer


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--camera1", type=Path, required=True)
    parser.add_argument("--camera2", type=Path, required=True)
    parser.add_argument("--h5-camera1", type=Path, required=True)
    parser.add_argument("--h5-camera2", type=Path, required=True)
    parser.add_argument("--video-check", type=Path, required=True)
    parser.add_argument("--snapshot", type=int, default=6200)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--pcutoff", type=float, default=0.60)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--view-width", type=int, default=900)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--parts", nargs="+")
    parser.add_argument("--confirm-pair", action="store_true")

    args = parser.parse_args()

    require(args.confirm_pair,
            "Confirm camera and pose correspondence explicitly")

    require(0 <= args.pcutoff <= 1, "Invalid pcutoff")
    require(args.radius >= 1, "Invalid radius")

    require(
        args.view_width >= 100 and args.view_width % 2 == 0,
        "View width must be even and at least 100"
    )

    require(
        math.isfinite(args.start_s) and args.start_s >= 0,
        "Invalid start time"
    )

    require(
        args.duration_s is None
        or (
            math.isfinite(args.duration_s)
            and args.duration_s > 0
        ),
        "Invalid duration"
    )

    videos = [
        args.camera1.resolve(),
        args.camera2.resolve()
    ]

    h5_files = [
        args.h5_camera1.resolve(),
        args.h5_camera2.resolve()
    ]

    require(videos[0] != videos[1], "Identical video paths")
    require(h5_files[0] != h5_files[1], "Identical H5 paths")

    qc = json.loads(args.video_check.read_text())

    require(qc["technical_checks_passed"],
            "Video quality control did not pass")

    counts = []
    rates = []

    for index, path in enumerate(videos, start=1):

        info = qc["cameras"][str(index)]

        require(Path(info["path"]).resolve() == path,
                "Video does not match QC report")

        require(sha256(path) == info["sha256"],
                "Video changed after quality control")

        counts.append(info["decoded_frames"])
        rates.append(info["fps"])

    require(counts[0] == counts[1] and counts[0] > 1,
            "Different decoded frame counts")

    require(
        math.isfinite(rates[0]) and rates[0] > 0
        and math.isclose(rates[0], rates[1], rel_tol=1e-6),
        "Invalid or different frame rates"
    )

    count = counts[0]
    fps = rates[0]

    input_hashes = {
        str(path): sha256(path)
        for path in videos + h5_files
    }

    require(input_hashes[str(h5_files[0])] !=
            input_hashes[str(h5_files[1])],
            "Identical pose files")

    scorers = [
        inspect_pose(path, count, args.snapshot)
        for path in h5_files
    ]

    require(scorers[0] == scorers[1],
            "Different pose scorers")

    pose_data = [load_pose(path) for path in h5_files]

    require(
        set(pose_data[0][1]) == set(pose_data[1][1]),
        "Different landmark sets"
    )

    parts = (
        list(dict.fromkeys(args.parts))
        if args.parts else pose_data[0][1]
    )

    for pose, available in pose_data:
        require(set(parts).issubset(available),
                "Requested landmark missing")

    start = int(round(args.start_s * fps))

    end = count if args.duration_s is None else (
        start + max(1, int(round(args.duration_s * fps)))
    )

    require(0 <= start < end <= count,
            "Requested interval outside decoded video")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    target = output / "landmarks_cam1_cam2.mp4"

    captures = [
        cv2.VideoCapture(str(path))
        for path in videos
    ]

    writer = None
    visible_counts = [0, 0]

    try:

        require(all(c.isOpened() for c in captures),
                "Cannot open camera videos")

        # Decode sequentially instead of relying on frame seeking.
        for _ in range(start):
            for capture in captures:
                ok, frame = capture.read()
                require(ok and frame is not None,
                        "Video ended before start frame")

        for index in range(start, end):

            views = []

            for camera, capture in enumerate(captures):

                ok, image = capture.read()

                require(ok and image is not None,
                        f"Unexpected video end at frame {index}")

                view, sx, sy = resize_geometry(
                    image, args.view_width
                )

                visible = draw_dots(
                    view,
                    pose_data[camera][0],
                    parts,
                    index,
                    args.pcutoff,
                    args.radius,
                    sx,
                    sy
                )

                visible_counts[camera] += visible

                put_text(
                    view,
                    f"Camera {camera + 1}",
                    (15, 28)
                )

                put_text(
                    view,
                    f"Snapshot {args.snapshot} | "
                    f"p >= {args.pcutoff:.2f} | "
                    f"Frame {index} | {visible} points",
                    (15, 55),
                    0.45
                )

                views.append(view)

            height = max(v.shape[0] for v in views)

            combined = np.hstack([
                pad_height(v, height) for v in views
            ])

            if writer is None:

                writer = cv2.VideoWriter(
                    str(target),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (2 * args.view_width, height)
                )

                require(writer.isOpened(),
                        "Cannot create output video")

            writer.write(combined)

    finally:

        if writer is not None:
            writer.release()

        for capture in captures:
            capture.release()

    # Decode the entire generated video for verification.
    cap = cv2.VideoCapture(str(target))

    written = 0

    try:

        require(cap.isOpened(), "Cannot read output")

        output_fps = cap.get(cv2.CAP_PROP_FPS)

        while True:

            ok, image = cap.read()

            if not ok:
                break

            require(
                image.shape[1] == 2 * args.view_width,
                "Incorrect output width"
            )

            written += 1

    finally:
        cap.release()

    require(written == end - start,
            "Output frame count mismatch")

    require(
        math.isclose(output_fps, fps, rel_tol=1e-6),
        "Incorrect output FPS"
    )

    for path in videos + h5_files:
        require(sha256(path) == input_hashes[str(path)],
                "Input changed during visualization")

    report = {
        "snapshot": args.snapshot,
        "scorer": scorers[0],
        "pcutoff": args.pcutoff,
        "radius": args.radius,
        "parts": parts,
        "start_frame": start,
        "end_frame_exclusive": end,
        "output_frames": written,
        "fps": fps,
        "output_width": 2 * args.view_width,
        "output_height": height,
        "visible_points_per_camera": visible_counts,
        "input_sha256": input_hashes,
        "output_sha256": sha256(target),
        "inputs_unchanged": True,
        "temporal_synchronization_verified": False
    }

    (output / "visualization_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("DLC DOT VIDEO CREATED AND VERIFIED")


if __name__ == "__main__":
    main()
