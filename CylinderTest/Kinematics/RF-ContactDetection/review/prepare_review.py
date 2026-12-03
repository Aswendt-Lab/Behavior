#!/usr/bin/env python3
"""Prepare a manual review of RF contact predictions."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import review_helpers as helper
from touch_next_video_6200 import load_pose


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    for name in [
        "camera1-video",
        "camera2-video",
        "camera1-h5",
        "camera2-h5",
        "results",
        "output"
    ]:
        parser.add_argument(
            "--" + name, type=Path, required=True
        )

    args = parser.parse_args()

    results = args.results.resolve()
    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(output)

    metadata = json.loads(
        (results / "run_metadata.json").read_text()
    )

    frames = pd.read_csv(
        results / "touch_frame_predictions.csv"
    )

    videos = [
        args.camera1_video.resolve(),
        args.camera2_video.resolve()
    ]

    poses = [
        args.camera1_h5.resolve(),
        args.camera2_h5.resolve()
    ]

    if videos[0] == videos[1] or poses[0] == poses[1]:
        raise ValueError("Two different camera inputs required.")

    assert [sha256(p) for p in poses] == metadata["pose_sha256"]

    fps = float(metadata["fps"])
    n = len(frames)

    assert n == metadata["frames_analyzed"]
    assert np.array_equal(frames.frame1, np.arange(n))
    assert np.array_equal(frames.frame2, np.arange(n))

    lengths = []

    for i, (video, pose) in enumerate(
        zip(videos, poses), start=1
    ):

        info = helper.video_metadata(video)

        if abs(info["fps"] - fps) > .01:
            raise ValueError("Video frame rate mismatch.")

        loaded = load_pose(pose, info["frames"], helper)
        lengths.append(len(loaded))

        metadata[f"camera{i}_video"] = str(video)
        metadata[f"h5_camera{i}"] = str(pose)
        metadata[f"video_metadata_camera{i}"] = info

    assert min(lengths) == n

    options = argparse.Namespace(
        candidate_half_window_s=.5,
        uncertain_candidates=20,
        rearing_candidates=25,
        random_controls=10,
        rearing_threshold=.18,
        minimum_rearing_frames=5
    )

    candidates = helper.build_review_candidates(
        frames, fps, options
    )

    metadata["review_candidates"] = len(candidates)

    output.mkdir(parents=True, exist_ok=False)

    shutil.copy2(
        results / "touch_frame_predictions.csv",
        output / "touch_frame_predictions.csv"
    )

    candidates.to_csv(
        output / "touch_review.csv", index=False
    )

    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print(candidates.event_type.value_counts())
    print("Total candidates:", len(candidates))
    print("Review directory:", output)


if __name__ == "__main__":
    main()
