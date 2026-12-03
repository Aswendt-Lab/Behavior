from __future__ import annotations

import argparse

from collections import Counter

import csv

from dataclasses import dataclass

import hashlib

import json

import math

from pathlib import Path

import random

import re

import sys

import tempfile

def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

def boolean(value):
    value = str(value).strip().lower()
    if value in ('true', '1', '1.0'):
        return True
    if value in ('false', '0', '0.0'):
        return False
    raise ValueError(f'Unerwarteter Wahrheitswert: {value!r}')

def nonnegative_integer(value):
    number = float(value)
    if not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError(f'Ungültiger Frameindex: {value!r}')
    return int(number)

@dataclass(frozen=True)
class Candidate:
    frame1: int
    frame2: int
    event: int
    tier: int
    probability: float
    values: dict

def choose_candidates(candidates, count, preferred_gap, seed):
    """Prefer evidence tiers; spread across events/time, relax gap only as needed."""
    # A preferred time gap must not force a weaker evidence tier when enough
    # distinct candidates with stronger evidence exist. First determine the
    # strongest cumulative pool that can meet the requested count.
    target = min(count, len(candidates))
    for maximum_tier in TIERS:
        pool = [candidate for candidate in candidates if candidate.tier <= maximum_tier]
        if len(pool) >= target:
            break
    candidates = pool
    rng = random.Random(seed)
    tie_breaks = {item.frame1: rng.random() for item in candidates}
    selected, selected_frames, events = [], set(), Counter()
    gap = max(1, int(preferred_gap))
    while len(selected) < target:
        for tier in TIERS:
            while len(selected) < count:
                valid = []
                for candidate in candidates:
                    if candidate.tier != tier or candidate.frame1 in selected_frames:
                        continue
                    distance = min((abs(candidate.frame1 - old.frame1) for old, _ in selected),
                                   default=math.inf)
                    if distance >= gap:
                        valid.append((candidate, distance))
                if not valid:
                    break
                candidate, _ = max(valid, key=lambda item: (
                    -events[item[0].event], item[1], item[0].probability,
                    tie_breaks[item[0].frame1]))
                selected.append((candidate, gap))
                selected_frames.add(candidate.frame1)
                events[candidate.event] += 1
        if gap == 1:
            break
        gap = max(1, gap // 2)
    return sorted(selected, key=lambda item: item[0].frame1)

def export_video(video, frames, destination, cv2):
    """Sequential decode preserves the original integer frame indices."""
    if not frames:
        return {}
    wanted, paths = set(frames), {}
    if len(wanted) != len(frames):
        raise ValueError('Doppelte ausgewählte Frameindizes.')
    print(f'  Exportiere {len(wanted)} Originalframes: {video.name}', flush=True)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f'Video lässt sich nicht öffnen: {video}')
        for frame in range(max(wanted) + 1):
            if not cap.grab():
                raise ValueError(f'{video.name}: Dekodierung bricht vor Frame {frame} ab.')
            if frame not in wanted:
                continue
            ok, image = cap.retrieve()
            if not ok or image is None:
                raise ValueError(f'{video.name}: Frame {frame} nicht lesbar.')
            path = destination / f'{video.stem}__img{frame:08d}.png'
            if not cv2.imwrite(str(path), image):
                raise OSError(f'PNG konnte nicht gespeichert werden: {path}')
            verified = cv2.imread(str(path))
            if verified is None or verified.shape != image.shape or (verified != image).any():
                raise OSError(f'PNG-Prüfung fehlgeschlagen: {path}')
            paths[frame] = path
    finally:
        cap.release()
    return paths

import pandas as pd
import cv2

TIERS = {
    1: "rf_v4_gated_contact_raw_roi_rearing",
    2: "rf_v4_model_contact_raw_roi",
    3: "rf_v4_model_contact_rearing",
    4: "rf_v4_model_contact_only"
}


def main():

    parser = argparse.ArgumentParser(
        description="Select paired validation images from RF V4 predictions"
    )

    parser.add_argument("--camera1-video", type=Path, required=True)
    parser.add_argument("--camera2-video", type=Path, required=True)
    parser.add_argument("--camera1-h5", type=Path, required=True)
    parser.add_argument("--camera2-h5", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--frames-per-video", type=int, default=20)
    parser.add_argument("--min-gap-seconds", type=float, default=1.0)
    parser.add_argument("--rearing-threshold", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--confirm-pair",
        action="store_true",
        help="Confirm video/H5 identity and synchronized camera assignment"
    )

    args = parser.parse_args()

    assert args.confirm_pair, "Confirm video identity and synchronization"
    assert args.frames_per_video > 0
    assert math.isfinite(args.min_gap_seconds)
    assert args.min_gap_seconds >= 0
    assert math.isfinite(args.rearing_threshold)
    assert args.rearing_threshold >= 0

    out = args.output.resolve()
    assert not out.exists(), "Output already exists"

    metadata_path = args.results / "run_metadata.json"
    predictions_path = args.results / "touch_frame_predictions.csv"

    metadata = json.loads(metadata_path.read_text())

    assert metadata["snapshot"] == 6200
    assert metadata["dlc_iteration"] == 16
    assert metadata["assumed_camera_offset_frames"] == 0

    videos = [
        args.camera1_video.resolve(),
        args.camera2_video.resolve()
    ]

    poses = [
        args.camera1_h5.resolve(),
        args.camera2_h5.resolve()
    ]

    assert videos[0] != videos[1]
    assert poses[0] != poses[1]

    assert [sha256(p) for p in poses] == metadata["pose_sha256"]

    fps = float(metadata["fps"])
    n = int(metadata["frames_analyzed"])

    assert math.isfinite(fps) and fps > 0
    assert n > 0

    for video, pose in zip(videos, poses):

        cap = cv2.VideoCapture(str(video))

        try:
            assert cap.isOpened(), f"Cannot open: {video}"

            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)

            assert abs(video_fps - fps) <= 0.01
            assert n <= count <= n + 1
            assert n <= len(pd.read_hdf(pose)) <= count

        finally:
            cap.release()

    df = pd.read_csv(predictions_path)

    assert len(df) == n
    assert df.frame1.tolist() == list(range(n))
    assert df.frame2.tolist() == list(range(n))

    candidates = []
    previous_touch = False
    event = 0

    for row in df.to_dict("records"):

        touch = (
            boolean(row["predicted_left_model"])
            or boolean(row["predicted_right_model"])
        )

        raw_roi = (
            boolean(row["rearing_roi_left_raw"])
            or boolean(row["rearing_roi_right_raw"])
        )

        gated = (
            boolean(row["predicted_left_rearing_gated"])
            or boolean(row["predicted_right_rearing_gated"])
        )

        score = float(row["rearing_score"])
        rearing = math.isfinite(score) and score >= args.rearing_threshold

        probabilities = [
            float(row["probability_left"]),
            float(row["probability_right"])
        ]

        assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)

        if touch:

            if not previous_touch:
                event += 1

            if gated and raw_roi and rearing:
                tier = 1
            elif raw_roi:
                tier = 2
            elif rearing:
                tier = 3
            else:
                tier = 4

            candidates.append(Candidate(
                int(row["frame1"]), int(row["frame2"]),
                event, tier, max(probabilities), row
            ))

        previous_touch = touch

    seed = int.from_bytes(
        hashlib.sha256(
            f"{args.seed}:{args.pair_id}".encode()
        ).digest()[:8], "big"
    )

    selected = choose_candidates(
        candidates,
        args.frames_per_video,
        math.ceil(args.min_gap_seconds * fps),
        seed
    )

    out.mkdir(parents=True, exist_ok=False)

    rows = []

    for camera, video in enumerate(videos, 1):

        folder = out / "frames" / f"camera{camera}"
        folder.mkdir(parents=True)

        indices = [
            getattr(item, f"frame{camera}")
            for item, _ in selected
        ]

        images = export_video(video, indices, folder, cv2)

        for item, gap in selected:

            index = getattr(item, f"frame{camera}")

            rows.append({
                "pair_id": args.pair_id,
                "camera": camera,
                "video_path": str(video),
                "frame_index": index,
                "paired_frame_index": getattr(item, f"frame{3-camera}"),
                "image_path": str(images[index]),
                "time_s": index / fps,
                "selection_tier": item.tier,
                "selection_reason": TIERS[item.tier],
                "event_id": item.event,
                "gap_at_selection_frames": gap,
                "probability_left": item.values["probability_left"],
                "probability_right": item.values["probability_right"],
                "rearing_score": item.values["rearing_score"],
                "label_source": "model_candidate_not_human_confirmed"
            })

    columns = [
        "pair_id", "camera", "video_path", "frame_index",
        "paired_frame_index", "image_path", "time_s",
        "selection_tier", "selection_reason", "event_id",
        "gap_at_selection_frames", "probability_left",
        "probability_right", "rearing_score", "label_source"
    ]

    pd.DataFrame(rows, columns=columns).to_csv(
        out / "selected_frames.csv", index=False
    )

    counts = Counter(item.tier for item, _ in selected)

    report = {
        "selection_policy": "rf_v4_v1",
        "requested_frames_per_camera": args.frames_per_video,
        "selected_frames_per_camera": len(selected),
        "available_candidates": len(candidates),
        "exported_images": len(rows),
        "rearing_threshold": args.rearing_threshold,
        "preferred_gap_seconds": args.min_gap_seconds,
        "seed": args.seed,
        "tiers": dict(counts),
        "events_represented": len({item.event for item, _ in selected}),
        "predictions_sha256": sha256(predictions_path),
        "metadata_sha256": sha256(metadata_path),
        "video_sha256": [sha256(p) for p in videos],
        "pose_sha256": metadata["pose_sha256"],
        "touch_model_sha256": metadata["touch_model_sha256"],
        "human_confirmed_labels": False,
        "camera_sync_independently_verified": False
    }

    (out / "selection_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("FRAME SELECTION COMPLETED")
    print("Output:", out)

    if len(selected) != args.frames_per_video:
        print("Warning: insufficient contact candidates.")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
