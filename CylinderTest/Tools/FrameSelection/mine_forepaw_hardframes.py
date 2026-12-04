"""Export difficult forepaw predictions for manual annotation."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FOREPAWS = ["forepaw_left", "forepaw_right"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_split(manifest, video):

    table = pd.read_csv(
        manifest, dtype=str, keep_default_na=False
    )

    columns = {
        "video_path", "animal_id", "recording_id", "split"
    }

    require(columns <= set(table.columns), "Missing manifest columns")

    for column in columns:
        require(table[column].str.strip().ne("").all(),
                f"Empty value: {column}")

    require(set(table.split) <= {"train", "validation", "test"},
            "Invalid dataset split")

    def resolve(value):
        return (manifest.parent / Path(value).expanduser()).resolve()

    table["path"] = table.video_path.map(resolve)

    require(not table.path.duplicated().any(),
            "Duplicate video paths")

    training = table.loc[table.split.eq("train")]
    held_out = table.loc[table.split.ne("train")]

    require(len(training) > 0 and len(held_out) > 0,
            "Register training and held-out videos")

    for column in ["animal_id", "recording_id"]:
        require(
            not set(training[column]) & set(held_out[column]),
            f"Training/validation overlap: {column}"
        )

    require(video in set(training.path),
            "Video is not registered for training")

    digest = sha256(video)

    for path in held_out.path:
        require(sha256(path) != digest,
                "Video content also exists in held-out split")

    return digest


def read_forepaws(path, snapshot):

    table = pd.read_hdf(path)

    require(len(table) > 0, "Empty H5")
    require(isinstance(table.columns, pd.MultiIndex),
            "Expected DLC MultiIndex")

    names = list(table.columns.names)

    require({"scorer", "bodyparts", "coords"} <= set(names),
            "Invalid DLC columns")

    scorers = table.columns.get_level_values("scorer").unique()

    require(
        len(scorers) == 1
        and re.search(
            rf"snapshot[-_]{snapshot}(?:\D|$)", str(scorers[0])
        ),
        "Unexpected DLC snapshot"
    )

    if "individuals" in names:
        require(
            len(table.columns.get_level_values("individuals").unique()) == 1,
            "Expected single-animal predictions"
        )

    require(
        np.array_equal(table.index.to_numpy(), np.arange(len(table))),
        "H5 frame indices must be contiguous and start at zero"
    )

    values = []

    for paw in FOREPAWS:

        coordinates = []

        for coord in ["x", "y", "likelihood"]:

            matches = [
                c for c in table.columns
                if c[names.index("bodyparts")] == paw
                and c[names.index("coords")] == coord
            ]

            require(len(matches) == 1, f"Missing or ambiguous {paw}/{coord}")

            coordinates.append(
                table[matches[0]].to_numpy(dtype=float)
            )

        values.append(np.column_stack(coordinates))

    return np.stack(values, axis=1)


def candidate_scores(pose, p_bound, epsilon):

    likelihood = pose[:, :, 2]
    finite = np.isfinite(likelihood)

    require(
        ((likelihood[finite] >= 0) & (likelihood[finite] <= 1)).all(),
        "Likelihood outside [0,1]"
    )

    missing = ~np.isfinite(pose).all(axis=2)

    minimum = np.where(missing, 0, likelihood).min(axis=1)

    uncertain = missing.any(axis=1) | (minimum < p_bound)

    jumps = np.zeros(len(pose))

    delta = np.diff(pose[:, :, :2], axis=0)

    distance = np.hypot(delta[:, :, 0], delta[:, :, 1])

    distance = np.where(np.isfinite(distance), distance, 0)

    jumps[1:] = distance.max(axis=1)

    return uncertain, minimum, jumps > epsilon, jumps


def select_frames(mask, scores, count, preferred_gap):

    indices = sorted(
        np.flatnonzero(mask),
        key=lambda i: (-float(scores[i]), int(i))
    )

    selected = []
    gap = max(1, preferred_gap)

    while len(selected) < min(count, len(indices)):

        for index in indices:

            if index in selected:
                continue

            if all(abs(index - old) >= gap for old in selected):
                selected.append(int(index))

            if len(selected) == count:
                break

        if gap == 1:
            break

        gap = max(1, gap // 2)

    return sorted(selected)


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--snapshot", type=int, default=6200)
    parser.add_argument("--p-bound", type=float, default=0.6)
    parser.add_argument("--epsilon", type=float, default=25)
    parser.add_argument("--frames-per-method", type=int, default=10)
    parser.add_argument("--min-gap-seconds", type=float, default=0.5)

    parser.add_argument("--confirm-inputs", action="store_true")

    args = parser.parse_args()

    require(args.confirm_inputs,
            "Confirm video/H5 identity and animal-level split assignments")

    require(0 <= args.p_bound <= 1, "Invalid likelihood threshold")
    require(math.isfinite(args.epsilon) and args.epsilon > 0,
            "Invalid jump threshold")
    require(args.frames_per_method > 0, "Invalid frame count")
    require(math.isfinite(args.min_gap_seconds)
            and args.min_gap_seconds >= 0, "Invalid time gap")

    video = args.video.resolve()
    out = args.output.resolve()

    require(not out.exists(), "Output already exists")

    video_hash = check_split(args.split_manifest.resolve(), video)

    pose = read_forepaws(args.h5, args.snapshot)

    cap = cv2.VideoCapture(str(video))

    try:

        require(cap.isOpened(), "Cannot open video")

        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        require(math.isfinite(fps) and fps > 0, "Invalid FPS")
        require(count - len(pose) in (0, 1),
                "Video/H5 frame count mismatch")

        uncertain, likelihood, jump, distance = candidate_scores(
            pose, args.p_bound, args.epsilon
        )

        gap = math.ceil(args.min_gap_seconds * fps)

        a = select_frames(
            uncertain, 1 - likelihood,
            args.frames_per_method, gap
        )

        b = select_frames(
            jump, distance,
            args.frames_per_method, gap
        )

        selected = sorted(set(a) | set(b))

        (out / "images").mkdir(parents=True, exist_ok=False)

        rows = []

        wanted = set(selected)

        for index in range(max(selected, default=-1) + 1):

            require(cap.grab(), f"Video ends before frame {index}")

            if index not in wanted:
                continue

            ok, image = cap.retrieve()

            require(ok and image is not None, "Frame decoding failed")

            path = out / "images" / f"img{index:08d}.png"

            require(cv2.imwrite(str(path), image), "PNG export failed")

            require(
                np.array_equal(cv2.imread(str(path)), image),
                "PNG pixel verification failed"
            )

            rows.append({
                "video_path": str(video),
                "frame_index": index,
                "time_s": index / fps,
                "image_path": str(path),
                "selected_uncertain": index in a,
                "selected_jump": index in b,
                "minimum_likelihood": float(likelihood[index]),
                "maximum_jump_px": float(distance[index]),
                "image_sha256": sha256(path),
                "label_status": "manual_annotation_required"
            })

    finally:
        cap.release()

    columns = [
        "video_path", "frame_index", "time_s", "image_path",
        "selected_uncertain", "selected_jump", "minimum_likelihood",
        "maximum_jump_px", "image_sha256", "label_status"
    ]

    pd.DataFrame(rows, columns=columns).to_csv(
        out / "hardframes.csv", index=False
    )

    report = {
        "snapshot": args.snapshot,
        "video_sha256": video_hash,
        "h5_sha256": sha256(args.h5),
        "split_manifest_sha256": sha256(args.split_manifest),
        "p_bound": args.p_bound,
        "epsilon_px": args.epsilon,
        "uncertain_candidates": int(uncertain.sum()),
        "jump_candidates": int(jump.sum()),
        "selected_uncertain": len(a),
        "selected_jump": len(b),
        "unique_exported_images": len(rows),
        "selection_policy": "severity_and_temporal_spacing_v1",
        "manual_annotation_required": True
    }

    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("HARD FRAME MINING COMPLETED")


if __name__ == "__main__":
    main()
