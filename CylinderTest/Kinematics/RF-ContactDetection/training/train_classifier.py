#!/usr/bin/env python3
"""Train new forepaw contact classifiers using reviewed DLC6200 recordings."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone

from review_labels import review_to_frame_labels

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "core"))

import touch_pipeline_6200_test as helper


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_pose(path, minimum, maximum):

    raw = pd.read_hdf(path)

    if not 0 < minimum <= len(raw) <= maximum:
        raise ValueError(f"Unexpected pose length: {path}")

    if not np.array_equal(
        raw.index.to_numpy(), np.arange(len(raw))
    ):
        raise ValueError(f"Non-consecutive frames: {path}")

    scorers = helper.h5_scorers(raw)

    if len(scorers) != 1 or not re.search(
        r"snapshot[-_]6200(?:\D|$)", str(scorers[0])
    ):
        raise ValueError(f"Expected Snapshot 6200: {path}")

    return helper.load_pose(
        path, expected_snapshot=None
    ).iloc[:minimum].reset_index(drop=True)


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument(
        "--template",
        type=Path,
        default=ROOT / "models/touch_classifier_snapshot_6200.joblib"
    )

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("Reference scikit-learn version 1.7.2 required.")

    manifest = json.loads(args.manifest.read_text())
    records = manifest["recordings"]

    if not records:
        raise ValueError("No training recordings specified.")

    base = args.manifest.resolve().parent

    def resolve(path):
        return (base / path).resolve()

    ids = [r["id"] for r in records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording identifiers.")

    # Only use trusted local model files.
    template = joblib.load(args.template)

    reference = joblib.load(
        ROOT / "models/touch_classifier_snapshot_6200.joblib"
    )

    if float(template["pcutoff"]) != 0.6:
        raise ValueError("Incompatible feature threshold.")

    if template["feature_columns"] != reference["feature_columns"]:
        raise ValueError("Incompatible feature definitions.")

    blocks = {side: [] for side in ("left", "right")}
    targets = {side: [] for side in blocks}
    weights = {side: [] for side in blocks}

    summary = []
    provenance = []
    exported_labels = []
    seen_inputs = set()

    for record in records:

        recording = str(record["id"])

        # Standard workflow: use a completed review directory.
        if "review_dir" in record:

            run = resolve(record["review_dir"])

            meta = json.loads(
                (run / "run_metadata.json").read_text()
            )

            if meta["snapshot"] != 6200:
                raise ValueError("Snapshot 6200 required.")

            paths = [
                Path(meta[f"h5_camera{i}"])
                for i in (1, 2)
            ]

            n = int(meta["frames_analyzed"])

            maximum = [
                int(meta[f"video_metadata_camera{i}"]["frames"])
                for i in (1, 2)
            ]

            if [sha256(p) for p in paths] != meta["pose_sha256"]:
                raise ValueError("Review pose checksum mismatch.")

            label_path = run / "touch_review.csv"

            review = pd.read_csv(
                label_path, keep_default_na=False
            )

            labels, conversion = review_to_frame_labels(
                review, n, recording
            )

        # Advanced workflow: explicit frame-level labels.
        else:

            paths = [
                resolve(record["camera1"]),
                resolve(record["camera2"])
            ]

            n = int(record["frames_analyzed"])

            maximum = record["expected_frames"]

            label_path = resolve(record["frame_labels"])

            labels = pd.read_csv(label_path)

            conversion = {
                "input_type": "frame_labels",
                "usable_training_frames": len(labels)
            }

        if paths[0].resolve() == paths[1].resolve():
            raise ValueError("Two distinct camera files required.")

        digests = [sha256(p) for p in paths]

        if len(set(digests)) != 2 or seen_inputs.intersection(digests):
            raise ValueError("Duplicate camera inputs.")

        seen_inputs.update(digests)

        poses = [
            read_pose(path, n, int(count))
            for path, count in zip(paths, maximum)
        ]

        if labels.empty:
            raise ValueError("Empty training labels.")

        frame_numbers = pd.to_numeric(
            labels["frame1"], errors="raise"
        ).to_numpy(float)

        if (
            not np.isfinite(frame_numbers).all()
            or not np.equal(frame_numbers, np.floor(frame_numbers)).all()
            or not ((frame_numbers >= 0) & (frame_numbers < n)).all()
            or len(np.unique(frame_numbers)) != len(frame_numbers)
        ):
            raise ValueError("Invalid or duplicated training frames.")

        labels["frame1"] = frame_numbers.astype(int)

        negative_weight = float(
            record.get("negative_weight", 1.0)
        )

        if not np.isfinite(negative_weight) or not 0 < negative_weight <= 1:
            raise ValueError("Invalid negative sample weight.")

        exported = labels.copy()
        exported["recording_id"] = recording

        for side in blocks:

            column = f"{side}_contact"

            if not labels[column].isin(
                ["contact", "no_contact"]
            ).all():
                raise ValueError("Invalid contact labels.")

            features, _ = helper.build_features(*poses, side)

            columns = template["feature_columns"][side]

            X = features.iloc[
                labels.frame1.to_numpy(int)
            ][columns].reset_index(drop=True)

            y = labels[column].eq("contact").astype(int)
            y = y.reset_index(drop=True)

            w = np.where(
                y.to_numpy() == 1, 1.0, negative_weight
            )

            blocks[side].append(X)
            targets[side].append(y)
            weights[side].append(w)

            exported[f"{side}_sample_weight"] = w

            summary.append({
                "recording": recording,
                "paw": side,
                "frames": len(y),
                "contact": int(y.sum()),
                "no_contact": int((y == 0).sum())
            })

        exported_labels.append(exported)

        provenance.append({
            "recording": recording,
            "pose_sha256": digests,
            "label_sha256": sha256(label_path),
            "negative_weight": negative_weight,
            "conversion": conversion
        })

        print(recording, ":", len(labels), "training frames")

    models = {}

    for side in blocks:

        X = pd.concat(blocks[side], ignore_index=True)
        y = pd.concat(targets[side], ignore_index=True)
        w = np.concatenate(weights[side])

        if set(y.unique()) != {0, 1}:
            raise ValueError(
                f"{side}: both contact classes required."
            )

        if not np.isfinite(X.to_numpy(float)).any():
            raise ValueError("No usable input features.")

        model = clone(template["models"][side])

        final_step = model.steps[-1][0]

        print(
            f"Training {side}: {len(y)} frames, "
            f"{int(y.sum())} contact frames",
            flush=True
        )

        model.fit(
            X, y,
            **{f"{final_step}__sample_weight": w}
        )

        models[side] = model

    bundle = {
        "schema_version": 4,
        "snapshot": 6200,
        "dlc_iteration": 16,
        "pcutoff": 0.6,
        "models": models,
        "feature_columns": template["feature_columns"],
        "postprocess": reference["postprocess"],
        "rearing_gate": reference["rearing_gate"]
    }

    args.output.mkdir(parents=True, exist_ok=False)

    destination = (
        args.output / "touch_classifier_snapshot_6200.joblib"
    )

    joblib.dump(bundle, destination, compress=3)

    pd.DataFrame(summary).to_csv(
        args.output / "training_summary.csv", index=False
    )

    pd.concat(exported_labels, ignore_index=True).to_csv(
        args.output / "reviewed_frame_labels.csv", index=False
    )

    (args.output / "training_metadata.json").write_text(
        json.dumps({
            "model_sha256": sha256(destination),
            "template_sha256": sha256(args.template),
            "manifest_sha256": sha256(args.manifest),
            "training_script_sha256": sha256(Path(__file__)),
            "feature_helper_sha256": sha256(Path(helper.__file__)),
            "scikit_learn": sklearn.__version__,
            "recordings": provenance
        }, indent=2) + "\n"
    )

    print("\nTRAINING COMPLETE")
    print("New model:", destination)


if __name__ == "__main__":
    main()
