"""Extend a single-animal DLC PyTorch training dataset."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

os.environ["DLClight"] = "True"
os.environ["MPLBACKEND"] = "Agg"

import cv2
import numpy as np
import pandas as pd
import yaml
import deeplabcut

from deeplabcut.utils import auxiliaryfunctions as af
from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader
from deeplabcut.generate_training_dataset import trainingsetmanipulation as tsm


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frame_key(index):
    value = "/".join(map(str, index)) if isinstance(index, tuple) else str(index)
    value = value.replace("\\", "/")
    parts = value.split("/")
    require(
        len(parts) == 3 and parts[0] == "labeled-data"
        and all(p not in ("", ".", "..") for p in parts),
        f"Invalid image reference: {value}"
    )
    return value


def create_dataset(config, cfg, merged, train, test, net_type):

    def selected_merger(project_cfg, folder):

        require(
            project_cfg["scorer"] == cfg["scorer"],
            "Unexpected scorer"
        )

        result = merged.copy(deep=True)

        target = Path(folder) / f"CollectedData_{cfg['scorer']}"

        result.to_hdf(
            str(target) + ".h5",
            key="df_with_missing",
            mode="w"
        )

        result.to_csv(str(target) + ".csv")

        return result

    original = tsm.merge_annotateddatasets

    tsm.merge_annotateddatasets = selected_merger

    try:
        tsm.create_training_dataset(
            str(config),
            Shuffles=[1],
            trainIndices=[train],
            testIndices=[test],
            engine=deeplabcut.Engine.PYTORCH,
            net_type=net_type,
            userfeedback=False
        )
    finally:
        tsm.merge_annotateddatasets = original


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--new-labels", type=Path,
                        action="append", default=[])
    parser.add_argument("--iteration", type=int, required=True)

    confirmation = parser.add_mutually_exclusive_group(required=True)

    confirmation.add_argument(
        "--confirm-reviewed-training",
        action="store_true"
    )

    confirmation.add_argument(
        "--technical-test-only",
        action="store_true"
    )

    args = parser.parse_args()

    require(
        deeplabcut.__version__.startswith(
            ("3.0.0rc13", "3.0.0rc14")
        ),
        "Unsupported DeepLabCut version"
    )

    config = args.config.resolve()
    cfg = yaml.safe_load(config.read_text())
    project = config.parent

    require(Path(cfg["project_path"]).resolve() == project,
            "Incorrect project path")

    require(not cfg.get("multianimalproject", False),
            "Expected single-animal project")

    require(args.iteration > int(cfg["iteration"]),
            "Use a new iteration number")

    old_dataset = project / af.get_training_set_folder(cfg)

    old = pd.read_hdf(
        old_dataset / f"CollectedData_{cfg['scorer']}.h5"
    )

    require(old.index.is_unique, "Duplicate original images")
    require(old.columns.is_unique, "Duplicate label columns")
    require(old.index.nlevels == 3, "Unexpected image index")

    old_keys = [frame_key(i) for i in old.index]

    split = DLCLoader.load_split(
        cfg, trainset_index=0, shuffle=1
    )

    train = list(split["train"])
    test = list(split["test"])

    require(
        len(train) + len(test) == len(old)
        and set(train) | set(test) == set(range(len(old)))
        and not set(train) & set(test),
        "Invalid original split"
    )

    original_loader = DLCLoader(
        str(config), trainset_index=0, shuffle=1
    )

    require(
        {frame_key(i) for i in original_loader.df_train.index}
        == {old_keys[i] for i in train},
        "Original training split mismatch"
    )

    require(
        {frame_key(i) for i in original_loader.df_test.index}
        == {old_keys[i] for i in test},
        "Original test split mismatch"
    )

    seen_keys = set(old_keys)

    print("Checking original image hashes...", flush=True)

    seen_hashes = {
        sha256(project / key) for key in old_keys
    }

    additions = []
    provenance = []

    for label_file in args.new_labels:

        label_file = label_file.resolve()

        require(
            label_file.is_relative_to(project / "labeled-data"),
            "Annotations must be inside labeled-data"
        )

        if not args.technical_test_only:
            require(
                "TECHNICAL_TEST_ONLY" not in str(label_file),
                "Technical fixtures prohibited in regular training"
            )

        data = pd.read_hdf(label_file)

        require(len(data) > 0, "Empty annotation file")
        require(data.index.is_unique, "Duplicate image indices")
        require(data.columns.is_unique, "Duplicate label columns")
        require(set(data.columns) == set(old.columns),
                "Annotation columns differ from existing model")

        data = data.reindex(columns=old.columns)

        coordinates = data.to_numpy(dtype=float)

        require(not np.isinf(coordinates).any(),
                "Infinite coordinates")

        require(not data.isna().all(axis=1).any(),
                "Empty annotation row")

        for index, row in data.iterrows():

            key = frame_key(index)
            path = project / key

            require(path.parent.resolve() == label_file.parent,
                    "Image belongs to a different annotation folder")

            require(path.resolve().is_relative_to(project),
                    "Image outside project")

            require(key not in seen_keys,
                    f"Image already registered: {key}")

            image = cv2.imread(str(path))

            require(image is not None,
                    f"Cannot decode image: {path}")

            height, width = image.shape[:2]

            for part in cfg["bodyparts"]:

                x = float(row[(cfg["scorer"], part, "x")])
                y = float(row[(cfg["scorer"], part, "y")])

                if np.isnan(x) and np.isnan(y):
                    continue

                require(
                    np.isfinite(x) and np.isfinite(y)
                    and 0 <= x < width and 0 <= y < height,
                    f"Invalid coordinates: {key}, {part}"
                )

            digest = sha256(path)

            require(digest not in seen_hashes,
                    f"Duplicate image content: {key}")

            seen_keys.add(key)
            seen_hashes.add(digest)

        additions.append(data)

        provenance.append({
            "annotation_file": str(label_file.relative_to(project)),
            "sha256": sha256(label_file),
            "images": len(data)
        })

    merged = pd.concat([old] + additions)

    require(merged.index.is_unique, "Merged indices not unique")

    added = len(merged) - len(old)

    train.extend(range(len(old), len(merged)))

    keys = [frame_key(i) for i in merged.index]

    fraction = round(len(train) / len(merged), 2)

    require(0 < fraction < 1, "Invalid training fraction")

    old_model = project / af.get_model_folder(
        cfg["TrainingFraction"][0], 1, cfg,
        engine=deeplabcut.Engine.PYTORCH
    ) / "train/pytorch_config.yaml"

    previous = yaml.safe_load(old_model.read_text())

    require(previous["method"] == "bu",
            "Expected bottom-up model")

    new_cfg = copy.deepcopy(cfg)
    new_cfg["iteration"] = args.iteration
    new_cfg["TrainingFraction"] = [fraction]
    new_cfg["snapshotindex"] = -1

    new_config = project / f"config.iteration{args.iteration}.yaml"

    dataset = project / af.get_training_set_folder(new_cfg)

    model_root = project / "dlc-models-pytorch" / (
        f"iteration-{args.iteration}"
    )

    require(not new_config.exists(), "Config already exists")
    require(not dataset.exists(), "Dataset already exists")
    require(not model_root.exists(), "Model iteration already exists")

    dataset.mkdir(parents=True)

    new_config.write_text(
        yaml.safe_dump(new_cfg, sort_keys=False)
    )

    create_dataset(
        new_config, new_cfg, merged, train, test,
        previous["net_type"]
    )

    model_config = project / af.get_model_folder(
        fraction, 1, new_cfg,
        engine=deeplabcut.Engine.PYTORCH
    ) / "train/pytorch_config.yaml"

    generated = yaml.safe_load(model_config.read_text())

    for key in [
        "bodyparts", "unique_bodyparts",
        "individuals", "with_identity"
    ]:
        require(
            generated["metadata"].get(key)
            == previous["metadata"].get(key),
            f"Incompatible model metadata: {key}"
        )

    updated = copy.deepcopy(previous)

    updated["metadata"] = generated["metadata"]
    updated["train_settings"].pop("weight_init", None)
    updated.pop("resume_training_from", None)
    updated.pop("logger", None)
    updated["runner"]["gpus"] = None

    model_config.write_text(
        yaml.safe_dump(updated, sort_keys=False)
    )

    loader = DLCLoader(
        str(new_config), trainset_index=0, shuffle=1
    )

    require(
        {frame_key(i) for i in loader.df_train.index}
        == {keys[i] for i in train},
        "New training split mismatch"
    )

    require(
        {frame_key(i) for i in loader.df_test.index}
        == {keys[i] for i in test},
        "New test split mismatch"
    )

    report = {
        "source_iteration": cfg["iteration"],
        "new_iteration": args.iteration,
        "original_images": len(old),
        "additional_images": added,
        "total_images": len(merged),
        "training_images": len(train),
        "test_images": len(test),
        "original_split_preserved": True,
        "new_images_training_only": True,
        "architecture_preserved": True,
        "technical_test_only": args.technical_test_only,
        "annotation_sources": provenance
    }

    (dataset / "preparation_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("NEW TRAINING DATASET PREPARED")
    print("Config:", new_config)


if __name__ == "__main__":
    main()
