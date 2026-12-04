#!/usr/bin/env python3

"""Prepare a local DeepLabCut project for cylinder test inference."""

import argparse
import hashlib
import shutil
from pathlib import Path

import yaml


SOURCE = Path(__file__).resolve().parent

MODEL = Path(
    "dlc-models-pytorch/iteration-16/"
    "CylinderBottomUpJan29-trainset90shuffle1"
)

SNAPSHOT = MODEL / "train/snapshot-6200.pt"


def read_yaml(path):
    with path.open() as f:
        return yaml.safe_load(f)


def write_yaml(path, data):
    with path.open("w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def prepare_project(destination, checkpoint):

    destination = destination.expanduser().resolve()
    checkpoint = checkpoint.expanduser().resolve()

    if destination.exists():
        raise FileExistsError(
            f"Destination already exists: {destination}"
        )

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    expected = (SOURCE / "SHA256SUMS").read_text().split()[0]

    if sha256(checkpoint) != expected:
        raise ValueError("Checkpoint checksum mismatch.")

    destination.mkdir(parents=True)

    files = [
        Path("config.yaml"),
        Path("training-datasets/iteration-16/UnaugmentedDataSet_CylinderBottomUpJan29/metadata.yaml"),
        MODEL / "train/pytorch_config.yaml",
        MODEL / "test/pose_cfg.yaml",
    ]

    for relative_path in files:
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / relative_path, target)

    shutil.copy2(checkpoint, destination / SNAPSHOT)

    for folder in ["videos", "labeled-data", "training-datasets"]:
        (destination / folder).mkdir(exist_ok=True)

    # Main project configuration
    config_path = destination / "config.yaml"

    config = read_yaml(config_path)
    config["project_path"] = str(destination)
    config["iteration"] = 16
    config["snapshotindex"] = -1
    config["video_sets"] = {}

    write_yaml(config_path, config)

    # PyTorch configuration
    pt_path = destination / MODEL / "train/pytorch_config.yaml"

    pt_config = read_yaml(pt_path)
    pt_config["metadata"]["project_path"] = str(destination)
    pt_config["metadata"]["pose_config_path"] = str(pt_path)

    pt_config.pop("resume_training_from", None)

    write_yaml(pt_path, pt_config)

    # Test configuration
    pose_path = destination / MODEL / "test/pose_cfg.yaml"

    pose_config = read_yaml(pose_path)
    pose_config["dataset"] = str(destination)

    write_yaml(pose_path, pose_config)

    # Verify the copied checkpoint
    assert sha256(destination / SNAPSHOT) == expected

    print("\nProject prepared successfully.")
    print("Project:", destination)
    print("Config:", config_path)
    print("Snapshot:", destination / SNAPSHOT)
    print("Landmarks:", len(config["bodyparts"]))


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prepare CylinderTest DLC project."
    )

    parser.add_argument(
        "destination",
        type=Path,
        help="Destination directory for the local DLC project."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=SOURCE / SNAPSHOT,
        help="Path to the original snapshot-6200.pt."
    )

    args = parser.parse_args()

    prepare_project(args.destination, args.checkpoint)

