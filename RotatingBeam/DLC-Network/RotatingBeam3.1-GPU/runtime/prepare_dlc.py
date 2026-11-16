"""Resolve checkout paths and GPU selection for the included DLC project.

SPDX-License-Identifier: LGPL-3.0-only. See NOTICE.md.
"""
from pathlib import Path
import json

import yaml

from infer import select_device


def model_folder(cfg):
    """Resolve the declared source shuffle instead of hard-coding a historical model."""
    shuffle = cfg.get("default_shuffle", cfg.get("source_model", {}).get("shuffle"))
    if type(shuffle) is not int or shuffle < 1:
        raise ValueError("Project must declare a positive integer default_shuffle")
    fractions = cfg.get("TrainingFraction", [])
    if len(fractions) != 1 or not 0 < fractions[0] <= 1:
        raise ValueError("Expected one valid TrainingFraction")
    if cfg.get("source_model", {}).get("shuffle") != shuffle:
        raise ValueError("Default shuffle and source-model provenance disagree")
    name = f"{cfg['Task']}{cfg['date']}-trainset{int(fractions[0] * 100)}shuffle{shuffle}"
    return Path("dlc-models-pytorch") / f"iteration-{cfg['iteration']}" / name


def prepare_project(project=None, device="auto"):
    project = Path(project or Path(__file__).resolve().parents[1]).resolve()
    config = project / "config.yaml"
    cfg = yaml.safe_load(config.read_text())
    if not isinstance(cfg, dict):
        raise ValueError("Project config.yaml must contain a DLC project mapping")
    for field in ("Task", "scorer", "date"):
        if not isinstance(cfg.get(field), str) or not cfg[field].strip():
            raise ValueError(f"DLC config.yaml has an empty {field}; restore the included GPU project config")
    if cfg.get("Task") != "RotatingBeamGPU" or cfg.get("engine") != "pytorch":
        raise ValueError("Expected the included RotatingBeamGPU PyTorch project")
    selected = str(select_device(device))
    relative = model_folder(cfg)
    pose_path = project / relative / "train/pytorch_config.yaml"
    pose = yaml.safe_load(pose_path.read_text())
    if pose["metadata"]["bodyparts"] != cfg["bodyparts"]:
        raise ValueError("Project and snapshot landmark order disagree")
    if not (pose_path.parent / "snapshot-000.pt").is_file():
        raise FileNotFoundError("The packaged native DLC snapshot is missing")
    metadata = json.loads((pose_path.parent / "snapshot-000.json").read_text())
    if (metadata.get("shuffle") != cfg["default_shuffle"]
            or metadata.get("iterations") != cfg["source_model"]["iterations"]
            or metadata.get("bodyparts") != cfg["bodyparts"]):
        raise ValueError("Packaged snapshot provenance disagrees with the project configuration")
    cfg["project_path"] = str(project)
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    pose["device"] = selected  # Resolve here, preventing DLC's own silent CPU fallback.
    pose["metadata"]["project_path"] = str(project)
    pose["metadata"]["pose_config_path"] = str(pose_path)
    pose_path.write_text(yaml.safe_dump(pose, sort_keys=False))
    return config
