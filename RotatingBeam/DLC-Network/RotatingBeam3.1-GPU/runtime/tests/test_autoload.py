"""Regress ordinary DLC imports and project-field validation.

SPDX-License-Identifier: LGPL-3.0-only.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import json
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_dlc import prepare_project, model_folder


class AutoloadTests(unittest.TestCase):
    def test_project_routes_to_declared_shuffle_and_rejects_mismatch(self):
        cfg = {"Task": "RotatingBeamGPU", "date": "Nov16", "iteration": 0,
               "TrainingFraction": [.95], "default_shuffle": 9, "source_model": {"shuffle": 9}}
        self.assertEqual(model_folder(cfg).name, "RotatingBeamGPUNov16-trainset95shuffle9")
        cfg["source_model"]["shuffle"] = 7
        with self.assertRaisesRegex(ValueError, "provenance disagree"):
            model_folder(cfg)

    @unittest.skipUnless(importlib.util.find_spec("deeplabcut"), "DeepLabCut not installed")
    def test_fresh_dlc_import_registers_adapter_lazily(self):
        runtime = str(Path(__file__).resolve().parents[1])
        code = "\n".join([
            "import sys",
            f"sys.path.insert(0, {runtime!r})",
            "assert 'deeplabcut' not in sys.modules",
            "from rotatingbeam_dlc_autoload import install",
            "install(); install()",
            "assert 'deeplabcut' not in sys.modules",
            "import deeplabcut",
            "from deeplabcut.pose_estimation_pytorch.models.backbones import BACKBONES",
            "from deeplabcut.pose_estimation_pytorch.models.heads import HEADS",
            "from deeplabcut.pose_estimation_pytorch.models.predictors import PREDICTORS",
            "assert BACKBONES.get('RotatingBeamTFGraph') is not None",
            "assert HEADS.get('RotatingBeamOutput') is not None",
            "assert PREDICTORS.get('RotatingBeamPredictor') is not None",
        ])
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_empty_project_date_is_rejected_before_dlc_path_building(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.yaml").write_text("Task: RotatingBeamGPU\nscorer: Behavior\ndate:\nengine: pytorch\n")
            with self.assertRaisesRegex(ValueError, "empty date"):
                prepare_project(root, device="cpu")

    def test_renamed_old_snapshot_cannot_impersonate_default_shuffle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"Task": "RotatingBeamGPU", "scorer": "Behavior", "date": "Nov16",
                   "iteration": 0, "TrainingFraction": [.95], "engine": "pytorch",
                   "default_shuffle": 9, "bodyparts": ["snout"],
                   "source_model": {"shuffle": 9, "iterations": 150000}}
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            train = root / model_folder(cfg) / "train"
            train.mkdir(parents=True)
            (train / "pytorch_config.yaml").write_text(yaml.safe_dump({"metadata": {"bodyparts": ["snout"]}}))
            (train / "snapshot-000.pt").touch()
            (train / "snapshot-000.json").write_text(json.dumps({"shuffle": 7, "iterations": 175000, "bodyparts": ["snout"]}))
            with self.assertRaisesRegex(ValueError, "snapshot provenance disagrees"):
                prepare_project(root, device="cpu")
