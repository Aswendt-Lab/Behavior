"""Native DLC preprocessing, snapshot loading, and predictor integration.

SPDX-License-Identifier: LGPL-3.0-only.
"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml

from model import OriginalResNet50, decode
from prepare_dlc import model_folder


@unittest.skipUnless(importlib.util.find_spec("deeplabcut"), "DeepLabCut not installed")
class DLCIntegrationTests(unittest.TestCase):
    def test_native_forward_enforces_cuda_precision_in_analysis_process(self):
        import dlc_adapter
        from deeplabcut.pose_estimation_pytorch.models.backbones import BACKBONES

        class CUDAInputProxy:
            is_cuda = True

            def float(self):
                return torch.zeros(1, 3, 32, 32)

        graph = BACKBONES.build({"type": "RotatingBeamTFGraph"})
        graph.eval()  # DLC's BaseBackbone.train() does not return self in rc6.
        with patch("infer.select_device") as configure, torch.inference_mode():
            graph(CUDAInputProxy())
        configure.assert_called_once_with("cuda")

    def test_dlc_preprocessing_and_predictions_preserve_original_graph(self):
        import dlc_adapter
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner

        torch.set_num_threads(2)
        project = Path(__file__).resolve().parents[2]
        cfg = yaml.safe_load((project / "config.yaml").read_text())
        train = project / model_folder(cfg) / "train"
        config = yaml.safe_load((train / "pytorch_config.yaml").read_text())
        runner = get_pose_inference_runner(deepcopy(config), train / "snapshot-000.pt",
                                           device="cpu", batch_size=1)
        artifact = torch.load(train / "snapshot-000.pt", map_location="cpu", weights_only=True)
        original = OriginalResNet50().eval()
        prefix = "backbone.network."
        original.load_state_dict({k[len(prefix):]: v for k, v in artifact["model"].items()}, strict=True)
        for height, width in ((95, 129), (96, 130)):
            image = np.random.default_rng(42).integers(0, 256, (height, width, 3), dtype=np.uint8)
            with torch.inference_mode():
                probs, offsets = original(torch.from_numpy(image).permute(2, 0, 1)[None].float())
                expected = decode(probs, offsets).numpy()
                actual = runner.inference([image])[0]["bodyparts"]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
