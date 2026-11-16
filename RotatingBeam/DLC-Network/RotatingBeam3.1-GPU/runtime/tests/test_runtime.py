"""Critical layout, decoding, precision, and comparison regression checks."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from model import Head, OriginalResNet50, decode, stable_sigmoid
from compare import compare
from infer import select_device, resolve_options


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_tf_transpose_same_alignment(self):
        head = Head(1, "test")
        with torch.no_grad():
            head.conv.weight.zero_()
            head.conv.bias.zero_()
            head.conv.weight[0, 0] = torch.arange(1, 10).reshape(3, 3)
        x = torch.zeros(1, 2048, 2, 2)
        x[0, 0, 0, 0] = 1
        y = head(x).detach().numpy()[0, 0]
        expected = np.zeros((4, 4))
        expected[:3, :3] = np.arange(1, 10).reshape(3, 3)
        np.testing.assert_equal(y, expected)

    def test_stride_dilation_and_odd_even_shapes(self):
        model = OriginalResNet50(joints=2).eval()
        self.assertEqual([u.stride for u in model.units], [1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(model.units[-1].conv2.conv.dilation, (2, 2))
        with torch.inference_mode():
            for h, w in ((95, 129), (96, 130), (97, 131)):
                p, l = model(torch.zeros(1, 3, h, w))
                self.assertEqual(p.shape, (1, 2, 2*((h+15)//16), 2*((w+15)//16)))
                self.assertEqual(l.shape[1], 4)
                self.assertTrue(torch.isfinite(p).all())
        self.assertFalse(model.root.bn.training)

    def test_original_xy_location_refinement_order(self):
        p = torch.zeros(1, 2, 2, 3)
        p[0, 0, 1, 2] = .99
        p[0, 1, 0, 0] = .8
        l = torch.zeros(1, 4, 2, 3)
        l[0, 0, 1, 2], l[0, 1, 1, 2] = .5, -.25
        l[0, 2, 0, 0], l[0, 3, 0, 0] = 1, -2
        np.testing.assert_allclose(decode(p, l, std=2).numpy()[0], [[21, 11.5, .99], [6, 0, .8]], atol=1e-6)

    def test_positive_sigmoid_does_not_tie_observed_peaks(self):
        logits = torch.tensor([11.45474624633789, 11.4583740234375])
        values = stable_sigmoid(logits)
        self.assertGreater(float(values[1]), float(values[0]))
        np.testing.assert_allclose(values.numpy(), torch.sigmoid(logits.double()).float().numpy(), atol=6e-8, rtol=0)

    def test_no_implicit_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False), patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "no implicit CPU fallback"):
                select_device("auto")
            self.assertEqual(select_device("cpu").type, "cpu")

    def test_config_relative_weights_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.yaml"
            config.write_text("weights: snapshot.pt\ndevice: auto\nbatch_size: 8\nlabeled: true\n")
            options = resolve_options(config, device="cpu", labeled=False)
            self.assertEqual(options["weights"], config.resolve().parent / "snapshot.pt")
            self.assertEqual(options["device"], "cpu")
            self.assertEqual(options["batch_size"], 8)
            self.assertFalse(options["labeled"])
            override = Path("other.pt")
            self.assertEqual(resolve_options(config, weights=override)["weights"], override)

    def test_config_rejects_dlc_project_or_invalid_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.yaml"
            for text in ("Task: RotatingBeam3.1\n", "weights: x.pt\nbatch_size: 0\n",
                         "weights: x.pt\ndevice: typo\n", "weights: x.pt\nlabeled: wrong\n"):
                config.write_text(text)
                with self.assertRaises(ValueError):
                    resolve_options(config)

    def test_comparison_rejects_drift_and_misalignment(self):
        columns = pd.MultiIndex.from_product([["scorer"], ["beam_left_top"], ["x", "y", "likelihood"]])
        a = pd.DataFrame([[10., 20., .99], [11., 20., .99]], columns=columns)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a.to_csv(root / "a.csv")
            b = a.copy()
            b.iloc[:, 0] += .05
            b.to_csv(root / "b.csv")
            self.assertTrue(compare(root / "a.csv", root / "b.csv")["passed"])
            b.iloc[:, 0] += 1
            b.to_csv(root / "b.csv")
            self.assertFalse(compare(root / "a.csv", root / "b.csv")["passed"])
            b.index = [1, 2]
            b.to_csv(root / "b.csv")
            with self.assertRaisesRegex(ValueError, "Frame indices"):
                compare(root / "a.csv", root / "b.csv")


if __name__ == "__main__":
    unittest.main()
