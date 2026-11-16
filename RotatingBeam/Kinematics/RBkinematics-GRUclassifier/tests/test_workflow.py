"""Analytical and integration checks for corrected kinematics; no study data required."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from rbkinematics.pipeline import (PARTS, BODY, FEATURES, Settings, read_pose, normalize,
                                  inner_angle, step_cycles, traversal, run_extraction, load_settings)
from rbkinematics.classification import validate_partitions, run_classification, predict_features


def synthetic_pose(n=120):
    coords = {"snout": (10, -6), "neck": (8, -5), "upper_back": (6, -5),
              "middle_back": (3, -4), "tailbase": (0, -3), "shoulder_right": (6, -3),
              "elbow_right": (7, -2), "wrist_right": (8, -1), "forepaw_right": (9, 0),
              "forepaw_left": (8, 0), "hip_right": (2, -3), "knee_right": (3, -2),
              "ankle_right": (4, -1), "hindpaw_right": (4, 0), "hindpaw_left": (3, 0)}
    values = {}
    for part in PARTS:
        if part in BODY:
            a, b = coords[part]
            x = 100 + a * 10 + np.arange(n) * 3
            y = np.full(n, 100 + b * 10, dtype=float)
            if part in ("forepaw_right", "hindpaw_right"):
                y += 2 * np.cos(np.arange(n) * 2 * np.pi / 15)
        else:
            x = np.full(n, 0 if "left" in part else 1200)
            y = np.full(n, 100 if "top" in part else 113)
        for name, data in (("x", x), ("y", y), ("likelihood", np.full(n, 0.99))):
            values[("scorer", part, name)] = data
    out = pd.DataFrame(values)
    out.columns.names = ["scorer", "bodyparts", "coords"]
    return out


def feature_table():
    rows = []
    for split in ("train", "validation", "test"):
        for label, value in (("control", 0), ("affected", 10)):
            for animal in range(2):
                for trial in range(2):
                    rows.append({"video_id": f"{split}_{label}_{animal}_{trial}",
                                 "animal_id": f"{split}_{label}_{animal}", "group": label,
                                 "timepoint": "session", "split": split, "status": "ok",
                                 **{name: value + animal * 0.1 + trial * 0.01 for name in FEATURES}})
    return pd.DataFrame(rows)


class GeometryTests(unittest.TestCase):
    def test_inner_angles_and_degenerate_points(self):
        a = np.array([[-1., 0], [1, 0], [0, 0]])
        b = np.zeros((3, 2))
        c = np.array([[1., 0], [0, 1], [1, 0]])
        np.testing.assert_allclose(inner_angle(a, b, c)[:2], [180, 90])
        self.assertTrue(np.isnan(inner_angle(a, b, c)[2]))
        np.testing.assert_allclose(inner_angle(-a, -b, -c)[:2], [180, 90])

    def test_rotated_geometry_and_direction(self):
        pose = synthetic_pose().droplevel(0, axis=1)
        baseline, _ = normalize(pose, Settings())
        theta = 0.12
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        changed = pose.copy()
        for part in PARTS:
            xy = pose[part][["x", "y"]].to_numpy() @ rotation.T + [83, 37]
            changed[(part, "x")] = xy[:, 0]
            changed[(part, "y")] = xy[:, 1]
        transformed, _ = normalize(changed, Settings())
        for part in PARTS:
            np.testing.assert_allclose(transformed[part][["x", "y"]], baseline[part][["x", "y"]], atol=1e-10)
        reverse, _ = normalize(pose, Settings(direction="right_to_left"))
        np.testing.assert_allclose(reverse["snout"].x, 120-baseline["snout"].x)
        pose[("beam_left_top", "likelihood")] = 0.1
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            normalize(pose, Settings())

    def test_cycles_measure_successive_stances_and_skip_long_gaps(self):
        fps = 100
        t = np.arange(500) / fps
        x, y = 2 * t, 0.3 * np.cos(4 * np.pi * t)
        _, rows = step_cycles(x, y, fps, Settings())
        self.assertGreater(len(rows), 5)
        self.assertAlmostEqual(np.median([r["cycle_dur"] for r in rows]), 0.5, places=2)
        self.assertAlmostEqual(np.median([r["stride_len"] for r in rows]), 1.0, places=2)
        y[100:200] = np.nan
        phase, rows = step_cycles(x, y, fps, Settings())
        self.assertTrue(np.isnan(phase[100:200]).all())
        self.assertFalse(any(r["start"] < 100 and r["end"] > 200 for r in rows))

    def test_start_failure_and_bad_configuration(self):
        pose = synthetic_pose().droplevel(0, axis=1)
        pose[("forepaw_right", "y")] = np.nan
        with self.assertRaisesRegex(ValueError, "No valid traversal start"):
            traversal(pose, 30, Settings())
        for settings in (Settings(finish_cm=999), Settings(likelihood_cutoff=2), Settings(cycle_resample_hz=0)):
            with self.assertRaises(ValueError):
                settings.validate()

    def test_end_rules_follow_seconds_and_complete_stop_window(self):
        pose, _ = normalize(synthetic_pose().droplevel(0, axis=1), Settings())
        start, end, reason = traversal(pose, 10, Settings(max_duration_s=1))
        self.assertEqual((start, end, reason), (0, 10, "timeout"))
        static = pose.copy()
        for part in BODY:
            static[(part, "x")] = static[(part, "x")].iloc[0]
        self.assertEqual(traversal(static, 10, Settings(stop_duration_s=0.5)), (0, 0, "stop"))
        invisible = pose.copy()
        invisible.loc[invisible.index[1:], ("snout", "x")] = np.nan
        self.assertEqual(traversal(invisible, 10, Settings(disappear_duration_s=0.3)), (0, 3, "disappear"))

    def test_unknown_config_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.json"
            p.write_text('{"beam_lenght_cm": 120}')
            with self.assertRaisesRegex(ValueError, "Unknown configuration keys"):
                load_settings(p)


class IntegrationTests(unittest.TestCase):
    def test_formats_reordering_batch_failure_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            data = synthetic_pose()
            data.to_csv(p / "a.csv")
            data.iloc[:, ::-1].to_hdf(p / "b.h5", key="df_with_missing")
            a, _ = read_pose(p / "a.csv")
            b, _ = read_pose(p / "b.h5")
            np.testing.assert_allclose(a, b)
            broken = data.copy()
            broken.loc[:, ("scorer", "beam_left_top", "likelihood")] = 0.1
            broken.to_csv(p / "bad.csv")
            pd.DataFrame([{"video_id": name, "dlc_file": file, "fps": 30, "animal_id": "mouse"}
                          for name, file in (("csv", "a.csv"), ("hdf", "b.h5"), ("bad", "bad.csv"))]).to_csv(p / "manifest.csv", index=False)
            self.assertTrue(run_extraction(p / "manifest.csv", None, p / "output"))
            result = pd.read_csv(p / "output/features.csv")
            self.assertEqual(result.status.tolist(), ["ok", "ok", "failed"])
            self.assertEqual(len(FEATURES), 221)
            self.assertTrue(np.isfinite(result.loc[0, FEATURES].to_numpy(dtype=float)).all())
            np.testing.assert_allclose(result.loc[0, FEATURES].to_numpy(dtype=float), result.loc[1, FEATURES].to_numpy(dtype=float), atol=1e-8, equal_nan=True)
            provenance = json.loads((p / "output/provenance.json").read_text())
            self.assertEqual(provenance["version"], "2.0.0")
            self.assertEqual(len(provenance["recordings"]), 3)
            self.assertEqual(len(provenance["manifest_sha256"]), 64)
            with self.assertRaises(FileExistsError):
                run_extraction(p / "manifest.csv", None, p / "output")

    def test_feature_classifier_and_animal_leakage(self):
        df = feature_table()
        validate_partitions(df)
        broken = df.copy()
        broken.loc[broken.split == "test", "animal_id"] = df.animal_id.iloc[0]
        with self.assertRaisesRegex(ValueError, "Animal leakage"):
            validate_partitions(broken)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            df.to_csv(p / "features.csv", index=False)
            run_classification(p / "features.csv", p / "models", ["rf", "svm", "mlp", "perceptron", "logistic", "knn", "radius", "nb"], trees=5)
            report = json.loads((p / "models/metrics.json").read_text())
            self.assertEqual(report["test"]["samples"], 8)
            self.assertEqual(report["test"]["balanced_accuracy"], 1.0)
            predict_features(p / "models/model.joblib", p / "features.csv", p / "predictions.csv")
            self.assertEqual(len(pd.read_csv(p / "predictions.csv")), len(df))


class GRUTests(unittest.TestCase):
    def test_all_batches_and_end_to_end_cpu(self):
        try:
            import torch
            from rbkinematics.gru import run_gru, evaluate, CoordinateGRU, predict_gru
        except ImportError:
            self.skipTest("Optional PyTorch not installed")
        torch.set_num_threads(1)
        model = CoordinateGRU(2, hidden=4)
        ds = torch.utils.data.TensorDataset(torch.zeros(5, 8, 90), torch.tensor([0, 1, 0, 1, 0]))
        prob, truth = evaluate(model, torch.utils.data.DataLoader(ds, batch_size=2), "cpu")
        self.assertEqual(prob.shape, (5, 2))
        self.assertEqual(len(truth), 5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            df = feature_table().groupby(["split", "group"]).head(1).copy()
            df["fps"] = 30
            for number, row in enumerate(df.to_dict("records")):
                folder = p / row["video_id"]
                folder.mkdir()
                data = synthetic_pose(20).droplevel(0, axis=1)
                data.columns = [f"{a}.{b}" for a, b in data.columns]
                data.iloc[:, 0] += number  # distinct recordings for duplicate-trajectory validation
                data.to_csv(folder / "preprocessed_crop.csv", index_label="frame")
            df.to_csv(p / "features.csv", index=False)
            attribution_available = importlib.util.find_spec("captum") is not None
            args = argparse.Namespace(features=p / "features.csv", output=p / "gru", device="cpu",
                                      epochs=1, batch_size=3, seed=42, episode_frames=8,
                                      overlap_frames=4, target_fps=30, attributions=attribution_available)
            run_gru(args)
            report = json.loads((p / "gru/metrics.json").read_text())
            self.assertEqual(report["video_test"]["samples"], 2)
            self.assertEqual(report["window_test"]["samples"], 8)
            self.assertTrue((p / "gru/best.pt").is_file())
            predict_gru(p / "gru/best.pt", p / "features.csv", p / "gru_predictions.csv")
            predictions = pd.read_csv(p / "gru_predictions.csv")
            self.assertEqual(len(predictions), len(df))
            self.assertEqual(set(predictions.status), {"ok"})
            self.assertEqual(set(predictions.windows), {4})
            if attribution_available:
                attributions = pd.read_csv(p / "gru/attributions.csv")
                self.assertEqual(len(attributions), 60)
                self.assertTrue(np.isfinite(attributions.mean_signed_attribution).all())


if __name__ == "__main__":
    unittest.main()
