"""Coordinate GRU with animal-separated windows. SPDX-License-Identifier: CC-BY-NC-SA-4.0."""
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from . import __version__
from .classification import metrics, validate_partitions
from .pipeline import BODY, checksum


class CoordinateGRU(nn.Module):
    def __init__(self, classes, hidden=128):
        super().__init__()
        self.rnn = nn.GRU(len(BODY) * 2 * 3, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 10), nn.Linear(10, classes))

    def forward(self, x):
        _, h = self.rnn(x)
        return self.head(torch.cat([h[-2], h[-1]], dim=1))


def encode(values, mean, scale):
    xy = (values[..., :2] - mean) / scale
    likelihood = values[..., 2]
    bands = np.where(likelihood < 0.6, 0, np.where(likelihood < 0.8, 1, 2))
    quality = np.eye(3, dtype=np.float32)[bands]
    return (xy[..., None] * quality[..., None, :]).reshape(*values.shape[:-2], len(BODY) * 6).astype(np.float32)


def prepare_windows(features, episode_frames, overlap_frames, target_fps=None):
    if episode_frames < 2 or not 0 <= overlap_frames < episode_frames:
        raise ValueError("Require episode_frames >= 2 and 0 <= overlap_frames < episode_frames")
    features = Path(features).resolve()
    df = pd.read_csv(features, dtype={"animal_id": str, "video_id": str})
    validate_partitions(df)
    fps_values = pd.to_numeric(df.fps, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(fps_values).all() or (fps_values <= 0).any():
        raise ValueError("Invalid recording FPS")
    target_fps = float(target_fps if target_fps is not None else df.loc[df.split == "train", "fps"].max())
    if not np.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("Target FPS must be positive")
    sequences = []
    columns = [f"{part}.{coordinate}" for part in BODY for coordinate in ("x", "y", "likelihood")]
    for row in df.to_dict("records"):
        if not isinstance(row["video_id"], str) or Path(row["video_id"]).name != row["video_id"]:
            raise ValueError("Invalid video_id")
        path = features.parent / row["video_id"] / "preprocessed_crop.csv"
        data = pd.read_csv(path)
        if not set(columns).issubset(data):
            raise ValueError(f"Missing named body-part columns: {path}")
        values = data[columns].to_numpy(dtype=float).reshape(len(data), len(BODY), 3)
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"GRU requires finite unfiltered trajectories with >=2 frames: {path}")
        if ((values[..., 2] < 0) | (values[..., 2] > 1)).any():
            raise ValueError(f"Invalid likelihood in {path}")
        frames = pd.to_numeric(data.frame, errors="raise").to_numpy(dtype=float)
        if not np.equal(np.diff(frames), 1).all():
            raise ValueError(f"Nonconsecutive frame indices in {path}")
        t = np.arange(len(values)) / float(row["fps"])
        grid = np.arange(int(np.floor(t[-1] * target_fps)) + 1) / target_fps
        # Linear interpolation avoids cubic overshoot in coordinates and likelihoods.
        resampled = np.stack([np.interp(grid, t, values.reshape(len(values), -1)[:, col])
                              for col in range(len(BODY) * 3)], axis=-1).reshape(len(grid), len(BODY), 3)
        sequences.append((row, resampled, frames[0], checksum(path)))
    train_frames = [v[..., :2] for r, v, _, _ in sequences if r["split"] == "train"]
    values = np.concatenate(train_frames)
    mean, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale < 1e-8] = 1
    labels = sorted(df.group.unique())
    windows, metadata, skipped = [], [], []
    for row, values, start_frame, digest in sequences:
        starts = range(0, len(values) - episode_frames + 1, episode_frames - overlap_frames)
        if len(starts) == 0:
            skipped.append(row["video_id"])
        for start in starts:
            windows.append(encode(values[start:start+episode_frames], mean, scale))
            metadata.append({"video_id": row["video_id"], "animal_id": row["animal_id"],
                             "group": row["group"], "split": row["split"],
                             "start_time_s": float(start_frame / row["fps"] + start/target_fps),
                             "trajectory_sha256": digest})
    if not windows:
        raise ValueError("No complete episodes; shorten --episode-frames or supply longer recordings")
    meta = pd.DataFrame(metadata)
    for split in ("train", "validation", "test"):
        if set(meta.loc[meta.split == split, "group"]) != set(labels):
            raise ValueError(f"No usable windows for every class in {split}; skipped videos: {skipped}")
    # Identical trajectories assigned different animal IDs must not cross partitions.
    if meta.groupby("trajectory_sha256").split.nunique().max() > 1:
        raise ValueError("Duplicate trajectories occur in different partitions")
    return np.stack(windows), meta, labels, mean, scale, target_fps, skipped


def evaluate(model, loader, device):
    """Visit all test batches, including the final partial batch."""
    model.eval()
    all_prob, all_truth = [], []
    with torch.no_grad():
        for x, y in loader:
            all_prob.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            all_truth.append(y.numpy())
    return np.concatenate(all_prob), np.concatenate(all_truth)


def predict_gru(model_path, features_path, output, device="cpu"):
    """Apply a saved GRU to extraction outputs, without fitting or requiring labels."""
    if Path(output).exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint["schema_version"] != __version__ or checkpoint["bodyparts"] != list(BODY):
        raise ValueError("GRU schema/landmarks differ from this implementation")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    features_path = Path(features_path).resolve()
    rows = pd.read_csv(features_path, dtype={"animal_id": str, "video_id": str})
    if "status" not in rows or (rows.status != "ok").any():
        raise ValueError("Only successfully extracted recordings can be predicted")
    model = CoordinateGRU(len(checkpoint["labels"])).to(device)
    model.load_state_dict(checkpoint["model"])
    mean, scale = checkpoint["mean"].numpy(), checkpoint["scale"].numpy()
    length, target_fps = checkpoint["episode_frames"], checkpoint["target_fps"]
    # Use the trained overlap if available; older checkpoints default to no overlap.
    overlap = checkpoint.get("overlap_frames", 0)
    columns = [f"{p}.{c}" for p in BODY for c in ("x", "y", "likelihood")]
    results = []
    for row in rows.to_dict("records"):
        video_id = str(row["video_id"])
        if Path(video_id).name != video_id:
            raise ValueError("Invalid video_id")
        data = pd.read_csv(features_path.parent / video_id / "preprocessed_crop.csv")
        values = data[columns].to_numpy(dtype=float).reshape(len(data), len(BODY), 3)
        if len(values) < 2 or not np.isfinite(values).all() or not np.isfinite(row["fps"]) or row["fps"] <= 0:
            raise ValueError(f"Invalid trajectory or FPS for {video_id}")
        if ((values[..., 2] < 0) | (values[..., 2] > 1)).any():
            raise ValueError(f"Invalid likelihood for {video_id}")
        frames = pd.to_numeric(data.frame, errors="raise").to_numpy(dtype=float)
        if not np.equal(np.diff(frames), 1).all():
            raise ValueError(f"Nonconsecutive frames for {video_id}")
        t = np.arange(len(values)) / row["fps"]
        grid = np.arange(int(np.floor(t[-1] * target_fps)) + 1) / target_fps
        resampled = np.stack([np.interp(grid, t, values.reshape(len(values), -1)[:, col])
                              for col in range(len(BODY)*3)], axis=-1).reshape(len(grid), len(BODY), 3)
        windows = [encode(resampled[start:start+length], mean, scale)
                   for start in range(0, len(resampled)-length+1, length-overlap)]
        prediction = ""
        if windows:
            ds = TensorDataset(torch.from_numpy(np.stack(windows)), torch.zeros(len(windows), dtype=torch.long))
            probabilities, _ = evaluate(model, DataLoader(ds, batch_size=128, drop_last=False), device)
            prediction = checkpoint["labels"][int(probabilities.mean(axis=0).argmax())]
        results.append({"video_id": video_id, "animal_id": row["animal_id"],
                        "prediction": prediction, "windows": len(windows),
                        "status": "ok" if windows else "too_short"})
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output, index=False)


def run_gru(args):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable in this process")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable in this process")
    if args.attributions:
        from captum.attr import IntegratedGradients
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    x, meta, labels, mean, scale, target_fps, skipped = prepare_windows(
        args.features, args.episode_frames, args.overlap_frames, args.target_fps)
    y = np.array([labels.index(label) for label in meta.group], dtype=np.int64)
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    meta.to_csv(output / "episodes.csv", index=False)
    masks = {s: (meta.split == s).to_numpy() for s in ("train", "validation", "test")}
    datasets = {s: TensorDataset(torch.from_numpy(x[m]), torch.from_numpy(y[m])) for s, m in masks.items()}
    counts = np.bincount(y[masks["train"]], minlength=len(labels))
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(torch.from_numpy(1.0 / counts[y[masks["train"]]]),
                                    len(datasets["train"]), replacement=True, generator=generator)
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, num_workers=0,
                            sampler=sampler if s == "train" else None, drop_last=False)
               for s, ds in datasets.items()}
    device = torch.device(args.device)
    model = CoordinateGRU(len(labels)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-6)
    history, best = [], -1.0
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n = 0.0, 0
        for batch, target in loaders["train"]:
            optimizer.zero_grad()
            loss = criterion(model(batch.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch)
            n += len(batch)
        probabilities, truth = evaluate(model, loaders["validation"], device)
        score = float(np.mean([np.mean(probabilities.argmax(axis=1)[truth == k] == k) for k in range(len(labels))]))
        history.append({"epoch": epoch, "train_loss": total_loss/n, "validation_balanced_accuracy": score})
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(f"epoch {epoch}/{args.epochs}: loss={total_loss/n:.4f}, validation balanced accuracy={score:.3f}", flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "labels": labels,
                        "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
                        "schema_version": __version__, "target_fps": target_fps,
                        "episode_frames": args.episode_frames, "bodyparts": list(BODY),
                        "overlap_frames": args.overlap_frames,
                        "quality_bands": [0.6, 0.8]}, output / "best.pt")
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    probabilities, truth = evaluate(model, loaders["test"], device)
    pred = probabilities.argmax(axis=1)
    report = {"schema_version": __version__, "features_sha256": checksum(args.features),
              "seed": args.seed, "device": args.device, "torch_version": torch.__version__,
              "best_epoch": checkpoint["epoch"], "target_fps": target_fps,
              "episode_frames": args.episode_frames, "overlap_frames": args.overlap_frames,
              "skipped_short_videos": skipped,
              "window_test": metrics(np.array(labels)[truth], np.array(labels)[pred], labels)}
    test_meta = meta.loc[masks["test"]].reset_index(drop=True)
    test_meta["prediction"] = np.array(labels)[pred]
    for k, label in enumerate(labels):
        test_meta[f"probability_{k}"] = probabilities[:, k]
    test_meta.to_csv(output / "test_windows.csv", index=False)
    per_video = []
    for video_id, rows in test_meta.groupby("video_id"):
        average = rows[[f"probability_{k}" for k in range(len(labels))]].mean().to_numpy()
        per_video.append({"video_id": video_id, "animal_id": rows.animal_id.iloc[0],
                          "group": rows.group.iloc[0], "prediction": labels[int(average.argmax())]})
    per_video = pd.DataFrame(per_video)
    per_video.to_csv(output / "test_videos.csv", index=False)
    report["video_test"] = metrics(per_video.group, per_video.prediction, labels)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.attributions:
        if device.type == "cuda":
            torch.backends.cudnn.enabled = False
        # Captum needs recurrent backward passes; disable dropout (zero here) and use train mode.
        model.train()
        ig = IntegratedGradients(model)
        sums = np.zeros((len(labels), len(BODY), 2))
        n = 0
        for batch, _ in loaders["test"]:
            batch = batch.to(device)
            for k in range(len(labels)):
                attribution = ig.attribute(batch, target=k, n_steps=16, internal_batch_size=args.batch_size)
                sums[k] += attribution.detach().cpu().numpy().reshape(len(batch), args.episode_frames, len(BODY), 2, 3).sum(axis=4).mean(axis=1).sum(axis=0)
            n += len(batch)
        rows = [{"class": label, "bodypart": part, "coordinate": coordinate,
                 "mean_signed_attribution": float(sums[k, j, c]/n)}
                for k, label in enumerate(labels) for j, part in enumerate(BODY) for c, coordinate in enumerate(("x", "y"))]
        pd.DataFrame(rows).to_csv(output / "attributions.csv", index=False)
