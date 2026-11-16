"""Run original DLC weights on MPS/CUDA, without TensorFlow or DLC at runtime.

SPDX-License-Identifier: LGPL-3.0-only. See NOTICE.md.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch

from model import OriginalResNet50, decode

ARCHITECTURE = "dlc-tf-slim-resnet50-os16-transpose3-stride2-v1"


def resolve_options(config=None, **overrides):
    """Load runner settings; config weights are relative to the config directory."""
    options = {"weights": None, "device": "auto", "batch_size": 1,
               "labeled": False, "pcutoff": 0.6}
    if config is not None:
        import yaml
        config = Path(config).resolve()
        settings = yaml.safe_load(config.read_text())
        if not isinstance(settings, dict) or set(settings) - set(options):
            raise ValueError("Unsupported runner configuration; this is not a DLC GUI project config")
        options.update(settings)
        if options["weights"] is not None:
            options["weights"] = config.parent / Path(options["weights"])
    options.update({key: value for key, value in overrides.items() if value is not None})
    if options["weights"] is None:
        raise ValueError("Supply --config or --weights")
    if options["device"] not in ("auto", "mps", "cuda", "cpu"):
        raise ValueError("Device must be auto, mps, cuda, or cpu")
    if type(options["batch_size"]) is not int or options["batch_size"] < 1:
        raise ValueError("Batch size must be a positive integer")
    if type(options["labeled"]) is not bool:
        raise ValueError("labeled must be true or false")
    if not isinstance(options["pcutoff"], (int, float)) or not 0 <= options["pcutoff"] <= 1:
        raise ValueError("pcutoff must be in [0,1]")
    return options


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "unavailable"
    if requested == "unavailable" or requested == "cuda" and not torch.cuda.is_available() or requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested GPU is unavailable. There is no implicit CPU fallback; use --device cpu explicitly if needed")
    if requested == "cuda":
        # Keep FP32 semantics. Reduced precision/TF32 require separate parity tests.
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    return torch.device(requested)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def run(weights, videos, output, device="auto", batch_size=1, labeled=False, pcutoff=0.6):
    if batch_size < 1 or not 0 <= pcutoff <= 1:
        raise ValueError("Batch size must be positive and plotting cutoff must be in [0,1]")
    videos = [Path(v).resolve() for v in videos]
    if any(not p.is_file() for p in videos) or len({p.stem for p in videos}) != len(videos):
        raise ValueError("Videos must exist and have distinct filename stems")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new output directory")
    device = select_device(device)
    artifact = torch.load(weights, map_location="cpu", weights_only=True)
    if "metadata" not in artifact or "architecture" not in artifact["metadata"]:
        raise ValueError("Not a converted original-weight artifact; use runtime/convert.py first")
    metadata = artifact["metadata"]
    if metadata["architecture"] != ARCHITECTURE:
        raise ValueError("Unsupported converted architecture")
    model = OriginalResNet50(joints=len(metadata["bodyparts"])).eval()
    state = artifact["model"]
    prefix = metadata.get("dlc_packaging", {}).get("state_dict_prefix")
    if prefix:
        if not all(key.startswith(prefix) for key in state):
            raise ValueError("Invalid packaged DLC state dictionary")
        state = {key[len(prefix):]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device)
    output.mkdir(parents=True)
    report = {"model": metadata, "weights_sha256": sha256(weights), "device": str(device),
              "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
              "batch_size": batch_size, "precision": "float32; TF32 disabled on CUDA",
              "sigmoid": "stable positive complement", "videos": []}
    print(f"Original trained weights, device={device}, batch_size={batch_size}", flush=True)
    palette = cv2.applyColorMap(np.linspace(0, 255, len(metadata["bodyparts"]), dtype=np.uint8)[:, None], cv2.COLORMAP_PLASMA)[:, 0]
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot decode video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0:
            cap.release()
            raise ValueError(f"Invalid video FPS: {path}")
        prefix = output / (path.stem + metadata["scorer"])
        writer = None
        if labeled:
            writer = cv2.VideoWriter(str(prefix) + "_labeled.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                cap.release()
                raise RuntimeError("Cannot create labeled MP4 output")
        predictions, batch = [], []
        network_seconds = 0.0
        started = time.perf_counter()
        try:
            while True:
                ok, frame = cap.read()
                if ok:
                    if frame.shape[:2] != (height, width):
                        raise ValueError("Video frame dimensions changed")
                    batch.append(frame)
                if len(batch) == batch_size or not ok and batch:
                    rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in batch])
                    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).contiguous()
                    synchronize(device)
                    start = time.perf_counter()
                    with torch.inference_mode():
                        heatmaps, offsets = model(x)
                        result = decode(heatmaps, offsets, metadata["locref_stdev"], metadata["stride"]).cpu().numpy()
                    synchronize(device)
                    network_seconds += time.perf_counter() - start
                    predictions.extend(result)
                    if writer:
                        for image, pose in zip(batch, result):
                            for point, color in zip(pose, palette):
                                if np.isfinite(point).all() and point[2] >= pcutoff:
                                    cv2.circle(image, tuple(np.rint(point[:2]).astype(int)), 3, tuple(int(c) for c in color), -1)
                            writer.write(image)
                    batch = []
                    if len(predictions) % (batch_size * 10) == 0:
                        print(f"{path.name}: {len(predictions)}/{expected_frames} frames", flush=True)
                if not ok:
                    break
        finally:
            cap.release()
            if writer:
                writer.release()
        elapsed = time.perf_counter() - started
        if not predictions or expected_frames > 0 and len(predictions) != expected_frames:
            raise RuntimeError(f"Decoded {len(predictions)} frames, expected {expected_frames}; output not accepted")
        columns = pd.MultiIndex.from_product([[metadata["scorer"]], metadata["bodyparts"], ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"])
        data = pd.DataFrame(np.asarray(predictions).reshape(len(predictions), -1), columns=columns)
        data.to_csv(str(prefix) + ".csv")
        data.to_hdf(str(prefix) + ".h5", key="df_with_missing", mode="w")
        item = {"input": str(path), "video_sha256": sha256(path), "frames": len(data),
                "dimensions": [width, height], "video_fps": fps, "elapsed_seconds": elapsed,
                "network_decode_seconds": network_seconds, "end_to_end_fps": len(data)/elapsed,
                "inference_fps": len(data)/network_seconds, "plotting_cutoff": pcutoff if labeled else None}
        report["videos"].append(item)
        output.joinpath("run.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{len(data)} frames: {len(data)/elapsed:.2f} end-to-end fps; saved {prefix}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="GPU runner YAML, not a DLC GUI config")
    parser.add_argument("--weights", type=Path, help="Override weights in --config")
    parser.add_argument("--video", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--labeled-video", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pcutoff", type=float)
    args = parser.parse_args()
    options = resolve_options(args.config, weights=args.weights, device=args.device,
                              batch_size=args.batch_size, labeled=args.labeled_video,
                              pcutoff=args.pcutoff)
    run(videos=args.video, output=args.output, **options)
