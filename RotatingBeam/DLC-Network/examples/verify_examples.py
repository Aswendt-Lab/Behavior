"""Recheck published examples without DLC, TensorFlow, or a GPU.

Original verification code: Apache-2.0, as in the repository LICENSE.
Requires numpy, pandas, tables and opencv-python from the runtime environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "RotatingBeam3.1-GPU/runtime"))
from compare import compare, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(path):
    cap = cv2.VideoCapture(str(path))
    require(cap.isOpened(), f"Cannot open {path}")
    width, height = (int(cap.get(prop)) for prop in
                     (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        require(frame.shape == (height, width, 3), f"Frame dimensions change: {path}")
        count += 1
    cap.release()
    require(count == declared and count > 0, f"Incomplete decode: {path}")
    return dict(frames=count, width=width, height=height, fps=fps)


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for item in manifest["files"]:
        content = (ROOT / item["path"]).read_bytes()
        require(len(content) == item["bytes"] and
                hashlib.sha256(content).hexdigest() == item["sha256"],
                f"File checksum mismatch: {item['path']}")
    results = {"verified_files": len(manifest["files"]), "recordings": [],
               "matched_checkpoint_parity": [], "rendering_notes": []}
    for recording in manifest["recordings"]:
        ident = recording["id"]
        folder = ROOT / ident
        historical, current = read(folder / "historical.h5"), read(folder / "shuffle9.h5")
        require(historical.index.equals(current.index) and
                historical.columns.equals(current.columns), f"Pose layout mismatch: {ident}")
        require(len(current) == recording["frames"] and
                np.array_equal(current.index, np.arange(len(current))), f"Frame index mismatch: {ident}")
        require(len(current.columns) == 57, f"Expected 19 landmarks: {ident}")
        for poses in (historical, current):
            values = poses.to_numpy().reshape(len(poses), 19, 3)
            require(np.isfinite(values).all() and
                    ((values[:, :, 2] >= 0) & (values[:, :, 2] <= 1)).all(),
                    f"Invalid pose values: {ident}")
        csv = pd.read_csv(folder / "shuffle9.csv", header=[0, 1, 2], index_col=0,
                          float_precision="round_trip").droplevel(0, axis=1)
        require(csv.index.equals(current.index) and csv.columns.equals(current.columns) and
                np.array_equal(csv.to_numpy().astype(current.to_numpy().dtype), current.to_numpy()),
                f"CSV/HDF5 disagreement: {ident}")
        a = historical.to_numpy().reshape(len(current), 19, 3)
        b = current.to_numpy().reshape(len(current), 19, 3)
        distances = np.linalg.norm(a[:, :, :2] - b[:, :, :2], axis=2)
        for cutoff, expected in recording["historical_comparison"].items():
            selected = (a[:, :, 2] >= float(cutoff)) & (b[:, :, 2] >= float(cutoff))
            require(int(selected.sum()) == expected["accepted_by_both"], f"Coverage mismatch: {ident}")
            actual = [np.median(distances[selected]), np.quantile(distances[selected], .95)]
            stats = expected["coordinate_error_px"]
            require(np.allclose(actual, [stats["median"], stats["p95"]], atol=1e-7, rtol=1e-7),
                    f"Historical comparison mismatch: {ident}")
        raw = decode(folder / "raw.mp4")
        require(raw["frames"] == len(current), f"Raw frame count mismatch: {ident}")
        for video in folder.glob("*_labeled.mp4"):
            info = decode(video)
            require(info["frames"] == raw["frames"], f"Overlay frame count mismatch: {video}")
            same_fps = abs(info["fps"] - raw["fps"]) < .01
            # Preserve and report the supplied historical PB1 playback rate.
            if not same_fps:
                expected_fps = recording.get("historical_overlay_fps")
                require(video.name == "historical_labeled.mp4" and expected_fps is not None and
                        abs(info["fps"] - expected_fps) < 1e-6, f"Unexpected overlay FPS: {video}")
            if not same_fps or (info["width"], info["height"]) != (raw["width"], raw["height"]):
                results["rendering_notes"].append({"path": video.relative_to(ROOT).as_posix(),
                                                   "raw": raw, "labeled": info})
        results["recordings"].append({"id": ident, **raw, "integrity_passed": True})
        print(f"{ident}: {len(current)} frames; exports, videos and historical statistics passed", flush=True)
    with tempfile.TemporaryDirectory() as temporary:
        for check in manifest["matched_checkpoint_checks"]:
            ident = check["recording"]
            reference = pd.read_hdf(ROOT / check["reference"])
            candidate = pd.read_hdf(ROOT / ident / "shuffle9.h5").iloc[check["original_frames"]].copy()
            candidate.index = reference.index  # Lossless sample clips used sequential indices.
            path = Path(temporary) / "selected.h5"
            candidate.to_hdf(path, key="df_with_missing", mode="w")
            result = compare(ROOT / check["reference"], path)
            require(result["passed"], f"Matched-checkpoint parity failed: {ident}")
            require(np.isclose(result["max_all_coordinate_error_px"],
                               check["expected_max_all_coordinate_error_px"], atol=1e-9, rtol=1e-6),
                    f"Archived parity result changed: {ident}")
            result["reference"] = check["reference"]
            result["candidate"] = f"{ident}/shuffle9.h5"
            result["original_frames"] = check["original_frames"]
            results["matched_checkpoint_parity"].append(result)
            print(f"{ident}: matched TensorFlow parity passed ({len(candidate)} frames)", flush=True)
    results["total_frames"] = sum(x["frames"] for x in results["recordings"])
    results["landmark_observations"] = results["total_frames"] * 19
    results["passed"] = True
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write JSON results to a new file")
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error("Report already exists; choose a new output file")
    result = verify()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {result['total_frames']} frames; {result['landmark_observations']} landmark observations")
