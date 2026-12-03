"""Read-only technical quality control for paired camera videos."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def integer(value):
    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def number(value):
    try:
        parts = str(value).split("/")

        result = (
            float(parts[0]) / float(parts[1])
            if len(parts) == 2 else float(value)
        )

        return result if math.isfinite(result) else None

    except (ValueError, TypeError, ZeroDivisionError):
        return None


def inspect_video(path, output, label, timeout, tolerance=0):

    info = {
        "path": str(path),
        "exists": path.is_file(),
        "healthy": False,
        "issues": [],
        "warnings": []
    }

    issues = info["issues"]

    if not path.is_file():
        issues.append("missing_file")
        return info

    info["bytes"] = path.stat().st_size
    info["sha256"] = sha256(path)

    command = [
        "ffprobe", "-v", "error",
        "-threads", "1",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,"
        "r_frame_rate,nb_frames,nb_read_frames,start_time,duration",
        "-of", "json", str(path)
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout
        )

        (output / f"{label}_ffprobe.log").write_text(
            result.stderr
        )

        parsed = json.loads(result.stdout or "{}")
        streams = parsed.get("streams", [])

        if result.returncode != 0:
            issues.append("ffprobe_failed")

        if result.stderr.strip():
            issues.append("decoder_errors")

        if not streams:
            issues.append("no_video_stream")

        stream = streams[0] if streams else {}

        info.update({
            "codec": stream.get("codec_name"),
            "width": integer(stream.get("width")),
            "height": integer(stream.get("height")),
            "declared_frames": integer(stream.get("nb_frames")),
            "decoded_frames": integer(stream.get("nb_read_frames")),
            "fps": number(stream.get("avg_frame_rate")),
            "nominal_fps": number(stream.get("r_frame_rate")),
            "start_time": number(stream.get("start_time")),
            "duration_s": number(stream.get("duration"))
        })

        count = info["decoded_frames"]
        declared = info["declared_frames"]

        if count is None or count < 2:
            issues.append("insufficient_decoded_frames")

        if declared is not None and count != declared:
            if count is not None and abs(count - declared) <= tolerance:
                info["warnings"].append(
                    "declared_decoded_frame_mismatch_within_tolerance"
                )
            else:
                issues.append("declared_decoded_frame_mismatch")

        if info["fps"] is None or info["fps"] <= 0:
            issues.append("invalid_fps")

        if not info["width"] or not info["height"]:
            issues.append("invalid_resolution")

    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        issues.append(f"ffprobe_exception: {exc}")

    cv_code = """
import cv2
import json
import sys

cap = cv2.VideoCapture(sys.argv[1])
opened = cap.isOpened()
ok, image = cap.read()

print(json.dumps({
    "first_frame_ok": bool(opened and ok and image is not None),
    "frame_count": cap.get(cv2.CAP_PROP_FRAME_COUNT),
    "fps": cap.get(cv2.CAP_PROP_FPS)
}))

cap.release()
"""

    try:

        result = subprocess.run(
            [sys.executable, "-c", cv_code, str(path)],
            capture_output=True,
            text=True,
            timeout=120
        )

        (output / f"{label}_opencv.log").write_text(
            result.stderr
        )

        if result.returncode != 0:
            issues.append("opencv_failed")

        else:

            cv = json.loads(result.stdout)

            info["opencv_first_frame_ok"] = cv["first_frame_ok"]
            info["opencv_frames"] = integer(cv["frame_count"])
            info["opencv_fps"] = number(cv["fps"])

            if not cv["first_frame_ok"]:
                issues.append("opencv_first_frame_failed")

            count = info.get("decoded_frames")
            cv_count = info["opencv_frames"]

            if cv_count is not None and cv_count > 0:
                if count is not None and cv_count != count:
                    if abs(cv_count - count) <= tolerance:
                        info["warnings"].append(
                            "opencv_frame_count_mismatch_within_tolerance"
                        )
                    else:
                        issues.append("opencv_frame_count_mismatch")

    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        issues.append(f"opencv_exception: {exc}")

    if sha256(path) != info["sha256"]:
        issues.append("file_changed_during_check")

    info["healthy"] = not issues

    return info


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--camera1", type=Path, required=True)
    parser.add_argument("--camera2", type=Path, required=True)

    parser.add_argument("--source1", type=Path)
    parser.add_argument("--source2", type=Path)

    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1200)

    parser.add_argument(
        "--allow-one-frame-metadata-difference",
        action="store_true"
    )

    args = parser.parse_args()

    tolerance = int(args.allow_one_frame_metadata_difference)

    if shutil.which("ffprobe") is None:
        raise RuntimeError("FFprobe is required")

    if args.timeout <= 0:
        raise ValueError("Timeout must be positive")

    if args.camera1.resolve() == args.camera2.resolve():
        raise ValueError("Camera paths must be different")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    cameras = {}

    for index in (1, 2):

        path = getattr(args, f"camera{index}").resolve()
        source = getattr(args, f"source{index}")

        print(f"Checking camera {index}: {path.name}", flush=True)

        info = inspect_video(
            path, output, f"camera{index}", args.timeout, tolerance
        )

        if source is not None:

            original = inspect_video(
                source.resolve(),
                output,
                f"source{index}",
                args.timeout, tolerance
            )

            info["archive_source"] = original

            info["source_identical"] = (
                info.get("sha256") is not None
                and info.get("sha256") == original.get("sha256")
            )

        cameras[str(index)] = info

    a, b = cameras["1"], cameras["2"]

    pair_issues = []

    if not a["healthy"] or not b["healthy"]:
        pair_issues.append("unhealthy_camera_video")

    for index, info in cameras.items():

        if "archive_source" in info:

            if not info["archive_source"]["healthy"]:
                pair_issues.append(f"camera{index}_archive_unhealthy")

            if not info["source_identical"]:
                pair_issues.append(f"camera{index}_source_mismatch")

    n1 = a.get("decoded_frames")
    n2 = b.get("decoded_frames")

    difference = None

    if n1 is not None and n2 is not None:

        difference = n2 - n1

        if difference != 0:
            pair_issues.append("camera_frame_count_mismatch")

    fps1, fps2 = a.get("fps"), b.get("fps")

    if fps1 is not None and fps2 is not None:

        if not math.isclose(fps1, fps2, rel_tol=1e-6):
            pair_issues.append("camera_fps_mismatch")

    if a.get("sha256") and a.get("sha256") == b.get("sha256"):
        pair_issues.append("identical_camera_files")

    report = {
        "cameras": cameras,
        "frame_count_difference": difference,
        "pair_issues": pair_issues,
        "technical_checks_passed": not pair_issues,
        "metadata_frame_tolerance": tolerance,
        "metadata_warnings_present": any(
            info["warnings"]
            or info.get("archive_source", {}).get("warnings")
            for info in cameras.values()
        ),
        "temporal_synchronization_verified": False,
        "files_modified": False
    }

    (output / "video_check_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    print(json.dumps(report, indent=2))

    if pair_issues:
        print("VIDEO CHECK FOUND ISSUES")
        return 2

    print("VIDEO TECHNICAL CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
