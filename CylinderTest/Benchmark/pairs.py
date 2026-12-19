"""Private paired-source audit. Check decoded presentation timestamps and acquisition evidence."""

import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def probe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-threads",
        "3",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate,start_time:format_tags=creation_time:frame=best_effort_timestamp_time",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    if result.stderr:
        raise ValueError(result.stderr[:250])
    d = json.loads(result.stdout)
    stream = d["streams"][0]
    pts = [float(f["best_effort_timestamp_time"]) for f in d["frames"]]
    bad = [i for i, t in enumerate(pts) if not abs(t - i / 30) <= 0.001]
    if not pts or (bad and bad != [len(pts) - 1]) or stream["r_frame_rate"] != "30/1":
        raise ValueError("Internal timestamp or frame rate mismatch")
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ]
    )
    import numpy as np

    return dict(
        path=str(path),
        sha256=digest(path),
        stream=stream,
        creation=d["format"].get("tags", {}).get("creation_time"),
        decoded=len(pts),
        prefix=len(pts) - len(bad),
        audio_sha256=hashlib.sha256(audio).hexdigest(),
        audio_duration=len(audio) / 16000,
        audio_std=float(np.frombuffer(audio, dtype="<i2").std()),
    )


def audit(item):
    video, root, out, times = item
    target = out / (video + ".json")
    try:
        meta = root / video.replace(" ", "_").replace(":", "-") / "run_metadata.json"
        data = json.loads(meta.read_text())
        cams = []
        for i in [1, 2]:
            path = Path(data[f"camera{i}_video"])
            if path.stem != video or path.parent.name != f"camera-{i}":
                raise ValueError("Unexpected camera metadata")
            cams.append(probe(path))
        a, b = cams
        n = min(a["prefix"], b["prefix"])
        lost = sum(round(t * 30) >= n for t in times)
        shared = a["audio_sha256"] == b["audio_sha256"] and a["audio_std"] > 1
        status = "review_sync"
        if shared and not lost and max(x["decoded"] - n for x in cams) <= 1:
            status = "shared_audio_and_pts"
        result = dict(
            video_id=video,
            cameras=cams,
            metadata_sha256=digest(meta),
            common_frames=n,
            lost_markers=lost,
            status=status,
        )
    except Exception as exc:
        result = dict(video_id=video, status="failed", reason=str(exc))
    with target.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(video, result["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["markers", "runs", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    recordings = {}
    with args.markers.open() as f:
        for r in csv.DictReader(f):
            recordings.setdefault(r["video_id"], []).append(float(r["time_sec"]))
    args.out.mkdir(exist_ok=False)
    with ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                audit, [(k, args.runs, args.out, v) for k, v in recordings.items()]
            )
        )
