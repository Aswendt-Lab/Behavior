"""Private reconstruction of the thesis benchmarks using the original evaluators."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

CT = Path(__file__).resolve().parents[2] / "CylinderTest"
POSE = CT / "DLC-Network/validation"
RF = CT / "Kinematics/RF-ContactDetection/validation"
V4 = "171346a42765fa78b9259bfd885025dcc5c26825d17bb4148fe5a0aafd423e76"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exclusion(row):
    if row["annotation_status"].strip().lower() != "finished":
        return "unfinished"
    dev = re.match(r"^0_(\d+)_", row["video_id"])
    if dev and int(dev[1]) in {*range(1030, 1037), 1038, 1041, 1042, 1079}:
        return "development"
    if row["manual_time_in_video"].lower() not in ("true", "1", "yes"):
        return "outside"
    if not (row["touch_label"] or row["drag_label"]):
        return "no contact"
    return ""


def events(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = read(args.matches)
    selected = [r for r in rows if not exclusion(r)]
    ids = sorted({r["video_id"] for r in selected})
    write(out / "selection.csv", [dict(r, exclusion=exclusion(r)) for r in rows])
    require(len(ids) == 58 and len(selected) == 865, "Unexpected cohort")
    require(len({r["annotation_id"] for r in selected}) == 865, "Duplicate markers")
    write(out / "markers.csv", selected)
    runs = {}
    for path in args.runs.glob("*/run_metadata.json"):
        meta = json.loads(path.read_text())
        name = Path(meta["video_name"]).stem
        if name in ids:
            require(name not in runs, "Duplicate run for " + name)
            require(meta["touch_model_sha256"] == V4, "Unexpected RF artifact")
            if (path.parent / "touch_frame_predictions.csv").is_file():
                runs[name] = str(path.parent.resolve())
    missing = sorted(set(ids) - runs.keys())
    (out / "missing.json").write_text(json.dumps(missing))
    require(not missing, "Missing runs, see missing.json")
    records = [dict(video_id=v, run_dir=runs[v]) for v in ids]
    (out / "manifest.json").write_text(json.dumps(dict(recordings=records), indent=2))
    subprocess.run(
        [
            sys.executable,
            RF / "validate_contacts.py",
            "--manifest",
            out / "manifest.json",
            "--annotations",
            out / "markers.csv",
            "--output",
            out / "results",
            "--tolerance",
            "1",
        ],
        check=True,
    )
    for name in (
        "confusion_matrix.csv",
        "temporal_coverage.csv",
        "event_match_by_batch.csv",
    ):
        expected = read(RF / name)
        measured = read(out / "results" / name)
        if name.startswith("event"):
            for r in measured:
                r["sheet"] = {
                    "0_BatchRightFormat!!": "0 Batch",
                    "2_Batch": "2 Batch",
                    "3rd Batch": "3 Batch",
                }.get(r["sheet"], r["sheet"])
        require(measured == expected, "Regression mismatch in " + name)


def landmarks(args):
    import pandas as pd

    sys.path.insert(0, str(POSE))
    from evaluate_ratings import visibility_metrics

    d = args.dataset
    frames = json.loads((d / "dataset.json").read_text())["frames"]
    require(len({f["id"] for f in frames}) == len(frames) == 240, "Frame IDs")
    counts = Counter((f["pair_id"], str(f["camera"])) for f in frames)
    require(len(counts) == 12 and set(counts.values()) == {20}, "Camera counts")
    for f in frames:
        require(sha(d / f["image"]) == f["image_sha256"], "Image mismatch")
    subprocess.run(
        [
            sys.executable,
            POSE / "evaluate_ratings.py",
            "--dataset",
            d,
            "--review1",
            args.review1,
            "--review2",
            args.review2,
            "--output",
            args.output,
        ],
        check=True,
    )
    data = pd.read_csv(args.output / "combined_visibility_ratings.csv")
    require(len(data) == 8160, "Incorrect number of observations")
    sides = []
    for paw in ("forepaw_left", "forepaw_right"):
        group = data[data.landmark == paw]
        for rater, items in group.groupby("rater"):
            counts = items.original_rating.value_counts()
            n = int(items.displayed.sum())
            correct = int(counts.get("correct", 0))
            missed = int(counts.get("visible_missed", 0))
            sides.append(
                dict(
                    paw=paw,
                    rater=rater,
                    displayed=n,
                    correct=correct,
                    missed=missed,
                    localization=correct / n if n else None,
                    combined=correct / (n + missed) if n + missed else None,
                    **visibility_metrics(items),
                )
            )
    pd.DataFrame(sides).to_csv(args.output / "sides.csv", index=False)
    inputs = [d / name for name in ("dataset.json", "predictions.csv")]
    inputs += list(d.glob("ratings*/**/bewerter*.csv")) + [args.review1, args.review2]
    (args.output / "inputs.json").write_text(
        json.dumps({str(p): sha(p) for p in inputs}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, fields in [
        (landmarks, ["dataset", "review1", "review2"]),
        (events, ["matches", "runs"]),
    ]:
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        for field in fields + ["output"]:
            cmd.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    args.fn(args)
