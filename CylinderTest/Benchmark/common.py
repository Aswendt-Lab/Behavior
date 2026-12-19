"""Shared checks and summaries for the frozen historical cohort."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
POSE = HERE.parent / "DLC-Network/validation"
CONTACT = HERE.parent / "Kinematics/RF-ContactDetection/validation"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(rows):
    return hashlib.sha256(
        json.dumps(sorted(rows), separators=(",", ":")).encode()
    ).hexdigest()


def frames_id(data):
    return fingerprint(
        [(r["id"], r["image_sha256"], r["width"], r["height"]) for r in data["frames"]]
    )


def markers_id(rows):
    fields = "video_id sheet annotation_id excel_row time_sec touch_label drag_label annotation_status".split()
    return fingerprint([tuple(r[k] for k in fields) for r in rows])


def protocol():
    return json.loads((HERE / "protocol.yaml").read_text())


def verify_images(root):
    data = json.loads((root / "dataset.json").read_text())
    spec = protocol()
    require(
        frames_id(data) == spec["images_sha256"]
        and sorted(data["labels"]) == sorted(spec["labels"]),
        "Historical image set or landmarks differ",
    )
    for f in data["frames"]:
        path = root / "images" / (f["id"] + ".png")
        require(
            f["image"] == "images/" + path.name and sha(path) == f["image_sha256"],
            "Image mismatch",
        )
    return data


def localization(root):
    rows = [
        r
        for r in read(root / "localization_performance.csv")
        if r["group"] == "Forepaws"
    ]
    require(len(rows) == 2, "Two ratings required")
    f1 = next(
        r for r in read(root / "Forepaws_metrics.csv") if r["Rater"] == "Rater mean"
    )
    return dict(
        correct_displayed=mean(float(r["correct_displayed_percent"]) for r in rows),
        combined_localization=mean(
            float(r["combined_localization_percent"]) for r in rows
        ),
        visibility_f1=100 * float(f1["F1"]),
    )


def events(root):
    rows = read(root / "confusion_matrix.csv")
    classes = ["left", "right", "both"]
    totals = {
        r["expected_paws"]: sum(int(r[k]) for k in classes + ["unmatched"])
        for r in rows
    }
    correct = {r["expected_paws"]: int(r[r["expected_paws"]]) for r in rows}
    n = sum(totals.values())
    require(n == 865 and set(totals) == set(classes), "Wrong marker cohort")
    matched = n - sum(int(r["unmatched"]) for r in rows)
    hit = sum(correct.values())
    metrics = dict(
        match_rate=100 * matched / n,
        correct_matched=100 * hit / matched if matched else None,
        correct_all=100 * hit / n,
    )
    metrics.update({k + "_correct_all": 100 * correct[k] / totals[k] for k in classes})
    return dict(markers=n, matched=matched, correct=hit, by_class=correct), metrics


def result(name, kind, counts, metrics, **details):
    return dict(
        protocol_sha256=sha(HERE / "protocol.yaml"),
        model=name,
        benchmark=kind,
        counts=counts,
        percent=metrics,
        **details,
    )


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
