"""Measure coverage, then optionally score independent human reviews."""

import argparse
import math
import subprocess
import sys
from pathlib import Path
from common import (
    POSE,
    protocol,
    read,
    require,
    result,
    save,
    sha,
    verify_images,
    localization,
)


def classify(row, frame):
    x, y, p = (float(row[k]) for k in ("x", "y", "likelihood"))
    require(math.isnan(p) or 0 <= p <= 1, "Likelihood outside [0,1]")
    inside = 0 <= x < frame["width"] and 0 <= y < frame["height"]
    return inside, "shown" if inside and p >= 0.5 else "hidden"


def normalize(data, rows):
    frames = {f["id"]: f for f in data["frames"]}
    expected = {(fid, label) for fid in frames for label in data["labels"]}
    cleaned = []
    for r in rows:
        key = r["frame_id"], r["bodypart"]
        require(key in expected, "Duplicate or unexpected prediction")
        expected.remove(key)
        inside, phase = classify(r, frames[key[0]])
        cleaned.append(
            dict(
                frame_id=key[0],
                bodypart=key[1],
                x=r["x"],
                y=r["y"],
                likelihood=r["likelihood"],
                inside_image=inside,
                phase=phase,
            )
        )
    require(not expected, "Missing predictions. Supply nan for absent points.")
    return cleaned


def coverage(rows):
    counts = {
        "observations": len(rows),
        "displayed": sum(r["phase"] == "shown" for r in rows),
    }
    for side in ("left", "right"):
        counts[side] = sum(
            r["phase"] == "shown" and r["bodypart"] == "forepaw_" + side for r in rows
        )
    return counts, dict(
        coverage=100 * (counts["left"] + counts["right"]) / 480,
        left_coverage=100 * counts["left"] / 240,
        right_coverage=100 * counts["right"] / 240,
    )


def evaluate(dataset, model, output, score=False):
    data = verify_images(dataset)
    path = dataset / "predictions.csv"
    raw = read(path)
    rows = normalize(data, raw)
    counts, metrics = coverage(rows)
    if score:
        require(
            data.get("predictions_sha256") == sha(path)
            and data["pcutoff"] == protocol()["cutoff"],
            "Score only unchanged prepared predictions",
        )
        from review import queue

        for who in (1, 2):
            for phase in ("shown", "hidden", "extra"):
                _, file, done, todo = queue(dataset, who, phase)
                require(
                    not todo and all(r["rating"] != "missing" for r in done),
                    "Incomplete ratings",
                )
                if phase == "extra":
                    if not file.exists():
                        file.write_text("frame_id,bodypart,visibility\n")
                    require(
                        all(r["visibility"] == r["rating"] for r in done),
                        "Conflicting review export",
                    )
        subprocess.run(
            [
                sys.executable,
                POSE / "evaluate_ratings.py",
                "--dataset",
                dataset,
                "--review1",
                dataset / "visibility_Rater_1.csv",
                "--review2",
                dataset / "visibility_Rater_2.csv",
                "--output",
                output,
            ],
            check=True,
        )
        metrics.update(localization(output))
    else:
        output.mkdir(parents=True, exist_ok=False)
    save(
        output / "pose.json",
        result(model, "pose", counts, metrics, predictions_sha256=sha(path)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--score", action="store_true")
    evaluate(**vars(p.parse_args()))
