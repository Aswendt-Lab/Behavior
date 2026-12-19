"""Recompute display coverage and paired CP16c development scores from private files."""

import argparse
import json
from thesis_validation import read, require
from pathlib import Path


def compute(original, review, predictions):
    summary = {}
    d = read(predictions)
    first = None
    for model in ["B2a", "B2b"]:
        rows = [r for r in d if r["model"] == model and r["stage"] == "legacy_gated"]
        truth = [(int(r["true_left"]), int(r["true_right"])) for r in rows]
        pred = [(int(r["pred_left"]), int(r["pred_right"])) for r in rows]
        require(
            len(rows) == len(set((r["animal"], r["frame"]) for r in rows)) == 22856,
            "Unexpected cohort",
        )
        keys = [(r["animal"], r["frame"], t) for r, t in zip(rows, truth)]
        if first is None:
            first = keys
        require(first == keys, "Non-paired inputs")
        summary[model] = {
            "n": len(rows),
            "correct": sum(x == y for x, y in zip(truth, pred)),
        }
        for name, test in [
            ("left_contact", lambda t: t[0]),
            ("right_contact", lambda t: t[1]),
            ("both", all),
            ("none", lambda t: not any(t)),
        ]:
            f1 = (
                2
                * sum(test(x) and test(y) for x, y in zip(truth, pred))
                / (sum(map(test, truth)) + sum(map(test, pred)))
            )
            summary[model][name] = round(f1 * 100, 2)
    summary["A"] = {}
    ids = None
    for name, file in [("DLC6200", original), ("M2a", review)]:
        rows = read(file)
        keys = {(r["frame_id"], r["bodypart"]) for r in rows}
        require(
            len(keys) == len(rows) == 4080 and (ids is None or ids == keys),
            "Landmark keys differ",
        )
        ids = keys
        summary["A"][name] = {}
        for group in ("all", "forepaw", "forepaw_left", "forepaw_right"):
            part = [
                r for r in rows if group == "all" or r["bodypart"].startswith(group)
            ]
            summary["A"][name][group] = sum(
                r["inside_image"] == "True" and float(r["likelihood"]) >= 0.5
                for r in part
            )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "review", "predictions"):
        p.add_argument(key, type=Path)
    print(json.dumps(compute(**vars(p.parse_args())), indent=2))
