#!/usr/bin/env python3
"""Evaluate two-rater pose localization and visibility assessments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import cohen_kappa_score


KEYS = ["frame_id", "landmark"]

PAWS = ["forepaw_left", "forepaw_right"]

PASS1 = ["correct", "near", "wrong", "missing"]

PASS2 = ["visible_missed", "not_visible", "unclear"]

VISIBILITY = ["visible", "not_visible", "unclear"]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def load_table(path):

    df = pd.read_csv(
        path, encoding="utf-8-sig",
        keep_default_na=False
    )

    df = df.rename(columns={"bodypart": "landmark"})

    require(
        not df.duplicated(KEYS).any(),
        f"Duplicate observations: {path}"
    )

    return df.set_index(KEYS)


def agreement(x, y, categories):

    x = x.to_numpy()
    y = y.to_numpy()

    n = len(x)

    require(n > 0, "Empty agreement dataset.")

    count = int((x == y).sum())

    observed = count / n

    proportions = np.array([
        ((x == c).sum() + (y == c).sum()) / (2 * n)
        for c in categories
    ])

    chance = (
        np.sum(proportions * (1 - proportions))
        / (len(categories) - 1)
    )

    return {
        "n": n,
        "agreements": count,
        "agreement_percent": observed * 100,
        "cohen_kappa": cohen_kappa_score(
            x, y, labels=categories
        ),
        "gwet_ac1": (observed - chance) / (1 - chance)
    }


def safe_div(a, b):

    return a / b if b else np.nan


def visibility_metrics(df):

    visible = df.visibility.eq("visible")
    invisible = df.visibility.eq("not_visible")
    displayed = df.displayed

    tp = int((visible & displayed).sum())
    fp = int((invisible & displayed).sum())
    tn = int((invisible & ~displayed).sum())
    fn = int((visible & ~displayed).sum())

    excluded = int(df.visibility.eq("unclear").sum())

    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "Excluded": excluded,
        "Total": len(df),
        "Evaluable": tp + fn + fp + tn,
        "Accuracy": safe_div(tp + tn, tp + fn + fp + tn),
        "Precision": safe_div(tp, tp + fp),
        "Recall": safe_div(tp, tp + fn),
        "Specificity": safe_div(tn, tn + fp),
        "FPR": safe_div(fp, fp + tn),
        "FNR": safe_div(fn, fn + tp),
        "F1": safe_div(2 * tp, 2 * tp + fp + fn)
    }


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--review1", type=Path, required=True)
    parser.add_argument("--review2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    require(
        not args.output.exists(),
        "Output directory already exists."
    )

    root = args.dataset

    dataset = json.loads(
        (root / "dataset.json").read_text()
    )

    cutoff = float(dataset["pcutoff"])

    predictions = load_table(root / "predictions.csv")

    expected_keys = {
        (frame["id"], landmark)
        for frame in dataset["frames"]
        for landmark in dataset["labels"]
    }

    require(
        set(predictions.index) == expected_keys,
        "Prediction dataset is incomplete."
    )

    inside = predictions.inside_image.astype(str).str.lower().isin(
        ["true", "1", "1.0"]
    )

    x = pd.to_numeric(predictions.x, errors="coerce")
    y = pd.to_numeric(predictions.y, errors="coerce")

    likelihood = pd.to_numeric(
        predictions.likelihood, errors="coerce"
    )

    displayed = (
        inside
        & np.isfinite(x)
        & np.isfinite(y)
        & likelihood.ge(cutoff)
    )

    shown_keys = set(predictions.index[displayed])
    hidden_keys = expected_keys - shown_keys

    phase1 = {}
    phase2 = {}
    wrong_keys = set()

    for i in (1, 2):

        a = load_table(
            root / f"ratings/bewerter{i}.csv"
        )

        b = load_table(
            root / "ratings_missing" /
            f"pcutoff_{cutoff:g}" /
            f"bewerter{i}.csv"
        )

        for table in (a, b):

            require(
                set(table.dataset_id) == {dataset["dataset_id"]},
                "Rating dataset identity mismatch."
            )

        require(
            set(a.index) == shown_keys,
            "Phase 1 items differ from displayed predictions."
        )

        require(
            set(b.index) == hidden_keys,
            "Phase 2 items differ from hidden predictions."
        )

        require(
            set(a.rating).issubset(PASS1[:3]),
            "Unexpected or incomplete phase 1 ratings."
        )

        require(
            set(b.rating).issubset(PASS2),
            "Unexpected or incomplete phase 2 ratings."
        )

        phase1[i] = a.rating.sort_index()
        phase2[i] = b.rating.sort_index()

        wrong_keys.update(
            a.index[a.rating.eq("wrong")]
        )

    args.output.mkdir(parents=True, exist_ok=False)

    localization = []
    agreements = []
    combined = []
    conflicts = []

    for i, review_path in [
        (1, args.review1),
        (2, args.review2)
    ]:

        a = phase1[i]
        b = phase2[i]

        review = load_table(review_path)

        require(
            set(review.index) == wrong_keys,
            "Review must cover the union of wrong ratings."
        )

        require(
            set(review.visibility).issubset(VISIBILITY),
            "Invalid or incomplete visibility review."
        )

        p1 = a.rename("original_rating").to_frame()
        p2 = b.rename("original_rating").to_frame()

        p1["displayed"] = True
        p2["displayed"] = False

        p1["visibility"] = a.map({
            "correct": "visible",
            "near": "visible",
            "wrong": "unresolved"
        })

        p1["new_visibility"] = review.visibility

        changed = p1.loc[
            p1.new_visibility.notna()
            & p1.original_rating.isin(["correct", "near"])
            & p1.new_visibility.ne("visible")
        ].copy()

        changed["rater"] = f"Rater_{i}"

        conflicts.append(changed.reset_index())

        reviewed = p1.new_visibility.notna()

        p1.loc[reviewed, "visibility"] = (
            p1.loc[reviewed, "new_visibility"]
        )

        p2["visibility"] = b.map({
            "visible_missed": "visible",
            "not_visible": "not_visible",
            "unclear": "unclear"
        })

        merged = pd.concat([p1, p2])

        require(
            merged.visibility.isin(VISIBILITY).all(),
            "Unresolved visibility assessments."
        )

        merged["rater"] = f"Rater_{i}"

        merged["is_forepaw"] = (
            merged.index.get_level_values("landmark").isin(PAWS)
        )

        combined.append(merged.reset_index())

        for group in ("All_landmarks", "Forepaws"):

            first, second = a, b

            if group == "Forepaws":

                first = a.loc[
                    a.index.get_level_values("landmark").isin(PAWS)
                ]

                second = b.loc[
                    b.index.get_level_values("landmark").isin(PAWS)
                ]

            correct = int(first.eq("correct").sum())

            missed = int(second.eq("visible_missed").sum())

            localization.append({
                "group": group,
                "rater": i,
                "displayed": len(first),
                "correct": correct,
                "near": int(first.eq("near").sum()),
                "wrong": int(first.eq("wrong").sum()),
                "not_displayed": len(second),
                "visible_missed": missed,
                "not_visible": int(second.eq("not_visible").sum()),
                "unclear": int(second.eq("unclear").sum()),
                "correct_displayed_percent":
                    100 * safe_div(correct, len(first)),
                "combined_localization_percent":
                    100 * safe_div(correct, len(first) + missed)
            })

    for phase, ratings, categories in [
        ("Phase_1", phase1, PASS1),
        ("Phase_2", phase2, PASS2)
    ]:

        for group in ("All_landmarks", "Forepaws"):

            a = ratings[1]
            b = ratings[2]

            if group == "Forepaws":

                a = a.loc[
                    a.index.get_level_values("landmark").isin(PAWS)
                ]

                b = b.loc[
                    b.index.get_level_values("landmark").isin(PAWS)
                ]

            require(
                a.index.equals(b.index),
                "Rater item mismatch."
            )

            result = agreement(a, b, categories)

            result["phase"] = phase
            result["group"] = group
            result["category_count"] = len(categories)

            result["gwet_ac1_three_categories"] = agreement(
                a, b, categories[:3]
            )["gwet_ac1"]

            agreements.append(result)

            matrix = pd.crosstab(a, b).reindex(
                index=categories,
                columns=categories,
                fill_value=0
            )

            matrix.to_csv(
                args.output /
                f"{phase}_{group}_agreement_matrix.csv"
            )

    combined = pd.concat(combined, ignore_index=True)
    conflicts = pd.concat(conflicts, ignore_index=True)

    combined.to_csv(
        args.output / "combined_visibility_ratings.csv",
        index=False
    )

    conflicts.to_csv(
        args.output / "visibility_rating_conflicts.csv",
        index=False
    )

    tables = []

    for group in ("All_landmarks", "Forepaws"):

        data = combined

        if group == "Forepaws":
            data = data.loc[data.is_forepaw]

        metrics = pd.DataFrame([
            {
                "Rater": f"Rater {i}",
                **visibility_metrics(
                    data.loc[data.rater.eq(f"Rater_{i}")]
                )
            }
            for i in (1, 2)
        ])

        mean = metrics.drop(
            columns="Rater"
        ).mean().to_dict()

        metrics = pd.concat([
            metrics,
            pd.DataFrame([{
                "Rater": "Rater mean",
                **mean
            }])
        ], ignore_index=True)

        metrics["Group"] = group

        metrics.to_csv(
            args.output / f"{group}_metrics.csv",
            index=False
        )

        tables.append(metrics)

    metrics = pd.concat(tables, ignore_index=True)

    metrics.to_csv(
        args.output / "All_classification_metrics.csv",
        index=False
    )

    localization = pd.DataFrame(localization)
    agreements = pd.DataFrame(agreements)

    localization.to_csv(
        args.output / "localization_performance.csv",
        index=False
    )

    agreements.to_csv(
        args.output / "inter_rater_agreement.csv",
        index=False
    )

    print("\nLOCALIZATION PERFORMANCE")
    print(localization.to_string(index=False))

    print("\nINTER-RATER AGREEMENT")
    print(agreements.to_string(index=False))

    print("\nVISIBILITY CLASSIFICATION")
    print(metrics.to_string(index=False))

    print("\nAdditional review items:", len(wrong_keys))
    print("Visibility conflicts:", len(conflicts))
    print("Results:", args.output)


if __name__ == "__main__":
    main()
