"""Animal-separated feature classification. SPDX-License-Identifier: CC-BY-NC-SA-4.0."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import __version__
from .pipeline import FEATURES, checksum


def validate_partitions(df):
    required = {"video_id", "animal_id", "group", "split", "status"}
    if not required.issubset(df):
        raise ValueError(f"Feature table requires {sorted(required)}")
    if (df.status != "ok").any():
        raise ValueError("Failed recordings in feature table; resolve or explicitly exclude them first")
    if df.empty or df.video_id.duplicated().any():
        raise ValueError("Nonempty unique video_id values are required")
    if any(df[c].isna().any() or df[c].astype(str).str.strip().eq("").any()
           for c in ("video_id", "animal_id", "group", "split")):
        raise ValueError("Every video needs animal_id, group, and explicit train/validation/test split")
    if set(df.split) != {"train", "validation", "test"}:
        raise ValueError("split must contain exactly train, validation, and test")
    if df.groupby("animal_id").split.nunique().max() != 1:
        raise ValueError("Animal leakage: the same animal appears in different partitions")
    if "dlc_file" in df and df.groupby("dlc_file").split.nunique().max() != 1:
        raise ValueError("The same prediction file appears in different partitions")
    if "pose_fingerprint" in df and df.groupby("pose_fingerprint").split.nunique().max() > 1:
        raise ValueError("Identical pose tables occur in different partitions")
    if "schema_version" in df and set(df.schema_version) != {__version__}:
        raise ValueError("Feature-definition versions differ from this implementation")
    labels = set(df.loc[df.split == "train", "group"])
    if len(labels) < 2:
        raise ValueError("Training requires at least two classes")
    for split in ("validation", "test"):
        if set(df.loc[df.split == split, "group"]) != labels:
            raise ValueError(f"{split} must contain each training class and no unknown classes")
    if df.groupby(["split", "group"]).animal_id.nunique().min() < 1:
        raise ValueError("Each class needs animals in each partition")


def metrics(truth, prediction, labels):
    return {"samples": int(len(truth)), "accuracy": float(accuracy_score(truth, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "weighted_f1": float(f1_score(truth, prediction, labels=labels, average="weighted", zero_division=0)),
            "classification_report": classification_report(truth, prediction, labels=labels,
                                                            output_dict=True, zero_division=0)}


def model_candidates(trees, seed):
    if trees < 1:
        raise ValueError("--trees must be positive")
    return {"rf": RandomForestClassifier(n_estimators=trees, random_state=seed, n_jobs=-1),
            "svm": SVC(kernel="linear"),
            "mlp": MLPClassifier(hidden_layer_sizes=(8, 8), max_iter=1000, random_state=seed),
            "perceptron": Perceptron(random_state=seed),
            "logistic": LogisticRegression(max_iter=1000, random_state=seed),
            "knn": KNeighborsClassifier(n_neighbors=5),
            "radius": RadiusNeighborsClassifier(radius=10000, outlier_label="most_frequent"),
            "nb": GaussianNB()}


def predict_features(model_path, features_path, output):
    """Apply a trusted local joblib artifact without fitting or requiring class labels."""
    if Path(output).exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    artifact = joblib.load(model_path)
    if artifact["schema_version"] != __version__:
        raise ValueError("Model feature-definition version differs from this implementation")
    df = pd.read_csv(features_path, dtype={"animal_id": str, "video_id": str})
    if "status" not in df or (df.status != "ok").any():
        raise ValueError("Only successfully extracted recordings can be predicted")
    names = artifact["feature_names"]
    if not set(names).issubset(df):
        raise ValueError("Required model features are missing")
    x = df[names].apply(pd.to_numeric, errors="raise")
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Features contain infinities")
    result = df[[c for c in ("video_id", "animal_id", "group", "timepoint") if c in df]].copy()
    result["prediction"] = artifact["pipeline"].predict(x)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)


def run_classification(features_path, output, models, trees=2000, seed=42):
    df = pd.read_csv(features_path, dtype={"animal_id": str, "video_id": str})
    validate_partitions(df)
    if not set(FEATURES).issubset(df):
        raise ValueError("Feature schema does not contain all 221 named features")
    x = df[FEATURES].apply(pd.to_numeric, errors="raise")
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Features contain infinities")
    masks = {s: df.split == s for s in ("train", "validation", "test")}
    train = masks["train"]
    labels = sorted(df.loc[train, "group"].unique())
    if "knn" in models and train.sum() < 5:
        raise ValueError("KNN requires at least five training recordings")
    all_missing = x.loc[train].isna().all()
    if all_missing.all():
        raise ValueError("All training features are missing")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    candidates = model_candidates(trees, seed)
    fitted, scores = {}, {}
    for name in dict.fromkeys(models):
        estimator = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), clone(candidates[name]))
        estimator.fit(x.loc[train], df.loc[train, "group"])
        pred = estimator.predict(x.loc[masks["validation"]])
        scores[name] = metrics(df.loc[masks["validation"], "group"], pred, labels)
        fitted[name] = estimator
        print(f"{name}: validation balanced accuracy {scores[name]['balanced_accuracy']:.3f}", flush=True)
    best = max(scores, key=lambda name: (scores[name]["balanced_accuracy"], scores[name]["weighted_f1"]))
    model = fitted[best]
    test = masks["test"]
    pred = model.predict(x.loc[test])
    report = {"version": __version__, "features_sha256": checksum(features_path), "seed": seed,
              "selection_metric": "validation balanced_accuracy, then weighted_f1; first model wins exact tie",
              "selected_model": best, "validation": scores,
              "test": metrics(df.loc[test, "group"], pred, labels),
              "all_missing_training_features_imputed_zero": x.columns[all_missing].tolist(),
              "split_animals": {s: sorted(df.loc[mask, "animal_id"].unique()) for s, mask in masks.items()}}
    joblib.dump({"pipeline": model, "feature_names": FEATURES, "labels": labels,
                 "schema_version": __version__}, output / "model.joblib")
    results = df.loc[test, ["video_id", "animal_id", "group", "timepoint"]].copy()
    results["prediction"] = pred
    results.to_csv(output / "test_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if best == "rf":
        importance = model.steps[-1][1].feature_importances_
        pd.DataFrame({"feature": FEATURES, "importance": importance,
                      "above_mean_importance": importance > importance.mean()}).sort_values(
                          "importance", ascending=False).to_csv(output / "feature_importance.csv", index=False)
    print(f"Selected {best}; test results saved to {output}", flush=True)
