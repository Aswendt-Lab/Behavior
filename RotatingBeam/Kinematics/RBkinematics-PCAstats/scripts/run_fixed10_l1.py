from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "el_ang_std",
    "hp_vel_max",
    "hdrop_tilt_low_mean",
    "sh_ang_mean",
    "sh_anginit_median",
    "hdrop_hip_ang_mean",
    "no_paw_contact",
    "sh_angv_min",
    "snout_h_max",
    "*hindpaw_left_right_offset_mean_cm",
]


META_COLS = {
    "file_name",
    "group",
    "mouse_id",
    "mouse_ID",
    "day",
    "timepoint_day",
    "trial",
    "fps",
    "n_trials",
    "reason_end",
    "analysis_day_window",
}


def normalize_group_label(x: str) -> str:
    if pd.isna(x):
        return x
    s = str(x).strip()
    if s in {"sham", "sham_stroke"}:
        return "sham"
    if s in {"tDCS", "tDCS_stroke", "tdcs"}:
        return "tDCS"
    return s


def read_and_prepare_mouse_level_table(input_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    if "timepoint_day" in df.columns and "day" not in df.columns:
        df = df.rename(columns={"timepoint_day": "day"})
    if "mouse_ID" in df.columns and "mouse_id" not in df.columns:
        df = df.rename(columns={"mouse_ID": "mouse_id"})
    df["group"] = df["group"].apply(normalize_group_label)
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df["mouse_id"] = df["mouse_id"].astype(str)
    return df


def build_l1_pipeline(inner_cv, random_state: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            Cs=np.logspace(-2, 1, 10),
            cv=inner_cv,
            penalty="l1",
            solver="liblinear",
            scoring="balanced_accuracy",
            class_weight="balanced",
            max_iter=5000,
            refit=True,
            random_state=random_state,
        )),
    ])


def run_l1_feature_selection(X: pd.DataFrame, y: np.ndarray, cv_repeats: int = 10, random_state: int = 42):
    feature_names = list(X.columns)
    outer_cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=cv_repeats, random_state=random_state)

    coef_store = []
    sign_store = []
    perf_rows = []

    fold_id = 0
    for train_idx, test_idx in outer_cv.split(X, y):
        fold_id += 1
        print(f"Running outer fold {fold_id}...")

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        inner_splits = min(3, int(pd.Series(y_train).value_counts().min()))
        inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state + fold_id)

        model = build_l1_pipeline(inner_cv=inner_cv, random_state=random_state + fold_id)
        model.fit(X_train, y_train)

        clf = model.named_steps["clf"]
        coefs = clf.coef_.ravel()
        coef_store.append(np.abs(coefs))
        sign_store.append(np.sign(coefs))

        y_pred = model.predict(X_test)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        except Exception:
            auc = np.nan

        perf_rows.append({
            "fold": fold_id,
            "balanced_accuracy": float(bal_acc),
            "roc_auc": float(auc) if pd.notna(auc) else np.nan,
            "best_C": float(clf.C_[0]),
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        })

    coef_mat = np.vstack(coef_store)
    sign_mat = np.vstack(sign_store)

    ranking_df = pd.DataFrame({
        "feature": feature_names,
        "l1_abs_coef_mean": coef_mat.mean(axis=0),
        "l1_abs_coef_std": coef_mat.std(axis=0, ddof=1),
        "selection_frequency": (coef_mat > 1e-8).mean(axis=0),
        "nonzero_count": (coef_mat > 1e-8).sum(axis=0),
        "positive_coef_frequency": (sign_mat > 0).mean(axis=0),
        "negative_coef_frequency": (sign_mat < 0).mean(axis=0),
    })

    perf_df = pd.DataFrame(perf_rows)
    return ranking_df, perf_df


def main():
    parser = argparse.ArgumentParser(description="L1 Logistic Regression on fixed 10 PCA features")
    parser.add_argument("--mouse-level-csv", required=True, type=str, help="Mouse-level CSV input")
    parser.add_argument("--output-dir", required=True, type=str, help="Output directory")
    parser.add_argument("--group1", default="sham", type=str)
    parser.add_argument("--group2", default="tDCS", type=str)
    parser.add_argument("--days", nargs="+", type=float, default=[12, 13])
    parser.add_argument("--cv-repeats", default=10, type=int)
    parser.add_argument("--random-state", default=42, type=int)
    args = parser.parse_args()

    mouse_csv = Path(args.mouse_level_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_and_prepare_mouse_level_table(mouse_csv)
    df = df[df["group"].isin([args.group1, args.group2])]
    df = df[df["day"].isin(args.days)]

    X = df[FEATURES].copy()
    y = (df["group"] == args.group2).astype(int).to_numpy()

    ranking_df, perf_df = run_l1_feature_selection(X, y, cv_repeats=args.cv_repeats, random_state=args.random_state)

    ranking_df.to_csv(output_dir / "l1_feature_ranking_fixed10.csv", index=False)
    perf_df.to_csv(output_dir / "l1_model_performance_fixed10.csv", index=False)

    # --------------------------
    # Model performance summary
    # --------------------------
    summary_dict = {
        "balanced_accuracy_mean": perf_df["balanced_accuracy"].mean(),
        "balanced_accuracy_std": perf_df["balanced_accuracy"].std(ddof=1),
        "roc_auc_mean": perf_df["roc_auc"].mean(),
        "roc_auc_std": perf_df["roc_auc"].std(ddof=1),
        "best_C_mean": perf_df["best_C"].mean(),
        "n_folds": len(perf_df),
        "n_features": len(FEATURES),
    }

    summary_df = pd.DataFrame([summary_dict])
    summary_df.to_csv(output_dir / "l1_model_performance_summary_fixed10.csv", index=False)

    print("\nModel Performance Summary:")
    for k, v in summary_dict.items():
        print(f"{k}: {v:.3f}")
        print("Done.")
        print(f"Features ranked: {FEATURES}")
        print(f"Ranking saved to: {output_dir / 'l1_feature_ranking_fixed10.csv'}")
        print(f"Performance saved to: {output_dir / 'l1_model_performance_fixed10.csv'}")


if __name__ == "__main__":
    main()