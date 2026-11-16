"""
@author: Motahare
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Set

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


def choose_feature_columns(df: pd.DataFrame) -> List[str]:
    feature_cols: List[str] = []
    for col in df.columns:
        if col in META_COLS:
            continue
        if str(col).startswith("Unnamed:"):
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)
            continue

        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0:
            feature_cols.append(col)

    return feature_cols


def read_and_prepare_mouse_level_table(input_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)

    if "timepoint_day" in df.columns and "day" not in df.columns:
        df = df.rename(columns={"timepoint_day": "day"})

    if "mouse_ID" in df.columns and "mouse_id" not in df.columns:
        df = df.rename(columns={"mouse_ID": "mouse_id"})

    if "group" not in df.columns:
        raise ValueError("Mouse-level CSV must contain a 'group' column.")

    if "day" not in df.columns:
        raise ValueError("Mouse-level CSV must contain a 'day' column or 'timepoint_day'.")

    if "mouse_id" not in df.columns:
        raise ValueError("Mouse-level CSV must contain a 'mouse_id' column or 'mouse_ID'.")

    df["group"] = df["group"].apply(normalize_group_label)
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df["mouse_id"] = df["mouse_id"].astype(str)

    feature_cols = choose_feature_columns(df)
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # If there are still repeated rows per mouse/day, aggregate them
    duplicate_count = df.duplicated(subset=["group", "mouse_id", "day"]).sum()
    if duplicate_count > 0:
        agg_dict = {col: "median" for col in feature_cols}
        df = (
            df.groupby(["group", "mouse_id", "day"], as_index=False)
            .agg(agg_dict)
            .copy()
        )

    return df


def read_stats_and_select_features(
    stats_csv: Path,
    effect_threshold: float = 0.6,
    fdr_threshold: float = 0.20,
) -> Set[str]:
    stats_df = pd.read_csv(stats_csv)

    required_cols = {"feature", "abs_recommended_effect_size", "fdr_p"}
    missing = required_cols - set(stats_df.columns)
    if missing:
        raise ValueError(
            f"Stats CSV is missing required columns: {sorted(missing)}"
        )

    stats_df["abs_recommended_effect_size"] = pd.to_numeric(
        stats_df["abs_recommended_effect_size"], errors="coerce"
    )
    stats_df["fdr_p"] = pd.to_numeric(stats_df["fdr_p"], errors="coerce")

    keep_mask = (
        (stats_df["abs_recommended_effect_size"] >= effect_threshold)
        | (stats_df["fdr_p"] < fdr_threshold)
    )

    selected = stats_df.loc[keep_mask, "feature"].dropna().astype(str).tolist()
    return set(selected)


def collapse_selected_days_per_mouse(
    df: pd.DataFrame,
    days: Sequence[float],
) -> pd.DataFrame:
    """
    Pool selected days into one row per mouse by median aggregation.
    """
    df = df.copy()
    df = df[df["day"].isin(days)].copy()

    if df.empty:
        return df

    feature_cols = choose_feature_columns(df)
    agg_dict = {col: "median" for col in feature_cols}

    collapsed = (
        df.groupby(["group", "mouse_id"], as_index=False)
        .agg(agg_dict)
        .copy()
    )

    collapsed["analysis_day_window"] = "_".join(
        str(int(d)) if float(d).is_integer() else str(d)
        for d in sorted(days)
    )

    return collapsed


def remove_bad_features(
    X: pd.DataFrame,
    max_missing_fraction: float = 0.30,
    min_unique_values: int = 3,
) -> List[str]:
    keep = []
    for col in X.columns:
        s = pd.to_numeric(X[col], errors="coerce")

        missing_fraction = s.isna().mean()
        unique_count = s.dropna().nunique()
        std_val = s.dropna().std(ddof=1) if s.dropna().shape[0] > 1 else 0.0

        if missing_fraction > max_missing_fraction:
            continue
        if unique_count < min_unique_values:
            continue
        if pd.isna(std_val) or std_val == 0:
            continue

        keep.append(col)

    return keep


def correlation_prune(
    ranking_df: pd.DataFrame,
    X: pd.DataFrame,
    top_k: int = 10,
    corr_threshold: float = 0.85,
) -> pd.DataFrame:
    if ranking_df.empty:
        return ranking_df.copy()

    X_num = X.copy()
    for col in X_num.columns:
        X_num[col] = pd.to_numeric(X_num[col], errors="coerce")

    X_imp = X_num.fillna(X_num.median(numeric_only=True))
    corr = X_imp.corr().abs()

    selected_features = []
    selected_rows = []

    for _, row in ranking_df.iterrows():
        feat = row["feature"]
        if feat not in corr.columns:
            continue

        too_correlated = False
        for sel in selected_features:
            if corr.loc[feat, sel] >= corr_threshold:
                too_correlated = True
                break

        if not too_correlated:
            selected_features.append(feat)
            selected_rows.append(row)

        if len(selected_rows) >= top_k:
            break

    if len(selected_rows) == 0:
        return pd.DataFrame(columns=ranking_df.columns)

    return pd.DataFrame(selected_rows).reset_index(drop=True)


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


def run_l1_feature_selection(
    X: pd.DataFrame,
    y: np.ndarray,
    cv_repeats: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_names = list(X.columns)

    class_counts = pd.Series(y).value_counts()
    min_class_n = int(class_counts.min())
    outer_splits = min(3, min_class_n)

    if outer_splits < 2:
        raise ValueError("Not enough samples per class for cross-validation.")

    outer_cv = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=cv_repeats,
        random_state=random_state,
    )

    coef_store = []
    sign_store = []
    perf_rows = []

    fold_id = 0

    for train_idx, test_idx in outer_cv.split(X, y):
        fold_id += 1
        print(f"Running outer fold {fold_id}...")

        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y[train_idx]
        y_test = y[test_idx]

        train_class_counts = pd.Series(y_train).value_counts()
        inner_splits = min(3, int(train_class_counts.min()))
        if inner_splits < 2:
            inner_splits = 2

        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state + fold_id,
        )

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
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
        })

    coef_mat = np.vstack(coef_store)
    sign_mat = np.vstack(sign_store)

    positive_freq = (sign_mat > 0).mean(axis=0)
    negative_freq = (sign_mat < 0).mean(axis=0)

    ranking_df = pd.DataFrame({
        "feature": feature_names,
        "l1_abs_coef_mean": coef_mat.mean(axis=0),
        "l1_abs_coef_std": coef_mat.std(axis=0, ddof=1),
        "selection_frequency": (coef_mat > 1e-8).mean(axis=0),
        "nonzero_count": (coef_mat > 1e-8).sum(axis=0),
        "positive_coef_frequency": positive_freq,
        "negative_coef_frequency": negative_freq,
    })

    max_coef = ranking_df["l1_abs_coef_mean"].max()
    if pd.isna(max_coef) or max_coef == 0:
        ranking_df["coef_strength_score"] = 0.0
    else:
        ranking_df["coef_strength_score"] = ranking_df["l1_abs_coef_mean"] / max_coef

    ranking_df["combined_score"] = (
        0.65 * ranking_df["selection_frequency"]
        + 0.35 * ranking_df["coef_strength_score"]
    )

    ranking_df = ranking_df.sort_values(
        by=["combined_score", "selection_frequency", "l1_abs_coef_mean"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    perf_df = pd.DataFrame(perf_rows)
    return ranking_df, perf_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prefiltered L1 Logistic Regression feature selection using mouse-level CSV + day12_13 feature statistics CSV."
    )
    parser.add_argument("--mouse-level-csv", required=True, type=str, help="Input mouse-level CSV.")
    parser.add_argument("--stats-csv", required=True, type=str, help="Input day12_13_feature_stats.csv.")
    parser.add_argument("--output-dir", required=True, type=str, help="Output directory.")
    parser.add_argument(
        "--days",
        nargs="+",
        default=[12, 13],
        type=float,
        help="Days to pool into one analysis window. Default: 12 13",
    )
    parser.add_argument("--group1", default="sham", type=str, help="First group. Default: sham")
    parser.add_argument("--group2", default="tDCS", type=str, help="Second group. Default: tDCS")
    parser.add_argument("--effect-threshold", default=0.6, type=float, help="Minimum abs_recommended_effect_size. Default: 0.6")
    parser.add_argument("--fdr-threshold", default=0.20, type=float, help="Maximum fdr_p for prefilter. Default: 0.20")
    parser.add_argument("--top-k", default=10, type=int, help="Number of final top features after correlation pruning.")
    parser.add_argument("--corr-threshold", default=0.85, type=float, help="Correlation threshold for pruning.")
    parser.add_argument("--max-missing-fraction", default=0.30, type=float, help="Maximum allowed missing fraction.")
    parser.add_argument("--cv-repeats", default=10, type=int, help="Number of repeated CV rounds.")
    parser.add_argument("--random-state", default=42, type=int, help="Random seed.")
    args = parser.parse_args()

    mouse_level_csv = Path(args.mouse_level_csv)
    stats_csv = Path(args.stats_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    group1 = normalize_group_label(args.group1)
    group2 = normalize_group_label(args.group2)
    selected_days = [float(d) for d in args.days]

    # Step 1: read both inputs
    df = read_and_prepare_mouse_level_table(mouse_level_csv)
    selected_from_stats = read_stats_and_select_features(
        stats_csv=stats_csv,
        effect_threshold=args.effect_threshold,
        fdr_threshold=args.fdr_threshold,
    )

    if len(selected_from_stats) == 0:
        raise ValueError(
            "No features passed the statistical prefilter. "
            "Try relaxing effect_threshold or fdr_threshold."
        )

    # Step 2: keep only requested groups
    df = df[df["group"].isin([group1, group2])].copy()

    # Step 3: pool selected days per mouse
    pooled = collapse_selected_days_per_mouse(df, selected_days)

    if pooled.empty:
        raise ValueError(f"No rows found for groups={group1}, {group2} and days={selected_days}")

    n_mice = pooled.groupby("group")["mouse_id"].nunique().to_dict()
    if group1 not in n_mice or group2 not in n_mice:
        raise ValueError(
            f"Could not find both groups after pooling. "
            f"Available groups: {sorted(pooled['group'].dropna().unique().tolist())}"
        )

    # Step 4: restrict to features selected by stats file
    all_feature_cols = choose_feature_columns(pooled)
    kept_features = [f for f in all_feature_cols if f in selected_from_stats]

    if len(kept_features) == 0:
        raise ValueError(
            "None of the statistically selected features are present in the mouse-level CSV."
        )

    X = pooled[kept_features].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Step 5: remove poor-quality ML features
    good_features = remove_bad_features(
        X,
        max_missing_fraction=args.max_missing_fraction,
        min_unique_values=3,
    )

    if len(good_features) == 0:
        raise ValueError("No valid features remain after ML quality filtering.")

    X = X[good_features].copy()
    y = (pooled["group"] == group2).astype(int).to_numpy()

    # Step 6: run L1 logistic regression
    ranking_df, perf_df = run_l1_feature_selection(
        X=X,
        y=y,
        cv_repeats=args.cv_repeats,
        random_state=args.random_state,
    )

    # Step 7: final correlation pruning
    top_df = correlation_prune(
        ranking_df=ranking_df,
        X=X,
        top_k=args.top_k,
        corr_threshold=args.corr_threshold,
    )

    # Step 8: save outputs
    pooled[["group", "mouse_id", "analysis_day_window"] + good_features].to_csv(
        output_dir / "pooled_dataset_used_for_prefiltered_l1.csv",
        index=False,
    )

    pd.DataFrame({
        "feature": kept_features
    }).to_csv(output_dir / "features_kept_after_stats_prefilter.csv", index=False)

    ranking_df.to_csv(output_dir / "prefiltered_l1_feature_ranking_full.csv", index=False)
    top_df.to_csv(output_dir / "prefiltered_l1_top_features_pruned.csv", index=False)
    perf_df.to_csv(output_dir / "prefiltered_l1_model_performance_by_fold.csv", index=False)

    perf_summary = pd.DataFrame([{
        "balanced_accuracy_mean": perf_df["balanced_accuracy"].mean(),
        "balanced_accuracy_std": perf_df["balanced_accuracy"].std(ddof=1),
        "roc_auc_mean": perf_df["roc_auc"].mean(),
        "roc_auc_std": perf_df["roc_auc"].std(ddof=1),
        "n_folds": len(perf_df),
        "n_features_after_stats_prefilter": len(kept_features),
        "n_features_after_ml_filter": len(good_features),
        "n_top_features_after_pruning": len(top_df),
        "group1_n_mice": n_mice.get(group1, 0),
        "group2_n_mice": n_mice.get(group2, 0),
    }])
    perf_summary.to_csv(output_dir / "prefiltered_l1_model_performance_summary.csv", index=False)

    with open(output_dir / "prefiltered_l1_top_features_list.txt", "w", encoding="utf-8") as f:
        for feat in top_df["feature"].tolist():
            f.write(f"{feat}\n")

    print("Done.")
    print(f"Mouse-level CSV: {mouse_level_csv}")
    print(f"Stats CSV: {stats_csv}")
    print(f"Output dir: {output_dir}")
    print(f"Days pooled for analysis: {selected_days}")
    print(f"Groups compared: {group1} vs {group2}")
    print(f"Unique mice in {group1}: {n_mice.get(group1, 0)}")
    print(f"Unique mice in {group2}: {n_mice.get(group2, 0)}")
    print(f"Features passing stats prefilter: {len(kept_features)}")
    print(f"Features passing ML quality filter: {len(good_features)}")
    print(f"Final top features after pruning: {len(top_df)}")
    print("\nTop features:")
    for feat in top_df["feature"].tolist():
        print(f" - {feat}")


if __name__ == "__main__":
    main()
