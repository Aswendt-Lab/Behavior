from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


TOP_FEATURES = [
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


def normalize_group_label(x: str) -> str:
    if pd.isna(x):
        return x
    s = str(x).strip()
    if s in {"sham_stroke", "sham"}:
        return "sham"
    if s in {"tDCS_stroke", "tDCS", "tdcs"}:
        return "tDCS"
    return s


def ensure_output_dir(path_str: str | Path) -> Path:
    out = Path(path_str)
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_and_prepare_table(file_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    if "timepoint_day" in df.columns and "day" not in df.columns:
        df = df.rename(columns={"timepoint_day": "day"})

    if "mouse_ID" in df.columns and "mouse_id" not in df.columns:
        df = df.rename(columns={"mouse_ID": "mouse_id"})

    required = {"group", "mouse_id", "day"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["group"] = df["group"].apply(normalize_group_label)
    df["mouse_id"] = df["mouse_id"].astype(str)
    df["day"] = pd.to_numeric(df["day"], errors="coerce")

    non_numeric_cols = {
        "group", "mouse_id", "day", "file_name", "reason_end",
        "trial", "fps", "n_trials", "analysis_day_window"
    }

    for col in df.columns:
        if col not in non_numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def filter_and_pool_days(df: pd.DataFrame, days: list[float], groups: list[str]) -> pd.DataFrame:
    df = df[df["day"].isin(days) & df["group"].isin(groups)].copy()

    if df.empty:
        return df

    feature_cols = [
        c for c in df.columns
        if c not in {
            "group", "mouse_id", "day", "file_name", "reason_end",
            "trial", "fps", "n_trials", "analysis_day_window"
        }
    ]

    agg_dict = {col: "median" for col in feature_cols}
    pooled = df.groupby(["mouse_id", "group"], as_index=False).agg(agg_dict)
    pooled["analysis_day_window"] = "_".join(str(int(d)) for d in sorted(days))
    return pooled


def targeted_group_median_imputation(
    df: pd.DataFrame,
    target_mouse_id: str,
    target_group: str,
    target_feature: str,
) -> tuple[pd.DataFrame, float]:
    out = df.copy()

    if target_feature not in out.columns:
        raise ValueError(f"Feature '{target_feature}' was not found in the dataset.")

    mask_group = out["group"] == target_group
    mask_other_mice = out["mouse_id"].astype(str) != str(target_mouse_id)

    reference_values = pd.to_numeric(
        out.loc[mask_group & mask_other_mice, target_feature],
        errors="coerce"
    ).dropna()

    if reference_values.empty:
        raise ValueError("Reference group values are empty. Cannot impute target feature.")

    replacement_value = float(reference_values.median())

    target_mask = (out["mouse_id"].astype(str) == str(target_mouse_id)) & (out["group"] == target_group)
    if target_mask.sum() == 0:
        raise ValueError(f"Target mouse {target_mouse_id} in group {target_group} was not found.")

    out.loc[target_mask, target_feature] = replacement_value
    return out, replacement_value


def confidence_ellipse(x, y, ax, n_std=2.0, **kwargs):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2 or len(y) < 2:
        return

    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)

    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=theta,
        fill=False,
        **kwargs,
    )
    ax.add_patch(ellipse)


def run_pca(df: pd.DataFrame, features: list[str]):
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(f"Missing PCA features: {missing_features}")

    pca_df = df[["mouse_id", "group"] + features].dropna().copy()
    if pca_df.empty:
        raise ValueError("No rows remained after dropping NaNs for PCA.")

    X = pca_df[features].to_numpy(dtype=float)
    groups = pca_df["group"].to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)

    scores = pd.DataFrame({
        "mouse_id": pca_df["mouse_id"].values,
        "group": groups,
        "PC1": pcs[:, 0],
        "PC2": pcs[:, 1],
    })

    loadings = pd.DataFrame(
        pca.components_.T,
        index=features,
        columns=["PC1_loading", "PC2_loading"],
    ).reset_index().rename(columns={"index": "feature"})

    explained = pd.DataFrame({
        "PC": ["PC1", "PC2"],
        "explained_variance_ratio": pca.explained_variance_ratio_,
    })

    return pca, scores, loadings, explained


def save_pca_scatter(scores: pd.DataFrame, pca: PCA, groups: list[str], out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))

    for group in groups:
        sub = scores[scores["group"] == group]
        if len(sub) == 0:
            continue
        ax.scatter(sub["PC1"], sub["PC2"], label=group, alpha=0.85)
        confidence_ellipse(sub["PC1"].values, sub["PC2"].values, ax, linewidth=1.5)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.set_title("PCA with targeted feature imputation")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run PCA while keeping one mouse and imputing one outlier feature."
    )
    parser.add_argument("--input-csv", required=True, type=str, help="Path to mouse_level_median.csv")
    parser.add_argument("--output-dir", required=True, type=str, help="Directory to save outputs")
    parser.add_argument("--mouse-id", required=True, type=str, help="Target mouse ID, e.g. 623")
    parser.add_argument("--group", required=True, type=str, help="Target group, e.g. tDCS")
    parser.add_argument("--feature", default="sh_ang_mean", type=str, help="Feature to impute")
    parser.add_argument("--days", nargs="+", default=[12, 13], type=float, help="Days to pool, default: 12 13")
    parser.add_argument("--groups", nargs="+", default=["sham", "tDCS"], type=str, help="Groups to include")
    return parser.parse_args()


def main():
    args = parse_args()

    input_csv = Path(args.input_csv)
    output_dir = ensure_output_dir(args.output_dir)
    target_mouse_id = str(args.mouse_id)
    target_group = normalize_group_label(args.group)
    target_feature = args.feature
    days = [float(d) for d in args.days]
    groups = [normalize_group_label(g) for g in args.groups]

    df = read_and_prepare_table(input_csv)
    pooled = filter_and_pool_days(df, days=days, groups=groups)

    if pooled.empty:
        raise ValueError("No data remained after filtering selected days and groups.")

    original_value = pd.to_numeric(
        pooled.loc[
            (pooled["mouse_id"].astype(str) == target_mouse_id) & (pooled["group"] == target_group),
            target_feature
        ],
        errors="coerce"
    )

    if original_value.empty:
        raise ValueError("Target mouse/feature combination was not found.")

    original_value = float(original_value.iloc[0])

    imputed_df, replacement_value = targeted_group_median_imputation(
        pooled,
        target_mouse_id=target_mouse_id,
        target_group=target_group,
        target_feature=target_feature,
    )

    pca, scores, loadings, explained = run_pca(imputed_df, TOP_FEATURES)

    scores.to_csv(output_dir / "pca_scores_imputed.csv", index=False)
    loadings.to_csv(output_dir / "pca_loadings_imputed.csv", index=False)
    explained.to_csv(output_dir / "pca_explained_variance_imputed.csv", index=False)
    save_pca_scatter(scores, pca, groups, output_dir / "pca_scatter_imputed.png")

    summary = pd.DataFrame([{
        "target_mouse_id": target_mouse_id,
        "target_group": target_group,
        "imputed_feature": target_feature,
        "original_value": original_value,
        "replacement_value_group_median": replacement_value,
        "days_pooled": ",".join(map(str, days)),
    }])
    summary.to_csv(output_dir / "imputation_summary.csv", index=False)

    print("PCA with targeted feature imputation completed.")
    print(f"Input file: {input_csv}")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Target mouse: {target_mouse_id}")
    print(f"Target group: {target_group}")
    print(f"Imputed feature: {target_feature}")
    print(f"Original value: {original_value}")
    print(f"Replacement value (group median): {replacement_value}")


if __name__ == "__main__":
    main()