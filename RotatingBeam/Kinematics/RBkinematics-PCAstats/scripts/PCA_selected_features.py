from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# =========================
# DEFAULT SETTINGS
# =========================
DEFAULT_DAYS = [12, 13]
DEFAULT_GROUPS = ["sham", "tDCS"]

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

GROUP_COLORS = {
    "sham": "#8E63BE",
    "tDCS": "#8C564B",
    "sham_stroke": "#8E63BE",
    "tDCS_stroke": "#8C564B",
}


# =========================
# HELPERS
# =========================
def ensure_output_dir(path_str: str | Path) -> Path:
    out = Path(path_str)
    out.mkdir(parents=True, exist_ok=True)
    return out


def normalize_group_label(x: str) -> str:
    if pd.isna(x):
        return x
    s = str(x).strip()
    if s in {"sham_stroke", "sham"}:
        return "sham"
    if s in {"tDCS_stroke", "tDCS", "tdcs"}:
        return "tDCS"
    return s


def read_and_prepare_table(file_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    if "timepoint_day" in df.columns and "day" not in df.columns:
        df = df.rename(columns={"timepoint_day": "day"})

    if "mouse_ID" in df.columns and "mouse_id" not in df.columns:
        df = df.rename(columns={"mouse_ID": "mouse_id"})

    if "group" not in df.columns:
        raise ValueError("Column 'group' was not found in the input file.")

    if "day" not in df.columns:
        raise ValueError("Column 'day' or 'timepoint_day' was not found in the input file.")

    if "mouse_id" not in df.columns:
        raise ValueError("Column 'mouse_id' or 'mouse_ID' was not found in the input file.")

    df["group"] = df["group"].apply(normalize_group_label)
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df["mouse_id"] = df["mouse_id"].astype(str)

    non_numeric_meta = {
        "group",
        "mouse_id",
        "day",
        "file_name",
        "reason_end",
        "trial",
        "fps",
        "n_trials",
        "analysis_day_window",
    }

    for col in df.columns:
        if col not in non_numeric_meta:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def collapse_day_12_13(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert day 13 to day 12 so both belong to the same intended timepoint.
    """
    out = df.copy()
    out["day"] = pd.to_numeric(out["day"], errors="coerce")
    out.loc[out["day"] == 13, "day"] = 12
    return out


def filter_and_collapse_days(df: pd.DataFrame, days: list[float], groups: list[str]) -> pd.DataFrame:
    """
    Keep selected days and groups, collapse day 13 into day 12,
    then aggregate duplicate rows per mouse/group/day using median.
    """
    df = df[df["day"].isin(days) & df["group"].isin(groups)].copy()

    if df.empty:
        return df

    df = collapse_day_12_13(df)

    meta_cols = {
        "group",
        "mouse_id",
        "day",
        "file_name",
        "reason_end",
        "trial",
        "fps",
        "n_trials",
        "analysis_day_window",
    }

    feature_cols = [c for c in df.columns if c not in meta_cols]

    agg_dict = {col: "median" for col in feature_cols}

    collapsed = df.groupby(["mouse_id", "group", "day"], as_index=False).agg(agg_dict)
    collapsed["analysis_day_window"] = "day13_collapsed_into_day12"

    return collapsed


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


# =========================
# PCA
# =========================
def run_pca(df: pd.DataFrame, features: list[str]):
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(f"These features are missing in the file: {missing_features}")

    pca_df = df[["mouse_id", "group"] + features].dropna().copy()

    if pca_df.empty:
        raise ValueError("No rows remained for PCA after dropping NaN values.")

    X = pca_df[features].to_numpy(dtype=float)
    groups = pca_df["group"].to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)

    scores = pd.DataFrame(
        {
            "mouse_id": pca_df["mouse_id"].values,
            "group": groups,
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
        }
    )

    component_loadings = pd.DataFrame(
        pca.components_.T,
        index=features,
        columns=["PC1_loading", "PC2_loading"],
    ).reset_index().rename(columns={"index": "feature"})

    corr_loadings = pd.DataFrame(
        pca.components_.T * np.sqrt(pca.explained_variance_),
        index=features,
        columns=["PC1_corr_loading", "PC2_corr_loading"],
    ).reset_index().rename(columns={"index": "feature"})

    loadings = component_loadings.merge(corr_loadings, on="feature")

    explained = pd.DataFrame(
        {
            "PC": ["PC1", "PC2"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
        }
    )

    return pca, scores, loadings, explained


def save_pca_scatter(scores: pd.DataFrame, pca: PCA, groups: list[str], out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))

    for group in groups:
        sub = scores[scores["group"] == group]
        if len(sub) == 0:
            continue

        color = GROUP_COLORS.get(group, "#4C4C4C")

        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            label=group,
            alpha=0.85,
            s=80,
            color=color,
            edgecolors="none",
        )

        confidence_ellipse(
            sub["PC1"].values,
            sub["PC2"].values,
            ax,
            n_std=2.0,
            edgecolor="black",
            linewidth=1.8,
            alpha=0.95,
        )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)", labelpad=10)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)", labelpad=10)
    ax.set_title("PCA - day 13 collapsed into day 12", pad=14)
    ax.legend()
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_pca_biplot(scores: pd.DataFrame, pca: PCA, features: list[str], groups: list[str], out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 7))

    for group in groups:
        sub = scores[scores["group"] == group]
        if len(sub) == 0:
            continue

        color = GROUP_COLORS.get(group, "#4C4C4C")

        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            label=group,
            alpha=0.85,
            s=80,
            color=color,
            edgecolors="none",
        )

    loading_vectors = pca.components_.T

    pc1_range = max(np.max(np.abs(scores["PC1"])), 1e-6)
    pc2_range = max(np.max(np.abs(scores["PC2"])), 1e-6)

    arrow_scale_x = pc1_range * 0.55
    arrow_scale_y = pc2_range * 0.55

    for i, feature in enumerate(features):
        x = loading_vectors[i, 0] * arrow_scale_x
        y = loading_vectors[i, 1] * arrow_scale_y

        ax.arrow(
            0,
            0,
            x,
            y,
            color="black",
            alpha=0.8,
            width=0.003,
            head_width=0.08,
            length_includes_head=True,
            zorder=3,
        )

        offset_x = 10 if x >= 0 else -10
        offset_y = 8 if y >= 0 else -8
        ha = "left" if x >= 0 else "right"
        va = "bottom" if y >= 0 else "top"

        ax.annotate(
            feature,
            xy=(x, y),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=9,
        )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)", labelpad=10)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)", labelpad=10)
    ax.set_title("PCA Biplot - day 13 collapsed into day 12", pad=14)
    ax.legend()
    ax.grid(False)
    ax.margins(x=0.18, y=0.18)

    plt.tight_layout()

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.with_suffix(".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")

    plt.close()


# =========================
# CLI
# =========================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PCA on selected rotating beam features after collapsing day 13 into day 12."
    )
    parser.add_argument(
        "--input-csv",
        required=True,
        type=str,
        help="Path to mouse_level_median.csv",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Directory to save PCA results",
    )
    parser.add_argument(
        "--days",
        nargs="+",
        default=DEFAULT_DAYS,
        type=float,
        help="Days to include before collapsing. Default: 12 13",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=DEFAULT_GROUPS,
        type=str,
        help="Groups to include. Default: sham tDCS",
    )
    return parser.parse_args()


# =========================
# MAIN
# =========================
def main():
    args = parse_args()

    input_file = Path(args.input_csv)
    output_dir = ensure_output_dir(args.output_dir)
    days = [float(d) for d in args.days]
    groups = [normalize_group_label(g) for g in args.groups]

    df = read_and_prepare_table(input_file)
    df = filter_and_collapse_days(df, days, groups)

    if df.empty:
        raise ValueError("No data found for the selected days and groups.")

    pca, scores, loadings, explained = run_pca(df, TOP_FEATURES)

    scores.to_csv(output_dir / "pca_day13_collapsed_into_day12_scores.csv", index=False)
    loadings.to_csv(output_dir / "pca_day13_collapsed_into_day12_loadings.csv", index=False)
    explained.to_csv(output_dir / "pca_day13_collapsed_into_day12_explained_variance.csv", index=False)

    save_pca_scatter(scores, pca, groups, output_dir / "pca_day13_collapsed_into_day12_scatter.png")
    save_pca_biplot(scores, pca, TOP_FEATURES, groups, output_dir / "pca_day13_collapsed_into_day12_biplot.png")

    print("PCA analysis complete.")
    print(f"Input file: {input_file}")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Input days used before collapse: {days}")
    print(f"Groups used: {groups}")
    print("Logic: day 13 was collapsed into day 12.")

    print("\nFeatures used:")
    for f in TOP_FEATURES:
        print(f" - {f}")

    print("\nExplained variance:")
    for _, row in explained.iterrows():
        print(f"{row['PC']}: {row['explained_variance_ratio'] * 100:.2f}%")


if __name__ == "__main__":
    main()