from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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

GROUP_COLORS = {
    "sham": "#8E63BE",
    "tDCS": "#8C564B",
    "sham_stroke": "#8E63BE",
    "tDCS_stroke": "#8C564B",
}

# Global plot style
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10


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

    if "group" not in df.columns:
        raise ValueError("Input CSV must contain a 'group' column.")

    if "day" not in df.columns:
        raise ValueError("Input CSV must contain a 'day' column or 'timepoint_day'.")

    if "mouse_id" not in df.columns:
        raise ValueError("Input CSV must contain a 'mouse_id' column or 'mouse_ID'.")

    df["group"] = df["group"].apply(normalize_group_label)
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df["mouse_id"] = df["mouse_id"].astype(str)

    for col in df.columns:
        if col not in META_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def collapse_selected_days_per_mouse(
    df: pd.DataFrame,
    days: List[float],
    groups: List[str],
) -> pd.DataFrame:
    """
    Pool selected days into one row per mouse by median aggregation.
    """
    df = df.copy()
    df = df[df["day"].isin(days) & df["group"].isin(groups)].copy()

    if df.empty:
        return df

    feature_cols = [c for c in df.columns if c not in META_COLS]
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


def sanitize_filename(name: str) -> str:
    cleaned = name.replace("*", "star_")
    cleaned = cleaned.replace("/", "_")
    cleaned = cleaned.replace("\\", "_")
    cleaned = cleaned.replace(" ", "_")
    return cleaned


def save_boxplot(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    groups = ["sham", "tDCS"]
    data = []

    for group in groups:
        vals = pd.to_numeric(df.loc[df["group"] == group, feature], errors="coerce").dropna()
        data.append(vals.values)

    positions = [1.00, 1.22]

    fig, ax = plt.subplots(figsize=(5.2, 5))

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        showfliers=False,
        boxprops=dict(linewidth=1.3, edgecolor="black"),
        whiskerprops=dict(linewidth=1.2, color="black"),
        capprops=dict(linewidth=1.2, color="black"),
        medianprops=dict(color="none", linewidth=0),   # hide median line
        meanprops=dict(
            linestyle="-",
            linewidth=2.0,
            color="black",
            solid_capstyle="butt",
        ),
    )

    for patch, group in zip(bp["boxes"], groups):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_alpha(0.95)

    ax.set_xticks(positions)
    ax.set_xticklabels(groups)
    ax.set_xlim(0.85, 1.37)

    ax.set_title(f"{feature} - boxplot", pad=12)
    ax.set_ylabel(feature)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_violinplot(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    groups = ["sham", "tDCS"]
    data = []

    for group in groups:
        vals = pd.to_numeric(df.loc[df["group"] == group, feature], errors="coerce").dropna()
        data.append(vals.values)

    positions = [1.00, 1.22]

    fig, ax = plt.subplots(figsize=(5.2, 5))
    parts = ax.violinplot(
        data,
        positions=positions,
        widths=0.16,
        showmeans=True,
        showmedians=True,
        showextrema=True,
    )

    for body, group in zip(parts["bodies"], groups):
        body.set_facecolor(GROUP_COLORS[group])
        body.set_edgecolor("black")
        body.set_alpha(0.85)

    if "cmeans" in parts:
        parts["cmeans"].set_color("black")
        parts["cmeans"].set_linewidth(1.8)

    #if "cmedians" in parts:
     #   parts["cmedians"].set_color("white")
     #   parts["cmedians"].set_linewidth(1.5)

    if "cbars" in parts:
        parts["cbars"].set_color("black")
    if "cmins" in parts:
        parts["cmins"].set_color("black")
    if "cmaxes" in parts:
        parts["cmaxes"].set_color("black")

    ax.set_xticks(positions)
    ax.set_xticklabels(groups)
    ax.set_xlim(0.85, 1.37)

    ax.set_title(f"{feature} - violin plot", pad=12)
    ax.set_ylabel(feature)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_group_summary_csv(df: pd.DataFrame, features: List[str], output_path: Path) -> None:
    rows = []

    for feature in features:
        for group in ["sham", "tDCS"]:
            vals = pd.to_numeric(df.loc[df["group"] == group, feature], errors="coerce").dropna()

            rows.append({
                "feature": feature,
                "group": group,
                "n": int(vals.shape[0]),
                "mean": float(vals.mean()) if vals.shape[0] > 0 else np.nan,
                "median": float(vals.median()) if vals.shape[0] > 0 else np.nan,
                "std": float(vals.std(ddof=1)) if vals.shape[0] > 1 else np.nan,
                "min": float(vals.min()) if vals.shape[0] > 0 else np.nan,
                "max": float(vals.max()) if vals.shape[0] > 0 else np.nan,
            })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create boxplots and violin plots for selected features."
    )
    parser.add_argument("--mouse-level-csv", required=True, type=str, help="Input mouse-level CSV.")
    parser.add_argument("--output-dir", required=True, type=str, help="Output directory.")
    parser.add_argument("--days", nargs="+", default=[12, 13], type=float, help="Days to pool. Default: 12 13")
    parser.add_argument("--group1", default="sham", type=str, help="First group. Default: sham")
    parser.add_argument("--group2", default="tDCS", type=str, help="Second group. Default: tDCS")
    args = parser.parse_args()

    mouse_level_csv = Path(args.mouse_level_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    group1 = normalize_group_label(args.group1)
    group2 = normalize_group_label(args.group2)
    selected_days = [float(d) for d in args.days]

    df = read_and_prepare_mouse_level_table(mouse_level_csv)
    collapsed = collapse_selected_days_per_mouse(df, selected_days, [group1, group2])

    if collapsed.empty:
        raise ValueError(
            f"No rows found for groups={group1}, {group2} and days={selected_days}"
        )

    available_features = [f for f in FEATURES if f in collapsed.columns]
    missing_features = [f for f in FEATURES if f not in collapsed.columns]

    if len(available_features) == 0:
        raise ValueError("None of the selected features were found in the input CSV.")

    boxplot_dir = output_dir / "boxplots"
    violin_dir = output_dir / "violinplots"
    boxplot_dir.mkdir(parents=True, exist_ok=True)
    violin_dir.mkdir(parents=True, exist_ok=True)

    for feature in available_features:
        safe_name = sanitize_filename(feature)

        save_boxplot(
            df=collapsed,
            feature=feature,
            output_path=boxplot_dir / f"{safe_name}_boxplot.png",
        )

        save_violinplot(
            df=collapsed,
            feature=feature,
            output_path=violin_dir / f"{safe_name}_violinplot.png",
        )

    save_group_summary_csv(
        df=collapsed,
        features=available_features,
        output_path=output_dir / "feature_group_summary.csv",
    )

    with open(output_dir / "feature_list_used.txt", "w", encoding="utf-8") as f:
        for feat in available_features:
            f.write(f"{feat}\n")

    if len(missing_features) > 0:
        with open(output_dir / "missing_features.txt", "w", encoding="utf-8") as f:
            for feat in missing_features:
                f.write(f"{feat}\n")

    print("Visualization completed.")
    print(f"Input CSV: {mouse_level_csv}")
    print(f"Output directory: {output_dir}")
    print(f"Days pooled: {selected_days}")
    print(f"Groups used: {group1} vs {group2}")
    print(f"Available features plotted: {len(available_features)}")

    print("\nPlotted features:")
    for feat in available_features:
        print(f" - {feat}")

    if len(missing_features) > 0:
        print("\nMissing features:")
        for feat in missing_features:
            print(f" - {feat}")


if __name__ == "__main__":
    main()