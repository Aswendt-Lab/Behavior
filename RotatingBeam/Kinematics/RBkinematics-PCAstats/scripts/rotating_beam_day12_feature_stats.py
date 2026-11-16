"""
Day-12 two-group feature statistics for rotating beam mouse-level data.

Recommended input:
    mouse_level_median.csv
from the longitudinal statistics pipeline.

What this script does:
1. Reads a mouse-level CSV table.
2. Filters to one day and two groups.
3. Compares every numeric feature between the two groups.
4. Chooses Welch t-test if both groups look approximately normal,
   otherwise Mann-Whitney U test.
5. Computes two effect sizes:
   - Hedges' g
   - Cliff's delta
6. Applies FDR correction across all features.
7. Saves one CSV file with all results.

Example:
    python day12_feature_stats.py \
        --input-csv mouse_level_median.csv \
        --output-csv day12_feature_stats.csv \
        --day 12 \
        --group1 sham \
        --group2 tDCS
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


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


def safe_series_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def shapiro_safe(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 3:
        return np.nan, np.nan
    if arr.size > 5000:
        arr = arr[:5000]
    try:
        stat, p = stats.shapiro(arr)
        return float(stat), float(p)
    except Exception:
        return np.nan, np.nan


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


def hedges_g(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    n1 = len(x)
    n2 = len(y)

    if n1 < 2 or n2 < 2:
        return np.nan

    mean1 = np.mean(x)
    mean2 = np.mean(y)
    sd1 = np.std(x, ddof=1)
    sd2 = np.std(y, ddof=1)

    pooled_num = (n1 - 1) * sd1**2 + (n2 - 1) * sd2**2
    pooled_den = n1 + n2 - 2
    if pooled_den <= 0:
        return np.nan

    pooled_sd = np.sqrt(pooled_num / pooled_den)
    if pooled_sd == 0:
        return np.nan

    d = (mean1 - mean2) / pooled_sd
    correction = 1.0 - (3.0 / (4.0 * (n1 + n2) - 9.0))
    g = correction * d
    return float(g)


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    n1 = len(x)
    n2 = len(y)

    if n1 == 0 or n2 == 0:
        return np.nan

    greater = 0
    lower = 0

    for xi in x:
        greater += np.sum(xi > y)
        lower += np.sum(xi < y)

    delta = (greater - lower) / (n1 * n2)
    return float(delta)


def interpret_hedges_g(g: float) -> str:
    if pd.isna(g):
        return "nan"
    a = abs(g)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    if a < 1.2:
        return "large"
    return "very_large"


def interpret_cliffs_delta(d: float) -> str:
    if pd.isna(d):
        return "nan"
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def choose_test(x: np.ndarray, y: np.ndarray) -> Tuple[str, float, float, float, float]:
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    shapiro_p_x = shapiro_safe(x)[1]
    shapiro_p_y = shapiro_safe(y)[1]

    both_normal_like = (
        pd.notna(shapiro_p_x)
        and pd.notna(shapiro_p_y)
        and shapiro_p_x >= 0.05
        and shapiro_p_y >= 0.05
    )

    if len(x) < 2 or len(y) < 2:
        return "insufficient_data", np.nan, np.nan, shapiro_p_x, shapiro_p_y

    if both_normal_like:
        stat, p = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
        return "welch_t", float(stat), float(p), shapiro_p_x, shapiro_p_y

    stat, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return "mannwhitney_u", float(stat), float(p), shapiro_p_x, shapiro_p_y


def compare_feature(df: pd.DataFrame, feature: str, group1: str, group2: str) -> Dict[str, object]:
    x = safe_series_numeric(df.loc[df["group"] == group1, feature]).values.astype(float)
    y = safe_series_numeric(df.loc[df["group"] == group2, feature]).values.astype(float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    test_name, stat, p_value, shapiro_p_x, shapiro_p_y = choose_test(x, y)

    g = hedges_g(x, y)
    cd = cliffs_delta(x, y)

    mean_x = float(np.mean(x)) if len(x) > 0 else np.nan
    mean_y = float(np.mean(y)) if len(y) > 0 else np.nan
    median_x = float(np.median(x)) if len(x) > 0 else np.nan
    median_y = float(np.median(y)) if len(y) > 0 else np.nan
    std_x = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
    std_y = float(np.std(y, ddof=1)) if len(y) > 1 else np.nan

    if pd.notna(mean_x) and pd.notna(mean_y):
        if mean_x > mean_y:
            higher_in = group1
        elif mean_y > mean_x:
            higher_in = group2
        else:
            higher_in = "equal"
    else:
        higher_in = "nan"

    if (
        pd.notna(shapiro_p_x)
        and pd.notna(shapiro_p_y)
        and shapiro_p_x >= 0.05
        and shapiro_p_y >= 0.05
    ):
        effect_name = "hedges_g"
        effect_value = g
        effect_abs = abs(g) if pd.notna(g) else np.nan
        effect_interpretation = interpret_hedges_g(g)
    else:
        effect_name = "cliffs_delta"
        effect_value = cd
        effect_abs = abs(cd) if pd.notna(cd) else np.nan
        effect_interpretation = interpret_cliffs_delta(cd)

    return {
        "feature": feature,
        "group1": group1,
        "group2": group2,
        "n_group1": int(len(x)),
        "n_group2": int(len(y)),
        "mean_group1": mean_x,
        "mean_group2": mean_y,
        "median_group1": median_x,
        "median_group2": median_y,
        "std_group1": std_x,
        "std_group2": std_y,
        "higher_in": higher_in,
        "shapiro_p_group1": shapiro_p_x,
        "shapiro_p_group2": shapiro_p_y,
        "test_used": test_name,
        "statistic": stat,
        "p_value": p_value,
        "hedges_g": g,
        "abs_hedges_g": abs(g) if pd.notna(g) else np.nan,
        "hedges_g_interpretation": interpret_hedges_g(g),
        "cliffs_delta": cd,
        "abs_cliffs_delta": abs(cd) if pd.notna(cd) else np.nan,
        "cliffs_delta_interpretation": interpret_cliffs_delta(cd),
        "recommended_effect_size_name": effect_name,
        "recommended_effect_size": effect_value,
        "abs_recommended_effect_size": effect_abs,
        "recommended_effect_interpretation": effect_interpretation,
    }


def read_and_prepare_table(input_csv: Path) -> pd.DataFrame:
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

    feature_cols = choose_feature_columns(df)
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    duplicate_count = df.duplicated(subset=["group", "mouse_id", "day"]).sum()
    if duplicate_count > 0:
        agg_dict = {col: "median" for col in feature_cols}
        df = (
            df.groupby(["group", "mouse_id", "day"], as_index=False)
            .agg(agg_dict)
            .copy()
        )

    return df


def collapse_selected_days_per_mouse(df: pd.DataFrame, days: Sequence[float]) -> pd.DataFrame:
    """
    Pool selected days (e.g. 12 and 13) into one row per mouse by median aggregation.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute pooled-day p-values and effect sizes for all features.")
    parser.add_argument("--input-csv", required=True, type=str, help="Input mouse-level CSV.")
    parser.add_argument("--output-csv", required=True, type=str, help="Output CSV path.")
    parser.add_argument(
        "--days",
        nargs="+",
        default=[12, 13],
        type=float,
        help="Days to pool into one analysis window. Default: 12 13",
    )
    parser.add_argument("--group1", default="sham", type=str, help="First group. Default: sham")
    parser.add_argument("--group2", default="tDCS", type=str, help="Second group. Default: tDCS")
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)

    group1 = normalize_group_label(args.group1)
    group2 = normalize_group_label(args.group2)
    selected_days = [float(d) for d in args.days]

    df = read_and_prepare_table(input_csv)
    df = df[df["group"].isin([group1, group2])].copy()

    df_pooled = collapse_selected_days_per_mouse(df, selected_days)

    if df_pooled.empty:
        raise ValueError(f"No rows found for days={selected_days} and groups={group1}, {group2}")

    n_mice_per_group = df_pooled.groupby("group")["mouse_id"].nunique().to_dict()

    if group1 not in n_mice_per_group or group2 not in n_mice_per_group:
        raise ValueError(
            f"Could not find both groups after pooling. "
            f"Available groups: {sorted(df_pooled['group'].dropna().unique().tolist())}"
        )

    feature_cols = choose_feature_columns(df_pooled)

    results = []
    for feat in feature_cols:
        results.append(compare_feature(df_pooled, feat, group1, group2))

    results_df = pd.DataFrame(results)

    results_df["fdr_p"] = np.nan
    mask = results_df["p_value"].notna()
    if mask.sum() > 0:
        results_df.loc[mask, "fdr_p"] = multipletests(
            results_df.loc[mask, "p_value"].values,
            method="fdr_bh"
        )[1]

    results_df["significant_raw_0_05"] = results_df["p_value"] < 0.05
    results_df["significant_fdr_0_05"] = results_df["fdr_p"] < 0.05

    results_df = results_df.sort_values(
        by=["significant_fdr_0_05", "fdr_p", "abs_recommended_effect_size"],
        ascending=[False, True, False],
        na_position="last",
    ).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_csv, index=False)

    print("Done.")
    print(f"Input file: {input_csv}")
    print(f"Output file: {output_csv}")
    print(f"Days pooled for analysis: {selected_days}")
    print(f"Groups compared: {group1} vs {group2}")
    print(f"Unique mice in {group1}: {n_mice_per_group.get(group1, 0)}")
    print(f"Unique mice in {group2}: {n_mice_per_group.get(group2, 0)}")
    print(f"Number of tested features: {len(results_df)}")


if __name__ == "__main__":
    main()