# Motahare Mousavi 07.04.2026

import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection


DEFAULT_GROUPS = ["sham_stroke", "tDCS_stroke"]
DEFAULT_DAYS = [0, 2]
EXCLUDE_COLUMNS = {
    "file_name",
    "group",
    "timepoint_day",
    "day",
    "mouse_id",
    "trial",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate repeated trials to the subject level using both mean and median, "
            "compare day 0 vs day 2 with paired tests, remove consensus outliers, "
            "and apply FDR correction separately within each aggregation method."
        )
    )
    parser.add_argument("--input_csv", type=str, help="Path to the input CSV file.")
    parser.add_argument("--results_csv", type=str, help="Path to save the statistical results CSV.")
    parser.add_argument("--outliers_csv", type=str, help="Path to save the outlier summary CSV.")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=DEFAULT_GROUPS,
        help="Groups to include and pool together (default: sham_stroke tDCS_stroke).",
    )
    parser.add_argument(
        "--days",
        nargs=2,
        type=int,
        default=DEFAULT_DAYS,
        help="Two paired days to compare (default: 0 2).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Alpha level for normality tests and FDR correction (default: 0.05).",
    )
    parser.add_argument(
        "--min_pairs",
        type=int,
        default=3,
        help="Minimum number of paired observations required to run a test (default: 3).",
    )
    return parser.parse_args()


def prompt_if_missing(value: str, prompt_text: str) -> str:
    if value:
        return value
    user_value = ""
    while not user_value:
        user_value = input(prompt_text).strip().strip('"')
    return user_value


def ensure_parent_dir(file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names so the script works with this file and similar files.
    """
    rename_map = {}
    if "timepoint_day" in df.columns:
        rename_map["timepoint_day"] = "day"
    df = df.rename(columns=rename_map)
    required_columns = {"group", "mouse_id", "day", "trial"}
    missing_required = required_columns - set(df.columns)
    if missing_required:
        raise ValueError(f"Missing required columns: {sorted(missing_required)}")
    return df


def detect_outliers_iqr(series: pd.Series) -> pd.Series:
    clean = series.dropna()
    result = pd.Series(False, index=series.index)
    if clean.shape[0] < 4:
        return result

    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or np.isclose(iqr, 0):
        return result

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    result.loc[clean.index] = (clean < lower) | (clean > upper)
    return result


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    clean = series.dropna()
    result = pd.Series(False, index=series.index)
    if clean.shape[0] < 3:
        return result

    std = clean.std(ddof=1)
    if pd.isna(std) or np.isclose(std, 0):
        return result

    mean = clean.mean()
    zscores = (clean - mean) / std
    result.loc[clean.index] = zscores.abs() > threshold
    return result


def detect_outliers_modified_zscore(series: pd.Series, threshold: float = 3.5) -> pd.Series:
    clean = series.dropna()
    result = pd.Series(False, index=series.index)
    if clean.shape[0] < 3:
        return result

    median = clean.median()
    mad = np.median(np.abs(clean - median))
    if pd.isna(mad) or np.isclose(mad, 0):
        return result

    modified_z = 0.6745 * (clean - median) / mad
    result.loc[clean.index] = np.abs(modified_z) > threshold
    return result


def select_numeric_features(df: pd.DataFrame) -> List[str]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [col for col in numeric_cols if col not in EXCLUDE_COLUMNS]
    if not features:
        raise ValueError("No numeric feature columns were found for analysis.")
    return features


def aggregate_trials(df: pd.DataFrame, features: List[str], aggregation_method: str) -> pd.DataFrame:
    """
    Collapse repeated trials into one value per mouse, per group, and per day.
    """
    if aggregation_method not in {"mean", "median"}:
        raise ValueError("aggregation_method must be 'mean' or 'median'.")

    grouped = (
        df.groupby(["mouse_id", "group", "day"], as_index=False)[features]
        .agg(aggregation_method)
    )
    grouped["aggregation_method"] = aggregation_method

    trial_counts = (
        df.groupby(["mouse_id", "group", "day"], as_index=False)
        .size()
        .rename(columns={"size": "n_trials_used"})
    )
    grouped = grouped.merge(trial_counts, on=["mouse_id", "group", "day"], how="left")
    return grouped


def build_paired_feature_table(
    aggregated_df: pd.DataFrame,
    feature: str,
    day_a: int,
    day_b: int,
) -> pd.DataFrame:
    subset = aggregated_df[["mouse_id", "group", "day", "n_trials_used", feature]].copy()
    subset = subset.rename(columns={feature: "value"})

    wide_values = subset.pivot_table(
        index=["mouse_id", "group"],
        columns="day",
        values="value",
        aggfunc="first",
    )
    wide_trials = subset.pivot_table(
        index=["mouse_id", "group"],
        columns="day",
        values="n_trials_used",
        aggfunc="first",
    )

    wide_values = wide_values.rename(columns={day_a: f"day_{day_a}", day_b: f"day_{day_b}"})
    wide_trials = wide_trials.rename(columns={day_a: f"n_trials_day_{day_a}", day_b: f"n_trials_day_{day_b}"})

    wide = pd.concat([wide_values, wide_trials], axis=1).reset_index()

    required_cols = [
        "mouse_id",
        "group",
        f"day_{day_a}",
        f"day_{day_b}",
        f"n_trials_day_{day_a}",
        f"n_trials_day_{day_b}",
    ]
    for col in required_cols:
        if col not in wide.columns:
            wide[col] = np.nan

    return wide[required_cols]


def normality_test_on_differences(
    differences: pd.Series,
    alpha: float,
    min_pairs: int,
) -> Tuple[str, float, bool, str]:
    clean_diff = differences.dropna()
    if clean_diff.shape[0] < min_pairs:
        return "not_run", np.nan, False, f"Normality test skipped: fewer than {min_pairs} paired differences."

    if np.isclose(clean_diff.std(ddof=1), 0):
        return "not_run", np.nan, False, "Normality test skipped: paired differences have zero variance."

    stat, pvalue = stats.shapiro(clean_diff)
    is_normal = bool(pvalue > alpha)
    note = "Paired differences look normal." if is_normal else "Paired differences do not look normal."
    return "Shapiro-Wilk", float(pvalue), is_normal, note


def paired_test(day0: pd.Series, day2: pd.Series, alpha: float, min_pairs: int) -> Dict[str, object]:
    paired = pd.concat([day0.rename("day0"), day2.rename("day2")], axis=1).dropna()
    n_pairs = paired.shape[0]

    if n_pairs < min_pairs:
        return {
            "normality_test": "not_run",
            "normality_p": np.nan,
            "selected_test": "not_run",
            "test_statistic": np.nan,
            "raw_p": np.nan,
            "test_note": f"Hypothesis test skipped: fewer than {min_pairs} paired observations after cleaning.",
        }

    differences = paired["day2"] - paired["day0"]
    normality_test, normality_p, is_normal, normality_note = normality_test_on_differences(
        differences, alpha, min_pairs
    )

    if np.allclose(differences.to_numpy(), 0):
        return {
            "normality_test": normality_test,
            "normality_p": normality_p,
            "selected_test": "not_run",
            "test_statistic": 0.0,
            "raw_p": 1.0,
            "test_note": "All paired differences are zero.",
        }

    if is_normal:
        stat, pvalue = stats.ttest_rel(paired["day2"], paired["day0"], nan_policy="omit")
        return {
            "normality_test": normality_test,
            "normality_p": normality_p,
            "selected_test": "paired_t_test",
            "test_statistic": float(stat),
            "raw_p": float(pvalue),
            "test_note": normality_note,
        }

    try:
        stat, pvalue = stats.wilcoxon(paired["day2"], paired["day0"], alternative="two-sided", zero_method="wilcox")
        return {
            "normality_test": normality_test,
            "normality_p": normality_p,
            "selected_test": "wilcoxon_signed_rank",
            "test_statistic": float(stat),
            "raw_p": float(pvalue),
            "test_note": normality_note,
        }
    except ValueError:
        return {
            "normality_test": normality_test,
            "normality_p": normality_p,
            "selected_test": "not_run",
            "test_statistic": np.nan,
            "raw_p": np.nan,
            "test_note": "Wilcoxon could not be computed, likely due to too many zero differences.",
        }


def collect_outlier_rows(
    paired_df: pd.DataFrame,
    feature: str,
    aggregation_method: str,
    day_label: int,
    value_column: str,
) -> Tuple[List[Dict[str, object]], Set[str]]:
    """
    Detect outliers for one feature at one timepoint and decide which mice should be removed.
    A mouse is marked for removal if all three methods agree at that timepoint.
    """
    series = paired_df[value_column]
    method_frame = pd.DataFrame(
        {
            "iqr": detect_outliers_iqr(series),
            "zscore": detect_outliers_zscore(series),
            "modified_zscore": detect_outliers_modified_zscore(series),
        }
    )
    method_frame["n_methods_flagged"] = method_frame.sum(axis=1)
    method_frame["consensus_all_3_methods"] = method_frame["n_methods_flagged"] == 3

    remove_ids = set(
        paired_df.loc[method_frame["consensus_all_3_methods"], "mouse_id"].astype(str).tolist()
    )

    outlier_rows: List[Dict[str, object]] = []
    flagged_any = method_frame["n_methods_flagged"] > 0
    if flagged_any.any():
        flagged_indices = method_frame.index[flagged_any]
        for idx in flagged_indices:
            outlier_rows.append(
                {
                    "aggregation_method": aggregation_method,
                    "feature": feature,
                    "mouse_id": str(paired_df.loc[idx, "mouse_id"]),
                    "group": paired_df.loc[idx, "group"],
                    "day": day_label,
                    "value": paired_df.loc[idx, value_column],
                    "iqr_outlier": bool(method_frame.loc[idx, "iqr"]),
                    "zscore_outlier": bool(method_frame.loc[idx, "zscore"]),
                    "modified_zscore_outlier": bool(method_frame.loc[idx, "modified_zscore"]),
                    "n_methods_flagged": int(method_frame.loc[idx, "n_methods_flagged"]),
                    "consensus_all_3_methods": bool(method_frame.loc[idx, "consensus_all_3_methods"]),
                }
            )

    return outlier_rows, remove_ids


def analyze_feature(
    aggregated_df: pd.DataFrame,
    feature: str,
    aggregation_method: str,
    day_a: int,
    day_b: int,
    alpha: float,
    min_pairs: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    paired_df = build_paired_feature_table(aggregated_df, feature, day_a, day_b)
    paired_df = paired_df.dropna(subset=[f"day_{day_a}", f"day_{day_b}"]).copy()

    outlier_rows: List[Dict[str, object]] = []
    remove_ids: Set[str] = set()

    if not paired_df.empty:
        rows_day_a, remove_day_a = collect_outlier_rows(
            paired_df=paired_df,
            feature=feature,
            aggregation_method=aggregation_method,
            day_label=day_a,
            value_column=f"day_{day_a}",
        )
        rows_day_b, remove_day_b = collect_outlier_rows(
            paired_df=paired_df,
            feature=feature,
            aggregation_method=aggregation_method,
            day_label=day_b,
            value_column=f"day_{day_b}",
        )

        outlier_rows.extend(rows_day_a)
        outlier_rows.extend(rows_day_b)

        # Remove a mouse if consensus outlier detection happened at day A or day B.
        remove_ids = set(remove_day_a).union(remove_day_b)

    cleaned = paired_df[~paired_df["mouse_id"].astype(str).isin(remove_ids)].copy()
    test_info = paired_test(cleaned[f"day_{day_a}"], cleaned[f"day_{day_b}"], alpha, min_pairs)

    result_row = {
        "aggregation_method": aggregation_method,
        "feature": feature,
        "comparison": f"day_{day_b}_vs_day_{day_a}",
        "analysis_scope": "pooled_groups_after_trial_aggregation",
        "groups_included": ", ".join(sorted(aggregated_df["group"].dropna().astype(str).unique().tolist())),
        "n_pairs_before_outlier_removal": int(paired_df.shape[0]),
        "n_consensus_removed": int(len(remove_ids)),
        "removed_mouse_ids": "; ".join(sorted(remove_ids)) if remove_ids else "",
        "n_pairs_used_for_test": int(cleaned.shape[0]),
        f"mean_day_{day_a}": float(cleaned[f"day_{day_a}"].mean()) if not cleaned.empty else np.nan,
        f"mean_day_{day_b}": float(cleaned[f"day_{day_b}"].mean()) if not cleaned.empty else np.nan,
        f"median_day_{day_a}": float(cleaned[f"day_{day_a}"].median()) if not cleaned.empty else np.nan,
        f"median_day_{day_b}": float(cleaned[f"day_{day_b}"].median()) if not cleaned.empty else np.nan,
        f"mean_n_trials_day_{day_a}": float(cleaned[f"n_trials_day_{day_a}"].mean()) if not cleaned.empty else np.nan,
        f"mean_n_trials_day_{day_b}": float(cleaned[f"n_trials_day_{day_b}"].mean()) if not cleaned.empty else np.nan,
        "mean_difference_dayB_minus_dayA": float(
            (cleaned[f"day_{day_b}"] - cleaned[f"day_{day_a}"]).mean()
        ) if not cleaned.empty else np.nan,
        **test_info,
    }

    return result_row, outlier_rows


def apply_fdr_per_aggregation(results_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """
    Apply FDR separately for mean-based and median-based analyses.
    """
    results_df = results_df.copy()
    results_df["fdr_bh_p"] = np.nan
    results_df["significant_after_fdr"] = False
    results_df["fdr_scope"] = "within_aggregation_method"

    for aggregation_method, group_df in results_df.groupby("aggregation_method"):
        valid_mask = group_df["raw_p"].notna()
        valid_index = group_df.index[valid_mask]
        if len(valid_index) == 0:
            continue

        rejected, corrected_p = fdrcorrection(
            results_df.loc[valid_index, "raw_p"].to_numpy(),
            alpha=alpha,
        )
        results_df.loc[valid_index, "fdr_bh_p"] = corrected_p
        results_df.loc[valid_index, "significant_after_fdr"] = rejected

    return results_df


def main() -> None:
    args = parse_args()

    input_csv = prompt_if_missing(args.input_csv, "Enter input CSV path: ")
    results_csv = prompt_if_missing(args.results_csv, "Enter output path for results CSV: ")
    outliers_csv = prompt_if_missing(args.outliers_csv, "Enter output path for outliers CSV: ")

    input_path = Path(input_csv)
    results_path = Path(results_csv)
    outliers_path = Path(outliers_csv)

    ensure_parent_dir(results_path)
    ensure_parent_dir(outliers_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)
    df = standardize_columns(df)

    df = df.copy()
    df["group"] = df["group"].astype(str)
    df["mouse_id"] = df["mouse_id"].astype(str)
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")

    groups_to_use = set(args.groups)
    day_a, day_b = args.days

    filtered = df[df["group"].isin(groups_to_use) & df["day"].isin([day_a, day_b])].copy()
    if filtered.empty:
        raise ValueError("No rows left after filtering by the requested groups and days.")

    features = select_numeric_features(filtered)

    aggregated_mean = aggregate_trials(filtered, features, aggregation_method="mean")
    aggregated_median = aggregate_trials(filtered, features, aggregation_method="median")

    results: List[Dict[str, object]] = []
    all_outliers: List[Dict[str, object]] = []

    for aggregation_method, aggregated_df in [
        ("mean", aggregated_mean),
        ("median", aggregated_median),
    ]:
        for feature in features:
            result_row, outlier_rows = analyze_feature(
                aggregated_df=aggregated_df,
                feature=feature,
                aggregation_method=aggregation_method,
                day_a=day_a,
                day_b=day_b,
                alpha=args.alpha,
                min_pairs=args.min_pairs,
            )
            results.append(result_row)
            all_outliers.extend(outlier_rows)

    results_df = pd.DataFrame(results)
    results_df = apply_fdr_per_aggregation(results_df, alpha=args.alpha)
    results_df = results_df.sort_values(
        by=["aggregation_method", "significant_after_fdr", "fdr_bh_p", "raw_p", "feature"],
        ascending=[True, False, True, True, True],
    )

    if all_outliers:
        outliers_df = pd.DataFrame(all_outliers)
        consensus_map = (
            outliers_df.groupby(["aggregation_method", "feature", "mouse_id"])["consensus_all_3_methods"]
            .any()
            .rename("excluded_from_test_for_this_feature")
            .reset_index()
        )
        outliers_df = outliers_df.merge(
            consensus_map,
            on=["aggregation_method", "feature", "mouse_id"],
            how="left",
        )
        outliers_df = outliers_df.sort_values(
            by=["aggregation_method", "feature", "mouse_id", "day"]
        )
    else:
        outliers_df = pd.DataFrame(
            columns=[
                "aggregation_method",
                "feature",
                "mouse_id",
                "group",
                "day",
                "value",
                "iqr_outlier",
                "zscore_outlier",
                "modified_zscore_outlier",
                "n_methods_flagged",
                "consensus_all_3_methods",
                "excluded_from_test_for_this_feature",
            ]
        )

    results_df.to_csv(results_path, index=False)
    outliers_df.to_csv(outliers_path, index=False)

    print("Analysis completed successfully.")
    print(f"Input file: {input_path}")
    print(f"Results file: {results_path}")
    print(f"Outliers file: {outliers_path}")
    print(f"Included groups (pooled): {', '.join(args.groups)}")
    print(f"Compared days: {day_a} vs {day_b}")
    print(f"Number of tested features: {len(features)}")
    print(f"Number of result rows: {len(results_df)}")
    print(f"Number of outlier rows saved: {len(outliers_df)}")
    print("Aggregation methods analyzed: mean, median")


if __name__ == "__main__":
    main()
