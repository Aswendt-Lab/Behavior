# Motahare Mousavi 07.04.2026

import argparse
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


META_COLUMNS = ["group", "mouse_id", "timepoint_day", "trial"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter significant features, build mouse-level mean/median data, "
                    "remove outliers, and test day2 vs day12/13."
    )
    parser.add_argument("--raw_csv", type=str, help="Path to rotating_beam_features.csv")
    parser.add_argument("--significant_results_csv", type=str,
                        help="Path to rotating_beam_results_mean_median.csv")
    parser.add_argument("--previous_outliers_csv", type=str,
                        help="Path to rotating_beam_outliers_mean_median.csv")
    parser.add_argument("--filtered_trial_csv", type=str,
                        help="Output path for filtered trial-level CSV")
    parser.add_argument("--mouse_level_mean_csv", type=str,
                        help="Output path for mouse-level mean CSV")
    parser.add_argument("--mouse_level_median_csv", type=str,
                        help="Output path for mouse-level median CSV")
    parser.add_argument("--analysis_outliers_csv", type=str,
                        help="Output path for the outliers used in this analysis")
    parser.add_argument("--stats_csv", type=str, help="Output path for statistics CSV")
    parser.add_argument(
        "--late_pool_mode",
        type=str,
        default="day12_anchor",
        choices=["day12_anchor", "union_pool"],
        help="How to pool day 12 and day 13."
    )
    return parser.parse_args()


def prompt_if_missing(value: str, prompt_text: str) -> str:
    if value:
        return value
    return input(prompt_text).strip()


def normalize_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    ).fillna(False)


def get_significant_feature_map(results_df: pd.DataFrame) -> Dict[str, List[str]]:
    results_df = results_df.copy()
    results_df["significant_after_fdr"] = normalize_bool_series(results_df["significant_after_fdr"])

    sig = results_df.loc[results_df["significant_after_fdr"]].copy()

    feature_map = {}
    for agg_method in ["mean", "median"]:
        feats = (
            sig.loc[sig["aggregation_method"].astype(str).str.lower() == agg_method, "feature"]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
        )
        feature_map[agg_method] = feats
    return feature_map


def filter_raw_to_significant_features(raw_df: pd.DataFrame, feature_map: Dict[str, List[str]]) -> pd.DataFrame:
    selected_features = sorted(set(feature_map["mean"]).union(feature_map["median"]))
    keep_cols = [c for c in META_COLUMNS if c in raw_df.columns] + [c for c in selected_features if c in raw_df.columns]
    return raw_df.loc[:, keep_cols].copy()


def build_mouse_level_summary(filtered_trial_df: pd.DataFrame, features: List[str], agg_method: str) -> pd.DataFrame:
    if not features:
        return pd.DataFrame(columns=["group", "mouse_id", "day"] + features)

    if agg_method == "mean":
        mouse_df = (
            filtered_trial_df
            .groupby(["group", "mouse_id", "timepoint_day"], as_index=False)[features]
            .mean()
        )
    elif agg_method == "median":
        mouse_df = (
            filtered_trial_df
            .groupby(["group", "mouse_id", "timepoint_day"], as_index=False)[features]
            .median()
        )
    else:
        raise ValueError(f"Unknown aggregation method: {agg_method}")

    mouse_df = mouse_df.rename(columns={"timepoint_day": "day"})
    return mouse_df


def build_late_timepoint(mouse_df: pd.DataFrame, features: List[str], pool_mode: str) -> pd.DataFrame:
    if mouse_df.empty or not features:
        return pd.DataFrame(columns=["group", "mouse_id"] + features)

    day12 = mouse_df.loc[mouse_df["day"] == 12, ["group", "mouse_id"] + features].copy()
    day13 = mouse_df.loc[mouse_df["day"] == 13, ["group", "mouse_id"] + features].copy()

    idx_cols = ["group", "mouse_id"]
    day12 = day12.set_index(idx_cols)
    day13 = day13.set_index(idx_cols)

    if pool_mode == "day12_anchor":
        target_index = day12.index
    elif pool_mode == "union_pool":
        target_index = day12.index.union(day13.index)
    else:
        raise ValueError(f"Unsupported pool mode: {pool_mode}")

    day12 = day12.reindex(target_index)
    day13 = day13.reindex(target_index)

    late_values = {}
    for feat in features:
        late_values[feat] = pd.concat([day12[feat], day13[feat]], axis=1).mean(axis=1, skipna=True)

    late_df = pd.DataFrame(late_values, index=target_index).reset_index()
    return late_df


def prepare_previous_day2_outlier_sets(previous_outliers_df: pd.DataFrame,
                                       feature_map: Dict[str, List[str]]) -> Dict[Tuple[str, str, str], Set[str]]:
    previous_outliers_df = previous_outliers_df.copy()
    previous_outliers_df["excluded_from_test_for_this_feature"] = normalize_bool_series(
        previous_outliers_df["excluded_from_test_for_this_feature"]
    )

    selected_features = set(feature_map["mean"]).union(feature_map["median"])

    day2_prev = previous_outliers_df.loc[
        (previous_outliers_df["day"] == 2)
        & (previous_outliers_df["excluded_from_test_for_this_feature"])
        & (previous_outliers_df["feature"].astype(str).isin(selected_features))
    ].copy()

    outlier_sets: Dict[Tuple[str, str, str], Set[str]] = {}
    for _, row in day2_prev.iterrows():
        key = (str(row["aggregation_method"]).lower(), str(row["feature"]), str(row["group"]))
        outlier_sets.setdefault(key, set()).add(str(row["mouse_id"]))
    return outlier_sets


def zscore_flags(values: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    if len(values) < 3:
        return np.zeros(len(values), dtype=bool)
    std = np.nanstd(values, ddof=1)
    if std == 0 or np.isnan(std):
        return np.zeros(len(values), dtype=bool)
    z = np.abs((values - np.nanmean(values)) / std)
    return z > threshold


def modified_zscore_flags(values: np.ndarray, threshold: float = 3.5) -> np.ndarray:
    if len(values) < 3:
        return np.zeros(len(values), dtype=bool)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if mad == 0 or np.isnan(mad):
        return np.zeros(len(values), dtype=bool)
    mod_z = 0.6745 * (values - median) / mad
    return np.abs(mod_z) > threshold


def iqr_flags(values: np.ndarray, multiplier: float = 1.5) -> np.ndarray:
    if len(values) < 3:
        return np.zeros(len(values), dtype=bool)
    q1 = np.nanpercentile(values, 25)
    q3 = np.nanpercentile(values, 75)
    iqr = q3 - q1
    if iqr == 0 or np.isnan(iqr):
        return np.zeros(len(values), dtype=bool)
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (values < lower) | (values > upper)


def detect_late_outliers(late_df: pd.DataFrame, features: List[str], agg_method: str) -> pd.DataFrame:
    records = []

    for group_name in sorted(late_df["group"].dropna().unique()):
        grp_df = late_df.loc[late_df["group"] == group_name].copy()

        for feat in features:
            valid = grp_df.loc[grp_df[feat].notna(), ["mouse_id", feat]].copy()
            if valid.empty:
                continue

            vals = valid[feat].astype(float).to_numpy()

            iqr_out = iqr_flags(vals)
            z_out = zscore_flags(vals)
            modz_out = modified_zscore_flags(vals)

            valid["aggregation_method"] = agg_method
            valid["feature"] = feat
            valid["group"] = group_name
            valid["day"] = "late_day12or13"
            valid["value"] = vals
            valid["iqr_outlier"] = iqr_out
            valid["zscore_outlier"] = z_out
            valid["modified_zscore_outlier"] = modz_out
            valid["n_methods_flagged"] = iqr_out.astype(int) + z_out.astype(int) + modz_out.astype(int)
            valid["consensus_all_3_methods"] = valid["n_methods_flagged"] == 3
            valid["excluded_from_test_for_this_feature"] = valid["consensus_all_3_methods"]
            valid["source"] = "current_analysis_late"
            records.append(valid)

    if not records:
        return pd.DataFrame(columns=[
            "aggregation_method", "feature", "mouse_id", "group", "day", "value",
            "iqr_outlier", "zscore_outlier", "modified_zscore_outlier", "n_methods_flagged",
            "consensus_all_3_methods", "excluded_from_test_for_this_feature", "source"
        ])

    out_df = pd.concat(records, ignore_index=True)
    out_df = out_df[[
        "aggregation_method", "feature", "mouse_id", "group", "day", "value",
        "iqr_outlier", "zscore_outlier", "modified_zscore_outlier", "n_methods_flagged",
        "consensus_all_3_methods", "excluded_from_test_for_this_feature", "source"
    ]]
    return out_df


def safe_shapiro(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return np.nan
    if np.allclose(values, values[0]):
        return np.nan
    try:
        return float(stats.shapiro(values).pvalue)
    except Exception:
        return np.nan


def run_paired_test(day2: np.ndarray, late: np.ndarray) -> Tuple[str, float, float]:
    diffs = late - day2
    normality_p = safe_shapiro(diffs)

    if np.isfinite(normality_p) and normality_p > 0.05:
        try:
            res = stats.ttest_rel(day2, late, nan_policy="omit")
            return "paired_t_test", float(res.statistic), float(res.pvalue)
        except Exception:
            pass

    try:
        if np.allclose(diffs, 0):
            return "wilcoxon_signed_rank", np.nan, 1.0
        res = stats.wilcoxon(day2, late, zero_method="wilcox", correction=False, alternative="two-sided", mode="auto")
        return "wilcoxon_signed_rank", float(res.statistic), float(res.pvalue)
    except Exception:
        return "wilcoxon_signed_rank", np.nan, np.nan


def run_independent_test(x: np.ndarray, y: np.ndarray) -> Tuple[str, float, float, float, float]:
    normality_x = safe_shapiro(x)
    normality_y = safe_shapiro(y)

    both_normal = (
        np.isfinite(normality_x)
        and np.isfinite(normality_y)
        and normality_x > 0.05
        and normality_y > 0.05
    )

    if both_normal:
        try:
            res = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
            return "welch_t_test", float(res.statistic), float(res.pvalue), normality_x, normality_y
        except Exception:
            pass

    try:
        res = stats.mannwhitneyu(x, y, alternative="two-sided")
        return "mannwhitney_u", float(res.statistic), float(res.pvalue), normality_x, normality_y
    except Exception:
        return "mannwhitney_u", np.nan, np.nan, normality_x, normality_y


def apply_fdr_by_family(stats_df: pd.DataFrame) -> pd.DataFrame:
    stats_df = stats_df.copy()
    stats_df["fdr_bh_p"] = np.nan
    stats_df["significant_after_fdr"] = False

    family_cols = ["aggregation_method", "comparison"]
    for _, idx in stats_df.groupby(family_cols).groups.items():
        idx = list(idx)
        raw_p = pd.to_numeric(stats_df.loc[idx, "raw_p"], errors="coerce")
        valid_mask = raw_p.notna()
        valid_idx = list(raw_p.index[valid_mask])

        if not valid_idx:
            continue

        rejected, p_adj, _, _ = multipletests(raw_p.loc[valid_idx], alpha=0.05, method="fdr_bh")
        stats_df.loc[valid_idx, "fdr_bh_p"] = p_adj
        stats_df.loc[valid_idx, "significant_after_fdr"] = rejected

    stats_df["fdr_scope"] = "within_aggregation_and_comparison"
    return stats_df


def main() -> None:
    args = parse_args()

    raw_csv = prompt_if_missing(args.raw_csv, "Enter path to rotating_beam_features.csv: ")
    significant_results_csv = prompt_if_missing(
        args.significant_results_csv,
        "Enter path to rotating_beam_results_mean_median.csv: "
    )
    previous_outliers_csv = prompt_if_missing(
        args.previous_outliers_csv,
        "Enter path to rotating_beam_outliers_mean_median.csv: "
    )
    filtered_trial_csv = prompt_if_missing(
        args.filtered_trial_csv,
        "Enter output path for filtered trial-level CSV: "
    )
    mouse_level_mean_csv = prompt_if_missing(
        args.mouse_level_mean_csv,
        "Enter output path for mouse-level mean CSV: "
    )
    mouse_level_median_csv = prompt_if_missing(
        args.mouse_level_median_csv,
        "Enter output path for mouse-level median CSV: "
    )
    analysis_outliers_csv = prompt_if_missing(
        args.analysis_outliers_csv,
        "Enter output path for analysis outliers CSV: "
    )
    stats_csv = prompt_if_missing(
        args.stats_csv,
        "Enter output path for final statistics CSV: "
    )

    raw_df = pd.read_csv(raw_csv)
    results_df = pd.read_csv(significant_results_csv)
    previous_outliers_df = pd.read_csv(previous_outliers_csv)

    feature_map = get_significant_feature_map(results_df)
    filtered_trial_df = filter_raw_to_significant_features(raw_df, feature_map)
    filtered_trial_df.to_csv(filtered_trial_csv, index=False)

    mean_mouse_df = build_mouse_level_summary(filtered_trial_df, feature_map["mean"], "mean")
    median_mouse_df = build_mouse_level_summary(filtered_trial_df, feature_map["median"], "median")
    mean_mouse_df.to_csv(mouse_level_mean_csv, index=False)
    median_mouse_df.to_csv(mouse_level_median_csv, index=False)

    agg_to_mouse_df = {"mean": mean_mouse_df, "median": median_mouse_df}
    previous_day2_outliers = prepare_previous_day2_outlier_sets(previous_outliers_df, feature_map)

    all_outlier_records = []
    stats_records = []

    previous_selected = previous_outliers_df.copy()
    previous_selected["excluded_from_test_for_this_feature"] = normalize_bool_series(
        previous_selected["excluded_from_test_for_this_feature"]
    )
    previous_selected = previous_selected.loc[
        (previous_selected["day"] == 2)
        & (previous_selected["feature"].astype(str).isin(set(feature_map["mean"]).union(feature_map["median"])))
    ].copy()
    previous_selected["source"] = "previous_script_day2"
    all_outlier_records.append(previous_selected[[
        "aggregation_method", "feature", "mouse_id", "group", "day", "value",
        "iqr_outlier", "zscore_outlier", "modified_zscore_outlier", "n_methods_flagged",
        "consensus_all_3_methods", "excluded_from_test_for_this_feature", "source"
    ]])

    for agg_method, mouse_df in agg_to_mouse_df.items():
        features = feature_map[agg_method]
        if not features:
            continue

        day2_df = mouse_df.loc[mouse_df["day"] == 2, ["group", "mouse_id"] + features].copy()
        late_df = build_late_timepoint(mouse_df, features, args.late_pool_mode)

        late_outliers_df = detect_late_outliers(late_df, features, agg_method)
        all_outlier_records.append(late_outliers_df)

        late_outlier_sets: Dict[Tuple[str, str, str], Set[str]] = {}
        if not late_outliers_df.empty:
            selected_late = late_outliers_df.loc[late_outliers_df["excluded_from_test_for_this_feature"]].copy()
            for _, row in selected_late.iterrows():
                key = (agg_method, str(row["feature"]), str(row["group"]))
                late_outlier_sets.setdefault(key, set()).add(str(row["mouse_id"]))

        for group_name in ["sham_stroke", "tDCS_stroke"]:
            grp_day2 = day2_df.loc[day2_df["group"] == group_name].copy()
            grp_late = late_df.loc[late_df["group"] == group_name].copy()

            common_mice = sorted(set(grp_day2["mouse_id"].astype(str)).intersection(set(grp_late["mouse_id"].astype(str))))

            for feat in features:
                day2_map = grp_day2.set_index(grp_day2["mouse_id"].astype(str))[feat].to_dict()
                late_map = grp_late.set_index(grp_late["mouse_id"].astype(str))[feat].to_dict()

                paired_rows = []
                for mouse_id in common_mice:
                    v2 = day2_map.get(mouse_id, np.nan)
                    vl = late_map.get(mouse_id, np.nan)
                    if pd.notna(v2) and pd.notna(vl):
                        paired_rows.append((mouse_id, float(v2), float(vl)))

                n_pairs_before = len(paired_rows)

                prev_out_ids = previous_day2_outliers.get((agg_method, feat, group_name), set())
                late_out_ids = late_outlier_sets.get((agg_method, feat, group_name), set())
                excluded_ids = {m for m, _, _ in paired_rows if (m in prev_out_ids) or (m in late_out_ids)}

                clean_rows = [(m, v2, vl) for m, v2, vl in paired_rows if m not in excluded_ids]
                n_pairs_after = len(clean_rows)

                if n_pairs_after >= 2:
                    clean_day2 = np.array([row[1] for row in clean_rows], dtype=float)
                    clean_late = np.array([row[2] for row in clean_rows], dtype=float)
                    selected_test, test_stat, raw_p = run_paired_test(clean_day2, clean_late)
                    diffs = clean_late - clean_day2
                    normality_p = safe_shapiro(diffs)
                    desc_a_mean = float(np.mean(clean_day2))
                    desc_b_mean = float(np.mean(clean_late))
                    desc_a_median = float(np.median(clean_day2))
                    desc_b_median = float(np.median(clean_late))
                else:
                    selected_test, test_stat, raw_p = np.nan, np.nan, np.nan
                    normality_p = np.nan
                    desc_a_mean = np.nan
                    desc_b_mean = np.nan
                    desc_a_median = np.nan
                    desc_b_median = np.nan

                stats_records.append({
                    "aggregation_method": agg_method,
                    "feature": feat,
                    "comparison": f"{group_name}: day2_vs_day12or13_pooled",
                    "analysis_scope": "within_group_paired",
                    "group_a": group_name,
                    "group_b": np.nan,
                    "pool_mode": args.late_pool_mode,
                    "n_late_candidates_before_pairing": int(grp_late["mouse_id"].astype(str).nunique()),
                    "n_day2_candidates_before_pairing": int(grp_day2["mouse_id"].astype(str).nunique()),
                    "n_pairs_before_outlier_removal": n_pairs_before,
                    "n_previous_day2_outliers_removed": len({m for m in prev_out_ids if m in {r[0] for r in paired_rows}}),
                    "n_current_late_outliers_removed": len({m for m in late_out_ids if m in {r[0] for r in paired_rows}}),
                    "n_total_removed": len(excluded_ids),
                    "removed_mouse_ids": ";".join(sorted(excluded_ids)) if excluded_ids else "",
                    "n_pairs_used": n_pairs_after,
                    "descriptor_day2_mean": desc_a_mean,
                    "descriptor_late_mean": desc_b_mean,
                    "descriptor_day2_median": desc_a_median,
                    "descriptor_late_median": desc_b_median,
                    "normality_test": "shapiro",
                    "normality_p": normality_p,
                    "selected_test": selected_test,
                    "test_statistic": test_stat,
                    "raw_p": raw_p,
                    "n_group_a": np.nan,
                    "n_group_b": np.nan,
                    "normality_p_group_a": np.nan,
                    "normality_p_group_b": np.nan,
                })

        sham_late = late_df.loc[late_df["group"] == "sham_stroke"].copy()
        tdcs_late = late_df.loc[late_df["group"] == "tDCS_stroke"].copy()

        sham_ids_all = set(sham_late["mouse_id"].astype(str))
        tdcs_ids_all = set(tdcs_late["mouse_id"].astype(str))

        for feat in features:
            sham_prev_out = set()
            tdcs_prev_out = set()
            sham_late_out = late_outlier_sets.get((agg_method, feat, "sham_stroke"), set())
            tdcs_late_out = late_outlier_sets.get((agg_method, feat, "tDCS_stroke"), set())

            sham_clean = sham_late.loc[
                sham_late[feat].notna() & (~sham_late["mouse_id"].astype(str).isin(sham_late_out)),
                ["mouse_id", feat]
            ].copy()

            tdcs_clean = tdcs_late.loc[
                tdcs_late[feat].notna() & (~tdcs_late["mouse_id"].astype(str).isin(tdcs_late_out)),
                ["mouse_id", feat]
            ].copy()

            x = sham_clean[feat].astype(float).to_numpy()
            y = tdcs_clean[feat].astype(float).to_numpy()

            if len(x) >= 2 and len(y) >= 2:
                selected_test, test_stat, raw_p, norm_x, norm_y = run_independent_test(x, y)
                desc_a_mean = float(np.mean(x))
                desc_b_mean = float(np.mean(y))
                desc_a_median = float(np.median(x))
                desc_b_median = float(np.median(y))
            else:
                selected_test, test_stat, raw_p = np.nan, np.nan, np.nan
                norm_x, norm_y = np.nan, np.nan
                desc_a_mean = np.nan
                desc_b_mean = np.nan
                desc_a_median = np.nan
                desc_b_median = np.nan

            removed_ids = sorted(sham_late_out.union(tdcs_late_out))

            stats_records.append({
                "aggregation_method": agg_method,
                "feature": feat,
                "comparison": "day12or13_pooled: sham_stroke_vs_tDCS_stroke",
                "analysis_scope": "between_group_independent",
                "group_a": "sham_stroke",
                "group_b": "tDCS_stroke",
                "pool_mode": args.late_pool_mode,
                "n_late_candidates_before_pairing": np.nan,
                "n_day2_candidates_before_pairing": np.nan,
                "n_pairs_before_outlier_removal": np.nan,
                "n_previous_day2_outliers_removed": 0,
                "n_current_late_outliers_removed": len(removed_ids),
                "n_total_removed": len(removed_ids),
                "removed_mouse_ids": ";".join(removed_ids) if removed_ids else "",
                "n_pairs_used": np.nan,
                "descriptor_day2_mean": np.nan,
                "descriptor_late_mean": np.nan,
                "descriptor_day2_median": np.nan,
                "descriptor_late_median": np.nan,
                "normality_test": "shapiro",
                "normality_p": np.nan,
                "selected_test": selected_test,
                "test_statistic": test_stat,
                "raw_p": raw_p,
                "n_group_a": len(x),
                "n_group_b": len(y),
                "n_group_a_before_outlier_removal": len(sham_ids_all),
                "n_group_b_before_outlier_removal": len(tdcs_ids_all),
                "normality_p_group_a": norm_x,
                "normality_p_group_b": norm_y,
                "descriptor_group_a_mean": desc_a_mean,
                "descriptor_group_b_mean": desc_b_mean,
                "descriptor_group_a_median": desc_a_median,
                "descriptor_group_b_median": desc_b_median,
            })

    outliers_used_df = pd.concat(all_outlier_records, ignore_index=True)
    outliers_used_df.to_csv(analysis_outliers_csv, index=False)

    stats_df = pd.DataFrame(stats_records)
    stats_df = apply_fdr_by_family(stats_df)
    stats_df.to_csv(stats_csv, index=False)

    print("Done.")
    print(f"Filtered trial-level CSV saved to: {filtered_trial_csv}")
    print(f"Mouse-level mean CSV saved to: {mouse_level_mean_csv}")
    print(f"Mouse-level median CSV saved to: {mouse_level_median_csv}")
    print(f"Analysis outliers CSV saved to: {analysis_outliers_csv}")
    print(f"Statistics CSV saved to: {stats_csv}")


if __name__ == "__main__":
    main()
