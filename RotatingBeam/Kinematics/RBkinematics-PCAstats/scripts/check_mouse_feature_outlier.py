from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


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


def read_and_prepare_table(file_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    if "timepoint_day" in df.columns and "day" not in df.columns:
        df = df.rename(columns={"timepoint_day": "day"})

    if "mouse_ID" in df.columns and "mouse_id" not in df.columns:
        df = df.rename(columns={"mouse_ID": "mouse_id"})

    required = {"group", "mouse_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["group"] = df["group"].apply(normalize_group_label)
    df["mouse_id"] = df["mouse_id"].astype(str)

    if "day" in df.columns:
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
    """
    Keep selected days and groups, then pool rows into one row per mouse
    by taking the median across available rows.
    """
    if "day" not in df.columns:
        raise ValueError("Column 'day' was not found in the input file.")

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
    return pooled


def safe_mad(x: np.ndarray) -> float:
    median_value = np.nanmedian(x)
    return float(np.nanmedian(np.abs(x - median_value)))


def analyze_one_feature(values: np.ndarray, target_value: float) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 3 or not np.isfinite(target_value):
        return {
            "n_reference": len(values),
            "mean_reference": np.nan,
            "median_reference": np.nan,
            "std_reference": np.nan,
            "z_score": np.nan,
            "robust_z_score": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "iqr": np.nan,
            "lower_fence": np.nan,
            "upper_fence": np.nan,
            "outlier_z_2": False,
            "outlier_z_3": False,
            "outlier_robust_z_3_5": False,
            "outlier_iqr_1_5": False,
        }

    mean_ref = float(np.nanmean(values))
    median_ref = float(np.nanmedian(values))
    std_ref = float(np.nanstd(values, ddof=1)) if len(values) > 1 else np.nan

    if np.isfinite(std_ref) and std_ref > 0:
        z_score = float((target_value - mean_ref) / std_ref)
    else:
        z_score = np.nan

    mad = safe_mad(values)
    if np.isfinite(mad) and mad > 0:
        robust_z = float(0.6745 * (target_value - median_ref) / mad)
    else:
        robust_z = np.nan

    q1 = float(np.nanpercentile(values, 25))
    q3 = float(np.nanpercentile(values, 75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    outlier_iqr = bool(target_value < lower_fence or target_value > upper_fence)

    return {
        "n_reference": len(values),
        "mean_reference": mean_ref,
        "median_reference": median_ref,
        "std_reference": std_ref,
        "z_score": z_score,
        "robust_z_score": robust_z,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "outlier_z_2": bool(np.isfinite(z_score) and abs(z_score) >= 2.0),
        "outlier_z_3": bool(np.isfinite(z_score) and abs(z_score) >= 3.0),
        "outlier_robust_z_3_5": bool(np.isfinite(robust_z) and abs(robust_z) >= 3.5),
        "outlier_iqr_1_5": outlier_iqr,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Check whether one mouse is an outlier in selected raw features within its own group."
    )
    parser.add_argument("--input-csv", required=True, type=str, help="Path to mouse_level_median.csv")
    parser.add_argument("--output-csv", required=True, type=str, help="Path to save the output CSV")
    parser.add_argument("--mouse-id", required=True, type=str, help="Mouse ID to check, for example 623")
    parser.add_argument("--group", required=True, type=str, help="Mouse group, for example tDCS")
    parser.add_argument("--days", nargs="+", default=[12, 13], type=float, help="Days to pool, default: 12 13")
    parser.add_argument(
        "--include-mouse-in-reference",
        action="store_true",
        help="If set, include the target mouse in the reference group. Default: excluded."
    )
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    mouse_id = str(args.mouse_id)
    group = normalize_group_label(args.group)
    days = [float(d) for d in args.days]

    df = read_and_prepare_table(input_csv)
    pooled = filter_and_pool_days(df, days=days, groups=[group])

    if pooled.empty:
        raise ValueError("No data remained after filtering by selected days and group.")

    if mouse_id not in pooled["mouse_id"].astype(str).tolist():
        raise ValueError(f"Mouse ID {mouse_id} was not found in the pooled dataset.")

    target_row = pooled[(pooled["mouse_id"].astype(str) == mouse_id) & (pooled["group"] == group)]
    if target_row.empty:
        raise ValueError(f"Mouse ID {mouse_id} was not found in group {group}.")

    target_row = target_row.iloc[0]

    results = []
    for feat in TOP_FEATURES:
        if feat not in pooled.columns:
            results.append({
                "feature": feat,
                "mouse_id": mouse_id,
                "group": group,
                "mouse_value": np.nan,
                "note": "feature_not_found_in_input"
            })
            continue

        target_value = pd.to_numeric(target_row[feat], errors="coerce")

        reference_df = pooled[pooled["group"] == group].copy()
        if not args.include_mouse_in_reference:
            reference_df = reference_df[reference_df["mouse_id"].astype(str) != mouse_id].copy()

        reference_values = pd.to_numeric(reference_df[feat], errors="coerce").to_numpy(dtype=float)

        stats_dict = analyze_one_feature(reference_values, target_value)

        if np.isfinite(target_value) and np.isfinite(stats_dict["median_reference"]):
            if target_value > stats_dict["median_reference"]:
                direction = "higher_than_group_median"
            elif target_value < stats_dict["median_reference"]:
                direction = "lower_than_group_median"
            else:
                direction = "equal_to_group_median"
        else:
            direction = "unknown"

        results.append({
            "feature": feat,
            "mouse_id": mouse_id,
            "group": group,
            "mouse_value": target_value,
            "direction_vs_group_median": direction,
            **stats_dict,
            "note": ""
        })

    results_df = pd.DataFrame(results)

    flag_cols = [
        "outlier_z_2",
        "outlier_z_3",
        "outlier_robust_z_3_5",
        "outlier_iqr_1_5",
    ]
    existing_flag_cols = [c for c in flag_cols if c in results_df.columns]
    results_df["n_outlier_flags"] = results_df[existing_flag_cols].sum(axis=1)

    results_df = results_df.sort_values(
        by=["n_outlier_flags", "outlier_robust_z_3_5", "outlier_iqr_1_5"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_csv, index=False)

    print("Feature-level outlier check completed.")
    print(f"Mouse checked: {mouse_id}")
    print(f"Group: {group}")
    print(f"Days pooled: {days}")
    print(f"Output saved to: {output_csv}")

    print("\nSummary:")
    show_cols = [
        "feature",
        "mouse_value",
        "median_reference",
        "z_score",
        "robust_z_score",
        "outlier_z_2",
        "outlier_z_3",
        "outlier_robust_z_3_5",
        "outlier_iqr_1_5",
        "n_outlier_flags",
    ]
    print(results_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()