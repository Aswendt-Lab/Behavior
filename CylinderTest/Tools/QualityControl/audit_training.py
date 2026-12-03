"""Read-only audit of DLC training datasets and annotations."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml


def frame_key(index):
    text = "/".join(map(str, index)) if isinstance(index, tuple) else str(index)
    text = text.replace("\\", "/")

    if "/labeled-data/" in text:
        text = "labeled-data/" + text.split("/labeled-data/", 1)[1]

    parts = text.split("/")

    if len(parts) != 3 or parts[0] != "labeled-data":
        raise ValueError(f"Invalid frame reference: {text}")

    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Invalid frame reference: {text}")

    return text


def read_labels(path):
    data = pd.read_hdf(path, key="df_with_missing")

    data.index = pd.Index(
        [frame_key(i) for i in data.index],
        name="frame_path"
    )

    if not data.index.is_unique:
        raise ValueError(f"Duplicate frame references: {path}")

    if not data.columns.is_unique:
        raise ValueError(f"Duplicate label columns: {path}")

    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    config = args.config.resolve()
    project = config.parent
    output = args.output.resolve()

    if output.exists():
        raise FileExistsError(output)

    cfg = yaml.safe_load(config.read_text())

    dataset_name = f"UnaugmentedDataSet_{cfg['Task']}{cfg['date']}"
    label_name = f"CollectedData_{cfg['scorer']}.h5"

    dataset_root = project / "training-datasets"
    model_root = project / "dlc-models-pytorch"

    iterations = set()

    for root in [dataset_root, model_root]:
        for path in root.glob("iteration-*"):
            match = re.fullmatch(r"iteration-(\d+)", path.name)
            if match and path.is_dir():
                iterations.add(int(match[1]))

    summary = []
    changes = []
    previous = None
    previous_iteration = None
    current = None

    for iteration in sorted(iterations):

        path = (
            dataset_root / f"iteration-{iteration}"
            / dataset_name / label_name
        )

        snapshots = []

        for checkpoint in (
            model_root / f"iteration-{iteration}"
        ).rglob("snapshot-*.pt"):

            match = re.fullmatch(
                r"snapshot-(?:best-)?(\d+)\.pt",
                checkpoint.name
            )

            if match:
                snapshots.append(int(match[1]))

        row = {
            "iteration": iteration,
            "snapshot_first": min(snapshots, default=None),
            "snapshot_last": max(snapshots, default=None),
            "snapshot_files": len(snapshots),
            "dataset_available": path.is_file()
        }

        if not path.is_file():
            summary.append(row)
            continue

        data = read_labels(path)

        row["annotated_rows"] = len(data)

        if iteration == int(cfg["iteration"]):
            current = data

        if previous is not None:

            added = sorted(set(data.index) - set(previous.index))
            removed = sorted(set(previous.index) - set(data.index))
            common = sorted(set(data.index) & set(previous.index))

            columns = data.columns.intersection(previous.columns)

            relabeled = []

            if common and len(columns):

                a = data.loc[common, columns]
                b = previous.loc[common, columns]

                equal = a.eq(b) | (a.isna() & b.isna())

                relabeled = list(
                    equal.index[~equal.all(axis=1)]
                )

            row.update({
                "previous_data_iteration": previous_iteration,
                "delta_rows": len(data) - len(previous),
                "added_frame_ids": len(added),
                "removed_frame_ids": len(removed),
                "relabeled_common_frames": len(relabeled),
                "common_frames": len(common),
                "label_schema_changed":
                    set(data.columns) != set(previous.columns)
            })

            for kind, keys in [
                ("added", added),
                ("removed", removed),
                ("labels_changed", relabeled)
            ]:
                for key in keys:
                    changes.append({
                        "iteration": iteration,
                        "previous_iteration": previous_iteration,
                        "change_type": kind,
                        "frame_id": key
                    })

        summary.append(row)

        previous = data
        previous_iteration = iteration

    if current is None:
        raise ValueError("Selected iteration has no annotation table")

    registered = {
        Path(str(v).replace("\\", "/")).stem
        for v in cfg.get("video_sets", {})
    }

    current_keys = set(current.index)

    diagnostics = []
    issues = []
    discovered_keys = set()

    for path in sorted(
        (project / "labeled-data").glob(f"*/{label_name}")
    ):

        if path.parent.name.endswith("_labeled"):
            continue

        folder = path.parent.name

        data = read_labels(path)

        keys = set(data.index)
        discovered_keys.update(keys)

        missing = []
        foreign = []
        empty = list(data.index[data.isna().all(axis=1)])

        for key in sorted(keys):

            image = project / key

            if (
                not image.resolve().is_relative_to(project)
                or not image.is_file()
            ):
                missing.append(key)

            if image.parent.resolve() != path.parent.resolve():
                foreign.append(key)

        for kind, items in [
            ("missing_image", missing),
            ("foreign_folder", foreign),
            ("empty_annotation", empty)
        ]:
            for key in items:
                issues.append({
                    "folder": folder,
                    "issue": kind,
                    "frame_id": key
                })

        diagnostics.append({
            "folder": folder,
            "registered_in_video_sets": folder in registered,
            "annotation_rows": len(data),
            "in_selected_dataset": len(keys & current_keys),
            "outside_selected_dataset": len(keys - current_keys),
            "missing_images": len(missing),
            "foreign_folder_references": len(foreign),
            "empty_annotation_rows": len(empty),
            "label_schema_matches":
                set(data.columns) == set(current.columns)
        })

    missing_dataset_images = [
        key for key in sorted(current_keys)
        if not (project / key).is_file()
        or not (project / key).resolve().is_relative_to(project)
    ]

    for key in missing_dataset_images:
        issues.append({
            "folder": key.split("/")[1],
            "issue": "missing_dataset_image",
            "frame_id": key
        })

    report = {
        "selected_iteration": int(cfg["iteration"]),
        "dataset_images": len(current),
        "annotation_folders": len(diagnostics),
        "registered_video_names": len(registered),
        "missing_dataset_images": len(missing_dataset_images),
        "dataset_images_without_folder_annotation":
            len(current_keys - discovered_keys),
        "folder_annotation_images_outside_dataset":
            len(discovered_keys - current_keys),
        "train_test_split_verified": False,
        "animal_level_independence_verified": False
    }

    output.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(summary).to_csv(
        output / "iteration_summary.csv", index=False
    )

    pd.DataFrame(changes, columns=[
        "iteration", "previous_iteration", "change_type", "frame_id"
    ]).to_csv(output / "iteration_frame_changes.csv", index=False)

    pd.DataFrame(diagnostics).to_csv(
        output / "annotation_folders.csv", index=False
    )

    pd.DataFrame(issues, columns=[
        "folder", "issue", "frame_id"
    ]).to_csv(output / "annotation_issues.csv", index=False)

    (output / "audit_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(pd.DataFrame(summary).to_string(index=False))
    print(json.dumps(report, indent=2))
    print("TRAINING DATA AUDIT COMPLETED")


if __name__ == "__main__":
    main()
