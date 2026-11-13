"""Prepare a separate PyTorch retraining candidate; never modify the source archive."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd
import yaml


def prepare(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate directory trees")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    cfg = yaml.safe_load((source / "config.yaml").read_text())
    tables = sorted((source / "labeled-data").glob("*/CollectedData*.h5"))
    if not tables:
        raise ValueError("No manual annotation tables found")
    records, frames = [], []
    for table in tables:
        data = pd.read_hdf(table)
        paths = []
        for index in data.index:
            parts = list(index) if isinstance(index, tuple) else str(index).replace("\\", "/").split("/")
            if len(parts) != 3 or parts[0] != "labeled-data" or any(x in (".", "..", "") for x in parts):
                raise ValueError(f"Unexpected frame path in {table}: {index}")
            if not source.joinpath(*parts).is_file():
                raise FileNotFoundError(source.joinpath(*parts))
            paths.append(tuple(parts))
        if set(data.columns.get_level_values("bodyparts")) != set(cfg["bodyparts"]):
            raise ValueError(f"Landmark mismatch: {table}")
        if set(data.columns.get_level_values("scorer")) != {cfg["scorer"]}:
            raise ValueError(f"Scorer mismatch: {table}")
        data.index = pd.MultiIndex.from_tuples(paths)
        frames.append((table.relative_to(source), data))
        records.append({"table": str(table.relative_to(source)), "rows": len(data)})
    destination.mkdir(parents=True)
    shutil.copytree(source / "labeled-data", destination / "labeled-data")
    if (source / "videos").exists():
        shutil.copytree(source / "videos", destination / "videos")
    for rel, data in frames:
        data.to_hdf(destination / rel, key="df_with_missing", mode="w")
        data.to_csv((destination / rel).with_suffix(".csv"))
    # A label folder identifies its source video even if that recording is unavailable.
    # Extracted images suffice for training; unavailable recordings cannot be re-extracted.
    videos = {}
    missing = []
    for folder in sorted({rel.parent.name for rel, _ in frames}):
        matches = [p for p in (destination / "videos").glob(folder + ".*")
                   if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
        video = matches[0] if len(matches) == 1 else destination / "videos" / (folder + ".mp4")
        relative = video.relative_to(destination).as_posix()
        videos[relative] = {}
        if not video.is_file():
            missing.append(relative)
    # DLC 3.0rc6's Path.with_suffix loader truncates dataset names containing dots.
    cfg.update(Task="RotatingBeamPortable", project_path=str(destination),
               engine="pytorch", video_sets=videos)
    (destination / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    report = {"source": str(source), "engine": "pytorch", "status": "prepared, not trained",
              "annotation_tables": records, "missing_source_videos": missing,
              "legacy_weights_copied": False, "legacy_split_reused": False}
    (destination / "migration-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
