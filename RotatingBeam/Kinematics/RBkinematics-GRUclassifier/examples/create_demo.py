"""Create synthetic DLC recordings and a manifest; contains no experimental results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def create(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    (output / "tracking").mkdir(parents=True)
    rng = np.random.default_rng(42)
    coords = {"snout": (10, -6), "neck": (8, -5), "upper_back": (6, -5),
              "middle_back": (3, -4), "tailbase": (0, -3), "shoulder_right": (6, -3),
              "elbow_right": (7, -2), "wrist_right": (8, -1), "forepaw_right": (9, 0),
              "forepaw_left": (8, 0), "hip_right": (2, -3), "knee_right": (3, -2),
              "ankle_right": (4, -1), "hindpaw_right": (4, 0), "hindpaw_left": (3, 0)}
    rows = []
    for split in ("train", "validation", "test"):
        for group in ("control", "affected"):
            video = f"{group}_{split}"
            data = {}
            t = np.arange(360) / 30
            speed = (7 if group == "affected" else 9) + rng.uniform(-0.1, 0.1)
            for part, (x, y) in coords.items():
                data[("demo", part, "x")] = 100 + x * 10 + speed * t * 10
                height = np.full(len(t), 100 + y * 10, dtype=float)
                if "paw" in part:
                    height += 2 * np.cos(2 * np.pi * (3 if group == "affected" else 4) * t)
                data[("demo", part, "y")] = height
                data[("demo", part, "likelihood")] = np.full(len(t), 0.99)
            for side, x in (("left", 0), ("right", 1200)):
                for edge, y in (("top", 100), ("bottom", 113)):
                    part = f"beam_{side}_{edge}"
                    data[("demo", part, "x")] = np.full(len(t), x)
                    data[("demo", part, "y")] = np.full(len(t), y)
                    data[("demo", part, "likelihood")] = np.full(len(t), 0.99)
            pose = pd.DataFrame(data)
            pose.columns.names = ["scorer", "bodyparts", "coords"]
            pose.to_csv(output / "tracking" / f"{video}.csv")
            rows.append({"video_id": video, "dlc_file": f"tracking/{video}.csv", "fps": 30,
                         "animal_id": f"demo_mouse_{split}_{group}", "group": group,
                         "timepoint": "synthetic", "split": split})
    pd.DataFrame(rows).to_csv(output / "manifest.csv", index=False)
    print(f"Synthetic files written to {output}; these are not scientific validation data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    create(parser.parse_args().output)
