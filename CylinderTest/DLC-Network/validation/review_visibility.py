import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--image-root", type=Path)
args = parser.parse_args()

root = args.dataset
out = args.output
image_root = (args.image_root or root).resolve()

assert not out.exists(), "Output already exists"

dataset = json.loads((root / "dataset.json").read_text())
frames = {f["id"]: f for f in dataset["frames"]}

payload = {k: v for k, v in dataset.items() if k != "dataset_id"}
digest = hashlib.sha256(json.dumps(
    payload, sort_keys=True, ensure_ascii=False, allow_nan=False
).encode()).hexdigest()

assert digest == dataset["dataset_id"]

keys = ["frame_id", "landmark"]

def finite(value):
    return value is not None and math.isfinite(float(value))

expected = {
    (f["id"], p["bodypart"])
    for f in dataset["frames"]
    for p in f["points"]
    if p["inside_image"]
    and all(finite(p[k]) for k in ["x", "y", "likelihood"])
    and p["likelihood"] >= dataset["pcutoff"]
}

def load_ratings(i):
    df = pd.read_csv(root / f"ratings/bewerter{i}.csv")
    assert set(df.dataset_id) == {dataset["dataset_id"]}
    df = df.rename(columns={"bodypart": "landmark"})
    assert not df.duplicated(keys).any()
    assert set(df[keys].itertuples(index=False, name=None)) == expected
    assert set(df.rating) <= {"correct", "near", "wrong"}
    return df[keys + ["rating"]].rename(
        columns={"rating": f"Rater_{i}"}
    )

merged = load_ratings(1).merge(
    load_ratings(2), on=keys, validate="one_to_one"
)

wrong = merged.loc[
    merged.Rater_1.eq("wrong") | merged.Rater_2.eq("wrong")
].copy()

wrong["is_forepaw"] = wrong.landmark.isin(
    ["forepaw_left", "forepaw_right"]
)

wrong = wrong.sort_values(
    ["is_forepaw", "frame_id", "landmark"],
    ascending=[False, True, True]
).reset_index(drop=True)

(out / "images").mkdir(parents=True, exist_ok=False)

wrong.to_csv(out / "original_wrong_ratings.csv", index=False)

rows = []

for i, row in wrong.iterrows():
    frame = frames[row.frame_id]
    source = (image_root / frame["image"]).resolve()

    assert image_root in source.parents
    assert hashlib.sha256(source.read_bytes()).hexdigest() == frame["image_sha256"]

    filename = f"{i+1:03d}.png"
    shutil.copy2(source, out / "images" / filename)

    rows.append({
        "review_id": f"{i+1:03d}",
        "frame_id": row.frame_id,
        "landmark": row.landmark,
        "is_forepaw": row.is_forepaw,
        "image": filename,
        "export_status": "Copied",
        "visibility_Rater_1": "",
        "visibility_Rater_2": "",
        "notes": ""
    })

columns = [
    "review_id", "frame_id", "landmark", "is_forepaw",
    "image", "export_status", "visibility_Rater_1",
    "visibility_Rater_2", "notes"
]

pd.DataFrame(rows, columns=columns).to_csv(
    out / "visibility_review.csv", index=False
)

print("Review observations:", len(wrong))
print("Forepaw observations:", wrong.is_forepaw.sum())
print("Output:", out)

import base64

items = []

for row in rows:
    encoded = base64.b64encode(
        (out / "images" / row["image"]).read_bytes()
    ).decode()

    items.append({
        "id": row["review_id"],
        "frame": row["frame_id"],
        "landmark": row["landmark"],
        "image": f"data:image/png;base64,{encoded}"
    })

template = Path(__file__).with_name(
    "visibility_template.html"
).read_text()

for rater in ["Rater_1", "Rater_2"]:

    if not items:
        pd.DataFrame(columns=[
            "review_id", "frame_id", "landmark", "visibility"
        ]).to_csv(out / f"visibility_{rater}.csv", index=False)
        continue

    html = template.replace(
        "__ITEMS__", json.dumps(items).replace("<", "\\u003c")
    ).replace("__RATER__", rater)

    (out / f"Review_{rater}.html").write_text(html)

print("Review preparation completed.")
