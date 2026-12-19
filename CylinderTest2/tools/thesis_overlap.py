"""Conservative screening of thesis recording names against pose and RF development."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from thesis_validation import read, write, require


def audit(dataset, model, cohort, output):
    output.mkdir(parents=True, exist_ok=False)
    with (model / "predictions_pixel_error.csv").open() as stream:
        rows = list(csv.reader(stream))[1:]
    membership = {r[0]: r[-1] for r in rows}
    require(
        Counter(membership.values()) == {"train": 1328, "validation": 147},
        "Unexpected split",
    )
    with (model / "CollectedData_C1_train.csv").open() as stream:
        require(
            {r[0] for r in list(csv.reader(stream))[3:]} == membership.keys(),
            "Label ID mismatch",
        )
    with (model / "predictions.csv").open() as stream:
        require(
            {r[0]: r[-1] for r in list(csv.reader(stream))[3:]} == membership,
            "Split mismatch",
        )
    folders = {Path(p).parent.name for p in membership}
    frames = json.loads((dataset / "dataset.json").read_text())["frames"]
    a = []
    for f in frames:
        name = f["video_name"]
        session = re.sub(r"[-_](P\d+|BL)[-_].*$", "", name)
        a.append(
            dict(
                frame=f["id"],
                pair=f["pair_id"],
                camera=f["camera"],
                index=f["original_frame_index"],
                sha256=f["image_sha256"],
                recording=name in folders,
                candidate_animal=any(
                    x.startswith(session + sep) for x in folders for sep in ("_", "-")
                ),
            )
        )
    b = []
    for row in read(cohort):
        video = row["video_id"]
        animal = int(video.split("_")[1])
        session = video.replace(" ", "_").replace(":", "-")
        b.append(
            dict(
                video=video,
                animal=animal,
                recording=any(
                    re.sub("^cam[12]_", "", x).startswith(session) for x in folders
                ),
                candidate_animal=any(
                    re.match(rf"^(cam[12]_)?\d+_{animal}_", x) for x in folders
                ),
                rf_animal=animal in {*range(1030, 1037), 1041},
            )
        )
    write(output / "a.csv", a)
    write(output / "b.csv", b)
    for group, items, key in [("A", a, "pair"), ("B", b, "video")]:
        print(
            group,
            len({r[key] for r in items}),
            {
                k: len({r[key] for r in items if r[k]})
                for k in ("recording", "candidate_animal", "rf_animal")
                if k in items[0]
            },
        )
    print("B distinct numeric animal IDs", len({r["animal"] for r in b}))
    print(
        "IDs flagged by either screen",
        len({r["animal"] for r in b if r["candidate_animal"] or r["rf_animal"]}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "model", "cohort", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    audit(**vars(parser.parse_args()))
