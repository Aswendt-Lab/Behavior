"""Run Lightning Pose in a private model copy and audit checkpoint resolution."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from importlib.metadata import version

WEIGHTS = "259ecb18ae7aab31766ebc8380887768014d08ad2c655cb82c6f1c6e2d025823"
CONFIG = "d5e1f526a8197efdf629a57d656437c80b597d87b3920790dca6ab3be44b0c18"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the planned run")
    frames = json.loads((a.dataset / "dataset.json").read_text())["frames"]
    if len(frames) != 240 or len({f["id"] for f in frames}) != 240:
        raise ValueError("Expected 240 distinct frames")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    images = out / "frames"
    images.mkdir()
    for f in frames:
        src = a.dataset / f["image"]
        if digest(src) != f["image_sha256"]:
            raise ValueError("Frame checksum mismatch")
        shutil.copyfile(src, images / (f["id"] + ".png"))
    model = out / "model"
    ckpt = Path(
        "tb_logs/M2a_MouseViT_768/version_0/checkpoints/epoch=61-step=20500-best.ckpt"
    )
    for rel, expected in [(ckpt, WEIGHTS), (Path("config.yaml"), CONFIG)]:
        path = model / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.model / rel, path)
        if digest(path) != expected:
            raise ValueError("Unexpected model artifact")
    loaded = []

    def audit(event, args):
        if event == "open" and str(args[0]).endswith(".ckpt"):
            path = Path(args[0]).resolve()
            if path != model / ckpt:
                raise ValueError("Unexpected checkpoint")
            loaded.append(str(path))

    sys.addaudithook(audit)
    table = out / "input.csv"
    with table.open("w") as stream:
        writer = csv.writer(stream)
        with (a.model / "CollectedData_C1_train.csv").open() as source:
            reader = csv.reader(source)
            headers = [next(reader) for _ in range(3)]
        writer.writerows(headers)
        for f in frames:
            writer.writerow(
                ["frames/" + f["id"] + ".png"] + [""] * (len(headers[0]) - 1)
            )
    from lightning_pose.api import Model

    info = dict(
        command=sys.argv,
        python=platform.python_version(),
        checkpoint=WEIGHTS,
        config=CONFIG,
        loaded=loaded,
        cuda=torch.version.cuda,
        versions={
            p: version(p) for p in ["lightning-pose", "torch", "numpy", "pandas"]
        },
    )
    print(info, flush=True)
    try:
        result = Model.from_dir(model).predict_on_label_csv(
            table, data_dir=out, compute_metrics=False
        )
        df = result.predictions
        if df.shape[1] == 52 and df.columns[-1][0] == "set":
            df = df.iloc[:, :-1]
        if df.shape != (240, 51) or set(df.index) != {
            "frames/" + f["id"] + ".png" for f in frames
        }:
            raise ValueError(df.shape)
        df.to_csv(out / "raw.csv")
    finally:
        (out / "provenance.json").write_text(json.dumps(info, indent=2))
    if not loaded:
        raise RuntimeError("Checkpoint resolution unconfirmed")


if __name__ == "__main__":
    run()
