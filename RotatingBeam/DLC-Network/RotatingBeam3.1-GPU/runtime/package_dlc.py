"""Package existing converted weights for DLC's PoseModel without retraining.

SPDX-License-Identifier: LGPL-3.0-only. See NOTICE.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def package(source, output):
    source, output = Path(source), Path(output)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    artifact = torch.load(source, map_location="cpu", weights_only=True)
    if artifact["metadata"]["architecture"] != "dlc-tf-slim-resnet50-os16-transpose3-stride2-v1":
        raise ValueError("Unsupported source graph")
    if any(key.startswith("backbone.") for key in artifact["model"]):
        raise ValueError("Source is already packaged for DLC")
    state = {"backbone.network." + key: value for key, value in artifact["model"].items()}
    metadata = dict(artifact["metadata"])
    metadata["dlc_packaging"] = {
        "task": "RotatingBeamGPU", "scorer": "Behavior", "date": "Nov16",
        "source_artifact_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "state_dict_prefix": "backbone.network.",
        "epochs_trained_in_adaptation": 0,
        "note": "snapshot-000 is a packaging index, not the original 175000 training iterations",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "metadata": metadata, "epoch": 0}, output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(package(args.source, args.output))
