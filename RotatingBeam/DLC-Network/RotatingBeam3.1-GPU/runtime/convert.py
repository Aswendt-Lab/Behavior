"""Map a TensorFlow DLC ResNet-50 checkpoint without training.

SPDX-License-Identifier: LGPL-3.0-only
DLC/TF-Slim source attribution and weight licensing: see NOTICE.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from model import OriginalResNet50, ConvBN, Head

ARCHITECTURE = "dlc-tf-slim-resnet50-os16-transpose3-stride2-v1"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(project, output, shuffle=7, iterations=175000):
    # TensorFlow is needed only for this one-time checkpoint read, not inference.
    import tensorflow as tf
    project = Path(project).resolve()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    cfg = yaml.safe_load((project / "config.yaml").read_text())
    folder = project / "dlc-models" / f"iteration-{cfg['iteration']}" / (
        f"{cfg['Task']}{cfg['date']}-trainset{int(cfg['TrainingFraction'][0]*100)}shuffle{shuffle}")
    pose = yaml.safe_load((folder / "test/pose_cfg.yaml").read_text())
    if pose["net_type"] != "resnet_50" or not pose.get("location_refinement", False):
        raise ValueError("This converter requires single-animal TF-Slim resnet_50 with location refinement")
    if cfg.get("multianimalproject", False) or pose["all_joints_names"] != cfg["bodyparts"]:
        raise ValueError("Expected matching single-animal landmark order")
    if pose.get("stride", 8) != 8:
        raise ValueError("Only the original stride-8 pose decoder is supported")
    prefix = folder / "train" / f"snapshot-{iterations}"
    files = [prefix.with_suffix(".index"), *sorted(prefix.parent.glob(prefix.name + ".data-*"))]
    if len(files) < 2 or any(not f.is_file() for f in files):
        raise FileNotFoundError(f"Missing checkpoint index/data files: {prefix}")
    reader = tf.train.load_checkpoint(str(prefix))
    model = OriginalResNet50(joints=len(cfg["bodyparts"]))
    mean = pose.get("mean_pixel", [123.68, 116.779, 103.939])
    if len(mean) != 3:
        raise ValueError("Expected three RGB mean values")
    model.mean_pixel.copy_(torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
    used = set()

    def get(name):
        used.add(name)
        return torch.from_numpy(reader.get_tensor(name).copy())

    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, ConvBN):
                scope = module.tf_scope
                module.conv.weight.copy_(get(scope + "/weights").permute(3, 2, 0, 1))
                for dest, name in (("weight", "gamma"), ("bias", "beta"),
                                   ("running_mean", "moving_mean"), ("running_var", "moving_variance")):
                    getattr(module.bn, dest).copy_(get(scope + "/BatchNorm/" + name))
            elif isinstance(module, Head):
                module.conv.weight.copy_(get(module.tf_scope + "/weights").permute(3, 2, 0, 1))
                module.conv.bias.copy_(get(module.tf_scope + "/biases"))
    extra = set(reader.get_variable_to_shape_map()) - used
    if extra:
        raise ValueError(f"Unmapped checkpoint tensors; refusing a partial conversion: {sorted(extra)}")
    metadata = {
        "architecture": ARCHITECTURE, "mapped_tensors": len(used),
        "bodyparts": cfg["bodyparts"], "task": cfg["Task"], "date": cfg["date"],
        "shuffle": shuffle, "iterations": iterations, "stride": 8,
        "locref_stdev": float(pose["locref_stdev"]),
        "scorer": f"DLC_resnet50_{cfg['Task']}{cfg['date']}shuffle{shuffle}_{iterations}",
        "input": "RGB float32, 0..255, no resizing; original mean subtraction inside graph",
        "checkpoint_files": {f.name: sha256(f) for f in files},
        "source_doi": "10.12751/g-node.eey1nz", "weight_license": "CC-BY-NC-4.0",
        "torch_version": str(torch.__version__), "tensorflow_version": str(tf.__version__),
        "retrained": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    torch.save({"model": model.eval().state_dict(), "metadata": metadata}, temp)
    temp.replace(output)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Mapped all {len(used)} tensors without training: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2] / "RotatingBeam3.1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shuffle", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=175000)
    args = parser.parse_args()
    convert(args.project, args.output, args.shuffle, args.iterations)
