"""Resume or fine-tune a prepared DLC PyTorch model."""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

os.environ["DLClight"] = "True"
os.environ["MPLBACKEND"] = "Agg"

import torch
import yaml
import deeplabcut

from deeplabcut.pose_estimation_pytorch.apis.training import train_network
from deeplabcut.pose_estimation_pytorch.data.dlcloader import DLCLoader


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def optimizer_steps(data):
    return {
        str(k): float(v["step"])
        for k, v in data["optimizer"]["state"].items()
        if "step" in v
    }


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-model-config", type=Path, required=True)

    parser.add_argument(
        "--mode", choices=["resume", "finetune"], required=True
    )

    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=50)

    parser.add_argument("--confirm-training", action="store_true")
    parser.add_argument("--technical-test-only", action="store_true")

    args = parser.parse_args()

    require(args.confirm_training, "Confirm training explicitly")

    require(
        deeplabcut.__version__.startswith(
            ("3.0.0rc13", "3.0.0rc14")
        ),
        "Unsupported DeepLabCut version"
    )

    require(
        min(args.epochs, args.batch,
            args.eval_interval, args.save_interval) > 0,
        "Invalid training parameters"
    )

    config = args.config.resolve()
    source = args.checkpoint.resolve()

    cfg = yaml.safe_load(config.read_text())

    require(
        Path(cfg["project_path"]).resolve() == config.parent,
        "Incorrect project path"
    )

    loader = DLCLoader(
        str(config), trainset_index=0, shuffle=1
    )

    folder = Path(loader.model_folder)

    require(not list(folder.glob("snapshot-*.pt")),
            "Target iteration already contains checkpoints")

    require(
        not (folder / "training_report.json").exists(),
        "Training report already exists"
    )

    require(source.parent != folder.resolve(),
            "Use a separate target iteration")

    train = loader.df_train
    test = loader.df_test

    require(len(train) > 0 and len(test) > 0,
            "Empty training or test split")

    require(train.index.is_unique and test.index.is_unique,
            "Duplicate image references")

    require(not set(train.index) & set(test.index),
            "Overlapping training and test images")

    technical = any(
        "TECHNICAL_TEST_ONLY" in str(i)
        for i in list(train.index) + list(test.index)
    )

    require(
        not technical or args.technical_test_only,
        "Technical test data prohibited in regular training"
    )

    previous = yaml.safe_load(
        args.source_model_config.read_text()
    )

    current = loader.model_cfg

    target_on_disk = yaml.safe_load(
        Path(loader.model_config_path).read_text()
    )

    require(previous["model"] == current["model"],
            "Model architectures differ")

    require(previous["method"] == current["method"] == "bu",
            "Expected bottom-up pose model")

    for key in [
        "bodyparts", "unique_bodyparts",
        "individuals", "with_identity"
    ]:
        require(
            previous["metadata"].get(key)
            == current["metadata"].get(key),
            f"Incompatible model metadata: {key}"
        )

    source_hash = sha256(source)

    original = torch.load(
        source, map_location="cpu", weights_only=True
    )

    original_epoch = int(original["metadata"]["epoch"])

    require(torch.cuda.is_available(), "CUDA unavailable")

    require(
        0 <= args.gpu < torch.cuda.device_count(),
        "Invalid GPU index"
    )

    free, total = torch.cuda.mem_get_info(args.gpu)

    require(free >= 4 * 2**30, "Insufficient free GPU memory")

    print("GPU:", torch.cuda.get_device_name(args.gpu))
    print("Free GPU memory GiB:", free / 2**30)

    updates = {
        "runner.eval_interval": args.eval_interval,
        "runner.snapshots.save_optimizer_state": True,
        "runner.load_weights_only": True,
        "runner.gpus": None
    }

    with tempfile.TemporaryDirectory(
        prefix="dlc-training-"
    ) as temporary:

        if args.mode == "resume":

            require(
                "optimizer" in original and "scheduler" in original,
                "Full checkpoint required for resume"
            )

            require(args.lr is None,
                    "Do not override learning rate during full resume")

            for key in ["optimizer", "scheduler"]:
                require(
                    previous["runner"][key] == target_on_disk["runner"][key],
                    f"Incompatible {key} configuration"
                )

            initial = source
            start_epoch = original_epoch

            updates["runner.load_scheduler_state_dict"] = True

        else:

            require(
                args.lr is not None
                and math.isfinite(args.lr)
                and args.lr > 0,
                "Provide a positive fine-tuning learning rate"
            )

            initial = Path(temporary) / "initial_weights.pt"

            torch.save({
                "metadata": {"epoch": 0},
                "model": original["model"]
            }, initial)

            start_epoch = 0

            updates.update({
                "runner.optimizer.params.lr": args.lr,
                "runner.scheduler": None,
                "runner.load_scheduler_state_dict": False
            })

        train_network(
            str(config),
            shuffle=1,
            trainingsetindex=0,
            device=f"cuda:{args.gpu}",
            snapshot_path=str(initial),
            load_head_weights=True,
            batch_size=args.batch,
            epochs=args.epochs,
            save_epochs=args.save_interval,
            display_iters=10,
            max_snapshots_to_keep=5,
            pytorch_cfg_updates=updates
        )

    expected_epoch = start_epoch + args.epochs

    candidates = []

    for path in sorted(folder.glob("snapshot-*.pt")):

        match = re.fullmatch(
            r"snapshot-(?:best-)?(\d+)\.pt", path.name
        )

        if match and int(match[1]) == expected_epoch:
            candidates.append(path)

    require(candidates, "Final checkpoint missing")

    target = candidates[0]

    trained = torch.load(
        target, map_location="cpu", weights_only=True
    )

    require(trained["metadata"]["epoch"] == expected_epoch,
            "Unexpected final epoch")

    require(
        set(original["model"]) == set(trained["model"]),
        "Model tensor keys changed"
    )

    changed = 0

    for name in original["model"]:

        before = original["model"][name]
        after = trained["model"][name]

        require(before.shape == after.shape, "Shape mismatch")
        require(before.dtype == after.dtype, "Dtype mismatch")
        require(torch.isfinite(after).all(), "Nonfinite weights")

        changed += int(not torch.equal(before, after))

    require(changed > 0, "No model weights changed")

    steps = optimizer_steps(trained)

    require(steps, "Missing optimizer steps")

    if args.mode == "resume":

        old_steps = optimizer_steps(original)

        require(old_steps.keys() == steps.keys(),
                "Optimizer parameters changed")

        require(
            all(steps[k] >= old_steps[k] for k in steps)
            and any(steps[k] > old_steps[k] for k in steps),
            "Optimizer state was not continued"
        )

        require(
            trained["scheduler"]["last_epoch"]
            == original["scheduler"]["last_epoch"] + args.epochs,
            "Scheduler state was not continued"
        )

    require(sha256(source) == source_hash,
            "Source checkpoint modified")

    report = {
        "mode": args.mode,
        "source_epoch": original_epoch,
        "starting_epoch": start_epoch,
        "final_epoch": expected_epoch,
        "checkpoint": target.name,
        "source_sha256": source_hash,
        "checkpoint_sha256": sha256(target),
        "source_checkpoint_unchanged": True,
        "training_images": len(train),
        "test_images": len(test),
        "batch_size": args.batch,
        "model_tensors": len(trained["model"]),
        "changed_model_tensors": changed,
        "optimizer_steps": sorted(set(steps.values())),
        "metrics": trained["metadata"]["metrics"],
        "technical_test_only": args.technical_test_only
    }

    (folder / "training_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("TRAINING AND CHECKPOINT VERIFICATION PASSED")


if __name__ == "__main__":
    main()
