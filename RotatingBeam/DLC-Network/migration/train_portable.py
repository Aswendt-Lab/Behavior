"""Train a new PyTorch model, recording a video-separated split and run state."""
import argparse
import json
import os
from pathlib import Path
import random
import traceback

os.environ.setdefault("DLClight", "True")

import numpy as np
import pandas as pd
import torch
import yaml
import deeplabcut
from deeplabcut.core.engine import Engine


def run(project, device, epochs, resume):
    project = project.resolve()
    config = str(project / "config.yaml")
    state_file = project / "training-status.json"
    state = {"status": "preparing", "device": device, "epochs": epochs,
             "shuffle": 1, "deeplabcut": deeplabcut.__version__,
             "torch": torch.__version__, "seed": 42}

    def save():
        state_file.write_text(json.dumps(state, indent=2) + "\n")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; run from a native terminal with GPU access")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    model_configs = list(project.glob("dlc-models-pytorch/**/*shuffle1/train/pytorch_config.yaml"))
    if model_configs and not resume:
        raise FileExistsError("Shuffle 1 exists; use --resume with a checkpoint to continue")
    save()
    try:
        if not model_configs:
            # Generate the merged table in DLC's own order before choosing indices.
            deeplabcut.create_training_dataset(config, Shuffles=[1], net_type="resnet_50",
                                               engine=Engine.PYTORCH, userfeedback=False)
            cfg = yaml.safe_load(Path(config).read_text())
            merged = (project / "training-datasets" / f"iteration-{cfg['iteration']}" /
                      f"UnaugmentedDataSet_{cfg['Task']}{cfg['date']}" /
                      f"CollectedData_{cfg['scorer']}.h5")
            data = pd.read_hdf(merged)
            holdout = "PB_T3_4_4_P3_RotatingBeam_1cropped"
            test = [i for i, row in enumerate(data.index) if row[1] == holdout]
            train = [i for i, row in enumerate(data.index) if row[1] != holdout]
            if not test or not train or round(len(train) / len(data), 2) != 0.95:
                raise ValueError("Expected a video-separated split rounding to 95% training")
            split = {"seed": 42, "holdout_video": holdout,
                     "train_indices": train, "test_indices": test,
                     "frame_paths": [list(row) for row in data.index]}
            (project / "portable-split.json").write_text(json.dumps(split, indent=2) + "\n")
            deeplabcut.create_training_dataset(config, Shuffles=[1], net_type="resnet_50",
                                               trainIndices=[train], testIndices=[test],
                                               engine=Engine.PYTORCH, userfeedback=False)
        state["status"] = "training"
        save()
        deeplabcut.train_network(
            config, shuffle=1, engine=Engine.PYTORCH, device=device,
            epochs=epochs, save_epochs=10, batch_size=4,
            snapshot_path=str(resume.resolve()) if resume else None,
            pytorch_cfg_updates={"train_settings.dataloader_workers": 0,
                                 "train_settings.display_iters": 50,
                                 "runner.eval_interval": 10,
                                 "runner.snapshots.save_optimizer_state": True},
        )
        state["status"] = "evaluating"
        save()
        deeplabcut.evaluate_network(config, Shuffles=[1], engine=Engine.PYTORCH,
                                    device=device, plotting=False, pcutoff=0.9)
        state["status"] = "trained_and_evaluated; behavioral_validation_pending"
        save()
    except Exception:
        state["status"] = "failed"
        state["error"] = traceback.format_exc()
        save()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="mps")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args.project, args.device, args.epochs, args.resume)
