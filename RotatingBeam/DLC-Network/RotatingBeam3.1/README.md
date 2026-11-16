# RotatingBeam3.1 — original refined Intel/TensorFlow project

[Network selection](../README.md) · [Illustrated GUI guide](../HOWTO.md) · [ARM / NVIDIA adaptation](../RotatingBeam3.1-GPU/README.md)

This is the inference subset of the supplied `RotatingBeam3.1-Sebastian_Kloubert-2020-07-12_refined` project: ResNet-50, shuffle **7**, training fraction **0.95**, checkpoint **175000**, 19 landmarks. The checkpoint data and index match that download byte for byte. It is not a copy of the complete training archive.

```text
RotatingBeam3.1/
├── config.yaml
├── environment-Intel.yml
├── training-datasets/iteration-0/UnaugmentedDataSet_RotatingBeam3.1Jul12/metadata.yaml
└── dlc-models/iteration-0/RotatingBeam3.1Jul12-trainset95shuffle7/
    ├── test/pose_cfg.yaml
    └── train/
        ├── pose_cfg.yaml
        ├── snapshot-175000.index
        └── snapshot-175000.data-00000-of-00001
```

The current GPU model uses the later deNBI **shuffle 9 / 150000** variant trained for additional views. This folder deliberately retains the original **shuffle 7 / 175000** model for historical reproduction; selecting a different shuffle is not just selecting different hardware.

## Reported Intel test machine

The user reports successful analysis on a **Mac Pro (Late 2013)**, **macOS Monterey 12.7.6**, **3 GHz 10-core Intel Xeon E5**, **128 GB 1066 MHz DDR3 RAM**, according to the supplied system screenshot. GPU details and the exact tested package versions are not shown. This is the user's inference machine, not the original training server described in the thesis.

[environment-Intel.yml](environment-Intel.yml) preserves the environment supplied as used for training and evaluation. It omits DLC, TensorFlow, and pip-installed dependencies; it is an incomplete software record, not a working installer or a verified export of every package on this Mac Pro. Its original `prefix:` is a historical installation path.

## Use the original project

Use the existing TensorFlow-compatible DLC environment. Open [config.yaml](config.yaml) in DLC and select shuffle **7**, training fraction **0.95**. `snapshotindex: -1` selects the included 175000 snapshot. Set `project_path` to this folder's absolute path when moving the checkout. Run from the repository root:

```python
from pathlib import Path
import deeplabcut

config = str(Path("RotatingBeam/DLC-Network/RotatingBeam3.1/config.yaml").resolve())
cfg = deeplabcut.auxiliaryfunctions.read_config(config)
cfg["project_path"] = str(Path(config).parent)
deeplabcut.auxiliaryfunctions.write_config(config, cfg)
deeplabcut.analyze_videos(config, ["/absolute/path/to/beam_video.mp4"],
                         shuffle=7, trainingsetindex=0, save_as_csv=True)
```

Follow the [illustrated guide](../HOWTO.md) for preparation and GUI settings. Prepared videos must retain the expected mouse/mirror/beam geometry; `cropping: false` means no additional global crop. The checkpoint is TensorFlow, not a DLC 3 PyTorch checkpoint. The historical thesis stack was DLC 2.2b7 / TensorFlow 1.13.1; that is not established as the exact software on the user's Mac Pro.

The included metadata registers shuffle 7 for the separately tested DLC 3.0.0rc6 TensorFlow compatibility path. It supplies no training labels and does not make this inference subset trainable. In that ARM environment, original-model CPU inference used tensorflow-macos 2.12.0 with eager execution disabled; it is not an Intel environment recipe.

Training data, other snapshots, videos, and evaluation datasets remain in the [source archive](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/). They are unnecessary for inference and are not included here.

## Source and integrity

Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. [DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

The data/index checkpoint is unchanged. Local paths and video lists were made portable; the TensorFlow engine and DLC 3 inference-shuffle registration are explicit. [SOURCES.json](SOURCES.json) records file hashes and modifications. The source [CC BY-NC 4.0 license](LICENSE) applies separately from the repository's Apache-2.0 license.
