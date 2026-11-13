# RotatingBeam3.1: inference project

[Network methods, validation, and usage](../README.md#open-the-network-in-deeplabcut)

ResNet-50, shuffle 7, training fraction 0.95, checkpoint 175,000. Open [config.yaml](config.yaml) in TensorFlow-based DeepLabCut 2.x and select shuffle 7.

```text
RotatingBeam3.1/
├── config.yaml
└── dlc-models/iteration-0/RotatingBeam3.1Jul12-trainset95shuffle7/
    ├── test/pose_cfg.yaml
    └── train/
        ├── pose_cfg.yaml
        ├── snapshot-175000.index
        └── snapshot-175000.data-00000-of-00001
```

The configuration, train/test pose settings, and checkpoint data/index total 98,463,726 bytes (93.9 MiB). DLC builds the inference graph from the pose settings and restores the data/index checkpoint, so the TensorFlow `.meta` graph, training logs, older checkpoints, videos, and labeled datasets are omitted. The training pose configuration is retained for DLC's scorer-name lookup.

Set `project_path` in `config.yaml` to the absolute path of this directory when moving the project. The [usage example](../README.md#open-the-network-in-deeplabcut) sets it automatically. Add new videos through DLC or pass their paths to `analyze_videos`; the copied `video_sets` mapping is empty. The annotation names, model settings, and directory names retain the original identifiers.

This subset supports video inference. Training, relabeling, and labeled-frame evaluation require the original project data from GIN. The historical training dataset paths in the pose configuration refer to those archived files.

## Source and license

Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. [DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

Copied from the archived `RotatingBeam3.1-Sebastian_Kloubert-2020-07-12` project. Project paths and initialization paths were adjusted for the local subset, and historical video paths were removed. Weights and the checkpoint index are unchanged. [SOURCES.json](SOURCES.json) records source URLs, changes, sizes, and SHA-256 checksums.

These files retain the archive's [CC BY-NC 4.0 license](LICENSE), separately from the repository's Apache-2.0 license.
