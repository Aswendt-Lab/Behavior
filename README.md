# Behavior
DeepLabCut networks and analysis workflows for automated video-based assessment of sensorimotor function and motor deficits in mouse models of stroke, including rotating beam, grid walk, and cylinder tests.

## Repository structure

```text
Behavior/
├── RotatingBeam/
│   ├── DLC-Network/
│   ├── Tools/
│   └── Kinematics/
├── CylinderTest/
│   ├── DLC-Network/
│   ├── Tools/
│   └── Kinematics/
├── CylinderTest2/
│   ├── docs/
│   └── tools/
└── GridWalkTest/
    ├── DLC-Network/
    ├── Tools/
    └── Kinematics/
```

The three original assay directories contain folders for its DeepLabCut network (`DLC-Network`), supporting utilities (`Tools`), and kinematic analysis pipelines (`Kinematics`).

## Assays

| Assay | Resources |
| --- | --- |
| [Rotating Beam](RotatingBeam/README.md) | [DLC project and checkpoint](RotatingBeam/DLC-Network/RotatingBeam3.1/README.md), [illustrated analysis how-to](RotatingBeam/DLC-Network/HOWTO.md), [network validation](RotatingBeam/DLC-Network/README.md), [tools](RotatingBeam/Tools/README.md), [kinematics](RotatingBeam/Kinematics/README.md) |
| [Cylinder Test](CylinderTest/README.md) | [Subset9 pose model](CylinderTest/DLC-Network/Subset9/README.md), [Random Forest V4 contact detection](CylinderTest/Kinematics/RF-ContactDetection/README.md) and manual review |
| [CylinderTest2](CylinderTest2/README.md) | Follow-up to CylinderTest. Includes the [M2a model comparison](CylinderTest2/docs/EXPERIMENT_HISTORY.md), [annotation GUI](CylinderTest2/tools/annotation_gui/README.md) and [behavioral validation plan](CylinderTest2/docs/CP16_PLAN.md). [M2a configuration and checkpoint details](CylinderTest2/experiments/CP09_MouseIdentity/models/M2a_MouseViT_768/README.md). Weights are stored separately. |
| [Grid Walk Test](GridWalkTest/README.md) | Planned |

![Rotating beam video with annotated mouse and beam landmarks](RotatingBeam/DLC-Network/images/marked_labels.png)

*Rotating Beam pose annotations. Kloubert, Aswendt & Wieters (2020), [GIN archive](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/), CC BY-NC 4.0.*

## Networks and data

A [local RotatingBeam3.1 inference project](RotatingBeam/DLC-Network/RotatingBeam3.1/README.md) includes the DLC configuration and 175,000-iteration checkpoint (shuffle 7; 93.9 MiB of inference files). See [opening and analysis instructions](RotatingBeam/DLC-Network/RotatingBeam3.1/README.md#use-the-original-project).

The [RotatingBeamGPU project](RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/README.md) now uses recovered **shuffle 9 / 150000** weights trained on deNBI in 2022 with additional recording views. Its ARM/NVIDIA adaptation preserves the trained values without new training. Apple MPS and native DLC execution are validated; CUDA/Windows tests remain pending. The original Intel/TensorFlow project separately retains **shuffle 7 / 175000** for reproduction. These are different trained variants, not hardware-specific copies of identical weights.

The complete original Rotating Beam projects, recordings, manual scores, and analysis results are available in the [GIN archive, DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/). The [network README](RotatingBeam/DLC-Network/README.md) provides direct project links, training details, and validation results.

## Software environments

The [network guide](RotatingBeam/DLC-Network/README.md) separates the original Intel/TensorFlow record from the ARM and NVIDIA setup recipes for the selected shuffle-9 GPU model. The recipes do not install DLC GUI dependencies; use the documented existing environment or install those separately.

## License and citation

The repository's [Apache-2.0 license](LICENSE) applies to original contributions except where a folder states otherwise. The 2020 GIN archive material retains its [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/), including the [local network files](RotatingBeam/DLC-Network/RotatingBeam3.1/LICENSE) and [reproduced figures](RotatingBeam/DLC-Network/images/README.md). Transformed original weights retain that license. The [faithful GPU runtime](RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/runtime/NOTICE.md) uses LGPL v3 for its implementation, with TF-Slim attribution, while the adapted [2021 kinematics workflow](RotatingBeam/Kinematics/RBkinematics-GRUclassifier/NOTICE.md) retains **CC BY-NC-SA 4.0**. The separately imported [PCA/statistics component](RotatingBeam/Kinematics/RBkinematics-PCAstats/NOTICE.md) retains its upstream **GPL v3** license. Attribution and license terms are included in each folder.

Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. [10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

The network methods and validation are also described in Sebastian Bernhard Kloubert's 2020 B.Sc. thesis of the same title, Heinrich-Heine-Universität Düsseldorf. See the [network references](RotatingBeam/DLC-Network/METHODS.md#sources-and-citation).
