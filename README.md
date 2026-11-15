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
└── GridWalkTest/
    ├── DLC-Network/
    ├── Tools/
    └── Kinematics/
```

Each assay contains folders for its DeepLabCut network (`DLC-Network`), supporting utilities (`Tools`), and kinematic analysis pipelines (`Kinematics`).

## Assays

| Assay | Resources |
| --- | --- |
| [Rotating Beam](RotatingBeam/README.md) | [DLC project and checkpoint](RotatingBeam/DLC-Network/RotatingBeam3.1/README.md), [illustrated analysis how-to](RotatingBeam/DLC-Network/HOWTO.md), [network validation](RotatingBeam/DLC-Network/README.md), [tools](RotatingBeam/Tools/README.md), [kinematics](RotatingBeam/Kinematics/README.md) |
| [Cylinder Test](CylinderTest/README.md) | Planned |
| [Grid Walk Test](GridWalkTest/README.md) | Planned |

![Rotating beam video with annotated mouse and beam landmarks](RotatingBeam/DLC-Network/images/marked_labels.png)

*Rotating Beam pose annotations. Kloubert, Aswendt & Wieters (2020), [GIN archive](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/), CC BY-NC 4.0.*

## Networks and data

A [local RotatingBeam3.1 inference project](RotatingBeam/DLC-Network/RotatingBeam3.1/README.md) includes the DLC configuration and 175,000-iteration checkpoint (shuffle 7; 93.9 MiB of inference files). See [opening and analysis instructions](RotatingBeam/DLC-Network/README.md#open-the-network-in-deeplabcut).

The [converted GPU checkpoint](RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/README.md) is included with checksums, provenance, and usage instructions. For Apple GPU inference, the [weight-preserving GPU runtime](RotatingBeam/DLC-Network/legacy_gpu/README.md) runs the original network without retraining. Its MPS output passed full-video numerical comparison against TensorFlow CPU at approximately 5.5× the measured speed. A CUDA path is included, with NVIDIA validation pending.

The complete original Rotating Beam projects, recordings, manual scores, and analysis results are available in the [GIN archive, DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/). The [network README](RotatingBeam/DLC-Network/README.md) provides direct project links, training details, and validation results.

## Software environments

The [Rotating Beam environment guide](RotatingBeam/DLC-Network/README.md#software-environments) distinguishes the original Intel Mac environment from the new Apple Silicon (M1) exports. It also links to a minimal PyTorch recipe for other platforms. The bundled conversion of the original weights is validated on M1; NVIDIA validation is pending. Experimental PyTorch retraining is documented separately.

## License and citation

The repository's [Apache-2.0 license](LICENSE) applies to original contributions except where a folder states otherwise. The 2020 GIN archive material retains its [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/), including the [local network files](RotatingBeam/DLC-Network/RotatingBeam3.1/LICENSE) and [reproduced figures](RotatingBeam/DLC-Network/images/README.md). Transformed original weights retain that license. The [faithful GPU runtime](RotatingBeam/DLC-Network/legacy_gpu/NOTICE.md) uses LGPL v3 for its implementation, with TF-Slim attribution. Attribution and license terms are included in each folder.

Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. [10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

The network methods and validation are also described in Sebastian Bernhard Kloubert's 2020 B.Sc. thesis of the same title, Heinrich-Heine-Universität Düsseldorf. See the [network references](RotatingBeam/DLC-Network/README.md#sources-and-citation).
