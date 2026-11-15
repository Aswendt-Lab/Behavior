# Rotating Beam: DLC network

[Repository overview](../../README.md) · [Rotating Beam](../README.md)

This folder documents the DeepLabCut (DLC) network developed for mouse rotating beam videos in Sebastian Bernhard Kloubert's bachelor thesis [1].

## GPU inference with the original weights

The [bundled GPU model](RotatingBeam3.1-GPU/README.md) contains the validated `snapshot-175000.pt`, provenance, checksums, and license. Use the [weight-preserving GPU runtime](legacy_gpu/README.md) to run the original trained model on Apple Silicon without retraining. It maps all 269 TensorFlow tensors into a matching PyTorch graph, preserving the original BatchNorm, padding, dilation, pose heads, and decoder. On the 312-frame reference video, MPS completed in **23.35 seconds (13.36 fps)** versus 128.15 seconds for TensorFlow CPU. Maximum coordinate disagreement was **0.000073 pixels**, with beam median likelihoods above 0.9999. See [validation details](legacy_gpu/VALIDATION.md).

The runtime also provides an explicit CUDA path; NVIDIA validation is pending. This inference artifact is separate from the newly trained `RotatingBeamPortable` project, whose epoch-130 results did not reproduce the original model's tracking quality. GPU conversion here preserves trained weights; it does not train that replacement estimator. Follow the runtime's command-line instructions rather than selecting the replacement in the DLC GUI.

From the repository root, on the current M1:

```bash
conda activate DEEPLABCUT
python RotatingBeam/DLC-Network/legacy_gpu/infer.py \
  --weights RotatingBeam/DLC-Network/RotatingBeam3.1-GPU/snapshot-175000.pt \
  --video "/absolute/path/to/beam_video.mp4" \
  --output local-projects/beam-gpu-results \
  --device mps --batch-size 8 --labeled-video
```

Choose a new output directory for every run. This writes CSV, HDF5, a labeled video, and a provenance/timing report. No conversion, retraining, or `config.yaml` edit is required. See the [complete instructions](legacy_gpu/README.md) for fresh environments, multiple videos, CUDA, and validation. The weights retain [CC BY-NC 4.0](RotatingBeam3.1-GPU/LICENSE).

## Video analysis how-to

For Apple GPU analysis, use the command above. For the original TensorFlow GUI workflow, follow the [illustrated how-to](HOWTO.md) to prepare and crop videos, load the project, export predictions, inspect labeled videos, and prepare the R analysis. The guide uses the local model's shuffle 7 and includes the SOP's GUI screenshots.

## Software environments

The original TensorFlow model and its faithful GPU conversion both retain shuffle **7**. The experimental retraining uses shuffle **1**. These workflows use different software stacks. The environment exports document their software; they do not convert model weights between backends.

| Environment file | Purpose and limitations |
| --- | --- |
| [DLC-RB-refined.yml](DLC-RB-refined.yml) | Intel Mac environment supplied as used for training and evaluation of the refined network. Records Python 3.10 and PyTables 3.8.0, but omits DLC, TensorFlow, and pip-installed dependencies. This is a partial specification, distinct from the historical thesis environment below. |
| [DLC-RB-AppleSilicon-M1.yml](DLC-RB-AppleSilicon-M1.yml) | Full user-supplied export of the new M1 environment, used for PyTorch training and inference. Includes macOS-specific dependencies; intended for Apple Silicon reconstruction rather than installation unchanged on Linux/Windows. |
| [DLC-RB-AppleSilicon-M1-history.yml](DLC-RB-AppleSilicon-M1-history.yml) | Explicitly requested Conda dependencies from the M1 environment. Useful as a minimal starting point, but omits pip-installed DLC and PyTorch. |

These three user-supplied files are preserved unchanged, including their original `prefix:` entries. Remove `prefix:` before sharing a modified copy, or override the environment name when recreating an export:

```bash
conda env create -n rb-apple-silicon -f RotatingBeam/DLC-Network/DLC-RB-AppleSilicon-M1.yml
```

The M1 installation reports DLC 3.0.0rc6, PyTorch 2.6.0, and torchvision 0.21.0. DLC was installed from a specific Git commit, which the raw version-only export does not preserve. See [environment exports and portability instructions](environments/README.md) for a prefix-free snapshot preserving that commit and a minimal PyTorch recipe for other platforms. Fresh installation of these recipes has not been validated; successful M1 execution does not establish CUDA or Windows compatibility.

The [migration guide](migration/README.md) describes reusing labeled images to train a new PyTorch model. That working copy uses shuffle **1**; shuffle **90** is only a smoke test. The original TensorFlow checkpoint below uses shuffle **7**. The replacement remains under validation and should not be assumed equivalent to the original model.

## Open the network in DeepLabCut

The [local RotatingBeam3.1 project](RotatingBeam3.1/README.md) contains the configuration and trained ResNet-50 checkpoint for analysis of new videos. Open [config.yaml](RotatingBeam3.1/config.yaml) as an existing project in a TensorFlow-based DeepLabCut 2.x environment and select **shuffle 7**, training fraction **0.95**. The included checkpoint is **175,000 iterations**; `snapshotindex: -1` selects it.

The five inference files total **93.9 MiB**. The largest file is 98,447,332 bytes (93.9 MiB), below GitHub's [100 MiB per-file limit](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). The project retains the archive's [CC BY-NC 4.0 license](RotatingBeam3.1/LICENSE).

```python
from pathlib import Path
import deeplabcut

# Run from the Behavior repository root.
config = str(Path("RotatingBeam/DLC-Network/RotatingBeam3.1/config.yaml").resolve())
# Set the project location for this checkout.
cfg = deeplabcut.auxiliaryfunctions.read_config(config)
cfg["project_path"] = str(Path(config).parent)
deeplabcut.auxiliaryfunctions.write_config(config, cfg)

deeplabcut.analyze_videos(
    config,
    ["/absolute/path/to/beam_video.mp4"],
    shuffle=7,
    trainingsetindex=0,
    save_as_csv=True,
)
```

The historical environment used DLC 2.2b7 and TensorFlow 1.13.1. Use the TensorFlow backend; these weights are not a native DLC 3 PyTorch model. Video paths and crop coordinates must match the new recordings. The original project's global `cropping: false`, `pcutoff: 0.6`, and pose settings are preserved; the R post-processing cutoff remains 0.9.

File layout, sizes, and checksums have been checked. The unchanged original checkpoint has also been run on Apple Silicon using TensorFlow 2.12 CPU inference and DLC 3.0.0rc6. On the supplied 312-frame reference video, 3,804 landmark/frame pairs with likelihood at least 0.9 in both runs had median disagreement of 0.30 pixels (95th percentile 1.50 pixels) against the historical output. All four beam landmarks had median likelihood above 0.9999. This establishes a faithful baseline on that recording, not general accuracy or GPU validation. See the [legacy inference setup](migration/README.md#preserve-the-original-tensorflow-model).

### Original projects and supporting data

The complete projects and training material remain available in the [GIN archive](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/) [2].

| Resource | Location |
| --- | --- |
| Refined project used for the reported results | [RotatingBeam3.1](https://gin.g-node.org/skloubert/Automated_Rotating_Beam_Analysis/src/master/Networks/RotatingBeam3.1-Sebastian_Kloubert-2020-07-12) |
| Initial project | [RotatingBeam3.0](https://gin.g-node.org/skloubert/Automated_Rotating_Beam_Analysis/src/master/Networks/RotatingBeam3.0-Sebastian_Kloubert-2020-07-12) |
| Pose predictions and analysis results | [DLC_results](https://gin.g-node.org/skloubert/Automated_Rotating_Beam_Analysis/src/master/DLC_results) |
| Original R analysis | [R_scripts](https://gin.g-node.org/skloubert/Automated_Rotating_Beam_Analysis/src/master/R_scripts) |
| Manual scoring | [Manual_Rotating_Beam_Analysis](https://gin.g-node.org/skloubert/Automated_Rotating_Beam_Analysis/src/master/Manual_Rotating_Beam_Analysis) |

The local copy contains only the files needed for inference. Retraining, label refinement, and evaluation against the original labeled frames require the corresponding training datasets, labeled data, and videos from GIN.

## Recording context

The setup used a 120 cm long, 13 mm diameter beam rotating clockwise at 6 rpm, with distance marks every 10 cm. A fixed Logitech Brio 4K camera recorded the mouse and a parallel mirror. This recording geometry matters when assessing whether the historical network transfers to new videos. [1, §2.1, p. 8]

![Rotating beam apparatus with parallel mirror](images/RBconstruction1.png)

*Rotating beam apparatus. Source: Kloubert, Aswendt & Wieters (2020) [2], CC BY-NC 4.0.*

## Network creation

| Item | Reported configuration |
| --- | --- |
| Initial DLC project | `RotatingBeam3.0` |
| Architecture | Pretrained ResNet-50; single-animal pose estimation |
| Source videos | Three videos, listed below |
| Frame selection | k-means; 150 frames per video, 450 total |
| Manual annotations | 15 mouse body parts and four beam landmarks |
| Initial split | 95% training / 5% test; reported as 428 / 22 frames |
| Initial training | 200,000 iterations |
| Refined project | `RotatingBeam3.1` |
| Refinement | Additional randomly selected frames containing hind-limb drops |
| Refined iteration comparison | 25,000, 50,000, 75,000, 100,000, 125,000, 150,000, 175,000, 200,000 |
| Selected model for detailed behavioral comparison | Refined network at 175,000 iterations |

The three training videos were:

- `Rotatingbeam_20200106_12_01_53_Pro.mp4`
- `RotatingBeam_V1_11_2_trail1.mp4`
- `RotatingBeam_WIN_20200106_11_03_22_Pro.mp4`

The initial network did not adequately track hind paws below the beam, limiting hind-limb-drop detection. Adding drop-containing frames improved tracking in these poses. The thesis reports useful results from 50,000 iterations and the best downstream results at 175,000 iterations. [1, §2.3, pp. 12-13; §3.2, pp. 23-25; §3.3, p. 25]

### Annotated landmarks

![Annotated mouse and four beam landmarks](images/marked_labels.png)

*Labels 1-15 identify mouse body parts; labels 16-19 mark the upper and lower beam edges at each end. Source: Kloubert, Aswendt & Wieters (2020) [2], CC BY-NC 4.0.*

<img src="images/marked_labels_detailed.png" alt="Close-up of the 15 annotated mouse body parts" width="700">

*Mouse landmarks shown in detail. Source: Kloubert, Aswendt & Wieters (2020) [2], CC BY-NC 4.0. Numbering follows thesis Figure 2.3.*

| Number | Landmark |
| --- | --- |
| 1 | snout |
| 2 | neck |
| 3 | upper back |
| 4 | middle back |
| 5 | tailbase |
| 6 | shoulder right |
| 7 | elbow right |
| 8 | wrist right |
| 9 | fore paw right |
| 10 | fore paw left |
| 11 | hip right |
| 12 | knee right |
| 13 | ankle right |
| 14 | hind paw right |
| 15 | hind paw left |
| 16 | beam left top |
| 17 | beam left bottom |
| 18 | beam right top |
| 19 | beam right bottom |

### Historical software and hardware

Training ran on a de.NBI virtual machine with Ubuntu 18.04.3 LTS, 128 GB RAM, 32 CPU cores, and a GPU with 16 GB memory. The reported software was Python 3.7.7, TensorFlow 1.13.1, and DeepLabCut 2.2b7. Downstream analysis used R 3.6.3 and RStudio 1.3.1073. [1, §§2.3-2.4, pp. 12-13]

## Outputs and downstream processing

DLC produced pose predictions in `.h5` format with optional `.csv` export. Optional filtering was available to reduce jitter. The R workflow imported CSV coordinates and prediction likelihoods, inverted the image y-axis, and replaced predictions with likelihood below 0.9 by `NA`. It added video frame rate and dimensions and used the beam landmarks for geometric calculations. The likelihood cutoff is a downstream inclusion rule, not a measure of model accuracy. [1, §§2.3-2.4, pp. 12-14]

Supporting utilities belong in [Tools](../Tools/README.md); behavioral and kinematic processing belongs in [Kinematics](../Kinematics/README.md).

## Validation reported in the thesis

### Pose estimation versus behavioral validation

The initial 450-frame dataset had a reported 22-frame test subset. The thesis describes DLC evaluation and qualitative inspection, but does not provide numerical train/test pixel errors in its methods or results. The quantitative results below evaluate the combined DLC predictions and R analysis against human scoring; they do not isolate pose-estimation error. [1, §2.3; chapter 3]

### Video cohort and model comparison

The behavioral comparison used 20 randomly selected videos of C57BL/6J mice from the PB/T3 project, recorded three days after induced cortical stroke. Three manual raters scored analysis start, analysis end, speed, and hind-limb drops. The same 20 videos were processed for the eight refined iteration counts; the 175,000-iteration model was then used for detailed statistics. These results therefore describe the evaluation cohort used for model comparison, rather than a separately documented final holdout cohort. [1, §2.2, pp. 11-12; §§3.3 and 3.5, pp. 25 and 27-34]

### Agreement with manual scoring

| Outcome | DLC versus individual manual raters | Reported ICC(3,1) |
| --- | --- | --- |
| Start | Spearman rho 0.539-0.839; Pearson r 0.804-0.944 | 0.876 |
| End | Spearman rho 0.951-0.979; Pearson r 0.991-0.999 | 0.977 |
| Speed | Pearson r 0.969-0.992 | 0.995 |
| Hind-limb-drop event timing, available pairs only | Spearman rho 0.599-0.805; Pearson r 0.472-0.867 | 0.592 |

<img src="images/175k_Pearson_Correlation_Speed.png" alt="Pearson correlation matrix for speed: three manual raters and the refined DLC model at 175,000 iterations" width="600">

*Speed agreement between manual raters and the refined network with R post-processing. Source: Kloubert, Aswendt & Wieters (2020) [2], CC BY-NC 4.0.*

Correlation ranges compare DLC with individual raters; ICC values are the thesis's reported reliability summaries of the rater/DLC comparison. Correlation alone does not establish absence of systematic error. [1, §3.5, pp. 28-32]

Hind-limb-drop detection was less complete than the timing and speed results might suggest. DLC tended to detect fewer drops than the manual raters. Relative to individual manual raters, its reported false-negative quotients were 0.49-0.58 and false-positive quotients 0.06-0.29. These are the thesis's event-count-normalized quotients, not conventional false-positive rates. The human raters also disagreed substantially. [1, §3.5, pp. 30-32]

The available-pair hind-limb-drop correlations omit unmatched events. When missing event times were replaced by the mean video length (468.3 frames), DLC-versus-rater correlations decreased to Spearman rho 0.339-0.497 and Pearson r 0.317-0.501, with reported ICC(3,1) 0.453. Thus, correlations of matched events should not be read as evidence of complete drop detection. [1, §3.5, pp. 32-34]

### Resolution comparison

For the example video `PB_T3_3_1_P3_RotatingBeam_1`, the refined 175,000-iteration network was compared at 1920×1080, 1440×810, 960×540, and 480×270. The thesis reports usable predictions down to 960×540. At 480×270, too many predictions fell below the 0.9 likelihood cutoff for consistent downstream analysis. This example does not establish a general minimum resolution for new recordings. [1, §3.4, pp. 25-27]

## Limitations

The thesis does not specify the number of added refinement frames, the refined train/test counts, or a split seed in §2.3. Independence of the refined training frames from the behavioral evaluation cohort is not established by the thesis description.

The results support traversal timing and speed in the studied setup. Hind-limb-drop completeness remained a limitation. The thesis also identifies other analysis termination reasons and comparisons with sham-treated mice as requiring further validation. Bilateral tracking using the mirror was proposed as future work, not part of the validated single-animal model. [1, §§4.2-4.3, pp. 38-40]

## Sources and citation

[1] Kloubert, Sebastian Bernhard (2020). *Automated movement analysis of mouse beam walking using neural networks*. Bachelor of Science thesis, Quantitative Biology, Heinrich-Heine-Universität Düsseldorf; work conducted at University Hospital Cologne, Neuroimaging and Neuroengineering of Experimental Stroke Lab. Submitted 2 December 2020.

[2] Kloubert S, Aswendt M, Wieters F (2020). *Automated movement analysis of mouse beam walking using neural networks*. G-Node. DOI [10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/).

Figures are reproduced unchanged from the GIN archive under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [image sources and license](images/README.md).
