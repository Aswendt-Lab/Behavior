# RBkinematics-GRUclassifier

[Pipeline comparison](../README.md) · [Assay overview](../../README.md) · [Repository overview](../../../README.md)

This folder documents the approach in Franziska Ziolkowski's 2021 B.Sc. thesis, *Kinematic Analysis of Sensory Motor Deficit after Experimental Stroke*, Heinrich-Heine-Universität Düsseldorf; University Hospital Cologne. It converts DeepLabCut (DLC) coordinates into gait features and compares feature-based classification with a coordinate-based recurrent classifier.

**Original code and data:** [GIN archive, DOI: 10.12751/g-node.0ql8po](https://doi.gin.g-node.org/10.12751/g-node.0ql8po/). Appendix A, **page A1** (PDF page 43), describes the supplementary files. This is a Python/Jupyter workflow, distinct from the earlier Kloubert R implementation linked below.

The reusable Python implementation is included in [rbkinematics](rbkinematics) with a command-line entry point, [run.py](run.py). It provides per-video feature extraction, eight optional feature classifiers, and a coordinate-based GRU. Inputs and study labels are configured independently of the original experiment. The original notebooks were reviewed rather than executed; their issues and the implemented changes are recorded in the [source audit](SOURCE_REVIEW.md) and [v2 definitions](CHANGES_FROM_THESIS.md).

## Run the reusable workflow

See [USAGE.md](USAGE.md) for environment setup, manifest fields, all commands, and output definitions. From the repository root:

```bash
conda env create -f RotatingBeam/Kinematics/RBkinematics-GRUclassifier/environment.yml
conda activate rb-kinematics
python RotatingBeam/Kinematics/RBkinematics-GRUclassifier/run.py extract --manifest my-manifest.csv --config RotatingBeam/Kinematics/RBkinematics-GRUclassifier/examples/config.json --output local-projects/my-kinematics
```

Start from the [manifest template](examples/manifest.csv) and replace its paths, actual recording FPS, and animal metadata. Classifier training additionally requires animal-separated `train`, `validation`, and `test` partitions. The [synthetic demo](examples/create_demo.py) exercises the workflow without study data. [Validation notes](VALIDATION.md) distinguish checks performed from scientific validation still needed.

The implementation retains the 221 feature names but corrects several definitions, so its **v2 results are not interchangeable with archived thesis values**. The sections below describe the historical approach; [CHANGES_FROM_THESIS.md](CHANGES_FROM_THESIS.md) defines the executable implementation.

## Files described on page A1

| Archive resource | Purpose |
| --- | --- |
| [Codes/1_feature_calc.ipynb](https://gin.g-node.org/doi/KinematicAnalysis/src/master/Codes/1_feature_calc.ipynb) | DLC preprocessing, traversal selection, and kinematic feature calculation. |
| [Codes/2_ feature_ML.ipynb](https://gin.g-node.org/doi/KinematicAnalysis/src/master/Codes/2_%20feature_ML.ipynb) | Comparison of eight feature-based classifiers. The archived filename contains a space after `2_`, unlike the name listed in A1. |
| [Codes/3_feature_RF.ipynb](https://gin.g-node.org/doi/KinematicAnalysis/src/master/Codes/3_feature_RF.ipynb) | Random-forest classification and feature importance. |
| [Codes/4_Classifier.ipynb](https://gin.g-node.org/doi/KinematicAnalysis/src/master/Codes/4_Classifier.ipynb) | Coordinate-based neural-network classification, including the GRU model. |
| `RawData/*.csv` | DLC predictions for 15 mouse and four beam landmarks, each with x, y, and likelihood. |
| `PreprocessedData/*_preprocessed_nan_crop.csv` | Selected traversal frames with low-likelihood coordinates replaced by missing values, for feature extraction. |
| `PreprocessedData/*_preprocessed_crop.csv` | Selected traversal frames retaining coordinates and likelihoods, for the neural-network branch. |
| `features.csv` | Published feature results. The extraction notebook writes `res_file.csv`; input/output names need reconciling. |
| `fps_file.csv` | Recording frame rates indexed by video prefix. Its published delimiter differs from the notebooks' parser; see the audit. |

The [published repository](https://gin.g-node.org/doi/KinematicAnalysis) also documents the original cohort and available trials. These describe that experiment, not mandatory group names for future studies.

## Coordinate preprocessing and feature extraction

The thesis describes the following workflow in §§2.2–2.3, printed pp. 5–10:

1. **Normalize coordinates.** Flatten the DLC headers into landmark/coordinate names and invert the image y-axis. Use median left/right beam endpoints to estimate the upper beam edge. Express y as height relative to that line and x as distance from the left endpoint. Convert pixels to centimeters assuming that the tracked endpoints span **120 cm**. This corrects offsets and beam slope, rather than performing a full perspective calibration.
2. **Select the traversal.** In the feature branch, replace x/y predictions below likelihood **0.9** with missing values. Start when the right forepaw and hind paw are tracked near the beam surface. Finish at **115 cm**, or terminate for turning, falling, stopping, disappearance, or excessive traversal time. Both branches use the selected frame interval, but the neural-network branch retains low-likelihood coordinates within it.
3. **Calculate features.** The thesis reports **221 features**, with definitions and units in Appendix C.1: time, distance, speed, hind-limb drops, body/paw positions, trunk tilt, six limb-joint angles and angular velocities, paw velocities, and gait-cycle summaries. Per-video summaries include minima, maxima, means, standard deviations, and medians where defined.
4. **Estimate step phases.** Interpolate paw-height trajectories, find local minima, and extend stance intervals around suitable minima; the remaining portions are swing. Calculate cycle/stance/swing durations, swing-to-stance ratio, stride-related measures, joint angles at initial contact/pre-swing, and proportions of single, double, and absent tracked-paw contact. This is a heuristic for the round beam surface; the thesis notes missed steps and limited reliability at low FPS.

Recording FPS is required for time and velocity calculations. Do not substitute an export FPS that merely changes playback timing. Beam dimensions, movement direction, tracking schema, and event thresholds must be explicit settings for another setup. A replacement pose model also needs a validated likelihood cutoff; the original threshold cannot be assumed equivalent across backends.

## Feature-based classification

The original study compared MOp, MOs, and white-matter stroke groups with their sham controls at baseline, day 3, and day 28. Those groups and comparisons are historical context, not generic class definitions.

Eight classifiers were compared: random forest, linear support-vector classification, multilayer perceptron, perceptron, logistic regression, k-nearest neighbors, radius neighbors, and Gaussian naïve Bayes. The procedure removed samples with missing features, made random 80/20 training/test splits, fitted scaling on training data, and compared accuracy, balanced accuracy, and weighted F1 over repeated runs. Subsequent analyses used random forests with **2,000 trees**, selecting the best test-accuracy model across 100 runs and features with impurity importance above the mean importance. (§§2.3.2–2.3.3, pp. 7–10.)

This describes the published procedure, not a recommended independent validation design. Selecting models repeatedly on test accuracy and allowing trials from the same mouse into different sets can yield optimistic estimates. For reuse, separate animals before splitting data, select models on validation folds, and retain an independent final test set. Feature importance describes the fitted classification task rather than establishing causal motor mechanisms.

## Coordinate-based GRU analysis

The second branch works directly on trajectories rather than the hand-selected feature table. The thesis credits Rahil Gholamipour with its main implementation. (§2.4, pp. 11–12.)

- Retain coordinates/likelihoods and exclude the four beam landmarks from classifier input.
- Interpolate recordings to the highest FPS in the comparison; create **100-frame episodes with 80-frame overlap**.
- Historically, shuffle episodes and split them 90/10; fit coordinate standardization on training data.
- Encode coordinates using likelihood bands below 0.6, from 0.6 to below 0.8, and from 0.8 to 1.0. Use weighted training sampling for class imbalance.
- Train a GRU with batch size **128**, learning rate **0.001**, and **100 epochs**. Use Captum Integrated Gradients for coordinate/body-part attribution.

This GRU classifies behavior downstream of DLC; it is not another pose-estimation network. In a new validation design, split animals/videos **before** creating overlapping episodes. The supplied notebook also assumes CUDA and fixed input dimensions and requires adaptation for CPU or Apple Silicon.

## Reuse status and limitations

The [audit](SOURCE_REVIEW.md) identifies issues in the upstream notebooks. The reusable modules replace their path/FPS handling, positional columns, evaluation design, and angle/stride implementations. The thesis explicitly reports an **elbow-angle calculation error** (§4.3, printed p. 34); the port uses a tested 0–180-degree inner-angle convention instead of the original flip rule. Check that convention against manually reviewed poses for the intended biological analysis. See the [change log](CHANGES_FROM_THESIS.md) for every deliberate numerical difference.

The thesis also notes tracking failures during severe falls, incomplete step detection, small groups, and neural-network overfitting. Results depend on tracking quality, event selection, and validation design. The current DLC GPU project preserves the recovered shuffle-9 checkpoint and passed numerical parity checks on MPS. It differs from the original shuffle-7 trained model; downstream feature/classifier validity must still be checked for the selected pose model.

## Earlier R workflow

Kloubert's 2020 [Automated Rotating Beam Analysis archive](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/) contains the earlier [R_scripts](https://gin.g-node.org/skloubert/Automated_Rotating_Beam_Analysis/src/master/R_scripts), including `analysis_functions.R`, `application_script.R`, `statistical_analysis.R`, and `stride_angle_calculation.R`. This is a separate source from the 2021 Python notebooks. See the [DLC network documentation](../../DLC-Network/README.md) for pose-model provenance and original validation.

## Sources and licensing

- Ziolkowski, Franziska (2021). *Kinematic Analysis of Sensory Motor Deficit after Experimental Stroke*. B.Sc. thesis, Quantitative Biology, Heinrich-Heine-Universität Düsseldorf; University Hospital Cologne. Submitted 15 September 2021. Methods §§2.2–2.4, limitations §4.3, file inventory Appendix A/A1, feature definitions Appendix C.1. Reviewed from the user-provided PDF; the PDF is not redistributed here.
- Ziolkowski F, Kloubert S, Fritz V, Wieters F, Aswendt M (2021). *Kinematic Analysis of Sensory Motor Deficit after Experimental Stroke*. G-Node. [DOI: 10.12751/g-node.0ql8po](https://doi.gin.g-node.org/10.12751/g-node.0ql8po/).

The 2021 archive uses **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**. The adapted code in this folder retains that license; see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). It is an exception to this repository's Apache-2.0 licensing of other original contributions. The separate 2020 archive uses CC BY-NC 4.0.
