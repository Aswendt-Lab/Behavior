# DeepLabCut Model Validation

This directory provides a two-rater validation workflow for assessing
landmark localization and visibility in DeepLabCut predictions.

The workflow was developed for the mouse cylinder test but can also
be used with other single-animal pose estimation models.

## Workflow

1. Prepare a validation dataset.
2. Assess displayed landmark predictions independently.
3. Assess landmarks without displayed predictions independently.
4. Perform an additional visibility review of incorrect predictions.
5. Calculate localization, agreement and visibility metrics.

## Requirements

Use the DeepLabCut environment described in ../INSTALLATION.md.
Dataset preparation additionally requires FFmpeg and OpenCV.

The first two review applications use a local browser-based interface.

## 1. Prepare the validation dataset

Prepare an inference project containing the desired model checkpoint.
For the distributed Subset9 model:

    python ../Subset9/prepare_model.py ~/CylinderTest-project

Provide a CSV manifest containing the following columns:

| Column | Description |
| --- | --- |
| image_path | Path to the original PNG image |
| video_path | Source video path |
| frame_index | Zero-based original frame index |
| pair_id | Recording or camera-pair identifier |
| camera | Camera identifier (1 or 2) |
| selection_reason | Optional frame selection description |

Relative paths are resolved relative to the manifest.

Run:

    python prepare_validation.py \
        --project ~/CylinderTest-project \
        --manifest selected_frames.csv \
        --snapshot 6200 \
        --pcutoff 0.5 \
        --output ~/CylinderTest-validation

The preparation script generates lossless FFV1 clips from the
selected images and verifies their pixel identity before inference.

The resulting dataset contains original images, labeled overlays,
prediction tables and model provenance information.

The dataset.json file is written after successful preparation.

## 2. Localization review

Start a separate session for each rater:

    python review_localization.py \
        --dataset ~/CylinderTest-validation \
        --user bewerter1

Repeat with bewerter2.

Only finite, in-image predictions meeting the likelihood threshold
are included in this review.

Rating categories:

- Correct: prediction located on the intended landmark.
- Near: prediction close to the intended landmark.
- Wrong: incorrectly localized prediction.

Keyboard shortcuts: 1, 2 and 3.

Ratings are automatically saved in the ratings directory.
The two raters should work independently.

## 3. Missing landmark review

    python review_missing.py \
        --dataset ~/CylinderTest-validation \
        --user bewerter1

Repeat with bewerter2.

The model snapshot and likelihood threshold are obtained from
the dataset metadata.

Original images are displayed without model predictions.

Rating categories:

- Visible missed: landmark visible but prediction not displayed.
- Not visible: landmark occluded or outside the image.
- Unclear: visibility cannot be reliably assessed.

Keyboard shortcuts: 1, 2 and 3.

Ratings are saved automatically in ratings_missing.

## 4. Additional visibility review

After both localization reviews have been completed, run:

    python review_visibility.py \
        --dataset ~/CylinderTest-validation \
        --output ~/CylinderTest-visibility-review

All observations rated wrong by at least one rater are selected.
Both raters assess the same observations independently.

Open Review_Rater_1.html and Review_Rater_2.html in a browser.

Rating categories:

- Visible
- Not visible
- Unclear

Use keys 1, 2 and 3 to rate observations.
Use the arrow keys to navigate.

IMPORTANT: Export the completed ratings using the Export CSV button.
Unlike the first two review applications, this interface does not
automatically save ratings.

## 5. Statistical evaluation

    python evaluate_ratings.py \
        --dataset ~/CylinderTest-validation \
        --review1 ~/CylinderTest-visibility-review/visibility_Rater_1.csv \
        --review2 ~/CylinderTest-visibility-review/visibility_Rater_2.csv \
        --output ~/CylinderTest-validation-results

Adjust the review paths if the exported CSV files are saved elsewhere.

Output includes:

- Localization performance for both raters.
- Exact inter-rater agreement.
- Unweighted Cohen's kappa.
- Unweighted Gwet's AC1.
- Agreement matrices.
- Binary visibility classification metrics.
- Documented visibility rating conflicts.

## Evaluation definitions

Strict localization performance is calculated as the number of
correct predictions divided by the number of displayed predictions.

Combined localization performance additionally includes visible
but non-displayed landmarks in the denominator.

Near predictions are not counted as strictly correct.

For historical reproducibility, phase 1 Gwet's AC1 uses four
categories, including the unused missing category.

The alternative three-category AC1 is also reported.
Phase 2 uses three categories.

For binary visibility classification, the direct additional
visibility review takes precedence over the original localization
ratings. Correct and near predictions without additional review
are assumed to correspond to visible landmarks.

Unclear visibility assessments are excluded from binary
classification metrics.

Visibility classification evaluates whether predictions are
displayed for visible landmarks, not their localization accuracy.

Undefined statistical coefficients are retained as NaN.

## Historical validation

The original validation of Subset9 snapshot 6200 used:

- 240 images from 12 camera recordings.
- 17 landmarks per image.
- 4,080 landmark observations per rater.
- Two independent raters.
- A likelihood threshold of 0.5.
- 2,865 displayed predictions per rater.
- 1,215 non-displayed predictions per rater.
- 25 additional visibility review observations.

The original localization results, agreement coefficients and
visibility classification tables were successfully reproduced.

Aggregate results and the reproduction report are included
in this directory.

## Technical verification

The portable preparation workflow was tested using 20 archived
images and the compact Subset9 checkpoint.

All 340 landmark observations were assigned to the correct
review phase. The subsequent review and evaluation workflow
was tested using artificial ratings in a separate directory.

Artificial ratings are not scientific results and are not
included in this repository.

## Limitations

Frame selection must be performed separately.
The manifest's source-video and frame-index assignments must
be verified by the user.

Dataset preparation requires a prepared single-animal PyTorch
inference project containing the selected checkpoint without cropping.

The complete workflow was tested at a likelihood threshold of 0.5.
Empty review phases and alternative thresholds have not been
comprehensively tested.

Validation results depend on the selected images and the manual
assessment protocol. They do not establish independent performance
on previously unseen animals.

Original images, individual ratings and internal recording
information are maintained separately from this repository.
