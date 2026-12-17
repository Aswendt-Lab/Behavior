# CylinderTest2 results

These aggregate CSVs retain the exported values from the lab archive. The [CP15 validation package](../../validation/README.md) contains the matching prediction rows under neutral image IDs.

| Export | Interpretation |
|---|---|
| [A0, A1 and A2](A0_A1_A2_metrics.csv) | Historical 164-image holdout. The over_50px column reports a percentage. |
| [CP09 model comparison](mouse_transfer_validation_metrics.csv) | Early C1c, C1e, M2a and M2b comparison. Keep the unfiltered and accepted columns separate. |
| [CP12 swap pilot](M4a_threshold_analysis.csv) | Proposed left/right swaps by probability threshold, with counts of improvements and deteriorations. |
| [CP12 confidence](M2a_confidence_calibration.csv) | Accepted M2a positions and localization error at each threshold. |
| [Static calibration](static_cylinder_calibration.csv) | Confidence and jitter by cylinder landmark and clip. |
| [CP13 confidence analysis](confidence_threshold_evaluation.csv) | Threshold sensitivity of localization and coverage. |
| [CP15 final comparison](final_pose_metrics_pcutoff05.csv) | 147 development images, likelihood ≥0.5. The over50 column counts accepted errors above 50 pixels. |
| [CP15 video coverage](video_detection_coverage.csv) | Fraction of frames with accepted predictions by clip and paw. Detection coverage alone cannot establish contact accuracy. |

From `CylinderTest2/`, run `python3 tools/verify_cp15.py` with Python 3.9 or later to verify the bundled images and reproduce the CP15 metrics. To check the original experiment archive instead, run `python3 tools/verify_cp15.py local_only/shared`. The [verifier](../../tools/verify_cp15.py) uses saved predictions in both cases.
