# CylinderTest2 results

These aggregate CSVs retain the exported values from the lab archive. Per-image predictions and identifiers remain private.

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

To reproduce CP15 from archived CSVs, run the following from CylinderTest2 with Python 3.9 or later.

```bash
python3 tools/verify_cp15.py local_only/shared
```

The [verifier](../../tools/verify_cp15.py) checks matching image IDs and the validation partition, then recomputes all numerical fields for each paw. It requires the archived CP09 M2a label table and CP09/CP13 prediction tables. It does not load checkpoints or rerun inference.
