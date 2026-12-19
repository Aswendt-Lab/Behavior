# Thesis validation update · 19 December 2026

[PDF report](reports/CylinderTest2_Handover_Manual_Validation.pdf) · [Reproduction and rater instructions](../experiments/ThesisValidation_M2a/README.md) · [Checksums and software](../experiments/ThesisValidation_M2a/provenance_public.json)

Florian Pietsch's bachelor thesis draft V2.6 describes the landmark and event evaluations on PDF pages 22–28 and reports results on pages 32–40. The two original analyses reproduced from archived data. **M2a has completed image inference only.** Neither benchmark has a verified independent subset. No pose weights or thresholds were optimized.

## A · Identical landmark observations

The original selection prioritized likely contact and rearing. Six pairs × 20 corresponding time points × two cameras give 240 images and 4,080 landmark positions. All original image hashes matched. The frozen 17-point M2a checkpoint ran on those PNGs without overlays. Both models use anatomical sides and display only finite, in-bounds points with likelihood ≥0.5.

| Endpoint | DLC6200 | M2a |
|---|---:|---:|
| All displayed | 2,865/4,080 | 3,665/4,080 |
| Left forepaw displayed | 166/240 | 214/240 |
| Right forepaw displayed | 155/240 | 213/240 |
| Forepaw coverage | 321/480 (66.9%) | 427/480 (89.0%) |
| Correct among displayed, rater mean | 96.88% | Awaiting ratings |
| Combined localization, rater mean | 76.81% | Awaiting ratings |
| Visibility precision / recall / F1 | 99.53% / 79.19% / 88.20% | Awaiting ratings |

M2a displayed 106 additional forepaw positions in total. Coverage alone cannot establish that they were correctly located. Each rater has 3,665 positional and 415 hidden-landmark decisions pending, followed by a separate visibility review of the union of wrong points. The original positional verdicts remain attached to DLC6200.

| Original forepaw results | Rater 1 | Rater 2 |
|---|---:|---:|
| Correct / displayed | 304/321 | 318/321 |
| Visible but missed | 87 | 81 |
| Correct / (displayed + visible misses) | 304/408 | 318/402 |
| Visibility TP / FN / FP / TN | 320 / 87 / 1 / 67 | 319 / 81 / 2 / 67 |
| Unclear excluded from visibility | 5 | 11 |

Near predictions do not count as correct. The original supplementary review covered 25 positions across all landmarks and yielded three visibility conflicts. Visibility updates leave the original positional decisions intact. Displayed forepaw agreement was 304/321 (94.7%), kappa 0.139 and AC1 0.946 with four categories. Hidden agreement was 135/159 (84.9%), kappa 0.721 and AC1 0.793 with three categories. See the [original aggregate tables](../../CylinderTest/DLC-Network/validation/README.md) and [left/right recalculation](../experiments/ThesisValidation_M2a/dlc_sides.csv).

## B · Historical event comparison

The two protocols count different events. Only the two-camera protocol has historical benchmark results.

```mermaid
flowchart TD
    A[Two cameras · historical protocol] --> B[DLC6200 pose per view]
    B --> C[V4 contact predictions per paw]
    C --> D[Merge frames into episodes]
    D --> E[Match each episode to at most one manual marker]
    F[One camera · proposed CP18A] --> G[Track paws during a rear]
    G --> H[Count first contact once and record first drag separately]
    H --> I[Reset when all four paws return to floor]
    I --> G
```

The normalized file contained 1,633 markers across 105 recordings, including 1,053 finished markers across 72 recordings. The archived timestamp comparison contained 1,326 rows. The original finished-clean rules excluded 441 unfinished and 20 development rows there. All 865 retained IDs, recordings, times in seconds and paw labels matched the normalized export. The 58 recordings had at most 20 markers each. Of 862 touches and 94 drags, 91 shared a marker. Paw labels were combined by union.

The original V4 per-frame outputs were rescored at 30 fps. Gaps of at most two frames are bridged and episodes require at least three frames. The [matcher](../../CylinderTest/Kinematics/RF-ContactDetection/validation/matching.py) maximizes chronological one-to-one assignments within one second, minimizes cumulative marker-to-interval distance, then prefers fewer class mismatches. Distance is zero inside an interval. Predictions starting more than one second after the last marker are censored.

| Manual / predicted | Left | Right | Both | Unmatched |
|---|---:|---:|---:|---:|
| Left | 14 | 1 | 90 | 23 |
| Right | 2 | 4 | 33 | 9 |
| Both | 4 | 7 | 639 | 39 |

**794/865 matched (91.8%)** and 657/794 matched classes agreed (82.7%), or 657/865 overall (76.0%). Only 14/128 left and 4/48 right markers received the correct class. The three batches matched 363/385, 306/335 and 125/145. The scorer left 376 interior and nine boundary episodes unassigned and censored 460 later episodes. Sparse manual scoring cannot support event precision or F1.

| Reusable timestamp windows | Exact | ±7 frames | ±0.5 s | ±1 s | ±2 s |
|---|---:|---:|---:|---:|---:|
| Touch / 862 | 456 | 641 | 753 | 795 | 819 |
| Drag / 94 | 58 | 80 | 86 | 88 | 90 |

These windows allow reuse of any contact. A positive hit for a drag says nothing about whether dragging was recognized. The [original batch and window exports](../../CylinderTest/Kinematics/RF-ContactDetection/validation/README.md) passed regression checks.

### Why the new event scores are unavailable

All 116 paired inputs were located and decoded. The cameras used separate OBS profiles. Every file had silent audio and lacked capture-time tags. Relative timestamps start at zero. Decoded counts differed by one frame in 19 pairs and by two in seven pairs. Container counts exceeded decoded counts by one in 70 streams. The timestamp check flagged a terminal discrepancy in 54 streams. No marker fell outside the proposed common prefixes, but acquisition offsets remain unknown in all 58 pairs. Equal lengths in the remaining 32 pairs cannot establish synchrony.

The historical path assumed zero offset. Following the predeclared synchronization requirement, no new full-length M2a run or comparator scoring was started. Verified offsets or a shared acquisition cue are needed first. The planned variants are M2a + unchanged V4, M2a + the verified seven-animal refit and DLC6200 + its matched refit. Use 52 features per paw, 0.6 feature confidence, original geometry, missing-data and rearing gates, and separate outputs. No paired improvement estimate or cluster interval is available.

## Independence and development evidence

- **A.** No identical image hashes among 1,328 training and 147 validation images. Recording names did not match. One of six complete animal IDs from thesis Table 1 also appears in another development session. Pretraining and earlier review membership remain incomplete.
- **B.** The 58 sessions map to 34 numeric animal IDs. Name-based screening flagged 40 sessions by M2a development animal ID and five by V4 training ID, with four in both. The historical exclusion rule is session-specific. No exact session-name match emerged in M2a labels. Absence of a match cannot establish independence across all prior tuning, reviews and pretraining.
- **Clean subset.** Zero cases certified for either benchmark. No clean-subset denominator, accuracy or baseline estimate can be assigned. The full historical denominators remain intact.

### CP15 through CP18A

[CP15](../README.md#final-model-comparison-cp15) used the internal development split. M2a median errors were 2.754/3.093 px and accepted RMSE 17.880/19.304 px. Within 25 px, counting misses as failures, it achieved 93.43%/92.59%. On MN, historical DLC6200 coverage was reported as 27.78%/22.78% (>0.5). M2a covered 98.00%/98.56% on MN and 66.83%/63.50% on PB24 (≥0.5 with bounds checks). The thresholds differ.

CP16c used seven paired development recordings with one excluded terminal label. The [recalculation](../experiments/ThesisValidation_M2a/coverage_development.json) checked 22,856 identical reviewed rows, leaving out one animal per RF fold. Final all-seven refits exist separately and their hashes matched the training run metadata. Each reviewed row had unit weight. Only six left-only and 257 right-only frames were available.

| Legacy gated frame endpoint | DLC + matched RF | M2a + matched RF |
|---|---:|---:|
| Left contact F1 | 76.29% | 84.50% |
| Right contact F1 | 77.25% | 85.37% |
| Both F1 | 78.06% | 85.13% |
| None F1 | 93.54% | 95.88% |
| Four-state accuracy | 20,197/22,856 (88.37%) | 21,093/22,856 (92.29%) |

The CP16d GUI keeps pose edits separate from contact decisions. The checked exports contained 30 corrections on 28 camera frames, 18 intervals marked correct and two pending. One marked-correct interval also included 53 left-frame overrides. No corrections entered this comparison. CP17b rejected geometry for all seven pairs and applied zero corrections across 140,898 camera frames. CP17a training completion was not established.

Proposed CP18A uses one camera, counting first left, right or indistinguishable bilateral contact once per rear. A later second paw does not increment the count. Reset after all four paws return to the floor. First drag is scored separately. This protocol was not run.
