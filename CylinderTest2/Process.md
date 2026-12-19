# CylinderTest2 import record

## 16 December 2026

The shared project supplied the model and experiment evidence. The documentation handoff supplied the illustrated overview, migration tools and annotation interface. The original CylinderTest workflow remains separate.

The import retained a selection of files in the ignored `local_only/shared/` archive. It preserves the original relative paths for the selected experiment files. The earlier, incomplete Downloads copy was excluded from verification. The original server project remains the source for the full training datasets, additional experiments and historical files.

The private copies of `Process.md`, `Process_v2.md` and `PROGRESS.md` preserve earlier development reports. Some reports described planned behavioral improvements as complete. No completed CP16 inference run was found in the shared experiment directory. The current [CP16 plan](docs/CP16_PLAN.md) keeps the unresolved recording excluded.

### Evidence checked

- M2a and M2b training logs recorded successful exits. The M2a status file records 30,000 steps. All three CP13 status files record 40,000 steps.
- The [CP15 verification](tools/verify_cp15.py) matched all eight exported rows from the archived predictions and annotations, including the 147-image validation split.
- Both [comparison clips](docs/examples/README.md) passed frame-count and frame-rate checks. Five review frames were extracted locally.
- The private CP14 database passed the SQLite integrity check. It contained 131 edited image paths, 130 marked reviewed. No review edits were applied to the training data.
- The annotation GUI smoke test passed on synthetic inputs. No new training, inference or behavioral validation was run.

The [checkpoint list](docs/results/checkpoints.sha256) is relative to the private archive root. Run `shasum -a 256 -c ../../docs/results/checkpoints.sha256` from `CylinderTest2/local_only/shared/` to check the archived weights. These hashes identify the imported files. They cannot prove which checkpoint produced each historical prediction.

## 17 December 2026

The two CP15 comparison MP4s and five PNGs were approved for publication. The seven copies matched the private originals byte for byte. Each PNG also matched the decoded video frame at the stated index.

All 147 paths in the shared validation partition matched files under the archived A1 labeled-data tree. Each PNG decoded successfully and had a unique SHA-256 digest. There were 145 images at 1920 × 1080 and two at 602 × 832. The private copies preserve the relative paths under `local_only/shared/validation/`. The checksum and dimensions inventory is in `local_only/migration/validation.csv`.

The saved prediction check passed for all four models. No fresh inference was performed.

## CP15 validation release

Published copies use neutral image paths and a generic manual scorer. All 147 PNGs retain their original bytes. The manual table and four prediction tables contain only the shared validation rows. All coordinate, likelihood and split values matched the corresponding archive rows. The bundled and private verification runs reproduced the eight CP15 metric rows.

## 19 December 2026 · Thesis validation

Read Pietsch draft V2.6 and reproduced the original two-rater and RF event baselines from private records. The registry includes [aggregate findings](docs/thesis_validation.md), [rater and reproduction instructions](experiments/ThesisValidation_M2a/README.md) and a [new partial report](docs/reports/CylinderTest2_Handover_Manual_Validation.pdf). The previous handover PDF was unavailable.

The Linux image-directory CLI rejected PNG directories. A CSV-list API run generated predictions but failed an output check because Lightning Pose appended a split field. After explicitly handling that field, a fresh run produced 240 rows with 51 numeric columns, identical to the earlier numeric output. Human scoring is pending. The 58-camera-pair audit found no corroborated acquisition offsets. No new paired inference, pose training or CP18A work was performed.

The current overlap screen uses the full animal ID in thesis Table 1, replacing an initial overly broad prefix comparison. Private manifests and outcomes remain under `local_only/thesis/`. Only aggregate evidence and code belong on the review branch.
