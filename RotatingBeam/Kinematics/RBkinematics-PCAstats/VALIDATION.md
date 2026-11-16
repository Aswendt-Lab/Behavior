# Import and validation record

Checked 16 November 2026 against upstream commit `9bc7ae76faffccf11448aef140a43ca6b5761f27`.

| Check | Result | Scope |
| --- | --- | --- |
| Source integrity | Ten Python scripts, upstream README and GPL license match recorded SHA-256 and byte counts | No executable code changes during import |
| Syntax | All ten imported Python scripts parse | Does not establish correct numerical behavior |
| CLI import/help | All ten scripts exit successfully with `--help` | Dependency imports and argument-parser entry points only; [CLI_CHECKS.json](CLI_CHECKS.json) |
| Real pose-table loading | Eight shuffle-9 CSVs load, 3453 frames total and 57 coordinate/likelihood columns per file | Loader accepts the named landmark schema; [SMOKE_CHECKS.json](SMOKE_CHECKS.json) |
| Original recording filenames | All eight rejected by the upstream day/mouse/trial/FPS parser | Confirms that the published examples need a real metadata adapter before a batch extraction run |
| Interpolation probe | Ten consecutive missing x-values are all filled by the default bidirectional five-frame limit | Reproduces a reuse issue; this is not a passing total-gap-limit test |

Checks used this Mac's existing ARM64 Python 3.10.20 `DEEPLABCUT` environment with the analysis dependencies already installed. `--help` checks used a noninteractive matplotlib backend. No packages were installed/updated for the import. The new dependency recipe is **not a validated reconstruction of upstream's environment**; solving it from scratch, other operating systems and other package versions are untested.

The inspected full upstream repository contained 49 Python files with no syntax failures. That broader static review included older multi-assay scripts which are not imported here; do not describe all 49 as tested components of this folder.

## Repeat limited checks

From the repository root:

```bash
python RotatingBeam/Kinematics/RBkinematics-PCAstats/verify_source.py
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/rotating_beam_FeatureExtraction.py --help
python RotatingBeam/Kinematics/RBkinematics-PCAstats/scripts/l1_logistic_feature_selection.py --help
```

Each script supports `--help`; [CLI_CHECKS.json](CLI_CHECKS.json) lists every checked file. Source integrity is standard-library only. Help checks need the analysis dependencies because imports occur before argument parsing.

Full extraction, geometry, event boundaries, gait cycles, cohort statistics, PCA conclusions, classifiers, fresh environment creation and cross-pipeline numerical agreement **have not been validated by this import**. No study classifier was trained. The imported study assumptions and known problems remain unchanged; inspect [SOURCE_REVIEW.md](SOURCE_REVIEW.md) and [AI_HANDOVER.md](../AI_HANDOVER.md) before adaptation.
