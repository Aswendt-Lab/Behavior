# Codex handoff — CylinderTest2 cleanup, documentation and Git publication

**Date:** 2026-12-16. **Task:** migrate and document completed pose-estimation development, not initiate new training. The user will copy the lab server files locally and explain the destination repository structure. Respect that structure. The supplied bundle is an overlay, not a complete server backup.

## Ground rules

- Read repository/parent AGENTS.md and existing README/Process/Progress first. Work in the user's existing clone, not a new unrelated branch or repo. Preserve existing Git history and unrelated CylinderTest code. Do not rewrite history, force-push, mass-delete or apply broad git add.
- First inventory the actual copied tree (including hidden/untracked files, symlinks, file sizes, checkpoints and git status). Compare against the server's collector manifest or request it if absent. Existing experiment files and user-reviewed labels are irreplaceable until verified copies are available.
- Terminal outputs and verified files outrank earlier generated claims. Never mark a checkpoint, video, run, metric, commit or push completed merely because a script exists.
- No raw datasets, unapproved research videos, animal identifiers/absolute private data manifests, review SQLite, credentials, huge checkpoints or training caches in public Git. Confirm permission for actual sample clips; keep local files and private archives intact. The user's request to publish documentation does not waive repository data policy.
- Existing pose work is frozen: M2a selected for behavioral development, retain M4b/M4d/M4c and historical comparators. No new pose annotations/training. CP16 preflight hit a 1041 label filename mismatch; no confirmed new inference. Do not silently include it.

## Desired layout (adapt to user's actual clone)

    CylinderTest2/
      README.md                     # supplied illustrated draft; verify and merge
      CODEX_HANDOFF.md               # this file
      docs/
        EXPERIMENT_HISTORY.md
        CP16_PLAN.md
        figures/                     # four original generated PNGs + future real frames
        examples/                    # approved actual comparison videos / thumbnails
        results/                     # concise published metric/log summaries
      tools/
        annotation_gui/              # existing reviewed GUI source; no database
        draw_documentation_figures.py
        collect_release_assets.py
        cp16_inference.py
      experiments/                   # retain existing structure and reproduction scripts/configs
        A1_DLC6200_finetune/
        A2_ROI_inference/
        C1_LightningPose_supervised/
        CP09_MouseIdentity/
        CP10_TemporalIdentity/
        CP11_MouseTemporal/
        CP13_FinalOptimization/
        CP14_AnnotationReview/       # database / exports private, preserve
        CP15_FinalModelSelection/
        CP16_BehavioralDetection/     # planned work and later runs
      results/                       # historical verified outputs; preserve provenance
      documentation/                 # existing Process/Progress/handoffs, merge indexes
      local_only/                    # ignored, private archive and manifests

Do not rename experiment folders until dependencies, paths and all configs are audited. Some workflows use absolute server paths; keep a configurable server-root option, document exact originals privately, and test any path migration. No duplicate top-level CylinderTest2/CylinderTest2 nesting.

## Server collection and transfer

The server originally nested CylinderTest2 under CylinderTest. This repository places it at the top level. Set DLC_ROOT to the original external DLC project directory. The supplied collector stages copies; it does not delete sources. Run dry first on the server:

    python3 tools/collect_release_assets.py --root "$PWD"

Then, after reviewing source paths:

    python3 tools/collect_release_assets.py --root "$PWD" --apply --stage-private --dlc-root "$DLC_ROOT"

The collector requires ffmpeg/ffprobe for video verification and frame extraction. It refuses to overwrite different bytes, stages actual video files, verifies count and fps, and records a private inventory in local_only/migration. Review required missing items; optional absent metrics should be resolved from actual run inventory, not generated from guesses. Existing experiment trees are otherwise unchanged. The two example videos are the original CP15 four-panel MP4s (~30/60 MB). They may be too large for repository policy; if approved, encode H264 from the authentic files, preserve original dimensions/frame count/fps and source SHA, inspect labels for readability; if necessary publish approved release assets or LFS. Preserve originals locally. Do not publish raw video if permission is uncertain.

The collector only stages essential external RF and rating files; it does not copy all original training_data, videos or checkpoints. Before cleanup, ensure the full RF archive (including trusted original joblib, labels, request JSON, training_data H5s, per-recording metadata, hard-negative weight policy), original DLC model/config/split and source-frame datasets are backed up privately. For self-contained local analysis, copy the exact external RF archive and necessary verified DLC artifacts into ignored local_only, preserving relative paths; record their original locations, checksums and licensing. Raw recordings may stay at the institutional path with a private manifest. Do not relocate the original DLC project or sibling RF directory. If transferring only Git-ready files, keep separate private backup on server.

## Preserve / audit this evidence

- CP06 training inventory, original configs and historical split; baseline snapshot-6200, inference output and SuperAnimal mapping checks; recover actual scripts and Process.md/Process_v2.md/Progress.md.
- A1 original initialization and selected checkpoint, CP07c predictions, identity swap/paired metrics, comparison examples and logs.
- A2 crop logic and manifest, coordinate transform, mapped predictions, metrics and examples.
- C1a–e exact configs, training campaign logs, best checkpoints and evaluation CSVs, representative labeled videos. Failed/restarted runs: keep explanation and concise error log, not redundant failed checkpoints after backup.
- CP09 M2a pretrained model identity, exact config, 17 names, split and best checkpoint hash; M2a video predictions. CP10 frame verification, mapping versions, extraction and split manifests, temporal scripts/failed experiments. Preserve context frames privately or reproducible recipe with source IDs.
- CP11 M3a and M2a-S fixed configs, scripts and 764-image context manifest; exact checkpoint and evaluation logs.
- CP13 three 40k configs/checkpoints, static calibration reports, confidence threshold analysis, actual prediction CSVs and completion log. Keep M4b/M4d/M4c in local model archive.
- CP14 annotation GUI (supplied source plus actual deployed version, reconcile differences), original labels and private review database/exports. Do not convert review exports into training data.
- CP15 quantitative CSV, two four-panel comparison videos and coverage CSV. Review failures listed in docs and extract real frames with collector.
- CP16 failed initial preflight explanation, supplied corrected 7-pair standalone inference script, RF archive and validation labels privately protected; no new run until user authorizes.

## README finishing checklist

Use provided README as a draft. Reconcile all experiment identifiers and omitted exploratory runs against actual configs/logs/Process files. Add exact backbone names, resize dimensions, train steps/epochs, augmentation settings, seeds, pretrained checkpoint sources and best artifact ID if recoverable; document unavailable fields explicitly. Keep the 164-image and 147-image evaluations separate. Preserve the observed legacy ground-truth issues, confidence thresholds and limits on visual review. Include all four supplied illustrations and actual approved video links plus extracted failure frame thumbnails. Distinguish planned CP16 from done. Use relative links, not /srv paths in GitHub-facing README. Avoid inventing performance or independence. Record update in repository Process/Progress files rather than discarding historical notes.

## Cleanup policy — dry run, approval, then reversible archive

1. Produce an inventory with path, size, purpose, SHA256 for retained configs/checkpoints/results, and disposition: track / retain privately / duplicate / reproducible cache / unknown. Include symlinks and missing targets. Do not recursively follow links into external projects.
2. Check active jobs (tmux ls, GPU processes) and paths being written; no file changes in active run directories. The user will approve specific cleanup. Never stop other sessions blindly. Capture session logs before closing stale named sessions.
3. For duplicates and caches first verify the canonical copy or reproducibility. Move approved candidates into a timestamped private quarantine outside the tracked tree, with original paths and SHA256; verify before any permanent deletion. Do not delete unknown or failed-run evidence simply because filename contains "failed".
4. Ensure a verified archive exists before replacing local-only data or moving large checkpoints. A hash manifest alone is not a backup.
5. Apply narrow ignore rules to .gitignore after checking existing tracked files. See docs/GITIGNORE_SUGGESTIONS.txt. Ignoring a file does not untrack it; do not use git rm without user approval.
6. Verify all scripts compile and GUI smoke tests run in suitable env. Verify all README relative links, actual video fps/count and thumbnail readability. Check no private paths/identifiers in staged public files. Remove or anonymize private metadata only in publication copies, preserve originals in ignored archive.
7. Inspect git diff --stat, git diff --check, git status, file sizes and staged list. Stage only reviewed files in CylinderTest2. Commit/push to user-specified remote/branch after authorization; report exact commit hash and remote result. If not authorized or missing materials, provide blockers rather than claim success.

## Acceptance criteria

- Illustrated README accurately recounts experimentation, negative results, selection rationale and limitations.
- Approved, authentic video examples and real extracted stills link correctly; otherwise explicit pending/private location, no fabricated files.
- All relevant experiment evidence has verified retained locations and checkpoint hashes, with private data separate from Git.
- Original models and GUI labels remain unchanged. No active run disrupted.
- CP16 can be resumed from documented instructions without long pasted Python; seven-pair inference only, 1041 held pending provenance.
- No unapproved Git push or destructive cleanup. Report precisely what remains unresolved.
