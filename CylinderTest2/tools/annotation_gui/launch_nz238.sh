#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${DLC_ROOT:?Set DLC_ROOT to the original DLC project}"
D="${CYLINDERTEST2_ROOT:-$HERE/../..}"
ANN="$ROOT/training-datasets/iteration-16/UnaugmentedDataSet_CylinderBottomUpJan29"
OUT="$D/experiments/CP14_AnnotationReview"
M2="$D/experiments/CP09_MouseIdentity/models/M2a_MouseViT_768/predictions.csv"
mkdir -p "$OUT"
# Use DLC's already-working environment for the historical HDF/pickle audit.
conda run -n dlc3 python "$HERE/prepare_holdout.py" "$ANN" "$OUT/historical_holdout.txt"
args=(--root "$ROOT" --annotations "$ANN/CollectedData_maswendt.csv" --output "$OUT" --split "$M2" --historical-holdout "$OUT/historical_holdout.txt" --prediction "M2a=$M2")
for spec in M4b:M4b_ForepawSpecialist_40k M4d:M4d_Animal9_40k M4c:M4c_FullLandmarkControl_40k; do
  name="${spec%%:*}"; model="${spec#*:}"
  file="$D/experiments/CP13_FinalOptimization/models/$model/predictions.csv"
  if [[ -s "$file" ]]; then args+=(--prediction "$name=$file"); fi
done
exec python "$HERE/annotator.py" "${args[@]}" --port 8765
