# Cylinder Annotation Studio
Local CPU-only review and annotation tool, designed for the CylinderTest2 project. No external service, inference, or training. Research images stay on the Linux server.

## Launch on nz238
From CylinderTest2 on the server with the archived experiments available, set the project paths.
```bash
conda activate mightymouse
export DLC_ROOT=/path/to/original/DLCproject
export CYLINDERTEST2_ROOT=/path/to/CylinderTest2
bash tools/annotation_gui/launch_nz238.sh
```
The launcher audits the original trusted DLC split in dlc3 (1639 merged rows, 1475 train, 164 test), reads M2a's actual partition names, gives historical holdout precedence, and includes available M4b/M4d/M4c prediction files. Restart the server to load newly completed model predictions. It does not write to the original DLC project. The partition audit deliberately stops if source order is inconsistent. The server binds to loopback only.

On the Mac, open a **separate local Terminal**:
```bash
ssh -N -L 8765:127.0.0.1:8765 your_username@nz238
```
Keep that terminal open (replace the hostname with your usual SSH host if necessary). In a browser open http://127.0.0.1:8765. The SSH tunnel carries images privately; the browser needs no internet connection. If using a remote desktop browser directly on nz238, no tunnel is needed.

## Review
- Queue sorted by greatest confident model-versus-original error or model disagreement. This is a prioritization heuristic, not verified error. Filter by partition, review status, or recording.
- Select a landmark, then click the original image. Blue = anatomical left, red = right, yellow = other landmarks. Clicks mapped to native image pixels. Scroll/zoom and pan with Space or right drag. Apply gamma and contrast without changing source pixels.
- Original labels are loaded as **legacy**, not verified. Missing original labels are **unreviewed**, not assumed invisible.
- Model overlays are disabled initially (blind review). Enable one or more reference models. Default likelihood cutoff .5. Explicitly accepting a selected prediction counts as a human decision; do not accept without visual verification.
- Use Swap L/R forepaws for confirmed annotation reversals, or place corrected points manually. Undo/redo during each image visit.
- Mark occluded, not visible, uncertain, or unreviewed without inventing a location. Uncertain may retain a coordinate in the audit database but is excluded from pose export. Frame reviewed means the operator reviewed that image, not that every landmark has been reviewed.
- New labels: bilateral wrists, elbows, shoulders, and digits II–V. Digits are optional; only label when anatomical identity is clear. Confirm anatomical definitions before large-scale labeling. Suggested definitions: wrist = carpal joint center; elbow = elbow joint center; shoulder = proximal humeral joint center (if discernible); digit = distal tip of each named digit. Existing forepaw definition remains unchanged.
- Keyboard: 1/2 left/right forepaw, left/right arrow image navigation, O occluded, U uncertain, V not visible, Ctrl/Cmd-Z undo, Shift-Ctrl/Cmd-Z redo.
- No video context is included in v1. Do not infer identity or joint locations from a still image when ambiguous; mark uncertain. Adjacent frames require a separately verified frame mapping.

## Storage and export
All edits persist automatically to `CP14_AnnotationReview/annotations.sqlite3`, transactional and separate from original labels. Use one browser tab. Save errors stop navigation rather than silently overwrite. The export button writes a timestamped folder with:
- Three-row-header DLC-style CSV for the full review dataset and separate partition CSVs.
- HDF5 counterparts if pandas and PyTables are installed; otherwise CSV remains available (if conversion fails, see HDF5_WARNING.txt).
- annotation_status.csv with separate human-reviewed/legacy/visibility status, per-image revision and notes.
- provenance.json with source hash and schema.
The all-data CSV includes legacy coordinate labels and may contain historical test/validation/unknown rows; **never use it as the training input without reviewing and approving a revised partition manifest**. Train-only exports include only the explicit M2a training partition minus historical holdout; this split is still not necessarily recording/animal independent. No training is launched. If you later alter the source labels or partition, choose a new output directory. Review holdout labels separately and avoid selecting model-dependent corrections for the final independent evaluation.

## Generic launcher
```bash
python annotator.py --root /path/to/DLCproject --annotations /path/to/CollectedData.csv --output /separate/review --split /path/to/predictions.csv --prediction M2a=/path/to/predictions.csv --port 8765
```
The server requires Python 3.9+ (standard library). HDF5 export is optional. Original images must resolve inside the supplied project root; does not follow image symlinks outside it. Missing image paths are skipped and the count reported at startup. CLI uses the confirmed dataset layout but has not been run on nz238 by the developer.
