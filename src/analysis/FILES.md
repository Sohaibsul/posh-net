# Files in `src/analysis/`

| File | What it does (from its header) |
|---|---|
| `ma_error_analysis.py` | Where do the microaneurysm errors of the final Stage B model come from? (2026-10-21, CPU, DDR VALIDATION only) B3 seed 0 on the cached validation images (training scale 0.58, tiles 512, no flips). Component-level analysis at threshold 0.5: missed GT MAs (false negatives) by component size; predicted MA components that match no GT MA (false positives) split into touching a haemorrhage annotation /  |
| `ma_error_analysis2.py` | MA error analysis, part 2 (2026-10-21, CPU, DDR VALIDATION only): is the pixel-level MA error (the AUPR / Dice metric) mostly DETECTION (whole MAs missed, whole false blobs) or EXTENT (detected MAs with the wrong size / boundary)? B3 seed 0 probabilities are cached (scratch npz) so further analyses do not recompute them. pixel FN at 0.5: in GT components with no prediction (missed) vs in detected  |
