# Files in `src/negative_results/`

| File | What it does (from its header) |
|---|---|
| `pseudo_label_idrid.py` | Amendment 6 (2026-10-26): IDRiD-only pseudo labels on IDRiD GRADING train images (413), teacher = IDRiD-only PBR (seed 0, w 0.75 from the IDRiD validation split), scale 0.27, same rules as pseudo_label_v9.py (grade 0 -> empty masks; grade >= 1 needs >= 1 blended-MA component). Every grading image that duplicates an IDRiD segmentation train / test image (best match per segmentation image, normalise |
| `pseudo_label_v9.py` | Amendment 5 (2026-10-26): grade-cleaned pseudo-labels for semi-supervised Stage B on DDR GRADING TRAIN images. Teacher = PBR ensemble (3 seeds, DDR-only, w 0.25), no flip TTA and peaks >= 0.05 rendered (speed). Writes cache/pseudo_ddr_s0.58/train/<name>.npz (image at 0.58 + 4 lesion masks, DDR cache format) and cache/pseudo_ddr_native/train/<name>.npz (native-resolution MA = discs of confident pea |
