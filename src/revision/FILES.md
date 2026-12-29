# src/revision (December 2026 revision)
| File | Purpose |
|---|---|
| `sa_rev.py`, `train_sa_rev.py` | PoSh-Net with revision switches (no stop-gradient, second pixel head, loss masking of tower terms, offset limit, ...) |
| `sa_unet.py` | EfficientNet-B0 U-Net with the same refinement head and towers (`detach_feat` = detached shared features) |
| `rev3_queue2.py`, `rev3_jobs.json` | job queue and the exact arguments of every revision run |
| `eval_rev.py` | evaluator for the revision arms (native resolution, 2000-bin histograms, blend weights 0-1) |
| `stats_families.py` | paired bootstrap, Holm families F18 / F14, secondary contrasts |
| `c06_*.py` | averaging control (second pixel head) |
| `c15_*.py` | stop-gradient control |
| `c01_maux_ddr_eval.py` | DDR loss masking of tower terms |
| `c04_off_eval.py` | official-split Point / Shape arms |
| `c20_unet_eval.py`, `c20b_unetdf_eval.py` | second backbone (original and detached-feature towers) |
| `eval_maspec*.py`, `eval_ens*.py`, `eval_perlesion.py` | validation-selected final IDRiD model |
| `ma_error_repeat.py`, `lowconf_ma.py`, `perimage_overlap.py`, `froc_dense.py` | lesion-level and error analyses |
| `val_blend_sweep.py`, `single_seeds_rev.py`, `ddr_abc.py` | validation blend sweep, single-seed and no-flip scores, DDR AP-estimator comparison |
