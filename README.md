# PoSh-Net: point and shape representations for lesion-specific DR lesion segmentation

> Code, results and protocol of the paper *PoSh-Net: Point and Shape Representations for Lesion-Specific Diabetic Retinopathy Segmentation* (Sohaib Sulman, Akhtar Jamil, Muhammad Atif Saeed, Alaa Ali Hameed, Roland Aydin), revised 29 December 2026.

## What this repository is
PoSh-Net gives each DR lesion type its own output representation on a shared SegFormer-B2 network: a **point tower** predicts
every microaneurysm (MA) as a centre, a sub-pixel offset and a radius and renders it as a soft disc at native resolution, and one
**shape tower** predicts truncated signed distance maps of haemorrhages (HE), hard exudates (EX) and soft exudates (SE). The
assignment is by lesion type, not by size (a small haemorrhage still goes to the shape tower). Both towers read **detached**
segmentation logits and non-detached shared features, add 0.45 M parameters, and each lesion probability is 0.5 seg + 0.5 render.

**Main model.** PoSh-Net with fixed settings: one network per fold for IDRiD cross-validation (CV) and the external sets (average of
the five CV networks), three seeds for the official IDRiD split and DDR. All controlled comparisons use this model.

## Main results (revised paper)
Pooled AUPR (%), paired image bootstrap (2,000 resamples, seed 0), Holm over the 18 PoSh-Net vs Control comparisons.

| Data | MA Control | MA PoSh-Net | Difference [95% CI] |
|---|---|---|---|
| IDRiD 5-fold CV (81 images) | 49.3 | 53.1 | +3.8 [2.9, 4.6] |
| IDRiD official test (27) | 47.9 | 53.4 | +5.5 [4.1, 7.0] |
| e-ophtha-MA (381, external) | 41.9 | 49.3 | +7.4 [6.1, 8.7] |
| MAPLES-DR (198, external) | 31.4 | 34.9 | +3.4 [2.8, 4.0] |
| DDR test (225, exploratory) | 17.9 | 19.0 | +1.1 [0.1, 2.5] |

- After Holm correction, **six of 18** comparisons favoured PoSh-Net and **one** favoured the control (SE on DDR, -11.7 points).
  Without DDR (14 comparisons) the same six remain and none favours the control.
- Four-arm ablation (Control / Point / Shape / Both): on IDRiD the combination beats each single tower (official test: Both - Point
  +1.8 [0.6, 2.9]); on DDR Both equals Point, and on MAPLES-DR the shape-only arm is best for MA.
- Controls: a second ordinary pixel head of matched size gives no MA gain (IDRiD CV -0.8); removing the stop-gradient lowers MA
  (IDRiD CV -4.2, DDR -5.3); masking the tower losses on DDR does not remove the SE loss; on an EfficientNet-B0 U-Net the towers
  raise MA by +1.3 [0.6, 2.1] when the shared features are detached (exploratory).
- Lesion level: at matched false positives PoSh-Net detects as many MAs as the control; the gain lies in MA extent (area ratio,
  boundary F1, count error).
- **Final IDRiD model** (validation-selected, up to 16 networks per lesion; benchmark result only): MA 56.2, HE 73.6, EX 88.2,
  SE 71.0, mean 72.2 on the IDRiD test set.
- DDR results are exploratory: the DDR test set informed the partial-label choice.

## Repository layout
| Folder | Content |
|---|---|
| `src/base_v6/` | base SegFormer-B2 + high-resolution head (`seg_model_v6.py`), tiled inference (`seg_infer_v6.py`), metrics |
| `src/data/` | IDRiD 5-fold CV split, external-set caches, DDR / IDRiD caches |
| `src/analysis/` | the microaneurysm error analysis that motivated the method |
| `src/models/` | point tower (`pbr_model.py`, PBR = point-based rendering), shape tower and PoSh-Net (`sa_model.py`), vessel network |
| `src/train/` | `train_sa.py` (PoSh-Net), `train_pbr.py` (PBR-Net), `train_ma.py` (control), losses (`combined_loss.py`) |
| `src/eval/` | `eval_lg.py` (main evaluation, histograms for pooled AUPR), external sets, paired bootstrap, thresholds |
| `src/experiments/` | one script per pre-registered experiment (`p2e*.py`) and the table builders (`posh_table.py`, `posh_metrics.py`) |
| `src/negative_results/` | pseudo-labelling (tested, not adopted) |
| `scripts/` | the shell scripts that ran each experiment (seeds, folds, order) |
| `reproductions/ddfu_net/` | **DDFU-Net reproduction**: model, training, evaluation, bootstrap, run scripts and all result files |
| `tools/figures/` | Figure and table scripts of the paper (the manuscript is added after publication) |
| `results/` | earlier tables (`POSH_TABLE.md`, `P2E18.md`, `P2E19.md`, ...) |
| `src/revision/` | **revision (Dec 2026)**: four-arm training (`train_sa_rev.py`, `sa_rev.py`), U-Net backbone (`sa_unet.py`), evaluator (`eval_rev.py`), statistics (`stats_families.py`), one script per control (`c01_*`, `c04_*`, `c06_*`, `c15_*`, `c20_*`), final IDRiD model (`eval_maspec4.py`, `eval_ens.py`), lesion-level and error analyses, job list `rev3_jobs.json` |
| `results/revision/` | all revision results (JSON/CSV): Holm tables `statistics_F18_F14.csv`, `statistics_secondary.csv`, controls `C01/C04/C06/C15/C20/C20B_*.json`, final model `MASPEC4_IDRIDOFF.json`, `ENS_IDRIDOFF.json` |
| `docs/revision/` | `PREREGISTRATION.md` (dated addenda), `protocol_log_rev.md`, `experiment_registry.csv` |
| `docs/` | `protocol.md`, `PATHS.md` |

## How to reproduce
1. `pip install -r requirements.txt`; download the datasets below; run `python tools/set_paths.py --map OLD=NEW ...` (see `docs/PATHS.md`).
2. **Caches and splits:** `src/data/cache_idrid_seg.py`, `src/data/make_idrid_cv.py`, `src/data/make_ext_caches.py`.
3. **Train PoSh-Net:** `python src/train/train_sa.py --out <run> --cache <crop cache> --pbr_w 0.5 --lg_w 0.5 --seed <s> [--partial for DDR]`
   (IDRiD: 44 training images, scale 0.40; DDR: scale 0.58; 30 epochs, final-epoch weights). The exact commands are in `scripts/`.
4. **Controls:** `src/train/train_ma.py` (no towers) and `src/train/train_pbr.py` (point tower only) with the same seeds.
5. **Evaluate:** `python src/eval/eval_lg.py --dataset idridoff|ddr|eophtha_ma|eophtha_ex|maples --arms <arms> --ckpt latest.pt`, then
   `src/experiments/posh_table.py` (controlled comparisons) and `src/experiments/p2e18_pick.py` (chooses, per lesion and on validation data only, which networks the reported PoSh-Net averages).
6. **Without training:** download the weights below (`idrid/`, `ddr/`, `idrid_cv/`) and run step 5.
7. **Revision (Dec 2026):** `src/revision/rev3_queue2.py` runs the jobs in `rev3_jobs.json` with `train_sa_rev.py`; `eval_rev.py --arm <arm> --cohort idrid_cv|idrid_off|ddr_test|eophtha_ma|eophtha_ex|maples` scores them; the `c*_eval.py` scripts compute each control contrast and `stats_families.py` the Holm families.

## DDFU-Net reproduction
`reproductions/ddfu_net/` trains DDFU-Net under the same protocol (Herrero-Tudela, Ann. Biomed. Eng. 2026, doi:10.1007/s10439-026-04032-w)
from its published description: multi-task dense U-Net, 5 encoder / 7 decoder blocks, 512 x 512 input, Adam 1e-4, batch 2,
early stopping on validation loss, the paper's augmentation and epoch sizes. Because the description leaves the encoder filters open,
three variants are trained (`--arch`): 64 -> 1024 + 2048 bottleneck (main, 87.4 M), fixed 128 (Table 1 reading, 3.4 M) and
128 -> 2048 without bottleneck (116.7 M); on IDRiD also the paper's random 90/10 split (`make_idrid_rs.py`). Each with 3 seeds.
Run: `scripts/run_p2e20*.sh` (train + evaluate), `src/ddfu_summary.py`, `src/p2e20_boot.py` (bootstrap against PoSh-Net).
All result files are in `reproductions/ddfu_net/results/`; weights in `reproductions/ddfu_net/` of the HF repository.
Differences to the published numbers are attributed to details the description does not specify.

## Datasets (public; download from the official sources described in these papers)
- IDRiD (Porwal, Data 2018, doi:10.3390/data3030025): A. Segmentation (81 images) and B. Disease Grading
- DDR (Li, Inf. Sci. 2019, doi:10.1016/j.ins.2019.06.011): lesion segmentation (757 images) and DR grading
- e-ophtha MA / EX (Decenciere, IRBM 2013, doi:10.1016/j.irbm.2013.01.010)
- MAPLES-DR (Lepetit-Aimon, Sci. Data 2024, doi:10.1038/s41597-024-03739-6)

## Data splits

The exact IDRiD splits are in `splits/`:

- `idrid_official_split.json`: the official split with the 10 validation images held out from the 54 training images (44 train, 10 valid, 27 test). Used for all official-split results.
- `idrid_cv_folds.json`: the five-fold cross-validation over all 81 images (test, valid and train images of each fold). It is produced by `src/data/make_idrid_cv.py` (numpy seed 0, validation seed 100 + fold).

DDR uses its official segmentation split (383 / 149 / 225), so no extra file is needed.

## Trained weights
All final weights (and the weights of the reproduced methods) are in the private Hugging Face model repository
**[sohaibsulman/posh-net](https://huggingface.co/sohaibsulman/posh-net)**. The full list with one line per file is in [`WEIGHTS.md`](WEIGHTS.md).
Weights of the December 2026 revision runs are in `revision/` of the same repository (ablation arms, controls, U-Net backbone and the networks of the final IDRiD model; one line per file in `revision/MANIFEST_revision.tsv`).

## Protocol
Experiments were recorded in a dated log (`docs/protocol.md`; data, model, metric and decision rule) and results are reported
whatever their sign. The revision controls were registered before training, selected on validation data and scored once per test set.
Paired bootstrap (2,000 resamples, seed 0, two-sided p with +1 correction, percentile intervals); Holm correction over the 18
PoSh-Net vs Control comparisons (and the 14 without DDR). The revision controls are registered in `docs/revision/PREREGISTRATION.md`.
Exceptions are stated in the paper: the DDR test set informed the partial-label choice, and the U-Net configuration with detached
features was defined after the first U-Net result.

## Notes
- Research code: each script is one experiment and records its purpose, inputs and outputs in its header (see `FILES.md` in each folder).
- Absolute paths: see `docs/PATHS.md` and `tools/set_paths.py`.
- Status: research code accompanying the papers; all rights reserved.

## Contact
Sohaib Sulman, Department of Data Science and Artificial Intelligence, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan. Email: i248068@isb.nu.edu.pk
