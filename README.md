# PoSh-Net: point and shape representations for size-specific DR lesion segmentation (Paper 2 / Stage B of CUA-Net)

> Private research repository of the MS thesis *CUA-Net: A Clinically Guided Uncertainty-Aware Network for Multimodal DR Segmentation*
> (Sohaib Sulman, FAST-NUCES Islamabad; supervisor Dr. Akhtar Jamil, co-supervisor Mr. Atif Saeed). Part of three repositories:
> `fundusthick` (Paper 1, Stage A), `posh-net` (Paper 2, Stage B), `cuanet-grading` (Paper 3, Stage C and the end-to-end pipeline).

## What this repository is
PoSh-Net gives each DR lesion size its own output representation on a shared SegFormer-B2 network: a **point tower** predicts
every microaneurysm (MA) as a centre, a sub-pixel offset and a radius and renders it as a soft disc at native resolution, and one
**shape tower** predicts truncated signed distance maps of haemorrhages (HE), hard exudates (EX) and soft exudates (SE). Both towers
read **detached** segmentation logits and add 0.45 M parameters. It is Stage B of the CUA-Net thesis and Paper 2.

**How the reported PoSh-Net is formed.** Like most segmentation results, the reported numbers average the probability maps of several
trained PoSh-Net networks: three seeds, and for the final IDRiD and DDR rows up to six networks (two training recipes, one or two
input scales), chosen per lesion on validation data only before the test set was scored. Every controlled comparison uses the same
number of networks for every model.

Main results: IDRiD test MA AUPR 53.4 %, mean 71.0 % (3 seeds); better than an identical network without towers in 9 of 14
dataset-lesion pairs (paired image bootstrap), including e-ophtha-MA (+7.1), e-ophtha-EX (+2.8) and MAPLES-DR without adaptation;
worse in one (SE on DDR). Against our **reproduction of DDFU-Net** scored with the same code: higher on IDRiD for MA, HE and EX
(MA +12.9 to +15.5 points), level on DDR (mean AUPR 43.8 vs 40.2-44.1 native; 43.2 vs 37.5-42.4 at 512 x 512).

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
| `results/` | `POSH_TABLE.md`, `P2E18.md` (networks of the reported PoSh-Net, chosen on validation), `P2E19.md` (512 protocol), ... |
| `docs/` | `protocol_log.md`, `PATHS.md` |

## How to reproduce
1. `pip install -r requirements.txt`; download the datasets below; run `python tools/set_paths.py --map OLD=NEW ...` (see `docs/PATHS.md`).
2. **Caches and splits:** `src/data/cache_idrid_seg.py`, `src/data/make_idrid_cv.py`, `src/data/make_ext_caches.py`.
3. **Train PoSh-Net:** `python src/train/train_sa.py --out <run> --cache <crop cache> --pbr_w 0.5 --lg_w 0.5 --seed <s> [--partial for DDR]`
   (IDRiD: 44 training images, scale 0.40; DDR: scale 0.58; 30 epochs, final-epoch weights). The exact commands are in `scripts/`.
4. **Controls:** `src/train/train_ma.py` (no towers) and `src/train/train_pbr.py` (point tower only) with the same seeds.
5. **Evaluate:** `python src/eval/eval_lg.py --dataset idridoff|ddr|eophtha_ma|eophtha_ex|maples --arms <arms> --ckpt latest.pt`, then
   `src/experiments/posh_table.py` (controlled comparisons) and `src/experiments/p2e18_pick.py` (chooses, per lesion and on validation data only, which networks the reported PoSh-Net averages).
6. **Without training:** download the weights below (`idrid/`, `ddr/`, `idrid_cv/`) and run step 5.

## DDFU-Net reproduction
`reproductions/ddfu_net/` re-implements DDFU-Net (Herrero-Tudela et al., Ann. Biomed. Eng. 2026, doi:10.1007/s10439-026-04032-w)
from its published description: multi-task dense U-Net, 5 encoder / 7 decoder blocks, 512 x 512 input, Adam 1e-4, batch 2,
early stopping on validation loss, the paper's augmentation and epoch sizes. Because the description leaves the encoder filters open,
three variants are trained (`--arch`): 64 -> 1024 + 2048 bottleneck (main, 87.4 M), fixed 128 (Table 1 reading, 3.4 M) and
128 -> 2048 without bottleneck (116.7 M); on IDRiD also the paper's random 90/10 split (`make_idrid_rs.py`). Each with 3 seeds.
Run: `scripts/run_p2e20*.sh` (train + evaluate), `src/ddfu_summary.py`, `src/p2e20_boot.py` (bootstrap against PoSh-Net).
All result files are in `reproductions/ddfu_net/results/`; weights in `reproductions/ddfu_net/` of the HF repository.
Differences to the published numbers are attributed to details the description does not specify.

## Datasets (public; download from the official sources described in these papers)
- IDRiD (Porwal et al., Data 2018, doi:10.3390/data3030025): A. Segmentation (81 images) and B. Disease Grading
- DDR (Li et al., Inf. Sci. 2019, doi:10.1016/j.ins.2019.06.011): lesion segmentation (757 images) and DR grading
- e-ophtha MA / EX (Decenciere et al., IRBM 2013, doi:10.1016/j.irbm.2013.01.010)
- MAPLES-DR (Lepetit-Aimon et al., Sci. Data 2024, doi:10.1038/s41597-024-03739-6)

## Data splits

The exact IDRiD splits are in `splits/`:

- `idrid_official_split.json`: the official split with the 10 validation images held out from the 54 training images (44 train, 10 valid, 27 test). Used for all official-split results.
- `idrid_cv_folds.json`: the five-fold cross-validation over all 81 images (test, valid and train images of each fold). It is produced by `src/data/make_idrid_cv.py` (numpy seed 0, validation seed 100 + fold).

DDR uses its official segmentation split (383 / 149 / 225), so no extra file is needed.

## Trained weights
All final weights (and the weights of the reproduced methods) are in the private Hugging Face model repository
**[sohaibsulman/posh-net](https://huggingface.co/sohaibsulman/posh-net)**. The full list with one line per file is in [`WEIGHTS.md`](WEIGHTS.md).

## Protocol
Every experiment was registered in `docs/protocol_log.md` (dated entry: data, model, metric and decision rule) **before** its test
result was read; choices were made on validation data only, test sets were scored once, and results are reported whatever their sign.
Paired bootstrap (2,000 resamples, seed 0); a 95 % interval that excludes zero is called significant.

## Notes
- Research code: each script is one experiment and records its purpose, inputs and outputs in its header (see `FILES.md` in each folder).
- Absolute paths: see `docs/PATHS.md` and `tools/set_paths.py`.
- Status: private until the paper is published; all rights reserved.

## Contact
Sohaib Sulman, Department of Data Science and Artificial Intelligence, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan. Email: i248068@isb.nu.edu.pk
