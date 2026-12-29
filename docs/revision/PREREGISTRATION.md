# REV-P2 technical revision: pre-registration (written 2026-12-26 08:27 PKT, before any new training run or new evaluation result)

Already known at this time (not new evidence): all four-arm REV P2 results (P2_ABLATION.md, 25-26 Dec), single-seed IDRiD results,
lesion-level results, SE branch split, DDFU-Net reimplementation results (P2-E20, 1-3 Dec), P2-E18, all historical P2-E* results.
New code: revision_p2_1226/code/{sa_rev.py,train_sa_rev.py}; 23/23 unit tests passed (tests/test_results.json); 4 GPU smoke runs passed.

## New training jobs (one recipe = train_sa_rev.py with original defaults unless stated; final-epoch weights; same caches/seeds as the matching REV P2 arm)
| id | purpose | comments | runs | baseline reused |
|---|---|---|---|---|
| PIX2 | ordinary second 4-channel pixel head (447,364 params vs towers 449,500), seg-loss x 0.5, 50:50 blend, no point/SDF targets | C06 | IDRiD CV f0-4 s0; DDR s0-2 (--partial) | rev2ctl, sa (CV); rev2ddrctl, ddrsa (DDR) |
| ND | Both without stop-gradient | C15 | IDRiD CV f0-4 s0; DDR s0-2 | sa_f*_s0, ddrsa_s0-2 |
| MAUX | DDR all-relevant-loss masking (point loss off for images without annotated MA; SE shape loss off without annotated SE) | C01, C11 | DDR Both, Point, Shape s0-2 | historical-policy arms; Control has no auxiliary loss, so rev2ddrctl is reused unchanged |
| TR16/TR64 | SDF truncation 16 / 64 input px (32 = baseline) | C15 | IDRiD official split s0 | saoff_s0 |
| E2 | MA sampler: uniform MA component (centroid-nearest pixel) instead of random MA pixel | C10, C16 | IDRiD official s0: Both and Control; DDR s0: Both | saoff_s0, rev2offctl_s0; ddrsa_s0 |

Primary DDR masking policy (chosen now, before MAUX outcomes, on method grounds): the historical segmentation-only policy stays primary
because every reported model used it; MAUX is a sensitivity analysis reported separately. Image-level annotation flags come from DDR
train native masks only (an image with zero annotated MA/SE pixels is 'not annotated' = assumed missing, not verified negative).

## Decision rules fixed now
* ND collapse/failure: NaN/inf loss, or final-epoch validation AP of the segmentation output (w = 0) of any lesion below 50% of the same-seed detached Both, or MA validation AP (w = 0.5) below 50% of it. Otherwise 'no collapse'.
* MA development (E2, TR, later E1/E3-E7): selection on the 10 official IDRiD validation images (and DDR validation 149 for DDR) only,
  from the training-time validation AP at the final epoch. Primary endpoint pooled native MA AP at w = 0.5. Adopt a variant only if
  MA AP >= +1.0 point over its matched baseline AND none of HE/EX/SE drops by more than 1.0 point; then confirm with seeds 1, 2 before any test scoring.
  Official test, DDR test, CV and external data are never used for these choices.
* Blend sweep: validation only (w in 0, .25, .5, .75, 1 from training-time validation logs); w = 0.5 stays fixed for the reported model.
* Test scoring of new arms: once, with the same evaluator (eval_rev.py) after training; DDR remains exploratory (test used during development, P2-E10/E11).

## Statistics (fixed now)
Paired image bootstrap, 2000 resamples, numpy default_rng(0) per comparison family (as P2_ABLATION), pooled AP recomputed per resample;
95% percentile CI; two-sided p = min(1, 2 min(P(d<=0), P(d>=0))) with the +1 correction (b+1)/(B+1) to avoid p = 0; Holm at alpha 0.05.
Family F18 = the 18 original Both-Control comparisons; family F14 = F18 without DDR (Holm re-applied). Secondary/exploratory: Both-Point,
Both-Shape, interaction (Both-Point)-(Shape-Control), Both-PIX2, Both-ND, MAUX-historical. Comparisons near alpha re-checked with 10,000 resamples.

## Not run in this revision unless GPU time remains (code/plan in next_runs.md): extra CV seeds, second backbone, E1 (FOV crop, CLAHE),
E3/E4 (training scale 0.55 / 0.75 needs new caches), E5 hard negatives, E6 verifier, E7 high-frequency path, offset/radius training ablations.

## Addendum 1 — 2026-12-26 08:44 PKT (before any of these jobs runs; DDR A/B/C audit of frozen histograms already read, see results/ddr_protocol_comparison.csv)
Code: train_sa_rev.py / sa_rev.py switches added and tested (27/27 tests): --off_lim, --hf {haar,conv}, --no_se_shape, --ex_boundary, --he_sampler size.
Caches: make_caches.py (FOV crop, CLAHE clip 2.0 tiles 8x8 on LAB-L, DDR scale 0.75); IDRiD 0.55 reuses CUA-Net-v7_novelty/cache/idrid_only055 (same 44/10 split).
Additional development jobs (all seed 0; IDRiD official 44/10 split unless stated; DDR train/valid; same recipe as E0 except the named factor):
| id | factor | runs |
| E1a / E1b | FOV-cropped cache / + CLAHE | rev3off{fov,clahe}_s0, rev3ddr{fov,clahe}_s0 |
| E3 / E4 | training scale 0.55 (IDRiD) / 0.75 (DDR), pixel / component MA sampler | rev3off{hi,hicomp}_s0, rev3ddr{hi,hicomp}_s0 |
| E2 DDR Control | component sampler, no towers | rev3ddrcompctl_s0 |
| OFFLIM | offset limit 0.5 / 1.0 (0.75 = E0) | rev3offlim{05,10}_s0 |
| E7 | Haar high-pass image branch (9 ch -> 16 -> 16) into the point tower vs identical branch on the raw image | rev3{off,ddr}{hf,hfconv}_s0 |
| L1 | SE shape loss off (SE scored from segmentation only); DDR SE-focused sampling (--se_focus 0.3, IDRiD uses existing saoffse_s0) | rev3{off,ddr}nose_s0, rev3ddrsefocus_s0 |
| L2 | EX boundary-band (5x5 morphological gradient) weighted BCE, weight 1+2, x0.3 | rev3{off,ddr}exb_s0 |
| L3 | HE component sampling stratified by training-derived HE area tertiles | rev3{off,ddr}hes_s0 |
| official four-arm | Point / Shape on the official split, seeds 0-2 | rev3off{pt,sh}_s{0,1,2} |
Selection rule for all of these = the MA rule above, extended for 5B (L4): a candidate is 'better' only with no class-wise validation AP drop > 1.0
versus E0 and MA (or its target class for L1-L3: SE, EX, HE) improved >= 1.0; four-class macro AP reported only where all four classes are annotated.
E5 (hard negatives), E6 (verifier) and inner-fold OOF models stay conditional on GPU time after all confirmed jobs.

## Addendum 2 — 2026-12-26 09:08 PKT (before any run): second backbone (C20)
sa_unet.UNetEffSA: EfficientNet-B0 encoder (timm efficientnet_b0.ra_in1k, ImageNet, local cache), FPN-style top-down decoder to 1/4 (128 ch),
the same HR refinement head and the same towers as PoSh-Net (4.29 M base + 0.37 M towers). Optimiser groups as in PoSh-Net (only tower
layers x10 lr; the new decoder trains at the base lr, a documented adapter choice). Runs: rev3unet{ctl,both}_f0-4_s0 on IDRiD CV, recipe
otherwise identical (30 epochs, repeat 20, seed 0). Contrast: Both - Control per lesion, pooled CV AP, paired image bootstrap; reported as a
portability check, not part of F18/F14. CPU smoke test passed (2 steps).

## Addendum 3 — 2026-12-26 09:41 PKT (author review points 1-7, 26 Dec; written before the analyses below are computed)
* Point 6 (very-low-confidence MAs, 31% vs 20% from the §3.2 repeat, already observed for seed 0): confirmatory re-analysis fixed now.
  Unit = annotated MA component (8-connected, 0.58-scale DDR validation mask); 'very low' = maximum segmentation probability over the
  component < 0.1 (no flips, input scale, as §3.2). Primary: Control vs PoSh-Net segmentation output, seed-matched pairs (s0, s1, s2) on the same
  60 images; paired McNemar exact test per seed; image-cluster bootstrap (2000, default_rng(0)) 95% CI of the difference in proportion;
  seed-pooled estimate = mean of the three paired differences with a cluster bootstrap over images. Secondary: PoSh-Net blend (0.5 seg + 0.5
  render) and all 132 MA-positive validation images. Stratified by component area tertile (training-derived cut points, 0.58 scale).
* Point 7 (combinations): after the individual screens, every variant meeting the Addendum-1 rule on a dataset enters one combination run
  per dataset (same seed 0, same recipe otherwise), compared on validation against E0 and Control with the same rule; if it passes it is
  confirmed with seeds 1-2 together with its matched baseline (existing Both seeds), then scored on test once. Conflicting variants (e.g.
  two samplers) are combined only in the pre-specified order E2/E4 > E3 > E1 > E7 > L1 > L2 > L3 and a conflict is resolved by the higher
  validation gain. No ceiling is assumed; all variants and combinations are reported.
* Point 1/2: wording in project documents corrected: the published DDR 42.49 / 48.86 are not declared unreachable; the evidence shows
  protocol sensitivity and an unresolved remaining gap.
- 2026-12-26 11:11 PKT queue order change (see progress.md); no design change.

## Addendum 4 — 2026-12-26 17:10 PKT (after the IDRiD validation screens E2/E3/E4 were read; before any test result of these variants and before seeds 1-2 exist): MA-specialist channel
* Motivation: MA is the primary target of the work. The scale-0.55 + component-sampler variant (rev3offhicomp_s0) raised IDRiD validation MA AP by +2.54 but missed the Addendum-1 guard for EX (-1.05 vs limit -1.0), so it did not pass the original rule. The original rule is NOT changed; this addendum adds a separate, clearly labelled analysis.
* Model: "PoSh-Net, MA-specialist channel" = MA probability from the scale+sampler configuration (3 seeds, w 0.5, its own training scale), HE/EX/SE probabilities unchanged from PoSh-Net (saoff_s0-2). Other lesions are therefore identical to the reported PoSh-Net by construction.
* Confirmation (validation only): seeds 1 and 2 (rev3offhicomp_s1, _s2; same recipe). Proceed to test only if the 3-seed mean validation MA AP gain over saoff_s0-2 (3-seed mean) is >= +1.0.
* Test: IDRiD official test (27) scored once; pooled MA AUPR, paired image bootstrap 2000 seed 0 against the 3-seed PoSh-Net. Reported whatever the result, labelled as an addendum made after validation screening.
* DDR: the same configuration on DDR (scale 0.75 cache + component sampler) only if GPU time allows before 30 Dec; otherwise stated as not done.
* Queue: rev3offhicomp_s1 and _s2 placed first in jobs_extra.json (backup jobs_extra_before_addendum4.json).

## Addendum 5 — 2026-12-26 22:39 PKT (author decision; before any DDR screen result exists)
* Variants that did not help on the IDRiD validation screens are not carried to DDR: component sampler alone (MA +0.4), higher scale alone (EX -1.2, SE -3.1), FOV crop (MA -1.1), CLAHE (MA -0.7) and the sampler control. Removed jobs: rev3offcompctl_s0, rev3ddrcomp_s0, rev3ddrhi_s0, rev3ddrfov_s0, rev3ddrclahe_s0, rev3ddrcompctl_s0 (backup logs/jobs_extra_before_addendum5.json).
* The scale+sampler (MA-specialist) configuration on DDR (rev3ddrhicomp_s0) is moved to the front of the queue. The high-frequency variants (IDRiD result pending) and the lesion-specific screens stay in the queue. Dropped variants are reported as screened-and-not-adopted, with their IDRiD validation numbers.

## Addendum 6 — 2026-12-26 22:52 PKT (before any of its predictions; inference only, no training)
* Goal: a stronger MA channel without new training. Candidates (all with HE/EX/SE unchanged from PoSh-Net):
  (a) MA-spec: rev3offhicomp_s0-2 at input scale 0.55 (Addendum 4 model, reference);
  (b) MA-spec^ms: the same networks, mean of input scales 0.55 and 0.70 (same 1.25 ratio as the P2-E18 '^ms' rule);
  (c) MA-mix: mean of the MA probabilities of (a) and of PoSh-Net saoff_s0-2 at 0.40 (six networks).
* Selection: highest pooled MA AUPR (w 0.5) on the 10 official IDRiD validation images; ties (difference < 0.1) -> fewer networks/scales.
* Test: only the selected candidate is scored on the 27 test images, once; paired image bootstrap (2000, seed 0) against PoSh-Net 53.4 and against (a) 55.1. Reported whatever the result, labelled as an addendum after validation screening. Code: revision_p2_1226/code/eval_maspec2.py.

## Addendum 7 — 2026-12-26 23:00 PKT (author request: try to raise MA further by 27 Dec evening; before any of these runs exist)
* New IDRiD MA-specialist runs (same recipe as rev3offhicomp: component sampler, 30 epochs): scale 0.75 (cache revision_p2_1226/cache/idrid_only075, built from the native cache with the make_ddr075 rule; rebuild check of the 0.55 cache: identical image, mask IoU 1.0) seeds 0-2 (rev3off75comp_s0-2); scale 0.55 seeds 3-4 (rev3offhicomp_s3, _s4).
* Selection on the 10 official IDRiD validation images only (pooled MA AUPR, w 0.5) among: 0.55 3 seeds, 0.55 5 seeds, 0.75 3 seeds, 0.55+0.75 combined, each at its training scale and as multi-scale mean; ties (< 0.1) -> fewer networks. HE/EX/SE stay from PoSh-Net.
* The selected configuration is scored once on the 27 test images (paired bootstrap vs PoSh-Net 53.4 and vs the Addendum-4 model 55.1). Reported whatever the result.
* Queue: these five runs first, then the IDRiD lesion screens (SE shape off, EX boundary, HE size sampler), then DDR. Backup logs/jobs_extra_before_addendum7.json.

## Addendum 8 — 2026-12-26 23:06 PKT (author request: improve HE/EX/SE as well, and on DDR; before these runs exist)
* Added DDR versions of the IDRiD EX-boundary and HE-size screens (rev3ddrexb_s0, rev3ddrhes_s0; same DDR recipe as rev3ddrnose_s0). DDR SE screens (rev3ddrnose_s0, rev3ddrsefocus_s0) were already registered.
* Per-lesion selection, per dataset, on validation only (IDRiD: 10 official validation images; DDR: official validation split): for each lesion the channel is taken from the screen with the highest validation AUPR at w 0.5 if it beats the PoSh-Net validation value by >= 0.5 points, else PoSh-Net is kept. Only the selected per-lesion model is scored once on test, paired bootstrap vs PoSh-Net, reported whatever the result.
* One training worker only (GPU load reduced). Order interleaved so each lesion is tested early: IDRiD SE/EX/HE screens, IDRiD 0.75 MA s0, DDR MA-specialist, IDRiD 0.55 MA s3, DDR SE, then the rest. Backup logs/jobs_extra_before_addendum8.json.

## Addendum 9 — 2026-12-26 23:48 PKT (author request: try small literature techniques for MA; before any result exists)
Source: GAA-Net (Digital Health 2026, PMC13886373): horizontal-flip TTA; weighted BCE (positive weight 1.5) + Dice. Plus checkpoint averaging.
* Inference-only (code/eval_maspec3.py, smoke-tested on 1 validation image, nothing written): on the Addendum-4 MA-specialist (rev3offhicomp_s0-2, 0.55, w 0.5): (a) reference; (d) + horizontal-flip TTA of the point tower; (e) weights = mean of best.pt and latest.pt (note: best.pt was itself chosen on the same 10 validation images); (f) d + e. Selection on the 10 official IDRiD validation images; ties (< 0.1) -> simpler. Only the selected candidate (if not a) is scored once on test, paired bootstrap vs PoSh-Net and vs the Addendum-4 model.
* Training: rev3offhicompwb_s0 = rev3offhicomp_s0 recipe + --ma_wbce 1.5 (extra MA-only weighted BCE + soft Dice on the segmentation MA logit, weight 0.3; train_sa_rev.py flag added, default 0 leaves all other runs unchanged; backup code/train_sa_rev_before_addendum9.py; smoke test 3 steps passed). Compared on IDRiD validation with rev3offhicomp_s0 (same seed); seeds 1-2 only if it gains >= 0.5 MA. Queued after the IDRiD lesion screens.
* Not adopted: removal of components < 20 px (removes true MA); CLAHE (already negative, -0.7).

## Addendum 10 — 2026-12-27 01:59 PKT (author request: if Addendum 7/9 MA runs do not help, try further MA techniques after the other lesion screens; registered before any result of these runs)
* rev3offhicompcw5_s0: rev3offhicomp_s0 recipe with MA class weight 5 instead of 3 in the segmentation loss (--cls_w 5,1.5,1,1).
* rev3offhicomppb1_s0: same recipe with point-tower loss weight 1.0 instead of 0.5 (--pbr_w 1.0).
* Queued right after the IDRiD lesion screens (EX boundary, HE size, HE hf-conv). Each compared with rev3offhicomp_s0 (same seed) on the 10 IDRiD validation images (MA AUPR, w 0.5); a further seed only if >= 0.5 gain; test only through the Addendum 7/8 selection, once.

## Addendum 11 — 2026-12-27 07:25 PKT (operationalises the Addendum-8 per-lesion rule for IDRiD; written before any per-lesion test scoring)
* code/eval_perlesion.py. HE, EX, SE separately: channel = w 0.5 blend (segmentation with flips + tower render), same scoring code as eval_rev / eval_maspec2. Validation AUPR recomputed with this code on the 10 official IDRiD validation images for PoSh-Net (saoff_s0-2) and each fixed candidate (single seed s0): hf, hfconv, nose, exb, hes, hicompcw5, hicomppb1, hicompwb, comp, hi, hicomp, 75comp, combo. fov/clahe excluded (different preprocessing caches; both negative). Training-log validation values are not used for the decision.
* Rule: best candidate per lesion if >= PoSh-Net + 0.5, else PoSh-Net. MA = Addendum-9 channel (test 55.37). Note: candidates are single networks, PoSh-Net is a 3-seed average; the winner-of-13 on 10 images is optimistic, so the test result is the evidence.
* Test once on 27 images: per-lesion and 4-lesion-mean paired bootstrap (2000, seed 0) vs PoSh-Net. Reported whatever the result. MA-only later runs (0.55 s3-4, 0.75 s1-2) do not change this HE/EX/SE selection.

## Addendum 12 — 2026-12-27 07:56 PKT (author request: try one more improvement after the Addendum-11 null; registered before running)
* code/eval_ens.py, inference only, IDRiD, HE/EX/SE separately (w 0.5 blend, same scoring). Candidates: (a) equal mean of all 16 networks (PoSh-Net saoff_s0-2 + the 13 Addendum-11 screen networks); (b) equal mean of PoSh-Net 3 seeds + the top-3 screens per lesion by Addendum-11 validation AUPR.
* Per lesion: best of a/b on the 10 validation images (a only if > b + 0.1), adopted if >= PoSh-Net validation + 0.5, else PoSh-Net. Selected channels scored once on the 27 test images, paired bootstrap vs PoSh-Net, MA = Addendum-9 channel. This is a further look at the IDRiD test set; it will be reported as a revision-stage, validation-selected analysis whatever the result.

## Addendum 13 — 2026-12-27 12:39 PKT (author request: one more attempt to raise IDRiD MA; registered before running)
* code/eval_maspec4.py, inference only. MA channel = equal mean over networks, each with horizontal-flip TTA of the point tower and mean of best.pt and latest.pt (Addendum-9 treatment). Nested candidates: (a) Addendum-9 model (hicomp_s0-2, 0.55); (b) a + hicomp_s3; (c) b + 75comp_s0-1 (0.75); (d) c + saoff_s0-2 (0.40) + hicompcw5, hicomppb1, hicompwb (0.55). Only finished runs; hicomp_s4 and 75comp_s2 are not finished and are not included.
* Selection on the 10 official IDRiD validation images (pooled MA AUPR): best candidate, ties (< 0.1) to fewer networks; consistency check: (a) must reproduce the Addendum-9 validation value 60.08. If (a) is selected nothing is rescored; otherwise scored once on the 27 test images, paired bootstrap vs PoSh-Net and vs the Addendum-9 model. Reported whatever the result.

## Addendum 14 — 2026-12-27 13:45 PKT (author request: try to raise IDRiD HE and EX; registered before running)
* code/eval_ens2.py, inference only. HE and EX channels of the Addendum-12 model, each network with the Addendum-9 treatment (horizontal-flip TTA of the tower render + mean of best.pt and latest.pt): (t) same networks as Addendum 12 (HE: PoSh-Net 3 + 13 screens; EX: PoSh-Net 3 + top-3); (t+) t + hicomp_s1-3 and 75comp_s1 (finished networks not in Addendum 12). Reference (r) = Addendum-12 channels (validation HE 77.75, EX 84.36).
* Per lesion: best of r/t/t+ on the 10 IDRiD validation images, ties (< 0.1) to the simpler; if r, no rescoring; otherwise scored once on the 27 test images, paired bootstrap vs PoSh-Net and vs r. SE and MA unchanged. Reported whatever the result.

## Addendum — 2026-12-28 16:48 PKT (before any run; written after the C20 result was seen, so this arm is exploratory, not confirmatory): C20b detached-feature towers
Motivation: in C20 the U-Net/EffB0 Both arm lost its SE segmentation output in all 5 folds (validation and test). Hypothesis: tower losses reach the
shared U-Net features (towers read detached logits but non-detached f and decoder features). Change (U-Net only, new flag --detach_feat): the towers
read f.detach() and feat.detach() as well, so no tower gradient reaches the encoder, decoder or HR head. Everything else as C20 (30 epochs, repeat 20,
seed 0, pbr_w 0.5, lg_w 0.5, same caches). Runs: rev3unetbothdf_f0-4_s0, queued after the DDR mask-aux runs. Contrast: Both-df - Control
(rev3unetctl, reused) per lesion, pooled IDRiD CV AP at w 0.5, paired image bootstrap 2000 seed 0; scored once. Reported as an exploratory
follow-up next to C20 (C20 stays reported unchanged); not part of F18/F14, no blend re-selection.
