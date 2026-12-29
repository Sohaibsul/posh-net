
## 2026-12-28 07:42 PKT — queue order only: U-Net backbone runs (10) moved ahead of rev3ddrnd_s2 and DDR mask-aux (9). No change to any job's arguments.

## 2026-12-28 14:52 PKT — C20 second backbone: all 10 runs DONE; locked IDRiD CV evaluation started (eval_rev.py --arm rev3unet_ctl / rev3unet_both --cohort idrid_cv), scored once; contrast as Addendum 2 (Both - Control, pooled CV AP, paired image bootstrap 2000 seed 0).

## 2026-12-28 15:08 PKT — RESULT C20 second backbone (IDRiD CV, 81 images, pooled AP, w 0.5, paired image bootstrap 2000 seed 0; results/C20_UNET_IDRID_CV.json)
U-Net/EffB0 Both - Control: MA 43.8 vs 43.8, +0.0 [-1.3, 1.3]; HE 61.3 vs 62.8, -1.5 [-3.5, 0.2]; EX 81.6 vs 82.0, -0.4 [-1.2, 0.3]; SE 2.7 vs 62.0, -59.3 [-66.7, -49.7].
Reference SegFormer Both - Control on the same images: MA +3.8 [2.9, 4.6]; HE +0.6; EX -0.1; SE -1.9 (n.s.).
Diagnostic (not a selection): the SE segmentation output of U-Net Both collapsed in all 5 folds already on validation (val AP 0.02-0.14 vs 0.60-0.75 for Control);
MA seg output also lower (val 0.28-0.33 vs 0.37-0.45), MA blend rises with w (w 0.75: 46.6). Towers read detached logits but non-detached shared features
(f, decoder feat) in both backbones (same design as sa_rev.py), so tower losses reach the small 128-ch U-Net decoder. Conclusion: the towers did not port to this
backbone under the unchanged recipe; reported as a limitation. No re-run or re-selection without a new pre-registered entry.

## 2026-12-28 16:48 PKT — C20b pre-registered (PREREGISTRATION.md addendum): detached-feature towers on U-Net, 5 runs queued after mask-aux; exploratory.

## 2026-12-28 18:12 PKT — RESULT MAUX both (C01/C11 sensitivity; DDR test 225, 3 seeds averaged, w 0.5, bootstrap 2000 seed 0; results/C01_MAUX_BOTH_DDR_TEST.json)
MAUX - historical Both: MA 18.7 vs 19.0, -0.3 [-1.3, 0.6]; HE 55.0 vs 55.0, +0.1 [-1.0, 1.3]; EX 60.8 vs 61.8, -1.1 [-2.3, 0.2]; SE 36.9 vs 36.6, +0.3 [-1.7, 2.5].
MAUX - Control: MA +0.8 [-0.2, 1.9]; HE +1.5; EX +2.6 [-0.4, 5.5]; SE -11.4 [-16.0, -6.2]. Masking policy does not change the DDR conclusions; SE deficit vs Control is not caused by the auxiliary losses on unannotated images.

## 2026-12-28 22:41 PKT — C01 MAUX pt RESULT (DDR test, 225 imgs, 3 seeds, scored once)
MAUX-pt vs historical pt policy: MA +0.4 [-0.6,1.3], HE -0.5 [-2.5,1.1], EX +0.4 [-0.0,0.8], SE +3.1 [0.5,5.8].
MAUX-pt vs Control: MA +1.5 [0.5,2.5], HE -1.0, EX +1.6, SE -8.8 [-13.0,-3.9].
Reading: masking policy changes MA/HE/EX nothing; SE partly recovers (+3.1) but SE deficit vs Control remains. File results/C01_MAUX_PT_DDR_TEST.json.

## 2026-12-29 08:45 PKT — C20b eval started (rev3unet_bothdf idrid_cv) + C01 sh contrast

## 2026-12-29 08:50 PKT — C01 MAUX sh RESULT (DDR test, 3 seeds, scored once)
MAUX-sh vs historical sh: MA +0.6 [0.2,1.2], HE +0.3, EX -0.2, SE +8.9 [5.6,12.1]. vs Control: MA -2.0 [-3.7,-0.3], HE -0.1, EX +1.4, SE -3.6 [-7.0,-0.2].
Reading (all three arms): masking policy leaves MA/HE/EX unchanged; it recovers part of SE (both +0.3, pt +3.1, sh +8.9) but SE stays below Control in every arm. File results/C01_MAUX_SH_DDR_TEST.json.

## 2026-12-29 08:50 PKT — C20b RESULT (U-Net detach_feat, IDRiD CV 81 imgs, w 0.5, exploratory, scored once)
Both-df - Control: MA +1.3 [0.6,2.1] (45.1 vs 43.8), HE +0.2 [-0.7,0.9], EX -1.1 [-2.1,-0.2], SE -0.9 [-3.0,1.6].
SE collapse of C20 removed. MA gain reproduces on second backbone, smaller than SegFormer (+3.8 [2.9,4.6]). C20 reported unchanged; C20b labelled post-hoc. File results/C20B_UNETDF_IDRID_CV.json.

## 2026-12-29 08:55 PKT — official-split Point/Shape (Addendum 1, rev3off{pt,sh}_s0-2) IDRiD official test scored once (eval_rev.py --cohort idrid_off, added cohort; same geometry as eval_lg idridoff); contrast vs saoff@3 (Both) and rev2offctl@3 (Control).

## 2026-12-29 09:07 PKT — RESULT official-split four arms (IDRiD official test 27, 3 seeds, w 0.5, scored once; results/C04_OFFICIAL_IDRID_TEST.json)
MA: Control 47.9, Point 51.6, Shape 47.4, Both 53.4; Point-Control +3.7 [2.0,5.7]; Shape-Control -0.5 [-3.1,2.0]; Both-Point +1.8 [0.6,2.9]; Both-Shape +6.0 [3.8,8.1].
EX: Point-Control -3.3 [-5.3,-1.6]; SE Shape-Control -5.4 [-15.4,5.3]. Validation-only checks: offset limit 0.5/1.0 MA 54.5/54.8 vs 56.0 (seed 0).
