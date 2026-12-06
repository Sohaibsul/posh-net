# Files in `scripts/`

| File | What it does (from its header) |
|---|---|
| `run_p2e10.sh` | P2-E10 (protocol_log 2026-11-26): DDR MA/SE incomplete labels. A = partial-label loss, B = IDRiD init, A+B; vs ddrctrl_s0. |
| `run_p2e11.sh` | P2-E11 (protocol_log 2026-11-26): size-aware final model (PBR on MA + one general SAC-SDR head on HE/EX/SE), IDRiD CV 5 folds, external zero-shot (5-fold mean), DDR (options from P2-E10 by the pre-registered rule). latest.pt primary. |
| `run_p2e12.sh` | P2-E12 (protocol_log 2026-11-26): size-aware final model on the IDRiD OFFICIAL split (44 train / 10 valid, as Paper 2), seeds 0-2; 3-seed ensemble tested ONCE on the 27 official test images next to the Paper 2 PBR-Net 3-seed ensemble (same eval script). |
| `run_p2e14.sh` | P2-E14 (protocol_log 2026-11-30): DDR-pretrained size-aware model fine-tuned on the IDRiD OFFICIAL split (44 train / 10 valid), seeds 0-2. Identical to P2-E12 saoff (train_sa.py, same args) except --init = ddrsa_s0/latest.pt (P2-E11 DDR model, epoch 30, partial-label loss). Cache: derived/idrid_off = the v7 idrid_only04 / idrid_only_native split with symlinks re-pointed to the /mnt/cuanet mount (s |
| `run_p2e14b.sh` | P2-E14b (protocol_log 2026-11-30): IDRiD official-split fine-tune from ddrsama_s0 (DDR PoSh-Net, partial-label on MA only), seeds 0-2. |
| `run_p2e15.sh` | P2-E15 (protocol_log 2026-11-30): PoSh-Net on DDR with the partial-label rule on MA only, at 0.58 and at native scale; then DDR test eval. |
| `run_p2e15c.sh` | P2-E15c (protocol_log 2026-11-30): seeds 1-2 of the DDR PoSh-Net variant picked on DDR validation (p2e15c_pick.py), same args as its seed 0; then the 3-seed ensemble on the DDR test (and the 1-seed arms for reference). |
| `run_p2e16.sh` | P2-E16 (protocol_log 2026-11-30): PoSh-Net on the IDRiD official split with 30% SE-centred crops (saoff recipe otherwise), seeds 0-2; then the official-test eval of all PoSh variants (after P2-E14 and P2-E14b have trained) and the selection summary. |
| `run_p2e17.sh` | P2-E17 (protocol_log 2026-12-01): DDR validation selection of test-time input scale for the per-image MA row, then one test scoring. |
| `run_p2e18.sh` | P2-E18 (protocol_log 2026-12-01): larger PoSh-Net ensembles chosen on validation, test once. |
| `run_p2e19.sh` | P2-E19 (protocol_log 2026-12-01): post-processing + 512x512 scoring of the P2-E18 picks. |
| `run_p2e4_cv.sh` | P2-E4 IDRiD 5-fold CV: control (pbr_w 0) vs PBR-Net (pbr_w 0.5), 3 seeds, scale 0.40, v7 IDRiD-only recipe. Resumable. |
| `run_p2e5_ext.sh` | !/bin/bash |
| `run_p2e5_fix.sh` | rerun MAPLES PBR + final after the GT-path fix (bug: GT not loaded for --ext without --ext_fold) |
| `run_p2e5b_indomain.sh` | P2-E5b queue: starts only after IDRiD CV (P2-E4), zero-shot tests (P2-E5) and the Duke U-Net seeds have finished. |
| `run_p2e6_spec.sh` | !/bin/bash |
| `run_p2e6_spec_resume.sh` | Resume of run_p2e6_spec.sh after the 2026-11-24 16:39 session logout: DDR part already done (P2E6DONE in log); skip finished specialist evals; append to log. |
| `run_p2e7a.sh` | P2-E7a (pre-registered 2026-11-24 in protocol_log.md): PBR on all four lesions, IDRiD CV folds 0-4, seed 0; paired eval vs ctrl/pbr s0. |
| `run_p2e7b.sh` | P2-E7b (protocol_log 2026-11-24 23:30): single PBR tower on HE / EX / SE, IDRiD CV folds 0-4, seed 0, fold-major; eval on final-epoch weights. |
| `run_p2e7c.sh` | P2-E7c (protocol_log 2026-11-25): single-lesion PBR on DDR (HE/EX/SE), seed 0; eval on final-epoch weights vs ddrfull_s0. |
| `run_p2e8a.sh` | P2-E8 lane A (protocol_log 2026-11-25): Experiment B large-lesion SAC-SDR tower, IDRiD CV folds 0-2 x {MA,HE,EX,SE}, seed 0. |
| `run_p2e8b.sh` | P2-E8 lane B (protocol_log 2026-11-25): DDR ctrl (pbr_w 0) + SAC-SDR tower on DDR x {MA,HE,EX,SE}; IDRiD CV folds 3-4; then the external zero-shot evals (e-ophtha MA, e-ophtha EX, MAPLES-DR) of the IDRiD-CV fold models after lane A has finished. |
