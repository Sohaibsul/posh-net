"""Amendment 4 (2026-10-23): per-lesion probability threshold for Dice / IoU chosen on DDR VALIDATION (pooled Dice over the grid
0.05..0.95), then applied unchanged to DDR test and IDRiD test. Uses the pooled probability histograms already saved by eval_pbr.py /
v6 eval (2000 bins on [0, 1]), so no inference is re-run. Writes stage_b/results/threshold_tuning.{json,txt}."""
import json, os
import numpy as np
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; R = os.path.join(V7, 'stage_b', 'results'); R6 = os.path.join(V6, 'stage_b', 'results')
CL = ['MA', 'HE', 'EX', 'SE']; NB = 2000; GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
# model: (DDR valid file, DDR test file, IDRiD valid-equivalent file (same w as the IDRiD test), IDRiD test file)
M = {'B3 (Thesis-1)': (f'{R6}/b3_ftfix_aug_hr_p512_ens3_ddr_valid.npz', f'{R6}/b3_ftfix_aug_hr_p512_ens3_ddr_test.npz', f'{R6}/b3_ftfix_aug_hr_p512_ens3_ddr_valid.npz', f'{R}/idr_b3ens3_w0_idrid_test.npz'),
     'PBR (DDR only)': (f'{R}/ma_pbr_ens3_w0.25_ddr_valid.npz', f'{R}/ma_pbr_ens3_w0.25_ddr_test.npz', f'{R}/ma_pbr_ens3_w0_ddr_valid.npz', f'{R}/idr_pbrens3_w0_idrid_test.npz'),
     'VA-PBR + IDRiD (best)': (f'{R}/ma_vapbridr_ens3_w0_ddr_valid.npz', f'{R}/ma_vapbridr_ens3_w0_ddr_test.npz', f'{R}/ma_vapbridr_ens3_w0_ddr_valid.npz', f'{R}/idr_vapbridr_ens3_w0_idrid_test.npz')}


def pooled(f):
    z = np.load(f, allow_pickle=True); return z['pos'].sum(0).astype(np.float64), z['neg'].sum(0).astype(np.float64)   # (4, NB)


def dice(pos, neg, t):
    b = int(round(t * NB)); tp, fp, fn = pos[b:].sum(), neg[b:].sum(), pos[:b].sum(); return 100 * 2 * tp / max(2 * tp + fp + fn, 1), 100 * tp / max(tp + fp + fn, 1)


out, L = {}, []
for name, (dv, dt, iv, it) in M.items():
    if not all(os.path.exists(f) for f in (dv, dt, iv, it)): L.append(f'{name}: missing files'); continue
    res = {}
    for tag, vf, tf in (('DDR', dv, dt), ('IDRiD', iv, it)):
        pv, nv = pooled(vf); pt, nt = pooled(tf); r = {}
        for c, nm in enumerate(CL):
            t = float(GRID[int(np.argmax([dice(pv[c], nv[c], g)[0] for g in GRID]))]); d5, i5 = dice(pt[c], nt[c], 0.5); dt_, it_ = dice(pt[c], nt[c], t)
            r[nm] = dict(t=t, dice05=d5, dice_t=dt_, iou05=i5, iou_t=it_)
        r['mean'] = {k: float(np.mean([r[n][k] for n in CL])) for k in ('dice05', 'dice_t', 'iou05', 'iou_t')}; res[tag] = r
        L.append(f"{name:24s} {tag:5s} | MA t {r['MA']['t']:.2f}: Dice {r['MA']['dice05']:.1f} -> {r['MA']['dice_t']:.1f}, IoU {r['MA']['iou05']:.1f} -> {r['MA']['iou_t']:.1f} | "
                 f"mean Dice {r['mean']['dice05']:.1f} -> {r['mean']['dice_t']:.1f} | t per lesion " + ' '.join(f"{n} {r[n]['t']:.2f}" for n in CL))
    out[name] = res
json.dump(out, open(os.path.join(R, 'threshold_tuning.json'), 'w'), indent=1); open(os.path.join(R, 'threshold_tuning.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
