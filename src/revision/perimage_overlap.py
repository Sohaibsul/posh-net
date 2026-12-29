"""REV-P2 per-image overlap (C12) from frozen per-image native histograms (one code path for all models). Threshold 0.5 (bins >= 1000).
Per lesion and model: pooled IoU/Dice; mean per-image IoU/Dice over lesion-positive images; all-image mean with the declared empty/empty
rule (empty reference + no predicted pixel = 1, empty reference + any predicted pixel = 0) reported separately; negative-image false-positive
burden (images with any predicted pixel, mean predicted pixels). DDFU-Net rows use its own validation-Dice threshold bins
(P2E20_*_s012.json 'thr_bin') AND 0.5, labelled."""
import json, csv, numpy as np
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'; LES = ['MA', 'HE', 'EX', 'SE']
def models():
    a = np.load(f'{R}/review/P2/hist_ddr_s0_latest.npz'); b = np.load(f'{R}/sa/hist_ddr_s0_latest.npz'); d = np.load(f'{R}/ddfu/hist_ddr_s012_test.npz')
    o = np.load(f'{R}/review/P2/hist_idridoff_s0_latest.npz'); q = np.load(f'{R}/off/hist_idridoff_s0_latest.npz'); e = np.load(f'{R}/ddfu/hist_idrid_s012_test.npz')
    assert (a['files'] == d['files']).all() and (o['files'] == q['files']).all() and (o['files'] == e['files']).all()
    tj = {ds: json.load(open(f'{R}/ddfu/P2E20_{ds}_s012.json'))['hnat'] for ds in ('ddr', 'idrid')}
    return {'DDR': {'Control': (a['rev2ddrctl@3'][:, :, 0], [1000] * 4), 'PoSh-Net': (b['ddrsa@3'][:, :, 2], [1000] * 4), 'DDFU-Net reimpl. (thr 0.5)': (d['hnat'], [1000] * 4),
                    'DDFU-Net reimpl. (val thr)': (d['hnat'], [tj['ddr'][L]['thr_bin'] for L in LES])},
            'IDRiD official': {'Control': (o['rev2offctl'][:, :, 0], [1000] * 4), 'PoSh-Net': (q['saoff'][:, :, 2], [1000] * 4), 'DDFU-Net reimpl. (thr 0.5)': (e['hnat'], [1000] * 4),
                               'DDFU-Net reimpl. (val thr)': (e['hnat'], [tj['idrid'][L]['thr_bin'] for L in LES])}}
rows = []
for ds, M in models().items():
    for name, (H, thr) in M.items():
        for c, L in enumerate(LES):
            t = thr[c]; tp = H[:, c, 0, t:].sum(1); fn = H[:, c, 0, :t].sum(1); fp = H[:, c, 1, t:].sum(1); pos = (tp + fn) > 0
            iou_i = np.where(pos, tp / np.maximum(tp + fp + fn, 1), np.where(fp == 0, 1.0, 0.0)); dice_i = np.where(pos, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.where(fp == 0, 1.0, 0.0))
            rows.append(dict(dataset=ds, model=name, lesion=L, threshold_bin=t, n_images=len(pos), n_positive=int(pos.sum()), pooled_IoU=tp.sum() / max(tp.sum() + fp.sum() + fn.sum(), 1),
                             pooled_Dice=2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1), perimage_IoU_pos=float(iou_i[pos].mean()), perimage_Dice_pos=float(dice_i[pos].mean()),
                             perimage_IoU_all_emptyrule=float(iou_i.mean()), perimage_Dice_all_emptyrule=float(dice_i.mean()), neg_images=int((~pos).sum()),
                             neg_images_any_fp=int(((fp > 0) & ~pos).sum()), neg_mean_fp_px=float(fp[~pos].mean()) if (~pos).any() else float('nan')))
with open(f'{OUT}/perimage_overlap.csv', 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if r['lesion'] in ('MA', 'SE'): print(r['dataset'], r['model'][:26].ljust(26), r['lesion'], 'n+', r['n_positive'], f"pooledDice {100*r['pooled_Dice']:.1f} perimgDice+ {100*r['perimage_Dice_pos']:.1f} perimgIoU+ {100*r['perimage_IoU_pos']:.1f} allDice {100*r['perimage_Dice_all_emptyrule']:.1f} negFP {r['neg_images_any_fp']}/{r['neg_images']}")
