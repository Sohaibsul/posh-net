"""P2-E20 summary (metrics as pre-registered): per lesion pooled AUPR (2000 bins), per-image AUPR (images with the lesion),
11-threshold AUPR (M2MRF / HRDecoder code), IoU / Dice at the bin maximising pooled VALIDATION Dice. Both protocols (512, native).
Usage: ddfu_summary.py ds tag  (tag e.g. s0 or s012) -> results/ddfu/P2E20_{ds}_{tag}.json and prints a table."""
import json, os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code')
from seg_infer_v6 import ap_from_hist  # noqa: E402
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/ddfu'; LES = ['MA', 'HE', 'EX', 'SE']


def pt11(pos, neg):
    pr, rc = [], []
    for t in np.linspace(0, 2000, 11).astype(int):
        tp = pos[t:].sum(); fp = neg[t:].sum(); rc.append(tp / pos.sum()); pr.append(tp / (tp + fp) if tp + fp > 0 else 1.0)
    rc, pr = np.array(rc), np.array(pr); o = np.argsort(rc); return float(np.trapezoid(pr[o], rc[o]))


def iou_dice(pos, neg, t):
    tp = pos[t:].sum(); fp = neg[t:].sum(); fn = pos[:t].sum(); return tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)


def best_t(pos, neg):
    return int(np.argmax([iou_dice(pos, neg, t)[1] for t in range(1, 2000)]) + 1)


def main(ds, tag):
    V = np.load(f'{R}/hist_{ds}_{tag}_valid.npz'); T = np.load(f'{R}/hist_{ds}_{tag}_test.npz'); out = {}
    for proto in ('h512', 'hnat'):
        hv, ht = V[proto], T[proto]; rows = {}
        for c, l in enumerate(LES):
            pv, nv = hv[:, c, 0].sum(0), hv[:, c, 1].sum(0); P, Nn = ht[:, c, 0].sum(0), ht[:, c, 1].sum(0)
            has = ht[:, c, 0].sum(1) > 0; t = best_t(pv, nv); iou, dice = iou_dice(P, Nn, t)
            rows[l] = dict(aupr=100 * ap_from_hist(P, Nn), aupr_img=100 * float(np.mean([ap_from_hist(a, b) for a, b in zip(ht[has, c, 0], ht[has, c, 1])])),
                           aupr11=100 * pt11(P, Nn), iou=100 * iou, dice=100 * dice, thr_bin=t, n_img=int(has.sum()))
        out[proto] = rows
        print(f'{ds} {tag} {proto}: ' + ' | '.join(f"{l} AUPR {r['aupr']:.1f} img {r['aupr_img']:.1f} 11pt {r['aupr11']:.1f} IoU {r['iou']:.1f} Dice {r['dice']:.1f}" for l, r in rows.items()))
    json.dump(out, open(f'{R}/P2E20_{ds}_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
