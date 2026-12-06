"""P2-E19 summary (protocol_log 2026-12-01): s and 512x512 thresholds chosen on validation, test once."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr  # noqa
from seg_infer_v6 import ap_from_hist  # noqa
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/posh'; LES = ['MA', 'HE', 'EX', 'SE']
iou = lambda t: 100 * t[0] / max(t.sum(), 1); dice = lambda t: 200 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
out = {}; md = ['# P2-E19 (choices on validation, test once)', '', '| Dataset | Lesion | s (px) | IoU / Dice native, no pp | **IoU / Dice native + pp** | AUPR 512 | IoU / Dice 512 |', '|---|---|---|---|---|---|---|']
for ds in ('idridoff', 'ddr'):
    v, t = np.load(f'{R}/p2e19_{ds}_valid.npz'), np.load(f'{R}/p2e19_{ds}_test.npz'); S = list(v['S']); out[ds] = {}
    for c, L in enumerate(LES):
        pv = v['pp'][:, c].sum(0); j = max(range(len(S)), key=lambda q: (round(dice(pv[q]), 9), -q)); pt = t['pp'][:, c].sum(0)
        hv = v['h512'][:, c].sum(0); tp = np.cumsum(hv[0][::-1])[::-1]; fp = np.cumsum(hv[1][::-1])[::-1]; fn = hv[0].sum() - tp
        k = int(np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))); ht = t['h512'][:, c].sum(0)
        T5 = np.array([ht[0][k:].sum(), ht[1][k:].sum(), ht[0][:k].sum()])
        r = dict(s=int(S[j]), nopp=[iou(pt[0]), dice(pt[0])], pp=[iou(pt[j]), dice(pt[j])], aupr512=100 * ap_from_hist(ht[0], ht[1]), thr512=k, iou512=iou(T5), dice512=dice(T5)); out[ds][L] = r
        md.append(f"| {ds} | {L} | {r['s']} | {r['nopp'][0]:.1f} / {r['nopp'][1]:.1f} | **{r['pp'][0]:.1f} / {r['pp'][1]:.1f}** | {r['aupr512']:.1f} | {r['iou512']:.1f} / {r['dice512']:.1f} |")
json.dump(out, open(f'{R}/P2E19.json', 'w'), indent=1, default=float); open(f'{R}/P2E19.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
