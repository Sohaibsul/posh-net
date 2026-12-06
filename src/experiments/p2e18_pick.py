"""P2-E18 (protocol_log 2026-12-01). Without --test: per dataset and lesion, pick the candidate ensemble with the highest pooled
validation AUPR (w 0.5; ties -> earlier in the list = fewer networks, then single scale) and the Dice-maximising threshold bin on
validation -> results/posh/P2E18_PICK.json. With --test: score the picks once on test, compare with the 3-seed rows (bootstrap)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr  # noqa
from train_pbr import WS  # noqa
from seg_infer_v6 import ap_from_hist  # noqa
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; J = WS.index(0.5); LES = ['MA', 'HE', 'EX', 'SE']
SETS = {'idridoff': (f'{R}/off/hist_idridoff_s0_latest', ['poshE3', 'poshE3^ms', 'poshE6', 'poshE6^ms'], 'saoff'),
        'ddr': (f'{R}/sa/hist_ddr_s0_latest', ['ddrsa@3', 'ddrsa@3^ms', 'ddrposh4', 'ddrposh4^ms'], 'ddrsa@3')}
AP = lambda h, ii=slice(None): 100 * ap_from_hist(h[ii, 0].sum(0), h[ii, 1].sum(0))


def dice_bin(h):
    P, Nn = h[:, 0].sum(0), h[:, 1].sum(0); tp = np.cumsum(P[::-1])[::-1]; fp = np.cumsum(Nn[::-1])[::-1]; fn = P.sum() - tp
    return int(np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1)))


def iou_dice(h, t):
    P, Nn = h[:, 0].sum(0), h[:, 1].sum(0); tp = P[t:].sum(); fp = Nn[t:].sum(); fn = P[:t].sum()
    return 100 * tp / max(tp + fp + fn, 1), 200 * tp / max(2 * tp + fp + fn, 1)


if '--test' not in sys.argv:
    pick = {}
    for ds, (f, cands, _) in SETS.items():
        v = np.load(f + '_valid.npz'); pick[ds] = {}
        for c, L in enumerate(LES):
            sc = {k: AP(v[k][:, c, J]) for k in cands}; best = cands[0]
            for k in cands[1:]:
                if sc[k] > sc[best] + 1e-9: best = k
            pick[ds][L] = dict(key=best, thr=dice_bin(v[best][:, c, J]), val={k: round(x, 2) for k, x in sc.items()})
            print(ds, L, pick[ds][L], flush=True)
    os.makedirs(f'{R}/posh', exist_ok=True); json.dump(pick, open(f'{R}/posh/P2E18_PICK.json', 'w'), indent=1)
else:
    pick = json.load(open(f'{R}/posh/P2E18_PICK.json')); out = {}; md = ['# P2-E18 test (picks from validation; * = 95% CI excludes 0)', '',
          '| Dataset | Lesion | pick | AUPR 3-seed | **AUPR ensemble** | diff [95% CI] | IoU | Dice |', '|---|---|---|---|---|---|---|---|']
    for ds, (f, cands, ref) in SETS.items():
        z = np.load(f + '.npz'); out[ds] = {}; n = z[ref].shape[0]; rng = np.random.default_rng(0); idx = [rng.integers(0, n, n) for _ in range(2000)]
        for c, L in enumerate(LES):
            p = pick[ds][L]; h = z[p['key']][:, c, J]; hr = z[ref][:, c, J]; d = [AP(h, i) - AP(hr, i) for i in idx]; lo, hi = np.percentile(d, [2.5, 97.5])
            iou, dc = iou_dice(h, p['thr']); out[ds][L] = dict(key=p['key'], aupr=AP(h), ref=AP(hr), d=[AP(h) - AP(hr), lo, hi], iou=iou, dice=dc)
            md.append(f"| {ds} | {L} | {p['key']} | {AP(hr):.1f} | **{AP(h):.1f}** | {AP(h) - AP(hr):+.1f} [{lo:+.1f}, {hi:+.1f}]{' *' if lo > 0 or hi < 0 else ''} | {iou:.1f} | {dc:.1f} |")
    json.dump(out, open(f'{R}/posh/P2E18.json', 'w'), indent=1, default=float); open(f'{R}/posh/P2E18.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
