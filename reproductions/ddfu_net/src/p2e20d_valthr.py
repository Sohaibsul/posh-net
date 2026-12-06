"""P2-E20d (protocol_log 2026-12-02): IDRiD PoSh 3-seed row (poshE3 == saoff, 3-seed probability ensemble) IoU/Dice at the
validation Dice-maximising bin, same functions as p2e18_pick.py (copied: importing p2e18_pick would rewrite P2E18_PICK.json).
Check: the bin-1000 (0.5) numbers must reproduce POSH_METRICS.md (fixed-0.5 row)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_pbr import WS  # noqa: E402
from seg_infer_v6 import ap_from_hist  # noqa: E402
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; J = WS.index(0.5); LES = ['MA', 'HE', 'EX', 'SE']


def dice_bin(h):   # == p2e18_pick.dice_bin
    P, Nn = h[:, 0].sum(0), h[:, 1].sum(0); tp = np.cumsum(P[::-1])[::-1]; fp = np.cumsum(Nn[::-1])[::-1]; fn = P.sum() - tp
    return int(np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1)))


def iou_dice(h, t):   # == p2e18_pick.iou_dice
    P, Nn = h[:, 0].sum(0), h[:, 1].sum(0); tp = P[t:].sum(); fp = Nn[t:].sum(); fn = P[:t].sum()
    return 100 * tp / max(tp + fp + fn, 1), 200 * tp / max(2 * tp + fp + fn, 1)


v = np.load(f'{R}/off/hist_idridoff_s0_latest_valid.npz'); t = np.load(f'{R}/off/hist_idridoff_s0_latest.npz')
assert J == 2 and all(np.array_equal(t['saoff'][:, c], t['poshE3'][:, c]) for c in range(4))
out = {}
for c, L in enumerate(LES):
    hv, ht = v['poshE3'][:, c, J], t['poshE3'][:, c, J]; b = dice_bin(hv); iou, dc = iou_dice(ht, b); i5, d5 = iou_dice(ht, 1000)
    out[L] = dict(aupr=100 * ap_from_hist(ht[:, 0].sum(0), ht[:, 1].sum(0)), thr_bin=b, iou=iou, dice=dc, iou_05=i5, dice_05=d5)
    print(f"{L}: AUPR {out[L]['aupr']:.1f} | val bin {b} -> IoU {iou:.1f} Dice {dc:.1f} | fixed 0.5 -> IoU {i5:.1f} Dice {d5:.1f}")
json.dump(out, open(f'{R}/posh/P2E20d_idrid_3seed_valthr.json', 'w'), indent=1)
