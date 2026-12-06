"""PoSh-Net metrics table (30 Nov 2026), analysis of existing eval histograms only (no inference, no selection on test).
Per dataset / lesion / arm: AUPR pooled over all images (headline); AUPR averaged per image over images that contain the lesion
(sensitivity analysis, as some papers may score); Dice and IoU pooled over all pixels at the FIXED threshold 0.5 (bin 1000 of 2000;
threshold declared before computing; validation-tuned thresholds are a later step). Arms and blend weights as posh_table.py.
-> results/posh/POSH_METRICS.md"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_pbr import WS  # noqa: E402
from seg_infer_v6 import ap_from_hist  # noqa: E402
from posh_table import SETS, LES, R, get, J  # noqa: E402
T = 1000


def metrics(h):
    pos, neg = h[:, 0], h[:, 1]; P, Nn = pos.sum(0), neg.sum(0)
    tp = P[T:].sum(); fp = Nn[T:].sum(); fn = P[:T].sum()
    has = pos.sum(1) > 0; per = np.mean([ap_from_hist(a, b) for a, b in zip(pos[has], neg[has])]) if has.any() else np.nan
    return 100 * ap_from_hist(P, Nn), 100 * per, 100 * 2 * tp / max(2 * tp + fp + fn, 1), 100 * tp / max(tp + fp + fn, 1), int(has.sum())


def main():
    md = ['# PoSh-Net: AUPR, per-image AUPR, Dice, IoU (%)', '',
          'AUPR = pooled over all test images (headline). AUPR/img = mean per-image AUPR over images containing the lesion (sensitivity).',
          'Dice / IoU = pooled pixels at fixed threshold 0.5. Ctrl = SegFormer control, PBR = PBR-Net, PoSh = PoSh-Net.', '',
          '| Dataset | Lesion | n img with lesion | AUPR Ctrl / PBR / **PoSh** | AUPR/img Ctrl / PBR / **PoSh** | Dice Ctrl / PBR / **PoSh** | IoU Ctrl / PBR / **PoSh** |',
          '|---|---|---|---|---|---|---|']
    for name, files, (ac, ap_, as_), les in SETS:
        if not all(os.path.exists(f) for f in files): continue
        for c in les:
            M = {}
            if ac: M['c'] = metrics(get(files, ac, c, 0))
            if ap_: M['p'] = metrics(get(files, ap_, c, J if (c == 0 or ap_ == 'pbroff') else 0))
            M['s'] = metrics(get(files, as_, c, J))
            col = lambda i: ' / '.join((f"{M[k][i]:.1f}" if k in M else '-') if k != 's' else f"**{M[k][i]:.1f}**" for k in ('c', 'p', 's'))
            md.append(f"| {name} | {LES[c]} | {M['s'][4]} | {col(0)} | {col(1)} | {col(2)} | {col(3)} |"); print(md[-1], flush=True)
    open(f'{R}/posh/POSH_METRICS.md', 'w').write('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
