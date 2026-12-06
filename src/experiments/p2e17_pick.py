"""P2-E17 (protocol_log 2026-12-01). Pick (input scale, w) for the DDR per-image MA row on DDR VALIDATION only; then (--test) report
the chosen candidate on the DDR test once, next to the current ddrsa@3 w0.5. Per-image AUPR = mean over images containing MA."""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_pbr import WS  # noqa: E402
from seg_infer_v6 import ap_from_hist  # noqa: E402
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/sa'; KEYS = ['ddrsa@3', 'ddrsa@3^0.75', 'ddrsa@3^ms']; J = WS.index(0.5)


def per_img(h):
    pos, neg = h[:, 0], h[:, 1]; has = pos.sum(1) > 0
    return 100 * np.mean([ap_from_hist(a, b) for a, b in zip(pos[has], neg[has])]), has


def pooled(h, ii=slice(None)):
    return 100 * ap_from_hist(h[ii, 0].sum(0), h[ii, 1].sum(0))


if '--test' not in sys.argv:
    z = np.load(f'{R}/hist_ddr_s0_latest_valid.npz'); best = None; L = []
    for si, k in enumerate(KEYS):                                   # order = tie rule: smaller scale first, then w closest to 0.5
        for j in sorted(range(len(WS)), key=lambda j: abs(WS[j] - 0.5)):
            v, has = per_img(z[k][:, 0, j]); L.append(f'{k} w{WS[j]}: per-img {v:.2f} pooled {pooled(z[k][:, 0, j]):.2f} (n {has.sum()})')
            if best is None or v > best[0] + 1e-9: best = (v, k, j)
    print('\n'.join(L)); print('PICK', best[1], best[2], f'{best[0]:.2f}')
    open(f'{R}/P2E17_PICK.txt', 'w').write(f'{best[1]} {best[2]}\n')
else:
    k, j = open(f'{R}/P2E17_PICK.txt').read().split(); j = int(j); z = np.load(f'{R}/hist_ddr_s0_latest.npz')
    hc, hn = z['ddrsa@3'][:, 0, J], z[k][:, 0, j]; vc, has = per_img(hc); vn, _ = per_img(hn)
    rng = np.random.default_rng(0); idx = np.where(has)[0]; d = []
    for _ in range(2000):
        ii = rng.choice(idx, len(idx)); pi = lambda h: np.mean([ap_from_hist(h[i, 0], h[i, 1]) for i in ii]); d.append(100 * (pi(hn) - pi(hc)))
    lo, hi = np.percentile(d, [2.5, 97.5])
    out = (f'# P2-E17 DDR test, MA (chosen on validation: {k} w {WS[j]})\n\n| | per-image AUPR | pooled AUPR |\n|---|---|---|\n'
           f'| ddrsa@3 w0.5 (P2-E15c) | {vc:.1f} | {pooled(hc):.1f} |\n| chosen | **{vn:.1f}** | {pooled(hn):.1f} |\n\n'
           f'per-image difference {vn - vc:+.1f} [{lo:+.1f}, {hi:+.1f}] (bootstrap over MA images, 2000, seed 0). DDFU-Net reports 42.49.\n')
    os.makedirs(f'{R}/../posh', exist_ok=True); open(f'{R}/../posh/P2E17.md', 'w').write(out); print(out)
