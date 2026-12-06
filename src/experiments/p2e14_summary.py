"""P2-E14 summary (protocol_log 2026-11-30): saoffddr (DDR-pretrained size-aware model, fine-tuned on the IDRiD official split) vs
saoff (same recipe, ADE20K init) and pbroff (Paper 2 PBR-Net), on the 27 official test images, AUPR at w 0.5 (MA render blend, HE/EX/SE
SDR blend), paired image bootstrap (2000, seed 0). Adoption per lesion is decided on the 10-image VALIDATION split only (mean over the
3 seeds of the epoch-30 validation AUPR at w 0.5, from history.json); the test numbers are reported, never used for choosing."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_pbr import WS  # noqa: E402  (also puts seg_infer_v6 on the path)
from seg_infer_v6 import ap_from_hist  # noqa: E402
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; LES = ['MA', 'HE', 'EX', 'SE']; J = WS.index(0.5)


def val_mean(arm):
    v = []
    for s in range(3):
        h = json.load(open(f'{N}/runs/{arm}_s{s}/history.json')); v.append([h[-1]['val_aupr'][c][J] for c in range(4)])
    return np.mean(v, 0)


def main():
    z = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz'); rng = np.random.default_rng(0)
    H = {a: z[a][:, :, J] for a in ('pbroff', 'saoff', 'saoffddr')}; n = H['saoff'].shape[0]
    idx = [rng.integers(0, n, n) for _ in range(2000)]
    ap = lambda h, c, ii=slice(None): ap_from_hist(h[ii, c, 0].sum(0), h[ii, c, 1].sum(0))
    vs, vd = val_mean('saoff'), val_mean('saoffddr'); out = {}
    print('P2-E14 official test (27), AUPR % at w 0.5; validation (10) decides adoption')
    for c, L in enumerate(LES):
        r = {a: 100 * ap(H[a], c) for a in H}
        for base in ('saoff', 'pbroff'):
            d = [100 * (ap(H['saoffddr'], c, i) - ap(H[base], c, i)) for i in idx]; r[f'd_{base}'] = [r['saoffddr'] - r[base], *np.percentile(d, [2.5, 97.5])]
        r['val_saoff'], r['val_saoffddr'] = 100 * vs[c], 100 * vd[c]; r['adopt'] = bool(vd[c] > vs[c]); out[L] = r
        print(f"{L}: pbroff {r['pbroff']:.1f} saoff {r['saoff']:.1f} saoffddr {r['saoffddr']:.1f} | vs saoff {r['d_saoff'][0]:+.1f} [{r['d_saoff'][1]:+.1f},{r['d_saoff'][2]:+.1f}]"
              f" | vs pbroff {r['d_pbroff'][0]:+.1f} [{r['d_pbroff'][1]:+.1f},{r['d_pbroff'][2]:+.1f}] | val {r['val_saoff']:.1f} -> {r['val_saoffddr']:.1f} adopt {r['adopt']}")
    json.dump(out, open(f'{N}/results/off/P2-E14_summary.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
