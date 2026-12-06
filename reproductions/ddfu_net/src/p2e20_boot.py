"""P2-E20 comparison (pre-registered): PoSh-Net vs the DDFU-Net reimplementation, paired image bootstrap (2000, seed 0) on
per-image AUPR (images containing the lesion), native protocol, same test images. Secondary: paired bootstrap on pooled AUPR.
PoSh-Net = the P2-E18 pick (ensemble) and the 3-seed reference row. Usage: p2e20_boot.py ds ddfu_tag  (ds idrid|ddr, tag s0|s012)."""
import json, os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code')
from seg_infer_v6 import ap_from_hist  # noqa: E402
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; LES = ['MA', 'HE', 'EX', 'SE']; J = 2   # WS.index(0.5) (P2-E18)
SETS = {'idrid': ('idridoff', f'{R}/off/hist_idridoff_s0_latest.npz', 'saoff'), 'ddr': ('ddr', f'{R}/sa/hist_ddr_s0_latest.npz', 'ddrsa@3')}


def per_img(h):   # (n, 2, 2000) -> per-image AP (nan if no positive pixel)
    return np.array([100 * ap_from_hist(a, b) if a.sum() > 0 else np.nan for a, b in zip(h[:, 0], h[:, 1])])


def pooled(h, ii): return 100 * ap_from_hist(h[ii, 0].sum(0), h[ii, 1].sum(0))


def main(ds, tag):
    # idrid_rs (P2-E20e): same 27 official test images as idrid; the file-order assert below checks it
    key, fp, ref = SETS[ds.replace('_rs', '')]; z = np.load(fp); d = np.load(f'{R}/ddfu/hist_{ds}_{tag}_test.npz'); pick = json.load(open(f'{R}/posh/P2E18_PICK.json'))[key]
    from train_pbr import WS  # noqa: E402
    assert WS.index(0.5) == J and list(z['files']) == list(d['files']), 'image order / weight index mismatch'
    n = len(d['files']); rng = np.random.default_rng(0); idx = [rng.integers(0, n, n) for _ in range(2000)]; out = {}
    md = [f'# P2-E20 {ds}: PoSh-Net vs DDFU-Net reimplementation ({tag}), native, test (* = 95% CI excludes 0)', '',
          '| Lesion | PoSh row | per-image AUPR PoSh | DDFU | diff [95% CI] | pooled AUPR PoSh | DDFU | diff [95% CI] |', '|---|---|---|---|---|---|---|---|']
    for c, L in enumerate(LES):
        hd = d['hnat'][:, c]
        for name, k in (('ensemble (P2-E18)', pick[L]['key']), ('3-seed', ref)):
            hp = z[k][:, c, J]
            assert (hp[:, 0].sum(1) == hd[:, 0].sum(1)).all(), f'{L}: positive pixel counts differ between PoSh and DDFU histograms'
            ap, ad = per_img(hp), per_img(hd); has = ~np.isnan(ap); dd = []
            for ii in idx:
                m = has[ii]; dd.append(np.mean(ap[ii][m]) - np.mean(ad[ii][m]))
            lo, hi = np.percentile(dd, [2.5, 97.5]); dp = [pooled(hp, ii) - pooled(hd, ii) for ii in idx]; plo, phi = np.percentile(dp, [2.5, 97.5])
            A, D, PA, PD = ap[has].mean(), ad[has].mean(), pooled(hp, slice(None)), pooled(hd, slice(None))
            out[f'{L}_{name}'] = dict(key=k, n_img=int(has.sum()), img=[A, D, A - D, lo, hi], pooled=[PA, PD, PA - PD, plo, phi])
            s = lambda a, b: ' *' if a > 0 or b < 0 else ''
            md.append(f'| {L} | {name} | {A:.1f} | {D:.1f} | {A - D:+.1f} [{lo:+.1f}, {hi:+.1f}]{s(lo, hi)} | {PA:.1f} | {PD:.1f} | '
                      f'{PA - PD:+.1f} [{plo:+.1f}, {phi:+.1f}]{s(plo, phi)} |')
    json.dump(out, open(f'{R}/ddfu/P2E20_boot_{ds}_{tag}.json', 'w'), indent=1, default=float)
    open(f'{R}/ddfu/P2E20_boot_{ds}_{tag}.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); main(sys.argv[1], sys.argv[2])
