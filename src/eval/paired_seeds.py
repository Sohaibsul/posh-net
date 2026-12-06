"""Seed-averaged paired bootstrap (2026-10-22): average single-model effect of the PBR head over the 3 seeds. For each image resample,
pooled AUPR / IoU / Dice of the MA class are computed for every single model (control s0-s2, PBR s0-s2, PBR w chosen on each seed's own
validation) and the mean over seeds of (PBR - control) is recorded; same for PBR - B3. DDR test, 225 images, 2000 resamples.
Appends to CUA-Net-v7_novelty/stage_b/results/PAIRED_v7.txt and writes paired_seeds.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code')
from seg_infer_v6 import ap_from_hist  # noqa: E402
R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/results'; R6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/results'


def w_of(tag):
    d = json.load(open(os.path.join(R7, f'{tag}_ddr_valid_wgrid.json'))); return max(d, key=lambda k: (d[k]['MA_aupr'], -float(k)))


def stats(z, ix, c=0):
    t = z['cnt'][ix, c].sum(0); return np.array([ap_from_hist(z['pos'][ix, c].sum(0), z['neg'][ix, c].sum(0)), t[0] / max(t[0] + t[1] + t[2], 1), 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)])


def main():
    L = lambda p: np.load(p)
    pbr = [L(os.path.join(R7, f'ma_pbr_s{s}_w{w_of(f"ma_pbr_s{s}")}_ddr_test.npz')) for s in range(3)]
    ctl = [L(os.path.join(R7, f'ma_control_s{s}_ddr_test.npz')) for s in range(3)]
    b3 = [L(os.path.join(R6, f'b3_ftfix_aug_hr_p512{x}_ddr_test.npz')) for x in ('', '_s1', '_s2')]
    N = len(pbr[0]['files']); assert all((z['files'] == pbr[0]['files']).all() for z in pbr + ctl + b3)
    full = np.arange(N); rng = np.random.default_rng(0); res, out = {}, ['Seed-averaged paired bootstrap, DDR test (225 images, 2000 resamples): mean over 3 seeds of the single-model difference, MA class, points']
    for nm, base in (('control', ctl), ('B3', b3)):
        d0 = np.mean([stats(p, full) - stats(b, full) for p, b in zip(pbr, base)], 0); D = []
        for _ in range(2000):
            ix = rng.integers(0, N, N); D.append(np.mean([stats(p, ix) - stats(b, ix) for p, b in zip(pbr, base)], 0))
        D = np.array(D); lo, hi = np.percentile(D, 2.5, 0), np.percentile(D, 97.5, 0); res[nm] = dict(delta=d0.tolist(), lo=lo.tolist(), hi=hi.tolist(), p_gt0=(D > 0).mean(0).tolist())
        out.append(f'  PBR - {nm}: ' + ' | '.join(f'MA {k} {100*d0[i]:+.1f} [{100*lo[i]:+.1f}, {100*hi[i]:+.1f}] P>0 {(D[:, i] > 0).mean():.3f}' for i, k in enumerate(('AUPR', 'IoU', 'Dice'))))
    txt = '\n'.join(out); print(txt); open(os.path.join(R7, 'PAIRED_v7.txt'), 'a').write(txt + '\n'); json.dump(res, open(os.path.join(R7, 'paired_seeds.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
