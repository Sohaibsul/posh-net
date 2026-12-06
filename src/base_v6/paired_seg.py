"""Paired bootstrap between Stage B models on the same DDR images: resample images, recompute pooled AUPR for both models from the
saved per-image score histograms (eval_seg_v6.py *.npz), report delta [95% CI] and P(delta > 0). CPU only.
usage: paired_seg.py --base b0_v5s1 --others b1_ftfix_p320 b2_ftfix_aug_p512 ... [--split test]"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from seg_infer_v6 import ap_from_hist  # noqa: E402
R = os.path.join(HERE, '..', 'results'); CL = ['MA', 'HE', 'EX', 'SE']
ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--others', nargs='+', required=True); ap.add_argument('--split', default='test'); ap.add_argument('--B', type=int, default=2000)
a = ap.parse_args()
load = lambda n: np.load(os.path.join(R, f'{n}_ddr_{a.split}.npz'))
def scores(z, ix): return np.array([ap_from_hist(z['pos'][ix, c].sum(0), z['neg'][ix, c].sum(0)) for c in range(4)])
base = load(a.base); N = len(base['files']); rng = np.random.default_rng(0); boots = [rng.integers(0, N, N) for _ in range(a.B)]; full = np.arange(N)
out = [f'paired bootstrap ({a.B} image resamples), DDR {a.split}, base = {a.base}; delta in AUPR points (other - base)']
b0 = scores(base, full); bb = np.array([scores(base, ix) for ix in boots])
for o in a.others:
    z = load(o); assert (z['files'] == base['files']).all(); s0 = scores(z, full); sb = np.array([scores(z, ix) for ix in boots]); d = sb - bb
    row = [f'{o}: mAUPR {100*np.nanmean(b0):.1f} -> {100*np.nanmean(s0):.1f}  delta {100*(np.nanmean(s0)-np.nanmean(b0)):+.1f} [{100*np.percentile(np.nanmean(d,1),2.5):+.1f}, {100*np.percentile(np.nanmean(d,1),97.5):+.1f}] P>0 {(np.nanmean(d,1)>0).mean():.3f}']
    row += [f'    {c}: {100*b0[i]:.1f} -> {100*s0[i]:.1f} delta {100*(s0[i]-b0[i]):+.1f} [{100*np.nanpercentile(d[:,i],2.5):+.1f}, {100*np.nanpercentile(d[:,i],97.5):+.1f}] P>0 {(d[:,i]>0).mean():.3f}' for i, c in enumerate(CL)]
    out += row
txt = '\n'.join(out); print(txt); open(os.path.join(R, f'paired_{a.base}_{a.split}.txt'), 'w').write(txt + '\n')
