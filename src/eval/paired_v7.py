"""Paired bootstrap between two Stage B result files (eval_seg_v6 / eval_pbr npz format, same DDR images): resample images, recompute
pooled AUPR (from per-image histograms) and pooled IoU / Dice at 0.5 for both, report delta [95% CI] and P(delta > 0) per lesion.
usage: paired_v7.py <base.npz> <other.npz> [label]   (prints and appends to CUA-Net-v7_novelty/stage_b/results/PAIRED_v7.txt)"""
import os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code')
from seg_infer_v6 import ap_from_hist  # noqa: E402
CL = ['MA', 'HE', 'EX', 'SE']; B = 2000


def stats(z, ix):
    ap = np.array([ap_from_hist(z['pos'][ix, c].sum(0), z['neg'][ix, c].sum(0)) for c in range(4)]); t = z['cnt'][ix].sum(0)
    return ap, t[:, 0] / np.maximum(t[:, 0] + t[:, 1] + t[:, 2], 1), 2 * t[:, 0] / np.maximum(2 * t[:, 0] + t[:, 1] + t[:, 2], 1)


def main():
    a, b = np.load(sys.argv[1]), np.load(sys.argv[2]); lab = sys.argv[3] if len(sys.argv) > 3 else ''
    assert (a['files'] == b['files']).all(); N = len(a['files']); rng = np.random.default_rng(0); full = np.arange(N)
    s0, s1 = stats(a, full), stats(b, full); D = [[], [], []]
    for _ in range(B):
        ix = rng.integers(0, N, N); x, y = stats(a, ix), stats(b, ix)
        for k in range(3): D[k].append(y[k] - x[k])
    D = [np.array(d) for d in D]
    out = [f'{lab}: {os.path.basename(sys.argv[2])} vs base {os.path.basename(sys.argv[1])} ({N} images, {B} paired image resamples; points)']
    for k, nm in enumerate(('AUPR', 'IoU@0.5 (pooled)', 'Dice@0.5 (pooled)')):
        out.append(f'  {nm}: ' + ' | '.join(f'{c} {100*s0[k][i]:.1f} -> {100*s1[k][i]:.1f} ({100*(s1[k][i]-s0[k][i]):+.1f} [{100*np.nanpercentile(D[k][:, i], 2.5):+.1f}, {100*np.nanpercentile(D[k][:, i], 97.5):+.1f}] P>0 {(D[k][:, i] > 0).mean():.3f})' for i, c in enumerate(CL)))
    txt = '\n'.join(out); print(txt)
    open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/results/PAIRED_v7.txt', 'a').write(txt + '\n')


if __name__ == '__main__':
    main()
