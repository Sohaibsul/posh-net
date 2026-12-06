"""Amendment 6/9: Dice threshold per lesion chosen on the IDRiD-only VALIDATION split (10 images of cache/idrid_only/SPLIT.txt), from the
per-image histograms of an eval_pbr.py run on the IDRiD train split; applied unchanged to the IDRiD test npz.
usage: thr_idrid_val.py <train-split npz> <test npz>"""
import sys, numpy as np
NB = 2000; GRID = np.round(np.arange(0.05, 0.951, 0.05), 2); CL = ['MA', 'HE', 'EX', 'SE']
VAL = open('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache/idrid_only/SPLIT.txt').read().split('valid:')[1].split()
VAL = {v.replace('.npz', '') for v in VAL}


def dice(pos, neg, t):
    b = int(round(t * NB)); tp, fp, fn = pos[b:].sum(), neg[b:].sum(), pos[:b].sum(); return 100 * 2 * tp / max(2 * tp + fp + fn, 1), 100 * tp / max(tp + fp + fn, 1)


v = np.load(sys.argv[1], allow_pickle=True); sel = np.array([str(f).rsplit('.', 1)[0] in VAL for f in v['files']]); assert sel.sum() == 10, sel.sum()
pv, nv = v['pos'][sel].sum(0).astype(float), v['neg'][sel].sum(0).astype(float); t_ = np.load(sys.argv[2], allow_pickle=True)
pt, nt = t_['pos'].sum(0).astype(float), t_['neg'].sum(0).astype(float); out = []
for c, nm in enumerate(CL):
    t = float(GRID[int(np.argmax([dice(pv[c], nv[c], g)[0] for g in GRID]))]); d, i = dice(pt[c], nt[c], t); out.append(f'{nm} t {t:.2f} Dice {d:.1f} IoU {i:.1f}')
print('THR ' + ' | '.join(out))
