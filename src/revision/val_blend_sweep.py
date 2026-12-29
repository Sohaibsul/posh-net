"""REV-P2 L0 / C15 validation blend sweep from training-time validation logs (history.json, final epoch 30, val_sa: MA rendered and scored
at native resolution, HE/EX/SE at input scale, no flips). No test data. Rows: arm x dataset x seed/fold x lesion x w in (0, .25, .5, .75, 1).
Shared training effect = Both(w0) - Control(w0); blending effect = Both(w0.5) - Both(w0)."""
import json, csv, os, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; OUT = f'{N}/revision_p2_1226/results'; LES = ['MA', 'HE', 'EX', 'SE']; WS = [0, 0.25, 0.5, 0.75, 1]
G = {('IDRiD CV', a): [f'{r}_f{k}_s0' for k in range(5)] for a, r in (('Control', 'rev2ctl'), ('Point', 'rev2pt'), ('Shape', 'rev2sh'), ('Both', 'sa'))}
G.update({('DDR', a): [f'{r}_s{s}' for s in range(3)] for a, r in (('Control', 'rev2ddrctl'), ('Point', 'rev2ddrpt'), ('Shape', 'rev2ddrsh'), ('Both', 'ddrsa'))})
G.update({('IDRiD official', a): [f'{r}_s{s}' for s in range(3)] for a, r in (('Control', 'rev2offctl'), ('Both', 'saoff'), ('Both, SE focus', 'saoffse'))})
rows = []; S = {}
for (ds, arm), runs in G.items():
    for r in runs:
        h = json.load(open(f'{N}/runs/{r}/history.json')); last = [e for e in h if 'val_aupr' in e][-1]; assert last['epoch'] == 30, r
        for c, L in enumerate(LES):
            v = last['val_aupr'][c]
            for j, w in enumerate(WS): rows.append(dict(dataset=ds, arm=arm, run=r, epoch=last['epoch'], lesion=L, w=w, val_ap=v[j]))
            S[(ds, arm, r, L)] = v
with open(f'{OUT}/val_blend_sweep.csv', 'w', newline='') as fh: w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
print('dataset/lesion: mean over runs, val AP x100 at w=0 .. 1  | shared effect Both(w0)-Control(w0) | blend effect Both(.5)-Both(0)')
for ds in ('IDRiD CV', 'DDR', 'IDRiD official'):
    for L in LES:
        def m(arm, j): return 100 * np.nanmean([S[(ds, arm, r, L)][j] for r in G[(ds, arm)]])
        line = f'{ds:14s} {L}: ' + ' '.join(f'{arm[:4]}[' + ','.join(f'{m(arm, j):.1f}' for j in range(5)) + ']' for arm in [a for (d, a) in G if d == ds])
        print(line, f'| shared {m("Both", 0) - m("Control", 0):+.1f} | blend {m("Both", 2) - m("Both", 0):+.1f}')
