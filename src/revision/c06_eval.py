"""C06 (PREREGISTRATION.md, PIX2 arm): IDRiD CV, Both (PoSh-Net, sa) - PIX2 (ordinary second pixel head, 50:50 blend) and PIX2 - Control,
pooled AUPR per lesion over all 81 CV test images, paired image bootstrap 2000 seed 0 (same helpers as stats_families.py). Scored once."""
import sys, json, numpy as np
sys.path.insert(0, '.'); import stats_families as SF
R = SF.R; NEW = SF.NEW; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
PIX = [f'{OUT}/eval/hist_idrid_f{k}.npz' for k in range(5)]; SA = [f'{R}/sa/hist_idrid_f{k}_s0_latest.npz' for k in range(5)]; CT = [f'{NEW}/hist_idrid_f{k}_s0_latest.npz' for k in range(5)]
fp, fs, fc = SF.files_of(PIX), SF.files_of(SA), SF.files_of(CT); assert list(fp) == list(fs) == list(fc), 'image order mismatch'
J = SF.J; LES = ['MA', 'HE', 'EX', 'SE']; rng = np.random.default_rng(0); n = len(fp); B = [rng.integers(0, n, n) for _ in range(2000)]; res = {}
for c in range(4):
    hp = SF.get(PIX, 'rev3pix2', c, J); hs = SF.get(SA, 'sa', c, J); hc = SF.get(CT, 'rev2ctl', c, 0)
    a = dict(pix2=SF.ap(hp), posh=SF.ap(hs), control=SF.ap(hc))
    for nm, (x, y) in {'posh-pix2': (hs, hp), 'pix2-control': (hp, hc)}.items():
        d = np.array([SF.ap(x[ii]) - SF.ap(y[ii]) for ii in B]); a[nm] = [SF.ap(x) - SF.ap(y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res[LES[c]] = a; print(LES[c], {k: (round(v, 1) if isinstance(v, float) else [round(t, 1) for t in v]) for k, v in a.items()}, flush=True)
json.dump(res, open(f'{OUT}/C06_IDRID_CV.json', 'w'), indent=1)
