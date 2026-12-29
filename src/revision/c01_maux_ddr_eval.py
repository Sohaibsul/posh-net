"""C01/C11 MAUX sensitivity (PREREGISTRATION.md): DDR test, all-relevant-loss masking arm (rev3maux_<arm>, 3 seeds averaged) - the same arm
under the historical segmentation-only policy (both: ddrsa@3; pt: rev2ddrpt@3; sh: rev2ddrsh@3), and MAUX - Control (rev2ddrctl@3, w 0).
Pooled AUPR per lesion over 225 DDR test images, blend w index J, paired image bootstrap 2000 seed 0. Scored once. usage: c01_maux_ddr_eval.py both|pt|sh"""
import sys, json, numpy as np
sys.path.insert(0, '.'); import stats_families as SF
arm = sys.argv[1]; R = SF.R; NEW = SF.NEW; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
MX = [f'{OUT}/eval/hist_ddr.npz']; HIST = {'both': ([f'{R}/sa/hist_ddr_s0_latest.npz'], 'ddrsa@3'), 'pt': ([f'{NEW}/hist_ddr_s0_latest.npz'], 'rev2ddrpt@3'), 'sh': ([f'{NEW}/hist_ddr_s0_latest.npz'], 'rev2ddrsh@3')}[arm]
CT = [f'{NEW}/hist_ddr_s0_latest.npz']
fm, fh, fc = SF.files_of(MX), SF.files_of(HIST[0]), SF.files_of(CT); assert list(fm) == list(fh) == list(fc), 'image order mismatch'
J = SF.J; LES = ['MA', 'HE', 'EX', 'SE']; rng = np.random.default_rng(0); n = len(fm); B = [rng.integers(0, n, n) for _ in range(2000)]; res = {'n': n, 'arm': arm}
for c in range(4):
    hm = SF.get(MX, f'rev3maux_{arm}', c, J); hh = SF.get(HIST[0], HIST[1], c, J); hc = SF.get(CT, 'rev2ddrctl@3', c, 0)
    a = dict(maux=SF.ap(hm), historical=SF.ap(hh), control=SF.ap(hc))
    for nm, (x, y) in {'maux-historical': (hm, hh), 'maux-control': (hm, hc), 'historical-control': (hh, hc)}.items():
        d = np.array([SF.ap(x[ii]) - SF.ap(y[ii]) for ii in B]); a[nm] = [SF.ap(x) - SF.ap(y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res[LES[c]] = a; print('MAUXRES', arm, LES[c], {k: (round(v, 1) if isinstance(v, float) else [round(t, 1) for t in v]) for k, v in a.items()}, flush=True)
json.dump(res, open(f'{OUT}/C01_MAUX_{arm.upper()}_DDR_TEST.json', 'w'), indent=1)
