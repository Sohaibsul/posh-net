"""C15 (PREREGISTRATION.md, no-detach arm): DDR test, PoSh-Net (ddrsa@3, detached towers) - ND (towers without stop-gradient), pooled AUPR per
lesion over 225 DDR test images (ND = rev3nd, seeds 0-2 averaged), at the fixed blend w 0.5 and for the segmentation output alone (w 0); paired image bootstrap 2000 seed 0
(same helpers as stats_families.py / c06_eval.py). Scored once."""
import sys, json, numpy as np
sys.path.insert(0, '.'); import stats_families as SF
R = SF.R; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
ND = [f'{OUT}/eval/hist_ddr.npz']; SA = [f'{R}/sa/hist_ddr_s0_latest.npz']
fn, fs = SF.files_of(ND), SF.files_of(SA); assert list(fn) == list(fs), 'image order mismatch'
LES = ['MA', 'HE', 'EX', 'SE']; rng = np.random.default_rng(0); n = len(fn); B = [rng.integers(0, n, n) for _ in range(2000)]; res = {}
for c in range(4):
    a = {}
    for tag, j in (('blend', SF.J), ('seg', 0)):
        hn = SF.get(ND, 'rev3nd', c, j); hs = SF.get(SA, 'ddrsa@3', c, j)
        d = np.array([SF.ap(hs[ii]) - SF.ap(hn[ii]) for ii in B])
        a[tag] = dict(posh=SF.ap(hs), nd=SF.ap(hn), posh_minus_nd=[SF.ap(hs) - SF.ap(hn), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    res[LES[c]] = a; print('C15RES', LES[c], json.dumps({t: {k: (round(v, 1) if isinstance(v, float) else [round(x, 1) for x in v]) for k, v in d_.items()} for t, d_ in a.items()}), flush=True)
json.dump(res, open(f'{OUT}/C15_ND_DDR_TEST.json', 'w'), indent=1)
