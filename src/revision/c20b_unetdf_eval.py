"""C20b (PREREGISTRATION.md Addendum 2026-12-28, exploratory; detach_feat, second backbone): IDRiD CV, U-Net/EfficientNet-B0 Both (towers, blend w 0.5) - Control (seg output),
pooled AUPR per lesion over all 81 CV test images, paired image bootstrap 2000 seed 0 (same helpers as stats_families.py / c06_eval.py).
SegFormer Both - Control on the same images is printed for reference only. Portability check, not part of F18/F14. Scored once."""
import sys, json, numpy as np
sys.path.insert(0, '.'); import stats_families as SF
R = SF.R; NEW = SF.NEW; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
UN = [f'{OUT}/eval/hist_idrid_f{k}.npz' for k in range(5)]; SA = [f'{R}/sa/hist_idrid_f{k}_s0_latest.npz' for k in range(5)]; CT = [f'{NEW}/hist_idrid_f{k}_s0_latest.npz' for k in range(5)]
fu, fs, fc = SF.files_of(UN), SF.files_of(SA), SF.files_of(CT); assert list(fu) == list(fs) == list(fc), 'image order mismatch'
J = SF.J; LES = ['MA', 'HE', 'EX', 'SE']; rng = np.random.default_rng(0); n = len(fu); B = [rng.integers(0, n, n) for _ in range(2000)]; res = {}
def diff(x, y):
    d = np.array([SF.ap(x[ii]) - SF.ap(y[ii]) for ii in B]); return [SF.ap(x) - SF.ap(y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
for c in range(4):
    ub = SF.get(UN, 'rev3unet_bothdf', c, J); uc = SF.get(UN, 'rev3unet_ctl', c, 0); sb = SF.get(SA, 'sa', c, J); sc = SF.get(CT, 'rev2ctl', c, 0)
    a = dict(unet_both=SF.ap(ub), unet_ctl=SF.ap(uc), unet_both_minus_ctl=diff(ub, uc), segformer_both=SF.ap(sb), segformer_ctl=SF.ap(sc), segformer_both_minus_ctl=diff(sb, sc))
    res[LES[c]] = a; print('C20BRES', LES[c], {k: (round(v, 1) if isinstance(v, float) else [round(t, 1) for t in v]) for k, v in a.items()}, flush=True)
json.dump(res, open(f'{OUT}/C20B_UNETDF_IDRID_CV.json', 'w'), indent=1)
