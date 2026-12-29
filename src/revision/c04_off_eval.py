"""C03/C04 official split (Addendum 1): IDRiD official test (27 images), Point (rev3offpt_s0-2) and Shape (rev3offsh_s0-2) 3-seed arms,
blend w 0.5, vs Control (rev2offctl, seg output) and Both (saoff, w 0.5); pooled AP, paired image bootstrap 2000 seed 0. Scored once."""
import sys, json, numpy as np
sys.path.insert(0, '.'); import stats_families as SF
R = SF.R; NEW = SF.NEW; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
A = [f'{OUT}/eval/hist_idridoff.npz']; C = [f'{NEW}/hist_idridoff_s0_latest.npz']; B = [f'{R}/off/hist_idridoff_s0_latest.npz']
assert list(SF.files_of(A)) == list(SF.files_of(C)) == list(SF.files_of(B)), 'image order mismatch'
J = SF.J; LES = ['MA', 'HE', 'EX', 'SE']; rng = np.random.default_rng(0); n = len(SF.files_of(A)); BS = [rng.integers(0, n, n) for _ in range(2000)]; res = {}
def diff(x, y):
    d = np.array([SF.ap(x[ii]) - SF.ap(y[ii]) for ii in BS]); return [SF.ap(x) - SF.ap(y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
for c in range(4):
    pt = SF.get(A, 'rev3offpt', c, J); sh = SF.get(A, 'rev3offsh', c, J); ct = SF.get(C, 'rev2offctl', c, 0); bo = SF.get(B, 'saoff', c, J)
    a = dict(control=SF.ap(ct), point=SF.ap(pt), shape=SF.ap(sh), both=SF.ap(bo), point_minus_control=diff(pt, ct), shape_minus_control=diff(sh, ct), both_minus_point=diff(bo, pt), both_minus_shape=diff(bo, sh))
    res[LES[c]] = a; print('C04RES', LES[c], {k: (round(v, 1) if isinstance(v, float) else [round(t, 1) for t in v]) for k, v in a.items()}, flush=True)
json.dump(res, open(f'{OUT}/C04_OFFICIAL_IDRID_TEST.json', 'w'), indent=1)
