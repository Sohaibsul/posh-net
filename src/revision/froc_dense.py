"""REV-P2 dense lesion-level evaluation from saved native prediction maps (preds/<set>/<cohort>). Per lesion: 8-connected components of
the reference and of the thresholded score (score >= t, t in 0.05..0.95 step 0.025 = 37 thresholds). Rules: (a) any-overlap (original rule:
a reference component is detected if any predicted pixel overlaps it; predicted components without overlap = FP); (b) one-to-one: greedy
matching by IoU >= 0.1, each predicted component matches at most one reference (unmatched predictions = FP). Sensitivity is lesion-weighted
(pooled over images). FROC sensitivity at FP/image in {0.125, 0.25, 0.5, 1, 2, 4, 8, 16} by linear interpolation; values outside the observed
FP range are reported as NA (no extrapolation). At t = 0.5 also: count MAE per image, median area ratio (matched pairs, any-overlap),
boundary F1 (2 native px), HD95 (per image with both masks non-empty, mean), and sensitivity by reference area tertile with cut points from
the TRAINING reference masks of the same dataset (input caches, scaled to native area)."""
import os, sys, json, glob, numpy as np, csv
from scipy import ndimage as ndi
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'; LES = ['MA', 'HE', 'EX', 'SE']; TS = np.round(np.arange(0.05, 0.951, 0.025), 3); RATES = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]
EIGHT = np.ones((3, 3))
def gt_of(cohort, f):
    sys.path.insert(0, f'{R}/code'); from save_preds import cohort as C
    for ff, ps, pn in C(cohort):
        if ff == f: z = np.load(pn); Cc, H, W = z['shape']; return np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(Cc, H, W)
def bf1(a, b, tol=2):
    ea = a ^ ndi.binary_erosion(a); eb = b ^ ndi.binary_erosion(b)
    if not ea.any() or not eb.any(): return np.nan
    da = ndi.distance_transform_edt(~ea); db = ndi.distance_transform_edt(~eb); p = (da[eb] <= tol).mean(); r = (db[ea] <= tol).mean(); return 2 * p * r / max(p + r, 1e-9)
def hd95(a, b):
    if not a.any() or not b.any(): return np.nan
    ea = a ^ ndi.binary_erosion(a); eb = b ^ ndi.binary_erosion(b); da = ndi.distance_transform_edt(~ea); db = ndi.distance_transform_edt(~eb)
    return float(np.percentile(np.concatenate([da[eb], db[ea]]), 95))
def run(pset, cohort, branch='blend', cuts=None):
    files = sorted(f for f in os.listdir(f'{R}/preds/{pset}/{cohort}') if f.endswith('.npz') and '.tmp' not in f); acc = {}
    for c, L in enumerate(LES):
        acc[L] = dict(any_tp=np.zeros(len(TS)), one_tp=np.zeros(len(TS)), any_fp=np.zeros(len(TS)), one_fp=np.zeros(len(TS)), nref=0, cnt_err=[], ratio=[], bf=[], hd=[], terc=np.zeros((3, 2)))
    for f in files:
        z = np.load(f'{R}/preds/{pset}/{cohort}/{f}'); gt = gt_of(cohort, f); seg = z['seg'].astype(np.float32); ren = z['render'].astype(np.float32)
        for c, L in enumerate(LES):
            p = seg[c] if branch == 'seg' else (0.5 * seg[c] + 0.5 * ren[c]); g = gt[c]; lg, ng = ndi.label(g, EIGHT); a = acc[L]; a['nref'] += ng
            areas = np.bincount(lg.ravel())[1:] if ng else np.zeros(0)
            for j, t in enumerate(TS):
                pr = p >= t; lp, npd = ndi.label(pr, EIGHT)
                hit = np.unique(lg[pr & (lg > 0)]); a['any_tp'][j] += len(hit); a['any_fp'][j] += npd - len(np.unique(lp[g & (lp > 0)]))
                if ng and npd:   # one-to-one greedy by IoU >= 0.1
                    pairs = {}
                    for gi, pi in zip(lg[(lg > 0) & (lp > 0)], lp[(lg > 0) & (lp > 0)]): pairs[(gi, pi)] = pairs.get((gi, pi), 0) + 1
                    pa = np.bincount(lp.ravel()); ga = np.bincount(lg.ravel()); cand = sorted(((inter / (ga[gi] + pa[pi] - inter), gi, pi) for (gi, pi), inter in pairs.items()), reverse=True)
                    ug, up = set(), set()
                    for iou, gi, pi in cand:
                        if iou >= 0.1 and gi not in ug and pi not in up: ug.add(gi); up.add(pi)
                    a['one_tp'][j] += len(ug); a['one_fp'][j] += npd - len(up)
                else: a['one_fp'][j] += npd
                if abs(t - 0.5) < 1e-6:
                    a['cnt_err'].append(abs(npd - ng))
                    for gi in hit:
                        cm = lg == gi; pcs = np.unique(lp[cm]); pcs = pcs[pcs > 0]; a['ratio'].append(np.isin(lp, pcs).sum() / cm.sum())
                    a['bf'].append(bf1(g, pr)); a['hd'].append(hd95(g, pr))
                    if cuts is not None and ng:
                        tb = np.digitize(areas, cuts[L]); det = np.isin(np.arange(1, ng + 1), hit)
                        for s_ in range(3): a['terc'][s_, 0] += det[tb == s_].sum(); a['terc'][s_, 1] += (tb == s_).sum()
    rows = []
    for L, a in acc.items():
        if a['nref'] == 0: continue
        for rule in ('any', 'one'):
            sens = a[f'{rule}_tp'] / a['nref']; fpi = a[f'{rule}_fp'] / len(files); o = np.argsort(fpi)
            at = {r: (float(np.interp(r, fpi[o], sens[o])) if fpi.min() <= r <= fpi.max() else None) for r in RATES}
            rows.append(dict(set=pset, cohort=cohort, branch=branch, lesion=L, rule=rule, n_images=len(files), n_ref_lesions=a['nref'], curve_fpi=list(map(float, fpi)), curve_sens=list(map(float, sens)),
                             sens_at=at, count_mae_0p5=float(np.mean(a['cnt_err'])), median_area_ratio_0p5=float(np.median(a['ratio'])) if a['ratio'] else None,
                             bf1_0p5=float(np.nanmean(a['bf'])), hd95_0p5=float(np.nanmean(a['hd'])), tertile_sens_0p5=[(float(x / y) if y else None, int(y)) for x, y in a['terc']]))
    return rows
def train_cuts(ds):
    from seg_infer_v6 import load_cached
    d = f'/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/ddr_seg_s0.58/train' if ds == 'ddr' else f'{N}/derived/idrid_cv/f0/s04/train'; s = (1 / 0.58) ** 2 if ds == 'ddr' else (1 / 0.4) ** 2
    ar = {L: [] for L in LES}
    for f in sorted(os.listdir(d)):
        if f.endswith('.npz') and '.tmp' not in f:
            _, m = load_cached(f'{d}/{f}')
            for c, L in enumerate(LES):
                lab, n = ndi.label(m[c], EIGHT)
                if n: ar[L] += list(np.bincount(lab.ravel())[1:] * s)
    return {L: list(np.quantile(v, [1 / 3, 2 / 3])) if v else [0, 0] for L, v in ar.items()}
if __name__ == '__main__':
    sys.path.insert(0, f'{N}/code/stage_b'); import eval_lg  # noqa
    jobs = json.loads(sys.argv[1]); out = []; cuts = {ds: train_cuts(ds) for ds in {j[2] for j in jobs}}
    for pset, cohort, ds, branch in jobs: out += run(pset, cohort, branch, cuts[ds]); print('done', pset, cohort, branch, flush=True)
    json.dump(dict(cuts=cuts, rows=out), open(f'{R}/results/froc_dense_{sys.argv[2]}.json', 'w')); print('FROCDONE')
