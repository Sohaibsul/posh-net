"""REV-P2 DDR protocol audit (section 3). Frozen per-image native histograms (2000 bins, edges linspace(0,1,2001)) of Control (rev2ddrctl@3,
w 0), Point (rev2ddrpt@3, MA w .5), Shape (rev2ddrsh@3, HE/EX/SE w .5), PoSh-Net (ddrsa@3, w .5) and the DDFU-Net reimplementations (P2-E20 main,
fix128, dbl128; 3-seed softmax ensembles; native 'hnat' and 512-grid 'h512'). Rows: A pooled over all 225 test images; B pooled over the images
with an annotated lesion; C mean of per-image AP over the same images (no AP assigned to empty references). AP variants on identical histograms:
released (sum dRecall x precision), trapezoid (with (0,1) start point), 11-threshold (t = 0, .1, ..., 1 = bin edges, right-step area).
Exact AP from raw probabilities needs probability maps (not saved) -> not computed here. Paired image bootstrap 2000, seed 0."""
import json, numpy as np, csv
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
LES = ['MA', 'HE', 'EX', 'SE']
def load():
    a = np.load(f'{R}/review/P2/hist_ddr_s0_latest.npz'); b = np.load(f'{R}/sa/hist_ddr_s0_latest.npz'); files = a['files']; assert (b['files'] == files).all()
    M = {'Control': a['rev2ddrctl@3'][:, :, 0], 'Point': np.stack([a['rev2ddrpt@3'][:, 0, 2]] + [a['rev2ddrpt@3'][:, c, 0] for c in (1, 2, 3)], 1),
         'Shape': np.stack([a['rev2ddrsh@3'][:, 0, 0]] + [a['rev2ddrsh@3'][:, c, 2] for c in (1, 2, 3)], 1), 'PoSh-Net': b['ddrsa@3'][:, :, 2],
         'PoSh-Net seg branch (w0)': b['ddrsa@3'][:, :, 0], 'PoSh-Net render only (w1)': b['ddrsa@3'][:, :, 4]}
    for v, f in (('main', ''), ('fix128', '_fix128'), ('dbl128', '_dbl128')):
        d = np.load(f'{R}/ddfu/hist_ddr_s012{f}_test.npz'); assert (d['files'] == files).all(), v
        M[f'DDFU-Net reimpl. {v} (native)'] = d['hnat']; M[f'DDFU-Net reimpl. {v} (512 grid)'] = d['h512']
    return files, M
def ap_rel(p, n):
    tp = np.cumsum(p[::-1]); fp = np.cumsum(n[::-1]); P = p.sum()
    if P == 0: return np.nan
    pr = tp / np.maximum(tp + fp, 1); rc = tp / P; return float(np.sum(np.diff(np.concatenate([[0.0], rc])) * pr))
def ap_trap(p, n):
    tp = np.cumsum(p[::-1]); fp = np.cumsum(n[::-1]); P = p.sum()
    if P == 0: return np.nan
    pr = np.concatenate([[1.0], tp / np.maximum(tp + fp, 1)]); rc = np.concatenate([[0.0], tp / P]); return float(np.trapezoid(pr, rc))
def ap_11(p, n):
    P = p.sum()
    if P == 0: return np.nan
    s, prev = 0.0, 0.0
    for k in range(10, -1, -1):
        b = k * 200; tp = p[b:].sum(); fp = n[b:].sum(); rc, pr = tp / P, tp / max(tp + fp, 1); s += (rc - prev) * pr; prev = rc
    return float(s)
def pooled(H, idx, c, f=ap_rel): return f(H[idx, c, 0].sum(0), H[idx, c, 1].sum(0))
def perimg(H, idx, c): return float(np.nanmean([ap_rel(H[i, c, 0], H[i, c, 1]) for i in idx]))
def iou_dice(H, idx, c):
    p, n = H[idx, c, 0].sum(0), H[idx, c, 1].sum(0); tp = p[1000:].sum(); fn = p[:1000].sum(); fp = n[1000:].sum()
    return tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)
if __name__ == '__main__':
    files, M = load(); rows = []; boot = []
    for c, L in enumerate(LES):
        pos = np.where(M['Control'][:, c, 0].sum(1) > 0)[0]; allx = np.arange(len(files)); neg = np.setdiff1d(allx, pos)
        for name, H in M.items():
            hp = np.where(H[:, c, 0].sum(1) > 0)[0]
            same = len(hp) == len(pos) and (hp == pos).all()
            rA = pooled(H, allx, c); rB = pooled(H, hp, c); rC = perimg(H, hp, c); iou, dice = iou_dice(H, allx, c)
            rows.append(dict(lesion=L, model=name, n_all=len(allx), n_pos=len(hp), same_positive_set_as_native=same, A_pooled_all=rA, B_pooled_pos=rB, C_mean_perimage_pos=rC,
                             B_minus_A=rB - rA, C_minus_B=rC - rB, A_trapezoid=pooled(H, allx, c, ap_trap), A_11thr=pooled(H, allx, c, ap_11), pooled_IoU_0p5=iou, pooled_Dice_0p5=dice,
                             neg_images=len(allx) - len(hp), neg_image_fp_pixels_0p5=int(H[np.setdiff1d(allx, hp), c, 1][:, 1000:].sum()),
                             neg_images_with_any_fp_0p5=int((H[np.setdiff1d(allx, hp), c, 1][:, 1000:].sum(1) > 0).sum())))
        rng = np.random.default_rng(0); BA = [rng.integers(0, len(allx), len(allx)) for _ in range(2000)]
        rng = np.random.default_rng(0); BP = [pos[rng.integers(0, len(pos), len(pos))] for _ in range(2000)]
        for other in ('Control', 'DDFU-Net reimpl. main (native)'):
            X, Y = M['PoSh-Net'], M[other]
            for row, fn, bs, base in (('A', lambda H, i: pooled(H, i, c), BA, allx), ('B', lambda H, i: pooled(H, i, c), BP, pos), ('C', lambda H, i: perimg(H, i, c), BP, pos)):
                d0 = fn(X, base) - fn(Y, base); d = np.array([fn(X, i) - fn(Y, i) for i in bs]); d = d[np.isfinite(d)]
                p = min(1.0, 2 * min(((d <= 0).sum() + 1) / (len(d) + 1), ((d >= 0).sum() + 1) / (len(d) + 1)))
                boot.append(dict(lesion=L, row=row, contrast=f'PoSh-Net - {other}', delta=d0, ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)), p_two_sided=p, n_images=len(base), resamples=len(d)))
        print(L, 'done', flush=True)
    for nm, R_ in (('ddr_protocol_comparison.csv', rows), ('ddr_protocol_bootstrap.csv', boot)):
        with open(f'{OUT}/{nm}', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(R_[0])); w.writeheader(); w.writerows(R_)
    json.dump(dict(files=[str(f) for f in files], ma_positive=[str(files[i]) for i in np.where(M['Control'][:, 0, 0].sum(1) > 0)[0]], se_positive=[str(files[i]) for i in np.where(M['Control'][:, 3, 0].sum(1) > 0)[0]]), open(f'{OUT}/ddr_test_ids.json', 'w'), indent=1)
    print('DDRABCDONE')
