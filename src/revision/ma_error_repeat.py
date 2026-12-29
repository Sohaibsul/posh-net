"""REV-P2 repeat of the historical §3.2 MA error analysis (CUA-Net-v7_novelty/.../ma_error_analysis2.py, 2026-10-21) with IDENTICAL rules:
DDR VALIDATION, input scale 0.58 cache, the first 60 MA-positive files in sorted order, no flips, threshold 0.5, 'near' = 3 binary
dilations of the 0.58-scale GT, component rules and Hessian vessel-likeness as in the original. Models: historical B3 (cached probabilities, the
original row), Control (rev2ddrctl_s0) and PoSh-Net (ddrsa_s0: segmentation alone, and 0.5 seg + 0.5 MA render at input scale); seed 0 single
networks as in the original. Also lists the 60 file IDs and how many MA-positive validation images exist."""
import json, os, sys, numpy as np, torch
from scipy import ndimage
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, f'{N}/code/stage_b'); sys.path.insert(0, f'{V7}/stage_b/code'); sys.path.insert(0, f'{V6}/stage_b/code')
import eval_lg  # noqa: F401 (paths)
from ma_model import HessianBlobTube, install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, load_cached, IMN, gauss  # noqa: E402
from sa_model import SegFormerSA, tiled_sa  # noqa: E402
from pbr_model import decode, render  # noqa: E402
def analyse(probs_fn, files, hbt):
    S = dict(fn_missed=0, fn_under=0, fp_halo=0, fp_blob=0, tp=0, gt=0); ratio, ciou, vt_true, vt_false = [], [], [], []; rec = {t: [0, 0] for t in (0.1, 0.3, 0.5)}
    for f in files:
        img, msk = load_cached(f); p = probs_fn(f, img)
        with torch.no_grad(): h = hbt((torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255 - IMN[0]) / IMN[1])[0].numpy()
        blob, tube = h[1::3].max(0), h[2::3].max(0); gt = msk[0].astype(bool); pred = p > 0.5
        near = ndimage.binary_dilation(gt, iterations=3); lg, ng = ndimage.label(gt); lp, npc = ndimage.label(pred)
        S['tp'] += int((pred & gt).sum()); S['gt'] += int(gt.sum())
        for c in range(1, ng + 1):
            cm = lg == c; hit = pred[cm].any()
            if not hit: S['fn_missed'] += int(cm.sum())
            else:
                S['fn_under'] += int((cm & ~pred).sum()); pcs = np.unique(lp[cm]); pcs = pcs[pcs > 0]; pm = np.isin(lp, pcs)
                ratio.append(float(pm.sum() / cm.sum())); ciou.append(float((pm & cm).sum() / (pm | cm).sum()))
            for t in rec: rec[t][0] += int((p[cm] > t).any()); rec[t][1] += 1
        S['fp_halo'] += int((pred & ~gt & near).sum()); S['fp_blob'] += int((pred & ~near).sum())
        for c in range(1, npc + 1):
            cm = lp == c; (vt_true if gt[cm].any() else vt_false).append(float(tube[cm].mean() > blob[cm].mean()))
    fn = S['fn_missed'] + S['fn_under']; fp = S['fp_halo'] + S['fp_blob']; q = lambda v: [round(float(np.percentile(v, k)), 3) for k in (25, 50, 75)] if v else None
    return dict(images=len(files), pixel_dice_at_0_5=2 * S['tp'] / max(2 * S['tp'] + fn + fp, 1), pixel_FN_share_missed_MAs=S['fn_missed'] / max(fn, 1), pixel_FN_share_under_segmentation=S['fn_under'] / max(fn, 1),
                pixel_FP_share_halo_within_3px=S['fp_halo'] / max(fp, 1), pixel_FP_share_false_blobs=S['fp_blob'] / max(fp, 1), FP_pixels_per_FN_pixel=fp / max(fn, 1),
                matched_area_ratio_q=q(ratio), matched_component_IoU_q=q(ciou), vessel_like_share_true=float(np.mean(vt_true)) if vt_true else None, vessel_like_share_false=float(np.mean(vt_false)) if vt_false else None,
                recall_GT_MA_at_threshold={str(t): v[0] / max(v[1], 1) for t, v in rec.items()}, share_MA_all_below_0_1=1 - rec[0.1][0] / max(rec[0.1][1], 1), n_GT_MA=rec[0.5][1], counts=S)
if __name__ == '__main__':
    torch.set_num_threads(8); hbt = HessianBlobTube(); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = f'{V6}/cache/ddr_seg_s0.58/valid'; allf = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.npz')); pos = [f for f in allf if load_cached(f)[1][0].any()]; files = pos[:60]
    out = dict(n_valid=len(allf), n_ma_positive_valid=len(pos), files=[os.path.basename(f) for f in files], rows={})
    PC = f'{V7}/cache/b3_valid_probs'
    if all(os.path.exists(os.path.join(PC, os.path.basename(f))) for f in files):
        out['rows']['historical B3 (cached, original)'] = analyse(lambda f, img: np.load(os.path.join(PC, os.path.basename(f)))['p'].astype(np.float32) / 255, files, hbt)
    def load(p): m = SegFormerSA(4); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); return m.to(dev).eval()
    mc = load(f'{N}/runs/rev2ddrctl_s0/latest.pt')
    out['rows']['Control rev2ddrctl_s0 (seg)'] = analyse(lambda f, img: tiled_probs([mc], img, ps=512, overlap=0.25, flips=False, dev=dev)[0], files, hbt); del mc
    mp = load(f'{N}/runs/ddrsa_s0/latest.pt'); C = {}
    def posh(f, img, w):
        if f not in C:
            seg, heat, off, logr, _ = tiled_sa(mp, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr); H, W = img.shape[:2]
            C[f] = (seg[0], render(cx, cy, r, s, 1.0, 1.0, H, W))
        a, b = C[f]; return (1 - w) * a + w * b
    out['rows']['PoSh-Net ddrsa_s0 (seg only)'] = analyse(lambda f, img: posh(f, img, 0.0), files, hbt)
    out['rows']['PoSh-Net ddrsa_s0 (0.5 seg + 0.5 render)'] = analyse(lambda f, img: posh(f, img, 0.5), files, hbt)
    json.dump(out, open(f'{N}/revision_p2_1226/results/ma_error_repeat.json', 'w'), indent=1)
    for k, v in out['rows'].items(): print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ('counts',)})
    print('MAERRDONE', out['n_ma_positive_valid'])
