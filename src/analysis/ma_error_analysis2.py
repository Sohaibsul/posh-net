"""MA error analysis, part 2 (2026-10-21, CPU, DDR VALIDATION only): is the pixel-level MA error (the AUPR / Dice metric) mostly
DETECTION (whole MAs missed, whole false blobs) or EXTENT (detected MAs with the wrong size / boundary)? B3 seed 0 probabilities are
cached (scratch npz) so further analyses do not recompute them.
  pixel FN at 0.5: in GT components with no prediction (missed) vs in detected components (under-segmentation)
  pixel FP at 0.5: within 3 px of a GT MA (halo / over-segmentation) vs in components far from any GT MA (false blobs)
  matched components: predicted / GT area ratio and component IoU
  vessel-likeness (Hessian tubeness > blobness) of TRUE and FALSE components (does the feature separate them?)
  recall of GT MAs at thresholds 0.1 / 0.3 / 0.5 (are missed MAs present at low confidence?)
Writes CUA-Net-v7_novelty/stage_b/results/ma_error_analysis2.json."""
import json, os, sys
import numpy as np, torch
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from ma_model import HessianBlobTube, install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, load_cached, IMN  # noqa: E402
PC = os.path.join(V7, 'cache', 'b3_valid_probs'); os.makedirs(PC, exist_ok=True)


def main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    torch.set_num_threads(8); m = None; hbt = HessianBlobTube()
    d = os.path.join(V6, 'cache', 'ddr_seg_s0.58', 'valid'); files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.npz'))
    files = [f for f in files if load_cached(f)[1][0].any()][:limit]
    S = dict(fn_missed=0, fn_under=0, fp_halo=0, fp_blob=0, tp=0, gt=0); ratio, ciou, vt_true, vt_false = [], [], [], []; rec = {t: [0, 0] for t in (0.1, 0.3, 0.5)}
    for i, f in enumerate(files):
        img, msk = load_cached(f); pc = os.path.join(PC, os.path.basename(f))
        if os.path.exists(pc): p = np.load(pc)['p'].astype(np.float32) / 255
        else:
            if m is None: m = build_models([os.path.join(V6, 'stage_b', 'checkpoints', 'b3_ftfix_aug_hr_p512', 'best.pt')], 'cpu')
            with torch.no_grad(): p = tiled_probs(m, img, ps=512, overlap=0.25, flips=False, dev='cpu')[0]
            np.savez_compressed(pc, p=(p * 255).round().astype(np.uint8))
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
        if (i + 1) % 10 == 0: print('image', i + 1, flush=True)
    fn = S['fn_missed'] + S['fn_under']; fp = S['fp_halo'] + S['fp_blob']; q = lambda v: [round(float(np.percentile(v, k)), 3) for k in (25, 50, 75)]
    res = dict(images=len(files), pixel_dice_at_0_5=2 * S['tp'] / (2 * S['tp'] + fn + fp), pixel_FN_share_missed_MAs=S['fn_missed'] / max(fn, 1), pixel_FN_share_under_segmentation=S['fn_under'] / max(fn, 1),
               pixel_FP_share_halo_within_3px=S['fp_halo'] / max(fp, 1), pixel_FP_share_false_blobs=S['fp_blob'] / max(fp, 1), FP_pixels_per_FN_pixel=fp / max(fn, 1),
               matched_area_ratio_pred_over_gt_q=q(ratio), matched_component_IoU_q=q(ciou), vessel_like_share_true_components=float(np.mean(vt_true)), vessel_like_share_false_components=float(np.mean(vt_false)),
               recall_GT_MA_at_threshold={str(t): v[0] / max(v[1], 1) for t, v in rec.items()}, counts=S)
    json.dump(res, open(os.path.join(V7, 'stage_b', 'results', 'ma_error_analysis2.json'), 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
