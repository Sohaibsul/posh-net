"""Where do the microaneurysm errors of the final Stage B model come from? (2026-10-21, CPU, DDR VALIDATION only)
B3 seed 0 on the cached validation images (training scale 0.58, tiles 512, no flips). Component-level analysis at threshold 0.5:
  missed GT MAs (false negatives) by component size; predicted MA components that match no GT MA (false positives) split into
  touching a haemorrhage annotation | vessel-like (Hessian tubeness > blobness, from ma_model.HessianBlobTube) | other.
Writes CUA-Net-v7_novelty/stage_b/results/ma_error_analysis.json and prints a summary."""
import json, os, sys
import numpy as np, torch
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from ma_model import HessianBlobTube, install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, load_cached, IMN  # noqa: E402


def main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    torch.set_num_threads(8); dev = 'cpu'; m = build_models([os.path.join(V6, 'stage_b', 'checkpoints', 'b3_ftfix_aug_hr_p512', 'best.pt')], dev); hbt = HessianBlobTube()
    files = sorted(os.path.join(V6, 'cache', 'ddr_seg_s0.58', 'valid', f) for f in os.listdir(os.path.join(V6, 'cache', 'ddr_seg_s0.58', 'valid')) if f.endswith('.npz'))
    files = [f for f in files if load_cached(f)[1][0].any()][:limit]
    fn_sizes, tp_sizes, fp = [], [], {'touches_HE': 0, 'vessel_like': 0, 'other': 0}; fp_sizes = []; n_pred = 0
    for i, f in enumerate(files):
        img, msk = load_cached(f)
        with torch.no_grad():
            p = tiled_probs(m, img, ps=512, overlap=0.0, flips=False, dev=dev)[0]
            x = (torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255 - IMN[0]) / IMN[1]; h = hbt(x)[0].numpy()
        blob, tube = h[1::3].max(0), h[2::3].max(0)
        gt, he = msk[0], ndimage.binary_dilation(msk[1], iterations=2); pred = p > 0.5; gtd = ndimage.binary_dilation(gt, iterations=2); prd = ndimage.binary_dilation(pred, iterations=2)
        lg, ng = ndimage.label(gt)
        for c in range(1, ng + 1):
            cm = lg == c; (tp_sizes if prd[cm].any() else fn_sizes).append(int(cm.sum()))
        lp, npc = ndimage.label(pred); n_pred += npc
        for c in range(1, npc + 1):
            cm = lp == c
            if gtd[cm].any(): continue
            fp_sizes.append(int(cm.sum()))
            if he[cm].any(): fp['touches_HE'] += 1
            elif tube[cm].mean() > blob[cm].mean(): fp['vessel_like'] += 1
            else: fp['other'] += 1
        if (i + 1) % 10 == 0: print('image', i + 1, flush=True)
    q = lambda v: [float(np.percentile(v, k)) for k in (25, 50, 75)] if v else []
    nfp = sum(fp.values()); res = dict(images=len(files), gt_MA=len(tp_sizes) + len(fn_sizes), detected=len(tp_sizes), missed=len(fn_sizes), recall=len(tp_sizes) / max(len(tp_sizes) + len(fn_sizes), 1),
                                        missed_size_q=q(fn_sizes), detected_size_q=q(tp_sizes), pred_components=n_pred, false_pos=nfp, fp_breakdown={k: v / max(nfp, 1) for k, v in fp.items()}, fp_size_q=q(fp_sizes))
    json.dump(res, open(os.path.join(V7, 'stage_b', 'results', 'ma_error_analysis.json'), 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
