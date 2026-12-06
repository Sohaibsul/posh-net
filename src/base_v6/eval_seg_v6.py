"""Stage B v6 evaluation on DDR (valid or test), scored at NATIVE resolution by default (--score_size / --score_long_side match the
lower-resolution protocols of published papers), same metrics and output layout as v5 eval_seg.py
(pooled AUPR with image-bootstrap CI, per-image AP, pooled IoU@0.5, per-image IoU, Dice@0.5), so v5 and v6 rows are comparable.
Differences from v5 (switchable): overlapping Gaussian-blended tiles (--overlap 0 = v5 tiling), LANCZOS downscaling as in training
(--resize bilinear = v5). Accepts v5 and v6 checkpoints (several = ensemble). Writes <out>.txt and <out>.npz."""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from seg_infer_v6 import tiled_probs, hist_pos_neg, ap_from_hist, build_models, EDGES  # noqa: E402

ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset/lesion_segmentation'); CL = ['MA', 'HE', 'EX', 'SE']
ap = argparse.ArgumentParser(); ap.add_argument('--checkpoints', nargs='+', required=True); ap.add_argument('--split', default='test'); ap.add_argument('--scale', type=float, default=0.58)
ap.add_argument('--patch', type=int, default=None); ap.add_argument('--overlap', type=float, default=0.25); ap.add_argument('--resize', choices=['lanczos', 'bilinear'], default='lanczos')
ap.add_argument('--no_flips', action='store_true'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--out', required=True)
ap.add_argument('--score_size', type=int, default=0, help='score at N x N (image and mask resized, aspect not kept; DDFU-Net style 512)')
ap.add_argument('--score_long_side', type=int, default=0, help='score with the long side resized to L, aspect kept (M2MRF style 1024)')
a = ap.parse_args(); dev = torch.device('cuda'); models = build_models(a.checkpoints, dev)
if a.patch is None:
    pt = [torch.load(c, map_location='cpu', weights_only=False).get('args', {}).get('patch', 320) for c in a.checkpoints]; a.patch = max(pt)
d = os.path.join(ROOT, a.split); lab = os.path.join(d, 'segmentation label' if a.split == 'valid' else 'label')
files = sorted(x for x in os.listdir(os.path.join(d, 'image')) if not x.startswith('.'))[: a.limit or None]
POS, NEG, DICE, CNT = [], [], [], []
for n, f in enumerate(files):
    im = Image.open(os.path.join(d, 'image', f)).convert('RGB'); W, H = im.size
    sm = im.resize((round(W * a.scale), round(H * a.scale)), Image.LANCZOS if a.resize == 'lanczos' else Image.BILINEAR)
    p = tiled_probs(models, np.array(sm, np.uint8), ps=a.patch, overlap=a.overlap, flips=not a.no_flips, dev=dev)
    if a.score_size: Hs, Ws = a.score_size, a.score_size
    elif a.score_long_side: r = a.score_long_side / max(W, H); Hs, Ws = round(H * r), round(W * r)
    else: Hs, Ws = H, W                                                                     # native resolution (default)
    up = F.interpolate(torch.from_numpy(p)[None], size=(Hs, Ws), mode='bilinear', align_corners=False, antialias=(Hs < p.shape[1]))[0].numpy(); ps_, ns_, ds_, cs_ = [], [], [], []
    for ci, c in enumerate(CL):
        q = os.path.join(lab, c, os.path.splitext(f)[0] + '.tif')
        gt = (np.array(Image.open(q).convert('L').resize((Ws, Hs), Image.NEAREST)) > 0) if os.path.exists(q) else np.zeros((Hs, Ws), bool)
        a_, b_ = hist_pos_neg(up[ci], gt); ps_.append(a_); ns_.append(b_); pr = up[ci] > 0.5
        cs_.append([(pr & gt).sum(), (pr & ~gt).sum(), (~pr & gt).sum(), gt.sum()]); ds_.append(2 * (pr & gt).sum() / (pr.sum() + gt.sum()) if gt.any() else np.nan)
    POS.append(ps_); NEG.append(ns_); DICE.append(ds_); CNT.append(cs_)
    if (n + 1) % 25 == 0: print('image', n + 1, flush=True)
pos, neg, dice, cnt = np.array(POS, np.int64), np.array(NEG, np.int64), np.array(DICE), np.array(CNT, np.int64); N = len(files); C = len(CL)
apimg = np.array([[ap_from_hist(pos[i, c], neg[i, c]) for c in range(C)] for i in range(N)])
np.savez(a.out + '.npz', pos=pos, neg=neg, dice=dice, cnt=cnt, apimg=apimg, files=np.array(files))
has = cnt[:, :, 3] > 0; iou_img = np.where(has, cnt[:, :, 0] / np.maximum(cnt[:, :, 0] + cnt[:, :, 1] + cnt[:, :, 2], 1), np.nan)
pooled_iou = lambda c: (lambda t: t[:, 0] / np.maximum(t[:, 0] + t[:, 1] + t[:, 2], 1))(c.sum(0))
rng = np.random.default_rng(0); bA, bI = [], []
for _ in range(1000):
    ix = rng.integers(0, N, N); bA.append([ap_from_hist(pos[ix, c].sum(0), neg[ix, c].sum(0)) for c in range(C)]); bI.append(pooled_iou(cnt[ix]))
bA, bI = np.array(bA), np.array(bI); pa = np.array([ap_from_hist(pos[:, c].sum(0), neg[:, c].sum(0)) for c in range(C)]); pi = pooled_iou(cnt)
sc = f'{a.score_size}x{a.score_size}' if a.score_size else (f'long side {a.score_long_side}' if a.score_long_side else 'native')
L = [f'ddr {a.split} ({N} images, scale {a.scale}, patch {a.patch}, overlap {a.overlap}, resize {a.resize}, flips {not a.no_flips}, scored at {sc}), {len(models)} model(s): {a.checkpoints}',
     'lesion | pooled AUPR [CI] | per-image mean AP | pooled IoU@0.5 [CI] | per-image mean IoU | Dice | n_img_with_lesion']
for c, nm in enumerate(CL):
    L.append(f'{nm}: AUPR {pa[c]:.3f} [{np.nanpercentile(bA[:, c], 2.5):.3f}, {np.nanpercentile(bA[:, c], 97.5):.3f}] | imgAP {np.nanmean(apimg[:, c]):.3f} | IoU {pi[c]:.3f} [{np.percentile(bI[:, c], 2.5):.3f}, {np.percentile(bI[:, c], 97.5):.3f}] | imgIoU {np.nanmean(iou_img[:, c]):.3f} | Dice {np.nanmean(dice[:, c]):.3f} | {int(has[:, c].sum())}')
mA, mI = np.nanmean(bA, 1), bI.mean(1)
L.append(f'mAP(pooled) {np.nanmean(pa):.3f} [{np.percentile(mA, 2.5):.3f}, {np.percentile(mA, 97.5):.3f}] | mean imgAP {np.nanmean(np.nanmean(apimg, 0)):.3f} | mIoU(pooled) {pi.mean():.3f} [{np.percentile(mI, 2.5):.3f}, {np.percentile(mI, 97.5):.3f}] | mean imgIoU {np.nanmean(np.nanmean(iou_img, 0)):.3f} | mean Dice {np.nanmean(np.nanmean(dice, 0)):.3f}')
open(a.out + '.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('SEGEVALDONE', flush=True)
