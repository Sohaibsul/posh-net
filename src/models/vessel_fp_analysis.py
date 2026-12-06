"""Why did the vessel prior not help? (2026-10-22 night) On DDR VALIDATION, PBR ensemble MA map (w from validation) at threshold 0.5:
connected components = predicted MAs; a predicted MA is a false positive (FP) if it touches no annotated MA. With the learned vessel map
(train_vessel.py, at the same scale) we count how many FP / TP predictions and how many annotated MAs lie ON a vessel (vessel p > 0.5,
dilated by 2 px; thick vessels = distance-to-background > 3 px). If few FPs are on vessels, a vessel prior cannot remove many errors.
Writes stage_b/results/vessel_fp_analysis.json / .txt."""
import json, os, sys
import numpy as np, torch
from PIL import Image
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from pbr_model import tiled_pbr, decode, render  # noqa: E402
from va_model import install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, load_cached, IMN, gauss  # noqa: E402
from train_vessel import VesselNet, predict as vpred  # noqa: E402
dev = torch.device('cuda'); CK = os.path.join(V7, 'stage_b', 'checkpoints'); R = os.path.join(V7, 'stage_b', 'results')
w = float(open(os.path.join(R, 'ma_pbr_ens3_chosen_w.txt')).read()); C = os.path.join(V6, 'cache', 'ddr_seg_s0.58', 'valid')
models = build_models([os.path.join(CK, f'ma_pbr_s{s}', 'best.pt') for s in range(3)], dev)
vn = VesselNet(pretrained=False).to(dev).eval(); vn.load_state_dict(torch.load(os.path.join(CK, 'vessel', 'best.pt'), map_location=dev)['model'])
cnt = dict(fp=0, fp_on=0, fp_thick=0, tp=0, tp_on=0, gt=0, gt_on=0, gt_thick=0, fp_near_gt=0)
for f in sorted(x for x in os.listdir(C) if x.endswith('.npz')):
    img, m = load_cached(os.path.join(C, f)); H, W = img.shape[:2]
    p = tiled_probs(models, img, ps=512, overlap=0.25, flips=True, dev=dev)[0]; rend = 0
    for mm in models:
        _, heat, off, logr = tiled_pbr(mm, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr); rend = rend + render(cx, cy, r, s, 1.0, 1.0, H, W) / len(models)
    pm = (1 - w) * p + w * rend; ves = vpred(vn, img, dev) > 0.5; on = ndimage.binary_dilation(ves, iterations=2); thick = ndimage.distance_transform_edt(ves) > 3
    thick = ndimage.binary_dilation(thick, iterations=4) & ves; gt = m[0]; near = ndimage.binary_dilation(gt, iterations=3)
    lab, n = ndimage.label(pm >= 0.5)
    for k in range(1, n + 1):
        comp = lab == k; hit = (comp & gt).any()
        if hit: cnt['tp'] += 1; cnt['tp_on'] += int((comp & on).any())
        else:
            cnt['fp'] += 1; cnt['fp_on'] += int((comp & on).any()); cnt['fp_thick'] += int((comp & thick).any()); cnt['fp_near_gt'] += int((comp & near).any())
    gl, gn = ndimage.label(gt)
    for k in range(1, gn + 1):
        comp = gl == k; cnt['gt'] += 1; cnt['gt_on'] += int((comp & on).any()); cnt['gt_thick'] += int((comp & thick).any())
fr = lambda a, b: round(cnt[a] / max(cnt[b], 1), 3)
res = dict(counts=cnt, fp_on_vessel=fr('fp_on', 'fp'), fp_on_thick_vessel=fr('fp_thick', 'fp'), fp_within_3px_of_true_MA=fr('fp_near_gt', 'fp'), tp_on_vessel=fr('tp_on', 'tp'),
           true_MA_on_vessel=fr('gt_on', 'gt'), true_MA_on_thick_vessel=fr('gt_thick', 'gt'), w=w)
json.dump(res, open(os.path.join(R, 'vessel_fp_analysis.json'), 'w'), indent=1)
txt = (f"DDR validation, PBR ens3 (w={w}), MA at p>=0.5: {cnt['fp']} false-positive and {cnt['tp']} true-positive predicted MAs; {cnt['gt']} annotated MAs.\n"
       f"FP on a vessel: {res['fp_on_vessel']:.1%} | FP on a THICK vessel: {res['fp_on_thick_vessel']:.1%} | FP within 3 px of a true MA: {res['fp_within_3px_of_true_MA']:.1%}\n"
       f"TP on a vessel: {res['tp_on_vessel']:.1%} | annotated MAs on a vessel: {res['true_MA_on_vessel']:.1%} | on a thick vessel: {res['true_MA_on_thick_vessel']:.1%}")
open(os.path.join(R, 'vessel_fp_analysis.txt'), 'w').write(txt + '\n'); print(txt); print('VESSELFPDONE')
