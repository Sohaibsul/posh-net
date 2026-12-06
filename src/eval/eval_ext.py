"""Evaluate B3 + PBR head on DDR (valid / test) with exactly the eval_seg_v6 protocol of every other Stage B row: original image,
LANCZOS to scale 0.58, tiles 512 overlap 0.25, segmentation with 4 flips, scored at NATIVE resolution against the original .tif labels,
pooled AUPR from 2000-bin histograms, IoU / Dice at 0.5. The PBR maps are computed without flips (offsets are direction-dependent),
rendered at native resolution and blended into the MA channel: MA = (1 - w) p_seg + w p_render, for every w of the grid in one pass.
Writes <out>_w<w>_ddr_<split>.{npz,txt} in the eval_seg_v6 format (so paired bootstraps work unchanged) and <out>_ddr_<split>_wgrid.json.
The headline w is the one chosen on DDR VALIDATION (pre-registered: argmax of validation MA AUPR; ties -> smaller w)."""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/pipeline/lib'); sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/code_lab/extra')
from pbr_model import tiled_pbr, decode, render  # noqa: E402
from va_model import install  # noqa: E402  (also loads VA-PBR checkpoints)
install()
from seg_infer_v6 import load_cached, tiled_probs, hist_pos_neg, ap_from_hist, build_models, IMN, gauss  # noqa: E402
ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset/lesion_segmentation'); CL = ['MA', 'HE', 'EX', 'SE']; RES = os.path.join(V7, 'stage_b', 'results')
IDRID = '/mnt/cuanet/folder2/disk2/data/refined_idrid/A. Segmentation'
IDRID_DIR = {'MA': '1. Microaneurysms', 'HE': '2. Haemorrhages', 'EX': '3. Hard Exudates', 'SE': '4. Soft Exudates'}


THR = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

D_IDRID = 3411.0   # median FOV diameter (px) of IDRiD segmentation images (fov(), 20 train images: 3409-3799)
def fov(im):
    r = np.array(im.convert('RGB'))[:, :, 0].astype(np.float32); m = r > max(15.0, 0.08 * np.percentile(r, 99)); cols = np.where(m.mean(0) > 0.02)[0]; rows = np.where(m.mean(1) > 0.02)[0]
    return float(max(cols[-1] - cols[0], rows[-1] - rows[0])) if len(cols) and len(rows) else float(max(im.size))
def ext_list(name):
    import glob; out = {}
    if name == 'eophtha':
        E = '/mnt/cuanet/folder2/disk2/data/e_ophtha/e_optha_MA'
        for p in glob.glob(f'{E}/MA/*/*') + glob.glob(f'{E}/healthy/*/*'):
            if not p.lower().endswith(('.jpg', '.jpeg')): continue
            b = os.path.splitext(os.path.basename(p))[0]; d = os.path.basename(os.path.dirname(p)); key = f'{d}_{b}.jpg'; e = {'img': p}
            g = f'{E}/Annotation_MA/{d}/{b}.png'
            if os.path.exists(g): e['MA'] = g
            out[key] = e
    else:
        L = '/mnt/cuanet/folder2/disk2/data/maples_dr/labels'; M = '/mnt/cuanet/folder2/disk2/data/messidor1/images'
        idx = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{M}/**/*', recursive=True) if p.lower().endswith('.tif')}
        for sp in ('train', 'test'):
            for g in glob.glob(f'{L}/{sp}/Microaneurysms/*.png'):
                b = os.path.splitext(os.path.basename(g))[0]; e = {'img': idx[b]}
                for c, d in (('MA', 'Microaneurysms'), ('HE', 'Hemorrhages'), ('EX', 'Exudates'), ('SE', 'CottonWoolSpots')): e[c] = f'{L}/{sp}/{d}/{b}.png'
                out[b + '.tif'] = e
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--checkpoint', nargs='+', required=True, help='several = ensemble: segmentation probabilities and rendered maps averaged'); ap.add_argument('--split', default='valid'); ap.add_argument('--out', required=True)
    ap.add_argument('--ws', default='0,0.25,0.5,0.75,1'); ap.add_argument('--scale', type=float, default=0.58); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--score_size', type=int, default=0, help='DDFU-Net style protocol: score at N x N (probabilities and masks resized, aspect not kept)')
    ap.add_argument('--mask_resize', choices=['nearest', 'any'], default='nearest', help='how masks are shrunk for --score_size: nearest pixel, or lesion if any covered pixel is lesion')
    ap.add_argument('--checkpoint2', nargs='*', default=[], help='Amendment 16: second model group at --scale2; its HE/EX/SE probabilities are averaged with the first group (MA unchanged)'); ap.add_argument('--scale2', type=float, default=0.27)
    ap.add_argument('--ms_all', action='store_true', help='Amendment 22: with --checkpoint2, also average MA (segmentation and rendered map) over the two scale groups')
    ap.add_argument('--lesion', action='store_true', help='also count MA at lesion (object) level: a GT MA is found / a predicted MA is correct if they overlap within 2 px')
    ap.add_argument('--dataset', choices=['ddr', 'idrid'], default='ddr', help='idrid: IDRiD segmentation (proposal root dataset), split train (54, used as validation: the model never saw IDRiD) or test (27)'); ap.add_argument('--cache_eval', default='', help='dir with small/ and nat/ npz caches (DDR test)'); ap.add_argument('--ext', default='', choices=['', 'eophtha', 'maples']); ap.add_argument('--ext_fold', type=int, default=-1, help='P2-E5b: test images of this in-domain fold only'); ap.add_argument('--cv_fold', type=int, default=-1, help='phase32 P2-E4: evaluate the test images of this IDRiD CV fold'); ap.add_argument('--res', default=''); a = ap.parse_args()
    global RES
    if a.res: RES = a.res; os.makedirs(RES, exist_ok=True)
    global S0, S2; S0, S2 = a.scale, a.scale2
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); models = build_models(a.checkpoint, dev); models2 = build_models(a.checkpoint2, dev) if a.checkpoint2 else []; WS = sorted(set(float(w) for w in a.ws.split(',')))
    if a.dataset == 'ddr':
        d = os.path.join(ROOT, a.split); lab = os.path.join(d, 'segmentation label' if a.split == 'valid' else 'label'); imd = os.path.join(d, 'image')
        gtp = lambda f, c: os.path.join(lab, c, os.path.splitext(f)[0] + '.tif')
    else:
        sub = 'a. Training Set' if a.split == 'train' else 'b. Testing Set'; imd = os.path.join(IDRID, '1. Original Images', sub)
        gtp = lambda f, c: os.path.join(IDRID, '2. All Segmentation Groundtruths', sub, IDRID_DIR[c], os.path.splitext(f)[0] + f'_{c}.tif')
    files = sorted(x for x in os.listdir(imd) if not x.startswith('.'))[: a.limit or None]; NPX = []
    if a.cv_fold >= 0:                                                                     # phase32: fold test images from both official splits
        info = json.load(open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/derived/idrid_cv/folds.json')); SUBD = {'train': 'a. Training Set', 'test': 'b. Testing Set'}
        names = info['folds'][a.cv_fold]['test']; subof = {b: SUBD[info['official_split'][b]] for b in names}
        files = [b + '.jpg' for b in names]; imd_of = lambda f: os.path.join(IDRID, '1. Original Images', subof[f[:-4]])
        gtp = lambda f, c: os.path.join(IDRID, '2. All Segmentation Groundtruths', subof[os.path.splitext(f)[0]], IDRID_DIR[c], os.path.splitext(f)[0] + f'_{c}.tif')
    elif a.ext:                                                                            # phase32 P2-E5: external zero-shot sets
        EXT = ext_list(a.ext); files = sorted(EXT)[: a.limit or None]
        if a.ext_fold >= 0: files = sorted(json.load(open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/derived/ext_folds.json'))[a.ext][a.ext_fold]['test'])
        imd_of = lambda f: os.path.dirname(EXT[f]['img']); gtp = lambda f, c: EXT[f].get(c, '/nonexistent')
    if a.cache_eval: files = sorted(x for x in os.listdir(os.path.join(a.cache_eval, 'small')) if x.endswith('.npz'))[: a.limit or None]
    if not a.ext: imd_of = imd_of if a.cv_fold >= 0 else (lambda f: imd)
    POS = {w: [] for w in WS}; NEG = {w: [] for w in WS}; DICE = {w: [] for w in WS}; CNT = {w: [] for w in WS}; LES = {w: [] for w in WS}; FROC = {w: [] for w in WS}; npk = []
    for n, f in enumerate(files):
        if a.cache_eval:                                                                   # phase32: evaluate from caches (image at --scale, masks native)
            sm, _ = load_cached(os.path.join(a.cache_eval, 'small', f)); _, GT = load_cached(os.path.join(a.cache_eval, 'nat', f)); H, W = GT.shape[1:]; NPX.append(W * H); im = None
        else:
            im = Image.open(EXT[f]['img'] if a.ext else os.path.join(imd_of(f), f)).convert('RGB'); W, H = im.size; NPX.append(W * H)
        if a.ext: a.scale, a.scale2 = S0 * D_IDRID / fov(im), S2 * D_IDRID / fov(im)
        if im is not None: sm = np.array(im.resize((round(W * a.scale), round(H * a.scale)), Image.LANCZOS), np.uint8)
        h, w_ = sm.shape[:2]
        p = tiled_probs(models, sm, ps=512, overlap=0.25, flips=True, dev=dev); rend = 0
        up = F.interpolate(torch.from_numpy(p)[None], size=(H, W), mode='bilinear', align_corners=False)[0].numpy()
        if models2:                                                                        # multi-scale: HE/EX/SE = mean of the two scales
            sm2 = np.array(im.resize((round(W * a.scale2), round(H * a.scale2)), Image.LANCZOS), np.uint8); p2 = tiled_probs(models2, sm2, ps=512, overlap=0.25, flips=True, dev=dev)
            u2 = F.interpolate(torch.from_numpy(p2)[None], size=(H, W), mode='bilinear', align_corners=False)[0].numpy(); k0 = 0 if a.ms_all else 1
            up[k0:] = (up[k0:] + u2[k0:]) / 2; del p2, u2
        for model in models:
            if not hasattr(model, 'pbr_heat'): continue                                   # plain B3 checkpoint: no rendered map (w has no effect)
            _, heat, off, logr = tiled_pbr(model, sm, IMN, gauss, ps=512, overlap=0.25, dev=dev)
            cx, cy, r, s = decode(heat, off, logr); npk.append(len(s)); rend = rend + render(cx, cy, r, s, W / w_, H / h, H, W) / len(models)
        if models2 and a.ms_all:                                                          # Amendment 22: rendered MA of both scale groups
            r2 = 0; h2, w2 = sm2.shape[:2]
            for model in models2:
                _, heat, off, logr = tiled_pbr(model, sm2, IMN, gauss, ps=512, overlap=0.25, dev=dev)
                cx, cy, r, s = decode(heat, off, logr); r2 = r2 + render(cx, cy, r, s, W / w2, H / h2, H, W) / len(models2)
            rend = (rend + r2) / 2; del sm2
        gts = [] if not a.cache_eval else [GT[k] for k in range(4)]
        for c in (CL if not a.cache_eval else []):
            q = gtp(f, c)
            gts.append(((lambda g: g if g.shape == (H, W) else np.array(Image.fromarray(g).resize((W, H), Image.NEAREST)))(np.array(Image.open(q).convert('L')) > 0)) if os.path.exists(q) else np.zeros((H, W), bool))
        if a.score_size:                                                                   # DDFU-Net protocol: everything at S x S
            S = a.score_size; rs = lambda m: F.interpolate(torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None] if m.ndim == 2 else torch.from_numpy(m)[None], size=(S, S), mode='bilinear', align_corners=False, antialias=True)[0]
            up = rs(up).numpy(); rend = rs(rend)[0].numpy() if not np.isscalar(rend) else rend
            if a.mask_resize == 'nearest': gts = [np.array(Image.fromarray(g).resize((S, S), Image.NEAREST)) for g in gts]
            else: gts = [F.interpolate(torch.from_numpy(g.astype(np.float32))[None, None], size=(S, S), mode='area')[0, 0].numpy() > 0 for g in gts]
        rest = [hist_pos_neg(up[ci], gts[ci]) for ci in range(1, 4)]; rest_c = []
        for ci in range(1, 4):
            pr, gt = up[ci] > 0.5, gts[ci]; rest_c.append(([(pr & gt).sum(), (pr & ~gt).sum(), (~pr & gt).sum(), gt.sum()], 2 * (pr & gt).sum() / (pr.sum() + gt.sum()) if gt.any() else np.nan))
        for w in WS:
            ma = (1 - w) * up[0] + w * rend; gt = gts[0]; a_, b_ = hist_pos_neg(ma, gt); pr = ma > 0.5
            POS[w].append([a_] + [x[0] for x in rest]); NEG[w].append([b_] + [x[1] for x in rest])
            CNT[w].append([[(pr & gt).sum(), (pr & ~gt).sum(), (~pr & gt).sum(), gt.sum()]] + [x[0] for x in rest_c])
            DICE[w].append([2 * (pr & gt).sum() / (pr.sum() + gt.sum()) if gt.any() else np.nan] + [x[1] for x in rest_c])
            if a.lesion:
                from scipy import ndimage
                gl, gn = ndimage.label(gt); pl, pn = ndimage.label(pr); prd, gtd = ndimage.binary_dilation(pr, iterations=2), ndimage.binary_dilation(gt, iterations=2)
                gh = len(np.setdiff1d(np.unique(gl[prd]), [0])); ph = len(np.setdiff1d(np.unique(pl[gtd]), [0])); LES[w].append([gn, gh, pn, ph])
                gtd2 = ndimage.binary_dilation(gt, iterations=2); fr = []
                for th in THR:                                                        # Phase 31: FROC over thresholds
                    p2 = ma > th; l2, n2 = ndimage.label(p2); d2 = ndimage.binary_dilation(p2, iterations=2)
                    fr.append([gn, len(np.setdiff1d(np.unique(gl[d2]), [0])), n2, len(np.setdiff1d(np.unique(l2[gtd2]), [0]))])
                FROC[w].append(fr)
        if (n + 1) % 25 == 0: print('image', n + 1, flush=True)
    summ = {}
    for w in WS:
        pos, neg, dice, cnt = np.array(POS[w], np.int64), np.array(NEG[w], np.int64), np.array(DICE[w]), np.array(CNT[w], np.int64); N = len(files)
        apimg = np.array([[ap_from_hist(pos[i, c], neg[i, c]) for c in range(4)] for i in range(N)]); tag = f'{a.out}_w{w:g}' + (f'_s{a.score_size}{a.mask_resize}' if a.score_size else '')
        if a.lesion:
            le = np.array(LES[w], np.int64).sum(0); rec, pre = le[1] / max(le[0], 1), le[3] / max(le[2], 1)
            fr = np.array(FROC[w], np.int64).sum(0); json.dump(dict(thr=THR, counts=fr.tolist(), n_img=N), open(os.path.join(RES, f'{tag}_{a.dataset}_{a.split}_froc.json'), 'w'))
            json.dump(dict(n_gt=int(le[0]), gt_found=int(le[1]), n_pred=int(le[2]), pred_correct=int(le[3]), recall=rec, precision=pre, f1=2 * rec * pre / max(rec + pre, 1e-9)),
                      open(os.path.join(RES, f'{tag}_{a.dataset}_{a.split}_lesion.json'), 'w'), indent=1)
        np.savez(os.path.join(RES, f'{tag}_{a.dataset}_{a.split}.npz'), pos=pos, neg=neg, dice=dice, cnt=cnt, apimg=apimg, files=np.array(files), npx=np.array(NPX))
        pa = [ap_from_hist(pos[:, c].sum(0), neg[:, c].sum(0)) for c in range(4)]; t = cnt.sum(0); iou = t[:, 0] / np.maximum(t[:, 0] + t[:, 1] + t[:, 2], 1)
        rng = np.random.default_rng(0); bA = [ap_from_hist(pos[ix, 0].sum(0), neg[ix, 0].sum(0)) for ix in (rng.integers(0, N, N) for _ in range(1000))]
        L = [f'{a.dataset} {a.split} ({N} images, scale {a.scale}, patch 512, overlap 0.25, seg flips True, PBR no flips, scored at native), {a.checkpoint}, MA = (1-w) seg + w render, w = {w:g}',
             'lesion | pooled AUPR [CI] | per-image mean AP | pooled IoU@0.5 | Dice | n_img_with_lesion']
        for c, nm in enumerate(CL):
            L.append(f'{nm}: AUPR {pa[c]:.3f}' + (f' [{np.percentile(bA, 2.5):.3f}, {np.percentile(bA, 97.5):.3f}]' if c == 0 else '') + f' | imgAP {np.nanmean(apimg[:, c]):.3f} | IoU {iou[c]:.3f} | Dice {np.nanmean(dice[:, c]):.3f} | {int((cnt[:, c, 3] > 0).sum())}')
        L.append(f'mAP(pooled) {np.nanmean(pa):.3f} | mIoU(pooled) {iou.mean():.3f} | mean Dice {np.nanmean(np.nanmean(dice, 0)):.3f} | PBR peaks per image {np.mean(npk):.0f}')
        open(os.path.join(RES, f'{tag}_{a.dataset}_{a.split}.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L), flush=True)
        summ[f'{w:g}'] = dict(MA_aupr=pa[0], MA_iou=float(iou[0]), MA_dice=float(np.nanmean(dice[:, 0])), mAUPR=float(np.nanmean(pa)))
    json.dump(summ, open(os.path.join(RES, f'{a.out}_{a.dataset}_{a.split}' + (f'_s{a.score_size}{a.mask_resize}' if a.score_size else '') + '_wgrid.json'), 'w'), indent=1); print('PBREVALDONE', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
