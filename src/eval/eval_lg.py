"""P2-E8 / Experiment B evaluation (2026-11-25). Same protocol as eval_pbrsel (P2-E7b): seg = tiled_probs with flips, scored at native
resolution; a tower's render (PBR blobs or SAC-SDR region, no flips) is blended only into the lesion that has the tower,
p = (1 - w) seg + w render, w grid (0, .25, .5, .75, 1). Per-image pos / neg histograms (arm x lesion x w) are saved for pooled AUPR
and image-bootstrap paired CIs. PRIMARY: final-epoch weights (latest.pt) of every arm.
  --dataset idrid   : IDRiD CV fold test images (fold caches), arms ctrl, pbr, pbr{he,ex,se}, lg{ma,he,ex,se}
  --dataset ddr     : DDR test (225), arms ddrctrl, ddrfull, ddrpbr{he,ex,se}, ddrlg{ma,he,ex,se}
  --dataset eophtha_ma | eophtha_ex | maples : external zero-shot sets, never used for training or selection; each arm = average of
                      its five IDRiD-CV fold models (latest.pt); image scaled to the IDRiD s04 field-of-view size (as eval_ext)."""
import argparse, glob, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr  # noqa: F401,E402
from pbr_model import SegFormerPBR, tiled_pbr, decode, render  # noqa: E402
from pbr_sel import SegFormerPBRSel  # noqa: E402
from lg_model import SegFormerLG, LES, tiled_lg  # noqa: E402
from seg_infer_v6 import tiled_probs, hist_pos_neg, load_cached, IMN, gauss  # noqa: E402
WS = (0.0, 0.25, 0.5, 0.75, 1.0); N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
S0 = 0.4; D_IDRID = 3411.0


ENS = {'poshE3': [('saoff', q) for q in range(3)], 'poshE6': [(a, q) for a in ('saoff', 'saoffse') for q in range(3)],   # P2-E18 ensembles
       'ddrposh4': [('ddrsa', q) for q in range(3)] + [('ddrsama', 0)]}


def arm_kind(arm):
    """-> (model class factory, tower kind 'pbr'|'lg'|None, tower lesion index)"""
    if arm in ENS: arm = ENS[arm][0][0]
    b = arm[3:] if arm.startswith('ddr') else arm
    if b in ('ctrl', 'pl', 'idr', 'plidr'): return (lambda: SegFormerPBR(4)), None, None   # P2-E10 arms: no tower, seg only
    if arm == 'pbroff': return (lambda: SegFormerPBR(4)), 'pbr', 0
    if b in ('sa', 'sapl', 'saidr', 'saplidr', 'sama', 'samahr') or arm in ('saoff', 'saoffddr', 'saoffddr2', 'saoffse'):   # saoffddr: P2-E14 (DDR-pretrained, IDRiD fine-tuned)                                         # P2-E11 size-aware: PBR on MA + SAC-SDR on HE/EX/SE
        from sa_model import SegFormerSA; return (lambda: SegFormerSA(4)), 'sa', None
    if b in ('pbr', 'full'): return (lambda: SegFormerPBR(4)), 'pbr', 0
    les = b[-2:].upper()
    if b.startswith('pbr'): return (lambda: SegFormerPBRSel(les, 4)), 'pbr', LES.index(les)
    if b.startswith('lg'): return (lambda: SegFormerLG(les, 4)), 'lg', LES.index(les)
    raise ValueError(arm)


def ckpt_path(arm, ds, k, s, ck):
    if ds == 'ddr': return f'{N}/runs/{arm}_s{s}/{ck}'
    return f'{N}/runs/cv_f{k}_{arm}_s{s}/{ck}' if arm in ('ctrl', 'pbr') else f'{N}/runs/{arm}_f{k}_s{s}/{ck}'


def fov(im):
    r = np.array(im.convert('RGB'))[:, :, 0].astype(np.float32); m = r > max(15.0, 0.08 * np.percentile(r, 99)); cols = np.where(m.mean(0) > 0.02)[0]; rows = np.where(m.mean(1) > 0.02)[0]
    return float(max(cols[-1] - cols[0], rows[-1] - rows[0])) if len(cols) and len(rows) else float(max(im.size))


def ext_items(name):
    """{key: {'img': path, LESION: png path (missing = no lesion of that class annotated, i.e. empty mask)}}"""
    out = {}
    if name in ('eophtha_ma', 'eophtha_ex'):
        L = name[-2:].upper(); E = f'/mnt/cuanet/folder2/disk2/data/e_ophtha/e_optha_{L}'
        for p in glob.glob(f'{E}/{L}/*/*') + glob.glob(f'{E}/healthy/*/*'):
            if not p.lower().endswith(('.jpg', '.jpeg')): continue
            b = os.path.splitext(os.path.basename(p))[0]; d = os.path.basename(os.path.dirname(p)); e = {'img': p}
            for g in (f'{E}/Annotation_{L}/{d}/{b}.png', f'{E}/Annotation_{L}/{d}/{b}_{L}.png'):
                if os.path.exists(g): e[L] = g
            out[f'{d}_{b}'] = e
    else:
        Lb = '/mnt/cuanet/folder2/disk2/data/maples_dr/labels'; M = '/mnt/cuanet/folder2/disk2/data/messidor1/images'
        idx = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f'{M}/**/*', recursive=True) if p.lower().endswith('.tif')}
        for sp in ('train', 'test'):
            for g in glob.glob(f'{Lb}/{sp}/Microaneurysms/*.png'):
                b = os.path.splitext(os.path.basename(g))[0]; e = {'img': idx[b]}
                for c, d in (('MA', 'Microaneurysms'), ('HE', 'Hemorrhages'), ('EX', 'Exudates'), ('SE', 'CottonWoolSpots')): e[c] = f'{Lb}/{sp}/{d}/{b}.png'
                out[b] = e
    return out


def scored(name):
    return {'eophtha_ma': [0], 'eophtha_ex': [2]}.get(name, [0, 1, 2, 3])


def run_models(models, kind, lk, img, Hn, Wn, dev):
    """Average over models of native-resolution seg (4, Hn, Wn) and render (Hn, Wn) or None."""
    H, W = img.shape[:2]; up = 0; rend = 0 if kind else None
    for m in models:
        p = tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev)
        up = up + F.interpolate(torch.from_numpy(p)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
        if kind == 'pbr':
            _, heat, off, logr = tiled_pbr(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr); rend = rend + render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)
        elif kind == 'lg':
            _, rr = tiled_lg(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev)
            rend = rend + F.interpolate(torch.from_numpy(rr)[None, None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0, 0].numpy()
        elif kind == 'sa':                                                       # 4-channel render: MA blobs + HE/EX/SE regions
            from sa_model import tiled_sa
            _, heat, off, logr, rr = tiled_sa(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr)
            r4 = np.concatenate([render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)[None], F.interpolate(torch.from_numpy(rr)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()])
            rend = rend + r4
    n = len(models); return up / n, (rend / n if kind else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True, choices=['idrid', 'ddr', 'idridoff', 'eophtha_ma', 'eophtha_ex', 'maples'])
    ap.add_argument('--fold', type=int, default=-1); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--ckpt', default='latest.pt'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--arms', required=True); ap.add_argument('--out', default=f'{N}/results/lg')
    ap.add_argument('--split', default='test', choices=['test', 'valid']); a = ap.parse_args()   # P2-E17: DDR validation split for test-time selection
    os.makedirs(a.out, exist_ok=True); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); k, s, ds = a.fold, a.seed, a.dataset
    ext = ds not in ('idrid', 'ddr', 'idridoff'); FP = {}
    if ext:
        EXT = ext_items(ds); files = sorted(EXT)[: a.limit or None]
    elif ds == 'idridoff' and a.split == 'valid':   # P2-E18: the 10 official-split validation images
        for f in sorted(os.listdir(f'{N}/derived/idrid_off/s04/valid')):
            if f.endswith('.npz'): FP[f] = (f'{N}/derived/idrid_off/s04/valid/{f}', f'{N}/derived/idrid_off/native/valid/{f}')
        files = sorted(FP)[: a.limit or None]; assert a.limit or len(files) == 10, len(files)
    elif ds == 'idridoff':                    # P2-E12: the 27 official IDRiD test images (IDRiD_55-81), cached once in the CV fold test dirs
        for kk in range(5):
            c4 = f'{N}/derived/idrid_cv/f{kk}'
            for f in os.listdir(f'{c4}/s04/test'):
                if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: FP[f] = (f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}')
        files = sorted(FP)[: a.limit or None]; assert a.limit or len(files) == 27, len(files)
    else:
        c4 = f'{N}/derived/idrid_cv/f{k}'
        DS, DN = (f'{c4}/s04/test', f'{c4}/nat/test') if ds == 'idrid' else (f'{V6}/cache/ddr_seg_s0.58/{a.split}', f'{V6}/cache/ddr_seg_s1.0/{a.split}')
        files = sorted(f for f in os.listdir(DS) if f.endswith('.npz') and '.tmp' not in f)[: a.limit or None]
    tag = a.ckpt.replace('.pt', ''); outp = f'{a.out}/hist_{ds}' + (f'_f{k}' if ds == 'idrid' else '') + f'_s{s}_{tag}' + ('' if a.split == 'test' else f'_{a.split}') + '.npz'
    HP = dict(np.load(outp)) if os.path.exists(outp) else {}; HP.pop('files', None); HP.pop('ws', None)
    for arm in a.arms.split(','):
        MS = arm.endswith('^ms'); S2 = 0.75 if ds == 'ddr' else 0.50; keys = [arm[:-3], arm[:-3] + f'^{S2:.2f}', arm] if MS else [arm]   # P2-E17: 'X@3^ms' -> scales 0.58, 0.75 and their mean
        if all(q in HP for q in keys): print('have', arm, flush=True); continue
        base = arm.split('@')[0].split('^')[0]; mk, kind, lk = arm_kind(base)     # 'ddrX@3' (P2-E15c): 3-seed ensemble runs/ddrX_s0-2
        if base in ENS: paths = [f'{N}/runs/{r}_s{q}/{a.ckpt}' for r, q in ENS[base]]
        elif ds == 'idridoff':                  # 3-seed ensembles trained on the official split: saoff (this study), pbroff (Paper 2 PBR-Net rows)
            V7C = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/checkpoints'
            paths = [f'{N}/runs/{arm}_s{q}/{a.ckpt}' for q in range(3)] if arm in ('saoff', 'saoffddr', 'saoffddr2', 'saoffse') else [f'{V7C}/idronly04_pbr_s{q}/best.pt' for q in range(3)]
        elif ds == 'ddr' and '@' in arm: paths = [ckpt_path(base, ds, k, q, a.ckpt) for q in range(int(arm.split('@')[1].split('^')[0]))]
        else: paths = [ckpt_path(arm, 'idrid', kk, s, a.ckpt) for kk in range(5)] if ext else [ckpt_path(arm, ds, k, s, a.ckpt)]
        if not all(os.path.exists(p) for p in paths): print('MISSING', [p for p in paths if not os.path.exists(p)], flush=True); continue
        models = []
        for p in paths:
            m = mk(); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); models.append(m.to(dev).eval())
        print(arm, paths, flush=True); HH = {q: np.zeros((len(files), 4, len(WS), 2, 2000), np.int64) for q in keys}
        for i, f in enumerate(files):
            if ext:
                e = EXT[f]; im = Image.open(e['img']).convert('RGB'); Wn, Hn = im.size; sc = S0 * D_IDRID / fov(im)
                img = np.array(im.resize((max(1, round(Wn * sc)), max(1, round(Hn * sc))), Image.LANCZOS))
                gt = np.zeros((4, Hn, Wn), bool)
                for c in range(4):
                    if LES[c] in e: g = Image.open(e[LES[c]]).convert('L'); gt[c] = np.array(g.resize((Wn, Hn), Image.NEAREST) if g.size != (Wn, Hn) else g) > 0
            else:
                ps_, pn_ = FP[f] if FP else (f'{DS}/{f}', f'{DN}/{f}')
                if ds == 'ddr' and base.endswith('hr'): ps_ = f'{DN}/{f}'      # P2-E15b: network trained at DDR native scale -> native input
                img, _ = load_cached(ps_); z = np.load(pn_); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
            out = [run_models(models, kind, lk, img, Hn, Wn, dev)]
            if MS:                                                              # same networks, input = native image x 0.75 (vs 0.58 in training)
                nat, _ = load_cached(pn_); im75 = np.array(Image.fromarray(nat).resize((round(Wn * S2), round(Hn * S2)), Image.LANCZOS))
                out.append(run_models(models, kind, lk, im75, Hn, Wn, dev)); out.append(tuple(0.5 * (x + y) for x, y in zip(out[0], out[1])))
            for q, (up, rend) in zip(keys, out):
                if q in HP: continue
                for c in (scored(ds) if ext else range(4)):
                    for j, w in enumerate(WS):
                        pr = (1 - w) * up[c] + w * rend[c] if kind == 'sa' else ((1 - w) * up[c] + w * rend if (c == lk) else up[c])
                        HH[q][i, c, j, 0], HH[q][i, c, j, 1] = hist_pos_neg(pr, gt[c])
            if (i + 1) % 25 == 0: print(f'  {i+1}/{len(files)}', flush=True)
        HP.update({q: v for q, v in HH.items() if q not in HP}); del models; torch.cuda.empty_cache()
        np.savez_compressed(outp, files=np.array(files), ws=np.array(WS), **HP); print('  done', arm, flush=True)
    print('LGEVALDONE', ds, k, tag, flush=True)


if __name__ == '__main__':
    main()
