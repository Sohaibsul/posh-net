"""Qualitative figures for Paper 2 (30 Nov 2026): Control vs PBR-Net vs PoSh-Net on IDRiD (CV test fold 0), DDR test and the external sets.
Image choice is fixed BEFORE looking at predictions: per dataset, images containing the scored lesion(s), drawn at random with seed 0
(--n per dataset). Models exactly as in the evaluation (eval_lg): IDRiD = fold-0 networks (images are fold-0 TEST images, never trained
on); DDR = ddr*_s0; external = the 5 IDRiD fold networks averaged. Probabilities blended at w 0.5 (PBR: MA only; PoSh: all four),
binarised at 0.5 for display only (AUPR is threshold free). Row 1: whole image, lesions coloured; row 2: zoom on the MA-densest window,
MA errors (green TP, red FP, blue FN). Colours: MA magenta, HE red, EX yellow, SE cyan.
Output: results/posh/vis/<dataset>_<image>.png"""
import argparse, os, sys
import numpy as np, torch
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_lg as E  # noqa: E402
from seg_infer_v6 import load_cached  # noqa: E402
N = E.N; OUT = f'{N}/results/posh/vis'
COL = np.array([[255, 0, 255], [255, 40, 40], [255, 255, 0], [0, 220, 255]], np.uint8)     # MA magenta, HE red, EX yellow, SE cyan
ARMS = {'idrid': ('ctrl', 'pbr', 'sa'), 'ddr': ('ddrctrl', 'ddrfull', 'ddrsa'), 'ext': ('ctrl', 'pbr', 'sa')}
TITLE = ['Image', 'Ground truth', 'Control', 'PBR-Net', 'PoSh-Net']


def items(ds, n):
    rng = np.random.default_rng(0)
    if ds in ('idrid', 'ddr'):
        DS, DN = (f'{N}/derived/idrid_cv/f0/s04/test', f'{N}/derived/idrid_cv/f0/nat/test') if ds == 'idrid' else (f'{E.V6}/cache/ddr_seg_s0.58/test', f'{E.V6}/cache/ddr_seg_s1.0/test')
        fs = sorted(f for f in os.listdir(DS) if f.endswith('.npz') and '.tmp' not in f); keep = []
        for f in fs:
            z = np.load(f'{DN}/{f}'); C, H, W = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)
            if gt[0].any() and gt[1:].any(): keep.append(f)
        return [(f, ('cached', f'{DS}/{f}', f'{DN}/{f}')) for f in rng.choice(keep, min(n, len(keep)), replace=False)]
    X = E.ext_items(ds); sc = E.scored(ds); keep = [k for k in sorted(X) if any(E.LES[c] in X[k] for c in sc)]
    if ds == 'maples': keep = [k for k in keep if all(np.array(Image.open(X[k][L])).any() for L in ('MA',))]
    return [(k, ('ext', X[k])) for k in rng.choice(keep, min(n, len(keep)), replace=False)]


def load(src):
    if src[0] == 'cached':
        img, _ = load_cached(src[1]); z = np.load(src[2]); C, H, W = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)
        disp = np.array(Image.fromarray(img).resize((W, H), Image.BILINEAR)); return img, gt, disp
    e = src[1]; im = Image.open(e['img']).convert('RGB'); W, H = im.size; s = E.S0 * E.D_IDRID / E.fov(im)
    img = np.array(im.resize((max(1, round(W * s)), max(1, round(H * s))), Image.LANCZOS)); gt = np.zeros((4, H, W), bool)
    for c in range(4):
        if E.LES[c] in e: g = Image.open(e[E.LES[c]]).convert('L'); gt[c] = np.array(g.resize((W, H), Image.NEAREST) if g.size != (W, H) else g) > 0
    return img, gt, np.array(im)


def predict(ds, arm, img, H, W, dev):
    mk, kind, lk = E.arm_kind(arm)
    paths = [E.ckpt_path(arm, 'ddr', 0, 0, 'latest.pt')] if ds == 'ddr' else ([E.ckpt_path(arm, 'idrid', 0, 0, 'latest.pt')] if ds == 'idrid' else [E.ckpt_path(arm, 'idrid', k, 0, 'latest.pt') for k in range(5)])
    ms = []
    for p in paths:
        m = mk(); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); ms.append(m.to(dev).eval())
    up, rend = E.run_models(ms, kind, lk, img, H, W, dev); del ms; torch.cuda.empty_cache()
    if kind == 'sa': return 0.5 * up + 0.5 * rend
    if kind == 'pbr': up[lk] = 0.5 * up[lk] + 0.5 * rend
    return up


def shrink(a, f):               # max-pool masks (tiny MA must stay visible), mean-pool images
    H, W = a.shape[-2:] if a.ndim == 3 and a.dtype == bool else a.shape[:2]; h, w = H // f * f, W // f * f
    if a.dtype == bool: return a[:, :h, :w].reshape(a.shape[0], h // f, f, w // f, f).any((2, 4))
    return a[:h, :w].reshape(h // f, f, w // f, f, 3).mean((1, 3)).astype(np.uint8)


def overlay(rgb, masks, sc):
    o = rgb.copy()
    for c in sc: o[masks[c]] = (0.35 * o[masks[c]] + 0.65 * COL[c]).astype(np.uint8)
    return o


def errmap(rgb, gt, pr):
    o = (rgb * 0.8).astype(np.uint8); o[pr & gt] = [0, 230, 0]; o[pr & ~gt] = [255, 30, 30]; o[~pr & gt] = [40, 90, 255]; return o


def label(a, t):
    im = Image.fromarray(a); d = ImageDraw.Draw(im); d.rectangle([0, 0, 8 * len(t) + 10, 18], fill=(0, 0, 0)); d.text((5, 3), t, fill=(255, 255, 255)); return np.array(im)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--datasets', default='idrid,ddr,eophtha_ma,eophtha_ex,maples'); ap.add_argument('--n', type=int, default=2); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for ds in a.datasets.split(','):
        sc = E.scored(ds) if ds not in ('idrid', 'ddr') else [0, 1, 2, 3]; arms = ARMS.get(ds, ARMS['ext'])
        for key, src in items(ds, a.n):
            op = f"{OUT}/{ds}_{os.path.splitext(key)[0]}.png"
            if os.path.exists(op): print('have', op); continue
            img, gt, disp = load(src); H, W = gt.shape[1:]
            P = [predict(ds, arm, img, H, W, dev) > 0.5 for arm in arms]
            f = max(1, round(W / 900)); d = shrink(disp, f); G = shrink(gt, f); Ps = [shrink(p, f) for p in P]
            row1 = [label(d, TITLE[0]), label(overlay(d, G, sc), TITLE[1])] + [label(overlay(d, p, sc), TITLE[2 + i]) for i, p in enumerate(Ps)]
            c0 = 0 if 0 in sc else sc[0]; k = max(96, H // 5); kw = int(round(k * d.shape[1] / d.shape[0])); dens = np.cumsum(np.cumsum(np.pad(gt[c0], ((1, 0), (1, 0))).astype(np.int32), 0), 1)
            ys, xs = np.arange(0, max(1, H - k), 16), np.arange(0, max(1, W - kw), 16); best = (0, 0, -1)
            for y in ys:
                for x in xs:
                    s = dens[y + k, x + kw] - dens[y, x + kw] - dens[y + k, x] + dens[y, x]
                    if s > best[2]: best = (y, x, s)
            y, x, _ = best; z = lambda m: m[y:y + k, x:x + kw]
            up = lambda m: np.array(Image.fromarray(m).resize((d.shape[1], d.shape[0]), Image.NEAREST)); zr = up(z(disp))
            ln = E.LES[c0]
            row2 = [label(zr, f'zoom ({ln})'), label(up(errmap(z(disp), z(gt[c0]), z(gt[c0]))), f'GT {ln}')] + [label(up(errmap(z(disp), z(gt[c0]), z(p[c0]))), f'{TITLE[2 + i]} {ln}: TP/FP/FN') for i, p in enumerate(P)]
            sep = lambda r: np.concatenate(sum([[x, np.full((x.shape[0], 6, 3), 255, np.uint8)] for x in r], [])[:-1], 1)
            fig = np.concatenate([sep(row1), np.full((6, sep(row1).shape[1], 3), 255, np.uint8), sep(row2)], 0)
            Image.fromarray(fig).save(op); print('saved', op, flush=True)
    print('VISDONE', flush=True)


if __name__ == '__main__':
    main()
