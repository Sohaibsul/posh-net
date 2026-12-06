"""Amendment 5 (2026-10-26): grade-cleaned pseudo-labels for semi-supervised Stage B on DDR GRADING TRAIN images.
Teacher = PBR ensemble (3 seeds, DDR-only, w 0.25), no flip TTA and peaks >= 0.05 rendered (speed). Writes cache/pseudo_ddr_s0.58/train/<name>.npz (image at 0.58 + 4 lesion masks, DDR
cache format) and cache/pseudo_ddr_native/train/<name>.npz (native-resolution MA = discs of confident peaks; mask + shape only).
Excluded: every lesion-segmentation image (train / valid / test) and every grading valid / test image. Resumable; GPU."""
import os, random, sys, json, time
import numpy as np, torch
from PIL import Image
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from pbr_model import tiled_pbr, decode, render  # noqa: E402
from va_model import install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, IMN, gauss  # noqa: E402
D = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset'); SC, W = 0.58, 0.25
OUT = os.path.join(V7, 'cache', 'pseudo_ddr_s0.58', 'train'); NAT = os.path.join(V7, 'cache', 'pseudo_ddr_native', 'train')


def pack(m): return np.packbits(m, axis=-1)


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(NAT, exist_ok=True)
    seg = set().union(*[set(os.listdir(f'{D}/lesion_segmentation/{s}/image')) for s in ('train', 'valid', 'test')])
    rows = [l.split() for l in open(f'{D}/DR_grading/train.txt') if len(l.split()) == 2]; rows = [(f, int(g)) for f, g in rows if int(g) < 5 and f not in seg]
    rng = random.Random(0); pos = [r for r in rows if r[1] >= 1]; neg = [r for r in rows if r[1] == 0]; rng.shuffle(pos); rng.shuffle(neg)
    dev = torch.device('cuda'); models = build_models([os.path.join(V7, 'stage_b', 'checkpoints', f'ma_pbr_s{s}', 'best.pt') for s in range(3)], dev)
    st = dict(pool=len(rows), pool_pos=len(pos), pool_neg=len(neg), kept_pos=0, dropped_pos=0, kept_neg=0, ma_peaks=0)
    def done(): return len([f for f in os.listdir(OUT) if f.endswith('.npz')])
    for f, g in pos + neg:
        if g >= 1 and st['kept_pos'] >= 1400: continue
        if g == 0 and st['kept_neg'] >= 500: continue
        if st['kept_pos'] >= 1400 and st['kept_neg'] >= 500: break
        base = os.path.splitext(f)[0]; dst = os.path.join(OUT, base + '.npz')
        if os.path.exists(dst): st['kept_pos' if g else 'kept_neg'] += 1; continue
        t0 = time.time(); im = Image.open(os.path.join(D, 'DR_grading', 'train', f)).convert('RGB'); Wn, Hn = im.size
        sm = np.array(im.resize((round(Wn * SC), round(Hn * SC)), Image.LANCZOS), np.uint8); h, w = sm.shape[:2]
        if g == 0:
            masks = np.zeros((4, h, w), bool); nat = np.zeros((1, Hn, Wn), bool)
        else:
            p = tiled_probs(models, sm, ps=512, overlap=0.25, flips=False, dev=dev); ri = 0
            for m in models:
                _, heat, off, logr = tiled_pbr(m, sm, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr)
                q = s >= 0.05; ri = ri + render(cx[q], cy[q], r[q], s[q], 1.0, 1.0, h, w) / len(models)   # peaks < 0.05 add < 0.0125 to the blend
            ma = (1 - W) * p[0] + W * ri; mam = ma >= 0.5; npk = int(ndimage.label(mam)[1])
            print(f'{f} g{g} {Wn}x{Hn} {time.time() - t0:.1f}s MA components {npk}', flush=True)
            if npk == 0: st['dropped_pos'] += 1; continue          # grade >= 1 but no confident MA -> dropped
            masks = np.stack([mam, p[1] >= 0.5, p[2] >= 0.5, p[3] >= 0.5]); st['ma_peaks'] += npk
            nat = np.array(Image.fromarray(mam).resize((Wn, Hn), Image.NEAREST))[None]          # native MA mask for the PBR centre / radius targets
        np.savez(os.path.join(NAT, base + '.tmp.npz'), mask=pack(nat), shape=np.array(nat.shape)); os.replace(os.path.join(NAT, base + '.tmp.npz'), os.path.join(NAT, base + '.npz'))
        np.savez(dst + '.tmp.npz', img=sm, mask=pack(masks), shape=np.array(masks.shape)); os.replace(dst + '.tmp.npz', dst)
        st['kept_pos' if g else 'kept_neg'] += 1
        if done() % 100 == 0: print('PSEUDO', done(), st, flush=True)
    json.dump(st, open(os.path.join(V7, 'cache', 'pseudo_ddr_s0.58', 'stats.json'), 'w'), indent=1); print('PSEUDODONE', st, flush=True)


if __name__ == '__main__':
    main()
