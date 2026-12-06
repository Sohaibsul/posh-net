"""Amendment 6 (2026-10-26): IDRiD-only pseudo labels on IDRiD GRADING train images (413), teacher = IDRiD-only PBR (seed 0, w 0.75 from
the IDRiD validation split), scale 0.27, same rules as pseudo_label_v9.py (grade 0 -> empty masks; grade >= 1 needs >= 1 blended-MA
component). Every grading image that duplicates an IDRiD segmentation train / test image (best match per segmentation image, normalised 64x43 grey correlation > 0.98) is
excluded. Writes cache/pseudo_idrid_s0.27/train and cache/pseudo_idrid_native/train + stats.json."""
import csv, json, os, sys, time
import numpy as np, torch
from PIL import Image
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from pbr_model import tiled_pbr, decode, render  # noqa: E402
from va_model import install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, IMN, gauss  # noqa: E402
G = '/home/sohaibsuleman/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'; S = os.path.expanduser('~/Desktop/CUA-Net/data/refined_idrid/A. Segmentation/1. Original Images')
SC = 0.27; OUT = os.path.join(V7, 'cache', 'pseudo_idrid_s0.27', 'train'); NAT = os.path.join(V7, 'cache', 'pseudo_idrid_native', 'train')


def hsig(p):
    x = np.asarray(Image.open(p).convert('L').resize((64, 43)), np.float32); return (x - x.mean()) / (x.std() + 1e-6)


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(NAT, exist_ok=True); ck = os.path.join(V7, 'stage_b', 'checkpoints', 'idronly_pbr_s0', 'best.pt')
    W = float(torch.load(ck, map_location='cpu', weights_only=False)['val']['best_w'])
    rows = list(csv.reader(open(f'{G}/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv'))); hdr = rows[0]; gi = [i for i, h in enumerate(hdr) if 'Retinopathy' in h][0]
    lab = {r[0].strip(): int(r[gi]) for r in rows[1:] if r and r[0].strip()}
    seg = [f'{S}/{sub}/{f}' for sub in ('a. Training Set', 'b. Testing Set') for f in os.listdir(f'{S}/{sub}') if not f.startswith('.')]
    names = [n for n in sorted(lab) if os.path.exists(f'{G}/1. Original Images/a. Training Set/{n}.jpg')]
    gs = np.stack([hsig(f'{G}/1. Original Images/a. Training Set/{n}.jpg') for n in names]); dupset = set()
    for p in seg:                                   # each segmentation image removes its single best match if it is a near-copy
        c = (gs * hsig(p)).mean((1, 2)); j = int(c.argmax())
        if c[j] > 0.98: dupset.add(names[j])
    keep = [(n, lab[n]) for n in names if n not in dupset]; dup = sorted(dupset)
    print('grading train', len(lab), 'duplicates of segmentation images', len(dup), 'kept pool', len(keep), flush=True)
    models = build_models([ck], torch.device('cuda')); st = dict(pool=len(keep), duplicates_removed=len(dup), kept_pos=0, dropped_pos=0, kept_neg=0, ma_comps=0, w=W)
    for n, g in keep:
        dst = os.path.join(OUT, n + '.npz')
        if os.path.exists(dst): st['kept_pos' if g else 'kept_neg'] += 1; continue
        t0 = time.time(); im = Image.open(f'{G}/1. Original Images/a. Training Set/{n}.jpg').convert('RGB'); Wn, Hn = im.size
        sm = np.array(im.resize((round(Wn * SC), round(Hn * SC)), Image.LANCZOS), np.uint8); h, w = sm.shape[:2]
        if g == 0: masks = np.zeros((4, h, w), bool); nat = np.zeros((1, Hn, Wn), bool)
        else:
            p = tiled_probs(models, sm, ps=512, overlap=0.25, flips=False, dev='cuda'); ri = 0
            if W > 0:
                _, heat, off, logr = tiled_pbr(models[0], sm, IMN, gauss, ps=512, overlap=0.25, dev='cuda'); cx, cy, r, s = decode(heat, off, logr); q = s >= 0.05
                ri = render(cx[q], cy[q], r[q], s[q], 1.0, 1.0, h, w)
            ma = (1 - W) * p[0] + W * ri; mam = ma >= 0.5; k = int(ndimage.label(mam)[1]); print(f'{n} g{g} {time.time() - t0:.1f}s MA components {k}', flush=True)
            if k == 0: st['dropped_pos'] += 1; continue
            masks = np.stack([mam, p[1] >= 0.5, p[2] >= 0.5, p[3] >= 0.5]); st['ma_comps'] += k; nat = np.array(Image.fromarray(mam).resize((Wn, Hn), Image.NEAREST))[None]
        np.savez(os.path.join(NAT, n + '.tmp.npz'), mask=np.packbits(nat, axis=-1), shape=np.array(nat.shape)); os.replace(os.path.join(NAT, n + '.tmp.npz'), os.path.join(NAT, n + '.npz'))
        np.savez(dst + '.tmp.npz', img=sm, mask=np.packbits(masks, axis=-1), shape=np.array(masks.shape)); os.replace(dst + '.tmp.npz', dst); st['kept_pos' if g else 'kept_neg'] += 1
    json.dump(st, open(os.path.join(V7, 'cache', 'pseudo_idrid_s0.27', 'stats.json'), 'w'), indent=1); print('PSEUDOIDRDONE', st, flush=True)


if __name__ == '__main__':
    main()
