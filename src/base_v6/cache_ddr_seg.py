"""Cache DDR lesion-segmentation images at the training scale, with exactly the preprocessing of the v5 ScaledDDR loader
(src/stage_b_segformer/train_combined.py): image LANCZOS resize by `scale`; each mask 'L' -> (v > 0) * 255 -> BILINEAR resize
to the scaled size -> > 63. Output <out>/<split>/<name>.npz with img uint8 (H, W, 3) and mask bool (4, H, W) in MA, HE, EX, SE order.
Resumable, fsync'd, atomic."""
import argparse, os
from multiprocessing import Pool
import numpy as np
from PIL import Image

ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset/lesion_segmentation'); CL = ['MA', 'HE', 'EX', 'SE']
HERE = os.path.dirname(os.path.abspath(__file__))


def work(job):
    split, fn, scale, out = job
    dst = os.path.join(out, split, os.path.splitext(fn)[0] + '.npz')
    if os.path.exists(dst): return 'skip'
    lab = os.path.join(ROOT, split, 'segmentation label' if split == 'valid' else 'label'); base = os.path.splitext(fn)[0]
    im = Image.open(os.path.join(ROOT, split, 'image', fn)).convert('RGB'); size = (round(im.size[0] * scale), round(im.size[1] * scale))
    im = im.resize(size, Image.LANCZOS); ms = []
    for c in CL:
        p = os.path.join(lab, c, base + '.tif')
        if os.path.exists(p):
            m = Image.open(p).convert('L').point(lambda v: 255 if v > 0 else 0).resize(size, Image.BILINEAR); ms.append(np.array(m) > 63)
        else: ms.append(np.zeros((size[1], size[0]), bool))
    tmp = dst + '.tmp.npz'
    with open(tmp, 'wb') as fh:
        np.savez(fh, img=np.array(im, np.uint8), mask=np.packbits(np.stack(ms), axis=-1), shape=np.array(np.stack(ms).shape)); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, dst); return 'ok'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scale', type=float, default=0.58); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default=None); a = ap.parse_args(); out = a.out or os.path.join(HERE, '..', '..', 'cache', f'ddr_seg_s{a.scale}')
    jobs = []
    for s in ('train', 'valid', 'test'):
        os.makedirs(os.path.join(out, s), exist_ok=True); jobs += [(s, f, a.scale, out) for f in sorted(os.listdir(os.path.join(ROOT, s, 'image'))) if not f.startswith('.')]
    with Pool(a.workers) as p: r = p.map(work, jobs, chunksize=2)
    print('DDRCACHEDONE', len(jobs), {k: r.count(k) for k in set(r)}, out)


if __name__ == '__main__':
    main()
