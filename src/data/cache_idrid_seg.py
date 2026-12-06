"""Stage B v8 (2026-10-22): IDRiD (thesis root dataset) lesion-segmentation TRAIN images in the DDR cache format, and a mixed DDR + IDRiD
training cache for the 'add the root dataset' experiment. IDRiD TEST images are never cached here (they are only read by eval_pbr.py).
  cache/idrid_seg_s<scale>/train/<name>.npz : image LANCZOS x scale (0.27 = the input scale chosen on IDRiD train, chain A), masks as cache_ddr_seg
  cache/idrid_seg_s1.0/train/<name>.npz     : native-resolution masks (PBR centre / radius targets)
  cache/mix_ddr_idrid/{train,valid}          : symlinks; train = DDR train (383) + IDRiD train (54, each linked 3x so that IDRiD is ~30 % of
                                               the samples), valid = DDR valid (unchanged epoch-selection rule); native_mix likewise."""
import os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'
IDRID = os.path.expanduser('~/Desktop/CUA-Net/data/refined_idrid/A. Segmentation'); SUB = 'a. Training Set'
DIRS = {'MA': '1. Microaneurysms', 'HE': '2. Haemorrhages', 'EX': '3. Hard Exudates', 'SE': '4. Soft Exudates'}; CL = list(DIRS)


def work(job):
    fn, scale = job; base = os.path.splitext(fn)[0]; out = os.path.join(V7, 'cache', f'idrid_seg_s{scale}', 'train'); dst = os.path.join(out, base + '.npz')
    if os.path.exists(dst): return 0
    im = Image.open(os.path.join(IDRID, '1. Original Images', SUB, fn)).convert('RGB'); size = (round(im.size[0] * scale), round(im.size[1] * scale))
    if scale != 1.0: im = im.resize(size, Image.LANCZOS)
    ms = []
    for c in CL:
        p = os.path.join(IDRID, '2. All Segmentation Groundtruths', SUB, DIRS[c], f'{base}_{c}.tif')
        if os.path.exists(p):
            m = Image.open(p).convert('L').point(lambda v: 255 if v > 0 else 0)
            ms.append(np.array(m.resize(size, Image.BILINEAR) if scale != 1.0 else m) > 63)
        else: ms.append(np.zeros((size[1], size[0]), bool))
    np.savez(dst + '.tmp.npz', img=np.array(im, np.uint8), mask=np.packbits(np.stack(ms), axis=-1), shape=np.array(np.stack(ms).shape)); os.replace(dst + '.tmp.npz', dst); return 1


def link_mix(scale):
    for kind, ddr, idr in (('mix_ddr_idrid', os.path.join(V6, 'cache', 'ddr_seg_s0.58'), os.path.join(V7, 'cache', f'idrid_seg_s{scale}')),
                           ('mix_ddr_idrid_native', os.path.join(V6, 'cache', 'ddr_seg_s1.0'), os.path.join(V7, 'cache', 'idrid_seg_s1.0'))):
        for sp in ('train', 'valid'):
            d = os.path.join(V7, 'cache', kind, sp); os.makedirs(d, exist_ok=True)
            for f in os.listdir(os.path.join(ddr, sp)):
                if f.endswith('.npz') and not os.path.exists(os.path.join(d, f)): os.symlink(os.path.join(ddr, sp, f), os.path.join(d, f))
            if sp == 'train':
                for f in os.listdir(os.path.join(idr, 'train')):
                    for r in range(3):
                        t = os.path.join(d, f.replace('.npz', f'_r{r}.npz'))
                        if not os.path.exists(t): os.symlink(os.path.join(idr, 'train', f), t)


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 0.27; files = sorted(f for f in os.listdir(os.path.join(IDRID, '1. Original Images', SUB)) if not f.startswith('.'))
    for s in (scale, 1.0): os.makedirs(os.path.join(V7, 'cache', f'idrid_seg_s{s}', 'train'), exist_ok=True)
    with Pool(6) as p: n = sum(p.map(work, [(f, s) for f in files for s in (scale, 1.0)]))
    link_mix(scale); print('IDRIDCACHEDONE', len(files), 'new', n, flush=True)


if __name__ == '__main__':
    main()
