"""DDR scale-0.75 cache from the native DDR cache (CUA-Net-v6_2026/cache/ddr_seg_s1.0; raw DDR label TIFFs are not on this machine).
Image: LANCZOS resize of the native image by 0.75; mask: (native mask * 255) BILINEAR resize > 63 = the cache_ddr_seg.py rule applied to the
binary native mask. A check compares the 0.58 cache rebuilt this way with the existing ddr_seg_s0.58 cache for 5 images (mask IoU)."""
import os, numpy as np
from multiprocessing import Pool
from PIL import Image
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/cache/ddr_seg_s0.75'
def build(nat, scale):
    z = np.load(nat); C, H, W = z['shape']; m = np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W); size = (round(W * scale), round(H * scale))
    im = np.array(Image.fromarray(z['img']).resize(size, Image.LANCZOS), np.uint8)
    ms = np.stack([np.array(Image.fromarray((m[c] * 255).astype(np.uint8)).resize(size, Image.BILINEAR)) > 63 for c in range(C)]); return im, ms
def job(a):
    sp, f = a; dst = f'{OUT}/{sp}/{f}'
    if os.path.exists(dst): return 'skip'
    im, ms = build(f'{V6}/ddr_seg_s1.0/{sp}/{f}', 0.75); tmp = dst + '.tmp.npz'
    with open(tmp, 'wb') as fh: np.savez(fh, img=im, mask=np.packbits(ms, axis=-1), shape=np.array(ms.shape)); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, dst); return 'ok'
if __name__ == '__main__':
    fs = sorted(os.listdir(f'{V6}/ddr_seg_s0.58/train'))[:5]; ious = []
    for f in fs:
        _, ms = build(f'{V6}/ddr_seg_s1.0/train/{f}', 0.58); z = np.load(f'{V6}/ddr_seg_s0.58/train/{f}'); C, H, W = z['shape']; m0 = np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)
        if ms.shape != m0.shape: ious.append(('shape', ms.shape, m0.shape)); continue
        ious.append([round(float((ms[c] & m0[c]).sum() / max((ms[c] | m0[c]).sum(), 1)), 3) for c in range(4)])
    print('rebuild check vs existing 0.58 cache (IoU per class):', ious, flush=True)
    J = []
    for sp in ('train', 'valid'):
        os.makedirs(f'{OUT}/{sp}', exist_ok=True); J += [(sp, f) for f in sorted(os.listdir(f'{V6}/ddr_seg_s1.0/{sp}')) if f.endswith('.npz') and '.tmp' not in f]
    with Pool(8) as p: r = p.map(job, J, chunksize=2)
    print('DDR075DONE', len(J), {k: r.count(k) for k in set(r)})
