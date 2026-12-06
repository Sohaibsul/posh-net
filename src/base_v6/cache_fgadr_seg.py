"""Cache FGADR-Seg (1842 images, 1280 x 1280, masks for MA / HE / EX / SE) in the DDR cache format (npz: img uint8 (H, W, 3), mask bool
(4, H, W) in MA, HE, EX, SE order) as extra Stage B training data (2026-10-21). Scale 0.8 brings the FGADR retina (~1200 px) to the size of a
DDR retina at the DDR training scale 0.58 (~1000 px). Mask processing as cache_ddr_seg.py (> 0 -> BILINEAR resize -> > 63).
FGADR is never used for Stage B validation or testing (those stay DDR). Resumable, atomic."""
import argparse, os
from multiprocessing import Pool
import numpy as np
from PIL import Image
ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/fgadr/FGADR-Seg-set_Release/Seg-set')
MASKS = ['Microaneurysms_Masks', 'Hemohedge_Masks', 'HardExudate_Masks', 'SoftExudate_Masks']   # MA, HE, EX, SE


def work(job):
    fn, scale, out = job; dst = os.path.join(out, os.path.splitext(fn)[0] + '.npz')
    if os.path.exists(dst): return 'skip'
    im = Image.open(os.path.join(ROOT, 'Original_Images', fn)).convert('RGB'); size = (round(im.size[0] * scale), round(im.size[1] * scale)); ms = []
    for d in MASKS:
        p = os.path.join(ROOT, d, fn)
        m = (np.array(Image.open(p).convert('L')) > 0).astype(np.uint8) * 255 if os.path.exists(p) else np.zeros((im.size[1], im.size[0]), np.uint8)
        ms.append(np.array(Image.fromarray(m).resize(size, Image.BILINEAR)) > 63)
    m = np.stack(ms); np.savez(dst + '.tmp.npz', img=np.array(im.resize(size, Image.LANCZOS), np.uint8), mask=np.packbits(m, axis=-1), shape=np.array(m.shape)); os.replace(dst + '.tmp.npz', dst); return 'ok'   # cache_ddr_seg.py format (packed mask + shape)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scale', type=float, default=0.8); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--out', default=None); a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'cache', f'fgadr_seg_s{a.scale}'); os.makedirs(out, exist_ok=True)
    jobs = [(f, a.scale, out) for f in sorted(os.listdir(os.path.join(ROOT, 'Original_Images'))) if not f.startswith('.')]
    with Pool(a.workers) as p: r = list(p.imap_unordered(work, jobs, chunksize=8))
    print('FGADRCACHEDONE', len(jobs), {k: r.count(k) for k in set(r)}, out)


if __name__ == '__main__':
    main()
