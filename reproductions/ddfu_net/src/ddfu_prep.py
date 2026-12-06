"""P2-E20 pre-processing (DDFU-Net paper): crop to the field-of-view bounding box, resize to 512 x 512 (image bilinear, labels nearest).
Source: the native-resolution caches all our models use (same images, same masks; channel order MA, HE, EX, SE).
Output derived/ddfu512/{ddr,idrid}/{train,valid,test}/<name>.npz: img (512,512,3) uint8, lab (512,512) uint8 in paper order
0 bg, 1 EX, 2 SE, 3 HE, 4 MA (overlaps -> rarer class: MA > SE > HE > EX), m512 packed (4,512,512) per-lesion nearest masks in
our order (MA, HE, EX, SE) for the 512 protocol, box (y0, y1, x0, x1) of the crop in native pixels, shape (H, W)."""
import os, sys
import numpy as np
from PIL import Image
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, f'{V6}/stage_b/code')
from seg_infer_v6 import load_cached  # noqa: E402
S = 512; PAPER = {2: 1, 3: 2, 1: 3, 0: 4}  # our channel -> paper class (EX 1, SE 2, HE 3, MA 4)


def sources():
    out = []
    for sp in ('train', 'valid', 'test'):
        d = f'{V6}/cache/ddr_seg_s1.0/{sp}'
        out += [('ddr', sp, f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('.npz') and '.tmp' not in f]
    for sp in ('train', 'valid'):
        d = f'{N}/derived/idrid_off/native/{sp}'
        out += [('idrid', sp, f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('.npz')]
    seen = {}
    for k in range(5):
        d = f'{N}/derived/idrid_cv/f{k}/nat/test'
        for f in os.listdir(d):
            if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: seen.setdefault(f, f'{d}/{f}')
    out += [('idrid', 'test', seen[f]) for f in sorted(seen)]
    return out


def fov_box(img):
    r = img[:, :, 0].astype(np.float32); m = r > max(15.0, 0.08 * np.percentile(r, 99))
    rows = np.where(m.mean(1) > 0.02)[0]; cols = np.where(m.mean(0) > 0.02)[0]
    if not len(rows) or not len(cols): return 0, img.shape[0], 0, img.shape[1]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def main():
    src = sources(); n = {}
    for ds, sp, p in src:
        n[(ds, sp)] = n.get((ds, sp), 0) + 1
    print(n, flush=True)
    assert n == {('ddr', 'train'): 383, ('ddr', 'valid'): 149, ('ddr', 'test'): 225, ('idrid', 'train'): 44, ('idrid', 'valid'): 10, ('idrid', 'test'): 27}, n
    for i, (ds, sp, p) in enumerate(src):
        o = f'{N}/derived/ddfu512/{ds}/{sp}/{os.path.basename(p)}'
        if os.path.exists(o): continue
        os.makedirs(os.path.dirname(o), exist_ok=True)
        img, gt = load_cached(p); H, W = img.shape[:2]; y0, y1, x0, x1 = fov_box(img)
        im = np.array(Image.fromarray(img[y0:y1, x0:x1]).resize((S, S), Image.BILINEAR))
        m = np.stack([np.array(Image.fromarray(gt[c, y0:y1, x0:x1].astype(np.uint8) * 255).resize((S, S), Image.NEAREST)) > 127 for c in range(4)])
        lab = np.zeros((S, S), np.uint8)
        for c in (2, 1, 3, 0):  # EX, HE, SE, MA: later wins
            lab[m[c]] = PAPER[c]
        np.savez_compressed(o + '.tmp.npz', img=im, lab=lab, m512=np.packbits(m, axis=-1), box=np.array([y0, y1, x0, x1]), shape=np.array([H, W]))
        os.replace(o + '.tmp.npz', o)
        if i % 100 == 0: print(i, ds, sp, os.path.basename(p), (y0, y1, x0, x1), (H, W), flush=True)
    print('PREPDONE', flush=True)


if __name__ == '__main__':
    main()
