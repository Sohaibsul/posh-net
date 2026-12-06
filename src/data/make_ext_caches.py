"""P2-E5b caches: MAPLES-DR (official 138/60; 10 train images -> validation, seed 0) and e-ophtha-MA (5-fold by image, seed 0,
MA and healthy images stratified). Image resized by the FOV rule s = 0.40 x 3411 / FOV; masks at that scale (> 63 after bilinear)
and at native resolution. Format = v7 IDRiD cache (img, packbits mask (4,H,W), shape). e-ophtha: only MA annotated (train MA-only)."""
import os, sys, json, glob, numpy as np
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b')
src = open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b/eval_ext.py').read(); ns = {'np': np, 'os': os, 'Image': Image}
exec(src[src.index('D_IDRID'):src.index('\n\ndef main')], ns); fov, ext_list = ns['fov'], ns['ext_list']
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/derived'; CL = ['MA', 'HE', 'EX', 'SE']
def work(job):
    ds, key, e = job; out = {}
    im = Image.open(e['img']).convert('RGB'); W, H = im.size; s = 0.40 * 3411.0 / fov(im)
    for tag, sc in (('s04', s), ('nat', 1.0)):
        d = f'{N}/{ds}_all/{tag}'; os.makedirs(d, exist_ok=True); dst = f'{d}/{os.path.splitext(key)[0]}.npz'
        if os.path.exists(dst): continue
        size = (round(W * sc), round(H * sc)); x = im.resize(size, Image.LANCZOS) if sc != 1.0 else im; ms = []
        for c in CL:
            p = e.get(c)
            if p and os.path.exists(p):
                m = Image.open(p).convert('L').point(lambda v: 255 if v > 0 else 0)
                if m.size != (W, H): m = m.resize((W, H), Image.NEAREST)
                ms.append(np.array(m.resize(size, Image.BILINEAR) if sc != 1.0 else m) > 63)
            else: ms.append(np.zeros((size[1], size[0]), bool))
        np.savez(dst + '.tmp.npz', img=np.array(x, np.uint8), mask=np.packbits(np.stack(ms), axis=-1), shape=np.array(np.stack(ms).shape)); os.replace(dst + '.tmp.npz', dst)
    return key
def link(ds, k, split, names):
    for tag in ('s04', 'nat'):
        d = f'{N}/{ds}_cv/f{k}/{tag}/{split}'; os.makedirs(d, exist_ok=True)
        for b in names:
            b = os.path.splitext(b)[0]
            if not os.path.exists(f'{d}/{b}.npz'): os.symlink(f'{N}/{ds}_all/{tag}/{b}.npz', f'{d}/{b}.npz')
if __name__ == '__main__':
    info = {}
    for ds in ('maples', 'eophtha'):
        E = ext_list(ds)
        with Pool(6) as p: p.map(work, [(ds, k, e) for k, e in E.items()])
        keys = sorted(E); rng = np.random.default_rng(0)
        if ds == 'maples':
            L = '/mnt/cuanet/folder2/disk2/data/maples_dr/labels'; te = sorted(f[:-4] + '.tif' for f in os.listdir(f'{L}/test/Microaneurysms')); tr = sorted(set(keys) - set(te))
            va = sorted(rng.choice(tr, 10, replace=False).tolist()); tr = sorted(set(tr) - set(va)); folds = [dict(train=tr, valid=va, test=te)]
        else:
            ma = [k for k in keys if 'MA' in E[k]]; he = [k for k in keys if 'MA' not in E[k]]; fm = np.array_split(rng.permutation(ma), 5); fh = np.array_split(rng.permutation(he), 5); folds = []
            for k in range(5):
                te = sorted(list(fm[k]) + list(fh[k])); rest = sorted(set(keys) - set(te)); r = np.random.default_rng(100 + k)
                rma = [x for x in rest if 'MA' in E[x]]; va = sorted(r.choice(rma, 10, replace=False).tolist() + r.choice([x for x in rest if x not in rma], 5, replace=False).tolist())
                folds.append(dict(train=sorted(set(rest) - set(va)), valid=va, test=te))
        for k, f in enumerate(folds):
            for sp in ('train', 'valid', 'test'): link(ds, k, sp, f[sp])
            print(ds, 'fold', k, {sp: len(f[sp]) for sp in f})
        info[ds] = folds
    json.dump(info, open(f'{N}/ext_folds.json', 'w'), indent=1); print('EXTCACHEDONE')
