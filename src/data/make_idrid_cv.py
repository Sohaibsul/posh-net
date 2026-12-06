"""P2-E4: IDRiD 5-fold CV over all 81 segmentation images. Caches (scale 0.40 and native) for the 27 official test images are
built here in the same format as v7 cache/idrid_seg_s*/train; the 54 train caches are symlinked from v7. Folds: random (seed 0),
sizes 17/16/16/16/16. For fold k: test = fold k; validation = 10 images drawn (seed 100+k) from the other 64-65; train = the rest."""
import os, json, numpy as np
from multiprocessing import Pool
from PIL import Image
D = '/mnt/cuanet/folder2/disk2'; V7 = f'{D}/CUA-Net-v7_novelty'; N = f'{D}/CUA-Net-v10_phase32'
IDRID = f'{D}/data/refined_idrid/A. Segmentation'; DIRS = {'MA': '1. Microaneurysms', 'HE': '2. Haemorrhages', 'EX': '3. Hard Exudates', 'SE': '4. Soft Exudates'}
ALL = {s: f'{N}/derived/idrid_all/s{s}' for s in (0.4, 1.0)}
def work(job):
    fn, scale = job; base = os.path.splitext(fn)[0]; dst = f'{ALL[scale]}/{base}.npz'
    if os.path.exists(dst): return 0
    sub = 'b. Testing Set'; im = Image.open(f'{IDRID}/1. Original Images/{sub}/{fn}').convert('RGB'); size = (round(im.size[0] * scale), round(im.size[1] * scale))
    if scale != 1.0: im = im.resize(size, Image.LANCZOS)
    ms = []
    for c, d in DIRS.items():
        p = f'{IDRID}/2. All Segmentation Groundtruths/{sub}/{d}/{base}_{c}.tif'
        if os.path.exists(p):
            m = Image.open(p).convert('L').point(lambda v: 255 if v > 0 else 0); ms.append(np.array(m.resize(size, Image.BILINEAR) if scale != 1.0 else m) > 63)
        else: ms.append(np.zeros((size[1], size[0]), bool))
    np.savez(dst + '.tmp.npz', img=np.array(im, np.uint8), mask=np.packbits(np.stack(ms), axis=-1), shape=np.array(np.stack(ms).shape)); os.replace(dst + '.tmp.npz', dst); return 1
if __name__ == '__main__':
    for s in ALL: os.makedirs(ALL[s], exist_ok=True)
    tr = sorted(f[:-4] for f in os.listdir(f'{V7}/cache/idrid_seg_s0.4/train') if f.endswith('.npz'))
    te = sorted(f for f in os.listdir(f'{IDRID}/1. Original Images/b. Testing Set') if not f.startswith('.'))
    for s, src in ((0.4, 'idrid_seg_s0.4'), (1.0, 'idrid_seg_s1.0')):
        for b in tr:
            t = f'{ALL[s]}/{b}.npz'
            if not os.path.exists(t): os.symlink(f'{V7}/cache/{src}/train/{b}.npz', t)
    with Pool(6) as p: n = sum(p.map(work, [(f, s) for f in te for s in ALL]))
    names = tr + [os.path.splitext(f)[0] for f in te]; split = {b: ('test' if b in {os.path.splitext(f)[0] for f in te} else 'train') for b in names}
    rng = np.random.default_rng(0); perm = rng.permutation(len(names)); folds = np.array_split(perm, 5); info = {'official_split': split, 'folds': []}
    for k, idx in enumerate(folds):
        test = sorted(names[i] for i in idx); rest = sorted(set(names) - set(test)); r = np.random.default_rng(100 + k); val = sorted(r.choice(rest, 10, replace=False).tolist()); trn = sorted(set(rest) - set(val))
        info['folds'].append(dict(test=test, valid=val, train=trn))
        for s, tag in ((0.4, 's04'), (1.0, 'nat')):
            for sp, lst in (('train', trn), ('valid', val), ('test', test)):
                d = f'{N}/derived/idrid_cv/f{k}/{tag}/{sp}'; os.makedirs(d, exist_ok=True)
                for b in lst:
                    if not os.path.exists(f'{d}/{b}.npz'): os.symlink(f'{ALL[s]}/{b}.npz', f'{d}/{b}.npz')
        print(f'fold {k}: train {len(trn)} valid {len(val)} test {len(test)} (official-test images in test: {sum(split[b]=="test" for b in test)})')
    json.dump(info, open(f'{N}/derived/idrid_cv/folds.json', 'w'), indent=1); print('CVDONE new caches', n)
