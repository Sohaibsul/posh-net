"""IDRiD (official 44/10 split) scale-0.75 cache from the native cache (CUA-Net-v7_novelty/cache/idrid_only_native), same rule as make_ddr075.py.
Check: the 0.55 cache rebuilt this way is compared with the existing idrid_only055 cache (image mean abs diff, mask IoU)."""
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from make_ddr075 import build
C7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/cache/idrid_only075'
def job(a):
    sp, f = a; dst = f'{OUT}/{sp}/{f}'
    if os.path.exists(dst): return 'skip'
    im, ms = build(f'{C7}/idrid_only_native/{sp}/{f}', 0.75); tmp = dst + '.tmp.npz'
    with open(tmp, 'wb') as fh: np.savez(fh, img=im, mask=np.packbits(ms, axis=-1), shape=np.array(ms.shape)); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, dst); return 'ok'
if __name__ == '__main__':
    chk = []
    for f in sorted(os.listdir(f'{C7}/idrid_only055/train'))[:3]:
        im, ms = build(f'{C7}/idrid_only_native/train/{f}', 0.55); z = np.load(f'{C7}/idrid_only055/train/{f}'); C, H, W = z['shape']
        m0 = np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)
        chk.append((f, ms.shape == m0.shape, round(float(np.abs(im.astype(int) - z['img'].astype(int)).mean()), 3), [round(float((ms[c] & m0[c]).sum() / max((ms[c] | m0[c]).sum(), 1)), 3) for c in range(4)]))
    print('rebuild check vs idrid_only055:', chk, flush=True)
    J = []
    for sp in ('train', 'valid'):
        os.makedirs(f'{OUT}/{sp}', exist_ok=True); J += [(sp, f) for f in sorted(os.listdir(f'{C7}/idrid_only_native/{sp}')) if f.endswith('.npz')]
    open(f'{OUT}/SPLIT.txt', 'w').write(open(f'{C7}/idrid_only055/SPLIT.txt').read())
    with Pool(6) as p: r = p.map(job, J)
    print('IDRID075DONE', len(J), {k: r.count(k) for k in set(r)})
