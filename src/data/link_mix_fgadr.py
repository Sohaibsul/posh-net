"""Stage B v8 (2026-10-22 evening, FGADR allowed by the user when it helps): training cache = DDR train (each linked 3x) + IDRiD train
(3x) + FGADR-Seg (1842, 1x; scale 0.8 as in v6, native masks for PBR targets); validation = DDR valid (unchanged selection rule).
FGADR is never used for validation or testing."""
import os
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'
for kind, ddr, idr, fg in (('mix_ddr_idrid_fgadr', f'{V6}/cache/ddr_seg_s0.58', f'{V7}/cache/idrid_seg_s0.27/train', f'{V6}/cache/fgadr_seg_s0.8'),
                           ('mix_ddr_idrid_fgadr_native', f'{V6}/cache/ddr_seg_s1.0', f'{V7}/cache/idrid_seg_s1.0/train', f'{V7}/cache/fgadr_seg_s1.0')):
    for sp in ('train', 'valid'):
        d = os.path.join(V7, 'cache', kind, sp); os.makedirs(d, exist_ok=True)
        src = [(os.path.join(ddr, sp), 3 if sp == 'train' else 1)] + ([(idr, 3), (fg, 1)] if sp == 'train' else [])
        for folder, n in src:
            for f in os.listdir(folder):
                if not f.endswith('.npz') or '.tmp' in f: continue
                for r in range(n):
                    t = os.path.join(d, f if n == 1 else f.replace('.npz', f'_r{r}.npz'))
                    if not os.path.exists(t): os.symlink(os.path.join(folder, f), t)
    print(kind, {sp: len(os.listdir(os.path.join(V7, 'cache', kind, sp))) for sp in ('train', 'valid')})
