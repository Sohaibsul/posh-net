"""Cache the final Stage B model (B3 seed 0) lesion probabilities on the DDR lesion-segmentation cache (scale 0.58), uint8 4 x H x W
(MA, HE, EX, SE), so the MA candidate / verifier work does not recompute them. Resumable.
Usage: cache_b3_probs.py <split> <dev> <overlap> <flips 0|1>   -> CUA-Net-v7_novelty/cache/b3_probs/<split>_ov<overlap>_f<flips>/<name>.npz"""
import os, sys
import numpy as np, torch
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from seg_infer_v6 import tiled_probs, build_models, load_cached  # noqa: E402


def main():
    split, dev, ov, fl = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] == '1'
    if dev == 'cpu': torch.set_num_threads(int(os.environ.get('THREADS', '8')))
    src = os.path.join(V6, 'cache', 'ddr_seg_s0.58', split); out = os.path.join(V7, 'cache', 'b3_probs', f'{split}_ov{ov:g}_f{int(fl)}'); os.makedirs(out, exist_ok=True)
    m = build_models([os.path.join(V6, 'stage_b', 'checkpoints', 'b3_ftfix_aug_hr_p512', 'best.pt')], dev); n = 0
    for f in sorted(x for x in os.listdir(src) if x.endswith('.npz') and '.tmp' not in x):
        dst = os.path.join(out, f)
        if os.path.exists(dst): continue
        img, _ = load_cached(os.path.join(src, f))
        with torch.no_grad(): p = tiled_probs(m, img, ps=512, overlap=ov, flips=fl, dev=dev)
        np.savez_compressed(dst + '.tmp.npz', p=(p * 255).round().astype(np.uint8)); os.replace(dst + '.tmp.npz', dst); n += 1
        if n % 25 == 0: print(split, n, flush=True)
    print('B3PROBSDONE', split, n, flush=True)


if __name__ == '__main__':
    main()
