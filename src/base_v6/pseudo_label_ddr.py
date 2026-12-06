"""Semi-supervised Stage B (2026-10-21): pseudo-labels on unlabeled DDR grading images (self-training, teacher = current final Stage B
model, B3 3-seed ensemble). Unlabeled pool = DDR GRADING TRAIN only, minus every image that is also in the lesion-segmentation train /
valid / TEST sets (152 lesion-seg test images are in grading train; they must never be used). Ungradable images are skipped.
Sampling: --n images, 75% with DR grade >= 1 (where lesions are), 25% grade 0, fixed seed. Teacher inference at the training scale 0.58
(tiles 512, no overlap, no flips); per-lesion thresholds = the validation-optimal Dice thresholds of the teacher (metrics_b.json), so the
pseudo masks follow the validation operating point. Output: cache/ddr_pseudo_s0.58/<name>.npz in the DDR cache format (img, mask).
Resumable, atomic."""
import argparse, json, os, random, sys
import numpy as np, torch
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from seg_infer_v6 import tiled_probs, build_models  # noqa: E402
V6 = os.path.abspath(os.path.join(HERE, '..', '..')); G = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=2000); ap.add_argument('--scale', type=float, default=0.58); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(V6, 'cache', 'ddr_pseudo_s0.58')); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    lab = {l.split()[0]: int(l.split()[1]) for l in open(f'{G}/DR_grading/train.txt') if len(l.split()) == 2}
    seg = set().union(*(os.listdir(f'{G}/lesion_segmentation/{s}/image') for s in ('train', 'valid', 'test')))
    pool = sorted(n for n, g in lab.items() if g < 5 and n not in seg); rng = random.Random(a.seed)
    dr, nodr = [n for n in pool if lab[n] >= 1], [n for n in pool if lab[n] == 0]; rng.shuffle(dr); rng.shuffle(nodr)
    pick = sorted(dr[: int(0.75 * a.n)] + nodr[: a.n - int(0.75 * a.n)])
    thr = json.load(open(os.path.join(V6, 'stage_b', 'results', 'metrics_b.json')))['models']['B3 ensemble (final)']['threshold_from_valid']
    print(f'unlabeled pool {len(pool)} (lesion-seg images removed: {len(set(lab) & seg)}); picked {len(pick)}; thresholds MA/HE/EX/SE {thr}', flush=True)
    json.dump(dict(files=pick, thresholds=thr, scale=a.scale), open(os.path.join(a.out, '_selection.json'), 'w'), indent=1)
    C = os.path.join(V6, 'stage_b', 'checkpoints'); models = build_models([f'{C}/b3_ftfix_aug_hr_p512{s}/best.pt' for s in ('', '_s1', '_s2')], 'cuda')
    for i, n in enumerate(pick):
        dst = os.path.join(a.out, os.path.splitext(n)[0] + '.npz')
        if os.path.exists(dst): continue
        im = Image.open(f'{G}/DR_grading/train/{n}').convert('RGB'); im = im.resize((round(im.size[0] * a.scale), round(im.size[1] * a.scale)), Image.LANCZOS); x = np.array(im, np.uint8)
        p = tiled_probs(models, x, ps=512, overlap=0.0, flips=False, dev='cuda'); m = np.stack([p[c] > thr[c] for c in range(4)])
        np.savez(dst + '.tmp.npz', img=x, mask=np.packbits(m, axis=-1), shape=np.array(m.shape)); os.replace(dst + '.tmp.npz', dst)   # cache_ddr_seg.py format (packed mask + shape)
        if (i + 1) % 100 == 0: print('pseudo-labelled', i + 1, flush=True)
    print('PSEUDODONE', len(pick), flush=True)


if __name__ == '__main__':
    main()
