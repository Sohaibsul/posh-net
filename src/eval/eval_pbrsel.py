"""P2-E7b evaluation (2026-11-24): paired comparison on the IDRiD CV fold TEST images, all arms through this one script, scored at
native resolution (seg: tiled_probs with flips as eval_pbr_v9; rendered map without flips, blended only on the lesion that has the tower).
PRIMARY: final-epoch weights (latest.pt, epoch 30) of every arm. Saves per-image pos/neg histograms (arm x lesion x w)."""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr  # noqa: F401,E402
from pbr_model import SegFormerPBR, tiled_pbr, decode, render  # noqa: E402
from pbr_sel import SegFormerPBRSel, LES  # noqa: E402
from seg_infer_v6 import tiled_probs, hist_pos_neg, load_cached, IMN, gauss  # noqa: E402
WS = (0.0, 0.25, 0.5, 0.75, 1.0); N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, default=-1); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--ckpt', default='latest.pt')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--arms', default='ctrl,pbr,pbrhe,pbrex,pbrse'); ap.add_argument('--out', default=f'{N}/results/pbrsel')
    ap.add_argument('--dataset', default='idrid', choices=['idrid', 'ddr'], help='ddr: DDR test (225), arms ddrfull (MA tower) and ddrpbr{he,ex,se}'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); k, s = a.fold, a.seed; c4 = f'{N}/derived/idrid_cv/f{k}'
    DS, DN = (f'{c4}/s04/test', f'{c4}/nat/test') if a.dataset == 'idrid' else ('/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/ddr_seg_s0.58/test', '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/ddr_seg_s1.0/test')
    files = sorted(f for f in os.listdir(DS) if f.endswith('.npz') and '.tmp' not in f)[: a.limit or None]; HP = {}
    for arm in a.arms.split(','):
        if a.dataset == 'ddr': path = f'{N}/runs/{arm}_s{s}/{a.ckpt}'
        else: path = f'{N}/runs/cv_f{k}_{arm}_s{s}/{a.ckpt}' if arm in ('ctrl', 'pbr') else f'{N}/runs/{arm}_f{k}_s{s}/{a.ckpt}'
        if not os.path.exists(path): print('MISSING', path, flush=True); continue
        les = arm[-2:].upper(); plain = arm in ('ctrl', 'pbr', 'ddrfull')
        lk = 0 if arm in ('pbr', 'ddrfull') else (None if arm == 'ctrl' else LES.index(les))
        model = SegFormerPBR(4) if plain else SegFormerPBRSel(les, 4)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model_state']); model.to(dev).eval(); print(arm, path, flush=True)
        H_ = np.zeros((len(files), 4, len(WS), 2, 2000), np.int64)
        for i, f in enumerate(files):
            img, _ = load_cached(f'{DS}/{f}'); H, W = img.shape[:2]
            z = np.load(f'{DN}/{f}'); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
            p = tiled_probs([model], img, ps=512, overlap=0.25, flips=True, dev=dev)
            up = F.interpolate(torch.from_numpy(p)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy(); rend = None
            if lk is not None:
                _, heat, off, logr = tiled_pbr(model, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr); rend = render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)
            for c in range(4):
                for j, w in enumerate(WS):
                    pr = (1 - w) * up[c] + w * rend if (c == lk) else up[c]
                    H_[i, c, j, 0], H_[i, c, j, 1] = hist_pos_neg(pr, gt[c])
        HP[arm] = H_; del model; torch.cuda.empty_cache(); print('  done', arm, flush=True)
    tag = a.ckpt.replace('.pt', '')
    np.savez_compressed(f'{a.out}/hist_f{k}_s{s}_{tag}.npz' if a.dataset == 'idrid' else f'{a.out}/hist_ddr_s{s}_{tag}.npz', files=np.array(files), ws=np.array(WS), **HP); print('PBRSELEVALDONE', k, tag, flush=True)


if __name__ == '__main__':
    main()
