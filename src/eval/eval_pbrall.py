"""P2-E7a evaluation (2026-11-24): paired comparison on the IDRiD CV fold TEST images (fold caches s04/test + nat/test), all arms
scored by this one script at native resolution: seg = tiled_probs with flips (as eval_pbr_v9), rendered maps without flips.
Per arm, lesion and w the per-image positive / negative histograms are saved, so pooled AUPR and image-bootstrap CIs over all
folds can be computed afterwards (pbrall_summary.py).
Arms: ctrl = cv_f{k}_ctrl_s0 (no rendering), pbr = cv_f{k}_pbr_s0 (MA rendered), pbrall = pbrall_f{k}_s0 (all lesions rendered)."""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr  # noqa: F401,E402  (paths + install)
from pbr_model import SegFormerPBR, tiled_pbr, decode, render  # noqa: E402
from pbr_multi import SegFormerPBRMulti, tiled_pbr_multi  # noqa: E402
from seg_infer_v6 import tiled_probs, hist_pos_neg, load_cached, IMN, gauss  # noqa: E402
WS = (0.0, 0.25, 0.5, 0.75, 1.0); N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'


def load(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False); m = (SegFormerPBRMulti if ck.get('arch', {}).get('pbr_multi') else SegFormerPBR)(4)
    m.load_state_dict(ck['model_state']); return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--pbrall_ckpt', default='')
    ap.add_argument('--out', default=f'{N}/results/pbrall'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = torch.device('cuda')
    k, s = a.fold, a.seed; c4 = f'{N}/derived/idrid_cv/f{k}'
    arms = {'ctrl': f'{N}/runs/cv_f{k}_ctrl_s{s}/best.pt', 'pbr': f'{N}/runs/cv_f{k}_pbr_s{s}/best.pt', 'pbrall': a.pbrall_ckpt or f'{N}/runs/pbrall_f{k}_s{s}/best.pt'}
    files = sorted(f for f in os.listdir(f'{c4}/s04/test') if f.endswith('.npz'))[: a.limit or None]
    HP = {arm: np.zeros((len(files), 4, len(WS), 2, 2000), np.int64) for arm in arms}
    for arm, ck in arms.items():
        model = load(ck, dev); print(arm, ck, flush=True)
        for i, f in enumerate(files):
            img, _ = load_cached(f'{c4}/s04/test/{f}'); H, W = img.shape[:2]
            z = np.load(f'{c4}/nat/test/{f}'); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
            p = tiled_probs([model], img, ps=512, overlap=0.25, flips=True, dev=dev)
            up = F.interpolate(torch.from_numpy(p)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
            rend = [None] * 4
            if arm == 'pbr':
                _, heat, off, logr = tiled_pbr(model, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr); rend[0] = render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)
            if arm == 'pbrall':
                _, q = tiled_pbr_multi(model, img, IMN, gauss, ps=512, overlap=0.25, dev=dev)
                for c in range(4):
                    heat, off, logr = q[c]; cx, cy, r, sc = decode(heat, off, logr); rend[c] = render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)
            for c in range(4):
                for j, w in enumerate(WS):
                    pr = up[c] if rend[c] is None else (1 - w) * up[c] + w * rend[c]
                    HP[arm][i, c, j, 0], HP[arm][i, c, j, 1] = hist_pos_neg(pr, gt[c])
            print(f'  {i+1}/{len(files)} {f}', flush=True)
        del model; torch.cuda.empty_cache()
    np.savez_compressed(f'{a.out}/hist_f{k}_s{s}.npz', files=np.array(files), ws=np.array(WS), **HP); print('PBRALLEVALDONE', k, flush=True)


if __name__ == '__main__':
    main()
