"""Microaneurysm channel from a second model set at a different input scale (2026-10-21).
HE / EX / SE always come from the base ensemble (B3, scale 0.58); MA = (1 - w) * base MA + w * MA-model MA, for every w in --weights.
Scored at native resolution exactly like eval_seg_v6.py. Run on the VALIDATION split to choose w (and the MA model), then once on test.
Writes <out>_w<w>.npz (same layout as eval_seg_v6.py, so metrics_b.py / paired_seg.py work) and <out>.txt."""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from seg_infer_v6 import tiled_probs, hist_pos_neg, ap_from_hist, build_models  # noqa: E402
ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset/lesion_segmentation'); CL = ['MA', 'HE', 'EX', 'SE']


def probs_at(models, im, scale, ps, H, W):
    w0, h0 = im.size; sm = im.resize((round(w0 * scale), round(h0 * scale)), Image.LANCZOS)
    p = tiled_probs(models, np.array(sm, np.uint8), ps=ps, overlap=0.25, flips=True, dev='cuda')
    return F.interpolate(torch.from_numpy(p)[None], size=(H, W), mode='bilinear', align_corners=False, antialias=(H < p.shape[1]))[0].numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', nargs='+', required=True); ap.add_argument('--base_scale', type=float, default=0.58)
    ap.add_argument('--ma', nargs='+', required=True); ap.add_argument('--ma_scale', type=float, required=True); ap.add_argument('--split', default='valid')
    ap.add_argument('--weights', default='0,0.25,0.5,0.75,1'); ap.add_argument('--patch', type=int, default=512); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--out', required=True); a = ap.parse_args()
    ws = [float(x) for x in a.weights.split(',')]; base, mam = build_models(a.base, 'cuda'), build_models(a.ma, 'cuda')
    d = os.path.join(ROOT, a.split); lab = os.path.join(d, 'segmentation label' if a.split == 'valid' else 'label')
    files = sorted(x for x in os.listdir(os.path.join(d, 'image')) if not x.startswith('.'))[: a.limit or None]
    R = {w: dict(pos=[], neg=[], dice=[], cnt=[]) for w in ws}
    for n, f in enumerate(files):
        im = Image.open(os.path.join(d, 'image', f)).convert('RGB'); W, H = im.size
        p0 = probs_at(base, im, a.base_scale, a.patch, H, W); p1 = probs_at(mam, im, a.ma_scale, a.patch, H, W)[0]
        gts = []
        for c in CL:
            q = os.path.join(lab, c, os.path.splitext(f)[0] + '.tif'); gts.append((np.array(Image.open(q).convert('L')) > 0) if os.path.exists(q) else np.zeros((H, W), bool))
        for w in ws:
            ps_, ns_, ds_, cs_ = [], [], [], []
            for ci in range(4):
                pr = ((1 - w) * p0[0] + w * p1) if ci == 0 else p0[ci]; gt = gts[ci]; x, y = hist_pos_neg(pr, gt); ps_.append(x); ns_.append(y); b = pr > 0.5
                cs_.append([(b & gt).sum(), (b & ~gt).sum(), (~b & gt).sum(), gt.sum()]); ds_.append(2 * (b & gt).sum() / (b.sum() + gt.sum()) if gt.any() else np.nan)
            R[w]['pos'].append(ps_); R[w]['neg'].append(ns_); R[w]['dice'].append(ds_); R[w]['cnt'].append(cs_)
        if (n + 1) % 25 == 0: print('image', n + 1, flush=True)
    L = [f'{a.split}: base {a.base} @ {a.base_scale}; MA model {a.ma} @ {a.ma_scale}; native scoring; {len(files)} images']
    for w in ws:
        pos, neg = np.array(R[w]['pos'], np.int64), np.array(R[w]['neg'], np.int64); apimg = np.array([[ap_from_hist(pos[i, c], neg[i, c]) for c in range(4)] for i in range(len(files))])
        np.savez(f'{a.out}_w{w:g}.npz', pos=pos, neg=neg, dice=np.array(R[w]['dice']), cnt=np.array(R[w]['cnt'], np.int64), apimg=apimg, files=np.array(files))
        apc = [ap_from_hist(pos[:, c].sum(0), neg[:, c].sum(0)) for c in range(4)]
        L.append(f'w={w:g}: ' + ' '.join(f'{c} {v:.4f}' for c, v in zip(CL, apc)) + f' | mAUPR {np.mean(apc):.4f}')
    open(a.out + '.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('MACOMBODONE', flush=True)


if __name__ == '__main__':
    main()
