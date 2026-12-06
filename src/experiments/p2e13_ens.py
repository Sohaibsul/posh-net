"""P2-E13 (protocol_log 2026-11-30): close the IDRiD official-test gap without training.
Per image of the IDRiD validation split (10, IDRiD_02/06/08/13/30/34/39/41/44/52; used for selection only) and the official test (27):
  F    = Paper 2 final 11-network model, exactly as eval_ext (8 nets at scale 0.40 + 3 nets at 0.55, ms_all, MA w 0.5)
  S40  = size-aware model (P2-E12 saoff_s0-2, latest.pt) at scale 0.40: seg with flips, renders (MA PBR, HE/EX/SE SDR) at w 0.5
  S55  = the same three networks at scale 0.55 (test-time multi-scale)
Candidates per lesion: F | S40 | S40+S55 (mean) | F+S40 (mean) | F+S40+S55 (F weight 1/2, S40 and S55 1/4 each).
Saves per-image pos/neg histograms of every candidate at NATIVE resolution (primary) and at 512 x 512 (DDFU-Net protocol; masks
nearest and 'any'). Selection rule (pre-registered): per lesion, the candidate with the highest pooled validation AUPR at native
resolution (ties -> earlier in the list). The test images are scored once; nothing is chosen on them."""
import os, sys, json
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_ext as E  # noqa: E402  (paths, install, IDRID constants)
from seg_infer_v6 import tiled_probs, hist_pos_neg, build_models, IMN, gauss  # noqa: E402
from pbr_model import tiled_pbr, decode, render  # noqa: E402
from sa_model import SegFormerSA, tiled_sa  # noqa: E402
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; CK = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/checkpoints'
VAL = ['IDRiD_02', 'IDRiD_06', 'IDRiD_08', 'IDRiD_13', 'IDRiD_30', 'IDRiD_34', 'IDRiD_39', 'IDRiD_41', 'IDRiD_44', 'IDRiD_52']
CANDS = ['F', 'S40', 'S40+S55', 'F+S40', 'F+S40+S55']; PROT = ['native', 's512nearest', 's512any']


def f_model(im, W, H, m1, m2, dev):
    sm = np.array(im.resize((round(W * 0.40), round(H * 0.40)), Image.LANCZOS), np.uint8); sm2 = np.array(im.resize((round(W * 0.55), round(H * 0.55)), Image.LANCZOS), np.uint8)
    up = F.interpolate(torch.from_numpy(tiled_probs(m1, sm, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(H, W), mode='bilinear', align_corners=False)[0].numpy()
    u2 = F.interpolate(torch.from_numpy(tiled_probs(m2, sm2, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(H, W), mode='bilinear', align_corners=False)[0].numpy()
    up = (up + u2) / 2; r1 = 0; r2 = 0
    for m in m1:
        _, heat, off, logr = tiled_pbr(m, sm, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr); r1 = r1 + render(cx, cy, r, s, W / sm.shape[1], H / sm.shape[0], H, W) / len(m1)
    for m in m2:
        _, heat, off, logr = tiled_pbr(m, sm2, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr); r2 = r2 + render(cx, cy, r, s, W / sm2.shape[1], H / sm2.shape[0], H, W) / len(m2)
    up[0] = 0.5 * up[0] + 0.5 * (r1 + r2) / 2; return up


def s_model(im, W, H, ms, scale, dev):
    sm = np.array(im.resize((round(W * scale), round(H * scale)), Image.LANCZOS), np.uint8); h, w = sm.shape[:2]
    up = F.interpolate(torch.from_numpy(tiled_probs(ms, sm, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(H, W), mode='bilinear', align_corners=False)[0].numpy()
    r4 = np.zeros_like(up)
    for m in ms:
        _, heat, off, logr, rr = tiled_sa(m, sm, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr)
        r4[0] += render(cx, cy, r, s, W / w, H / h, H, W) / len(ms)
        r4[1:] += F.interpolate(torch.from_numpy(rr)[None], size=(H, W), mode='bilinear', align_corners=False)[0].numpy() / len(ms)
    return 0.5 * up + 0.5 * r4


def rescale(p, gts, S):
    rs = lambda m: F.interpolate(torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None], size=(S, S), mode='bilinear', align_corners=False, antialias=True)[0].numpy()
    pn = rs(p); gn = [np.array(Image.fromarray(g).resize((S, S), Image.NEAREST)) for g in gts]
    ga = [F.interpolate(torch.from_numpy(g.astype(np.float32))[None, None], size=(S, S), mode='area')[0, 0].numpy() > 0 for g in gts]
    return pn, gn, ga


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--out', default=f'{N}/results/p2e13'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m1 = build_models([f'{CK}/idronly04_pbr_s{s}/best.pt' for s in range(5)] + [f'{CK}/idrse04_pbr_s{s}/best.pt' for s in range(3)], dev)
    m2 = build_models([f'{CK}/idronly055_pbr_s{s}/best.pt' for s in range(3)], dev); ms = []
    for s in range(3):
        m = SegFormerSA(4); m.load_state_dict(torch.load(f'{N}/runs/saoff_s{s}/latest.pt', map_location='cpu', weights_only=False)['model_state']); ms.append(m.to(dev).eval())
    for split, names in (('val', VAL), ('test', [f'IDRiD_{i}' for i in range(55, 82)])):
        sub = 'a. Training Set' if split == 'val' else 'b. Testing Set'; names = names[: a.limit or None]; outp = f'{a.out}/hist_{split}.npz'
        if os.path.exists(outp): print('have', outp); continue
        H_ = np.zeros((len(names), len(PROT), len(CANDS), 4, 2, 2000), np.int64)
        for i, b in enumerate(names):
            im = Image.open(os.path.join(E.IDRID, '1. Original Images', sub, b + '.jpg')).convert('RGB'); W, H = im.size
            gts = []
            for c in E.CL:
                q = os.path.join(E.IDRID, '2. All Segmentation Groundtruths', sub, E.IDRID_DIR[c], f'{b}_{c}.tif')
                gts.append(((lambda g: g if g.shape == (H, W) else np.array(Image.fromarray(g).resize((W, H), Image.NEAREST)))(np.array(Image.open(q).convert('L')) > 0)) if os.path.exists(q) else np.zeros((H, W), bool))
            pf = f_model(im, W, H, m1, m2, dev); p40 = s_model(im, W, H, ms, 0.40, dev); p55 = s_model(im, W, H, ms, 0.55, dev)
            P = {'F': pf, 'S40': p40, 'S40+S55': (p40 + p55) / 2, 'F+S40': (pf + p40) / 2, 'F+S40+S55': 0.5 * pf + 0.25 * p40 + 0.25 * p55}
            for j, cn in enumerate(CANDS):
                for c in range(4): H_[i, 0, j, c, 0], H_[i, 0, j, c, 1] = hist_pos_neg(P[cn][c], gts[c])
                pn, gn, ga = rescale(P[cn], gts, 512)
                for c in range(4):
                    H_[i, 1, j, c, 0], H_[i, 1, j, c, 1] = hist_pos_neg(pn[c], gn[c]); H_[i, 2, j, c, 0], H_[i, 2, j, c, 1] = hist_pos_neg(pn[c], ga[c])
            print(split, i + 1, len(names), b, flush=True)
        np.savez_compressed(outp, hist=H_, files=np.array(names), cands=np.array(CANDS), prot=np.array(PROT)); print('saved', outp, flush=True)
    print('P2E13DONE', flush=True)


if __name__ == '__main__':
    main()
