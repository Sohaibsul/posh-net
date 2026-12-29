"""REV-P2 point 6 (Addendum 3): very-low-confidence MAs (max prob < 0.1 over the component), Control vs PoSh-Net, DDR validation, 0.58 scale,
no flips, seeds 0-2; McNemar exact test per seed, image-cluster bootstrap CI; secondary blend and all 132 positive images; area tertiles."""
import os, sys, json, numpy as np, torch
from scipy import ndimage as ndi
from scipy.stats import binomtest
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; R = f'{N}/revision_p2_1226'
sys.path.insert(0, f'{N}/code/stage_b'); import eval_lg  # noqa
from seg_infer_v6 import tiled_probs, load_cached, IMN, gauss
from sa_model import SegFormerSA, tiled_sa
from pbr_model import decode, render
dev = torch.device('cuda'); EIGHT = np.ones((3, 3))
d = f'{V6}/cache/ddr_seg_s0.58/valid'; allf = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.npz')); pos = [f for f in allf if load_cached(f)[1][0].any()]
ar = []
for f in sorted(os.listdir(f'{V6}/cache/ddr_seg_s0.58/train')):
    if f.endswith('.npz') and '.tmp' not in f:
        lab, n = ndi.label(load_cached(f'{V6}/cache/ddr_seg_s0.58/train/{f}')[1][0], EIGHT)
        if n: ar += list(np.bincount(lab.ravel())[1:])
cuts = list(np.quantile(ar, [1 / 3, 2 / 3]))
def load(p): m = SegFormerSA(4); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); return m.to(dev).eval()
rec = {}   # (model, seed) -> list over images of arrays of component max prob ; plus image index and area
meta = None
for s in range(3):
    for name, run in (('Control', f'rev2ddrctl_s{s}'), ('PoSh', f'ddrsa_s{s}')):
        m = load(f'{N}/runs/{run}/latest.pt'); seg_l, bl_l, img_ix, areas = [], [], [], []
        for i, f in enumerate(pos):
            img, msk = load_cached(f); lab, n = ndi.label(msk[0], EIGHT)
            if name == 'Control': p = tiled_probs([m], img, ps=512, overlap=0.25, flips=False, dev=dev)[0]; q = p
            else:
                sg, heat, off, logr, _ = tiled_sa(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr); H, W = img.shape[:2]
                p = sg[0]; q = 0.5 * p + 0.5 * render(cx, cy, r, sc, 1.0, 1.0, H, W)
            mx = ndi.maximum(p, lab, index=np.arange(1, n + 1)); mxb = ndi.maximum(q, lab, index=np.arange(1, n + 1))
            seg_l.append(np.asarray(mx)); bl_l.append(np.asarray(mxb)); img_ix += [i] * n; areas += list(np.bincount(lab.ravel())[1:])
        rec[(name, s)] = (np.concatenate(seg_l), np.concatenate(bl_l)); meta = (np.array(img_ix), np.array(areas)); print(name, s, 'done', flush=True); del m; torch.cuda.empty_cache()
img_ix, areas = meta; terc = np.digitize(areas, cuts); first60 = img_ix < 60
def analyse(sel, branch):
    out = {}; rng = np.random.default_rng(0); imgs = np.unique(img_ix[sel]); B = [rng.choice(imgs, len(imgs), replace=True) for _ in range(2000)]
    diffs = []
    for s in range(3):
        c = rec[('Control', s)][0][sel] < 0.1; p = rec[('PoSh', s)][branch][sel] < 0.1; b01 = int((c & ~p).sum()); b10 = int((~c & p).sum())
        mc = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0; dlt = p.mean() - c.mean(); diffs.append(dlt)
        ii = img_ix[sel]; bs = []
        for smp in B:
            idx = np.concatenate([np.where(ii == g)[0] for g in smp]); bs.append(p[idx].mean() - c[idx].mean())
        out[f's{s}'] = dict(n_MA=int(sel.sum()), control_share=float(c.mean()), posh_share=float(p.mean()), diff=float(dlt), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                            mcnemar_discordant_control_only=b01, discordant_posh_only=b10, mcnemar_exact_p=float(mc),
                            by_tertile={t: dict(n=int((terc[sel] == t).sum()), control=float(c[terc[sel] == t].mean()) if (terc[sel] == t).any() else None, posh=float(p[terc[sel] == t].mean()) if (terc[sel] == t).any() else None) for t in range(3)})
    ii = img_ix[sel]; bs = []
    C = [rec[('Control', s)][0][sel] < 0.1 for s in range(3)]; P = [rec[('PoSh', s)][branch][sel] < 0.1 for s in range(3)]
    for smp in B:
        idx = np.concatenate([np.where(ii == g)[0] for g in smp]); bs.append(np.mean([P[s][idx].mean() - C[s][idx].mean() for s in range(3)]))
    out['seed_pooled'] = dict(diff=float(np.mean(diffs)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], seed_diffs=[float(x) for x in diffs])
    return out
res = dict(cuts_area_0p58=cuts, n_pos_valid=len(pos), primary_60_seg=analyse(first60, 0), secondary_60_blend=analyse(first60, 1), secondary_all132_seg=analyse(np.ones_like(first60), 0))
json.dump(res, open(f'{R}/results/lowconf_ma.json', 'w'), indent=1)
for k in ('primary_60_seg', 'secondary_60_blend', 'secondary_all132_seg'):
    v = res[k]; print(k, 'pooled diff %.3f CI %s' % (v['seed_pooled']['diff'], [round(x, 3) for x in v['seed_pooled']['ci']]), [(round(v[f's{s}']['control_share'], 3), round(v[f's{s}']['posh_share'], 3), '%.2g' % v[f's{s}']['mcnemar_exact_p']) for s in range(3)])
print('LOWCONFDONE')
