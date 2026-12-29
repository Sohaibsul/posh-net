"""REV-P2 single-network results (C08, C19): every seed alone, with and without segmentation flip averaging, for Control and Both on the
IDRiD official test (27) and DDR test (225); 3-seed probability ensembles with flips are taken from the existing histograms. Pooled AP at w 0
(Control) / w 0.5 (Both, towers without flips). Writes results/single_seeds_rev.json (per seed, mean, SD)."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b'); import eval_lg as EL
from seg_infer_v6 import tiled_probs, load_cached, hist_pos_neg, ap_from_hist, IMN, gauss
from pbr_model import decode, render
from sa_model import SegFormerSA, tiled_sa
N = EL.N; V6 = EL.V6; dev = torch.device('cuda'); R = f'{N}/revision_p2_1226'
def items(ds):
    if ds == 'idrid_off':
        FP = {}
        for kk in range(5):
            c4 = f'{N}/derived/idrid_cv/f{kk}'
            for f in os.listdir(f'{c4}/s04/test'):
                if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: FP[f] = (f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}')
        assert len(FP) == 27; return [FP[f] for f in sorted(FP)]
    DS, DN = f'{V6}/cache/ddr_seg_s0.58/test', f'{V6}/cache/ddr_seg_s1.0/test'
    return [(f'{DS}/{f}', f'{DN}/{f}') for f in sorted(os.listdir(DS)) if f.endswith('.npz') and '.tmp' not in f]
RUNS = {('idrid_off', 'Control'): 'rev2offctl', ('idrid_off', 'Both'): 'saoff', ('ddr', 'Control'): 'rev2ddrctl', ('ddr', 'Both'): 'ddrsa'}
out = json.load(open(f'{R}/results/single_seeds_rev.json')) if os.path.exists(f'{R}/results/single_seeds_rev.json') else {}
for (ds, arm), run in RUNS.items():
    key = f'{ds}/{arm}'
    if key in out and len(out[key]['per_seed']) == 3: continue
    res = {}; its = items(ds)
    for s in range(3):
        p = f'{N}/runs/{run}_s{s}/latest.pt'; assert os.path.exists(p), p
        m = SegFormerSA(4); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); m.to(dev).eval()
        H = {fl: np.zeros((4, 2, 2000), np.int64) for fl in (True, False)}
        for ps_, pn_ in its:
            img, _ = load_cached(ps_); z = np.load(pn_); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn); H_, W_ = img.shape[:2]
            if arm == 'Both':
                _, heat, off, logr, rr = tiled_sa(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr)
                r4 = np.concatenate([render(cx, cy, r, sc, Wn / W_, Hn / H_, Hn, Wn)[None], F.interpolate(torch.from_numpy(rr)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()])
            for fl in (True, False):
                up = F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=fl, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
                P = 0.5 * up + 0.5 * r4 if arm == 'Both' else up
                for c in range(4): a, b = hist_pos_neg(P[c], gt[c]); H[fl][c, 0] += a; H[fl][c, 1] += b
        res[s] = {('flips' if fl else 'no_flips'): [100 * ap_from_hist(H[fl][c, 0], H[fl][c, 1]) for c in range(4)] for fl in (True, False)}
        print(key, s, res[s], flush=True); del m; torch.cuda.empty_cache()
    o = {}
    for mode in ('flips', 'no_flips'):
        A = np.array([res[s][mode] for s in range(3)]); o[mode] = dict(per_seed=A.tolist(), mean=A.mean(0).tolist(), sd=A.std(0, ddof=1).tolist())
    out[key] = dict(run=run, per_seed={str(s): res[s] for s in res}, summary=o); json.dump(out, open(f'{R}/results/single_seeds_rev.json', 'w'), indent=1)
print('SINGLESEEDSDONE')
