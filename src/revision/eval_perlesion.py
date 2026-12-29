"""Addendum 11 (PREREGISTRATION.md; operationalises the Addendum-8 per-lesion rule for IDRiD). For HE, EX and SE separately, the channel
(w 0.5 blend of segmentation-with-flips and tower render, same scoring as eval_rev/eval_maspec2) is taken from the candidate run with the
highest pooled validation AUPR on the 10 official IDRiD validation images, if it beats PoSh-Net (saoff_s0-2, same code) by >= 0.5 points;
else PoSh-Net is kept. Candidates (fixed before this run, single seed s0): hf, hfconv, nose, exb, hes, hicompcw5, hicomppb1, hicompwb,
comp, hi, hicomp, 75comp, combo (fov/clahe excluded: different preprocessing caches). MA = Addendum-9 channel (test 55.37, not rescored).
Selected channels are scored once on the 27 test images; paired bootstrap (2000, seed 0) per lesion vs PoSh-Net and for the 4-lesion mean."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rev import build, second, tiled_probs, hist_pos_neg, load_cached, N, OUT
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
OUTJ = f'{OUT}/PERLESION_IDRIDOFF.json'
if os.path.exists(OUTJ): raise SystemExit('exists, not overwritten')
CANDS = ['rev3off' + t + '_s0' for t in ('hf', 'hfconv', 'nose', 'exb', 'hes', 'hicompcw5', 'hicomppb1', 'hicompwb', 'comp', 'hi', 'hicomp', '75comp', 'combo')]
POSH = [f'saoff_s{q}' for q in range(3)]
SC = {'idrid_only04': 0.40, 'idrid_only055': 0.55, 'idrid_only075': 0.75}
def scale(run): return SC[json.load(open(f'{N}/runs/{run}/args.json'))['cache'].rstrip('/').split('/')[-1]]
def items(split):
    if split == 'valid':
        d = f'{N}/derived/idrid_off'; fs = sorted(f for f in os.listdir(f'{d}/s04/valid') if f.endswith('.npz')); return [(f, f'{d}/s04/valid/{f}', f'{d}/native/valid/{f}') for f in fs]
    FP = {}
    for kk in range(5):
        c4 = f'{N}/derived/idrid_cv/f{kk}'
        for f in os.listdir(f'{c4}/s04/test'):
            if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: FP[f] = (f, f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}')
    return [FP[f] for f in sorted(FP)]
def hists(runs, split, chans):
    """pooled-blend (mean over runs) w 0.5 probabilities -> per-image histograms for the given channels; returns (n_img, len(chans), 2, 2000)"""
    ms = [build(r).to(dev).eval() for r in runs]; s = scale(runs[0]); assert all(scale(r) == s for r in runs); H = []; t0 = time.time()
    for i, (f, p04, pn) in enumerate(items(split)):
        nat, _ = load_cached(pn); z = np.load(pn); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
        img = load_cached(p04)[0] if s == 0.40 else np.array(Image.fromarray(nat).resize((round(Wn * s), round(Hn * s)), Image.LANCZOS))
        up = 0; sec = 0
        with torch.no_grad():
            for m in ms:
                up = up + F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
                sec = sec + second(m, 'sa', img, Hn, Wn, dev)
        P = 0.5 * up / len(ms) + 0.5 * sec / len(ms); H.append(np.stack([np.stack(hist_pos_neg(P[c], gt[c])) for c in chans]))
        print(f'{runs[0]} {split} {i+1} {time.time()-t0:.0f}s', flush=True)
    del ms; torch.cuda.empty_cache(); return np.stack(H)
ap = lambda h: 100 * ap_from_hist(h[:, 0].sum(0), h[:, 1].sum(0))
if __name__ == '__main__':
    while torch.cuda.mem_get_info()[0] / 2**30 < 3.5: print('waiting for GPU memory', flush=True); time.sleep(60)
    dev = torch.device('cuda'); L = ['MA', 'HE', 'EX', 'SE']; CH = [1, 2, 3]
    VP = hists(POSH, 'valid', CH); val = {'PoSh-Net': {L[c]: ap(VP[:, j]) for j, c in enumerate(CH)}}
    for r in CANDS:
        V = hists([r], 'valid', CH); val[r] = {L[c]: ap(V[:, j]) for j, c in enumerate(CH)}; print('VALID', r, val[r], flush=True)
        json.dump(dict(valid=val), open(f'{OUT}/PERLESION_valid_partial.json', 'w'), indent=1)
    sel = {}
    for c in CH:
        l = L[c]; best = max(CANDS, key=lambda r: val[r][l])
        sel[l] = best if val[best][l] >= val['PoSh-Net'][l] + 0.5 else 'PoSh-Net'
    print('SELECTED', sel, flush=True)
    base = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz')['saoff'][:, :, 2]   # (27, 4, 2, 2000) PoSh-Net test, w 0.5
    A9 = np.load(f'{OUT}/hist_idridoff_maspec3_f.npz')['hist']
    T = base.copy(); T[:, 0] = A9
    for c in CH:
        if sel[L[c]] != 'PoSh-Net': T[:, c] = hists([sel[L[c]]], 'test', [c])[:, 0]
    rng = np.random.default_rng(0); B = [rng.integers(0, 27, 27) for _ in range(2000)]; res = dict(valid=val, selected=sel, test={})
    for c in range(4):
        d = np.array([ap(T[ii, c]) - ap(base[ii, c]) for ii in B]); res['test'][L[c]] = dict(new=ap(T[:, c]), posh=ap(base[:, c]), diff=ap(T[:, c]) - ap(base[:, c]), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    mn = lambda X, ii: np.mean([ap(X[ii, c]) for c in range(4)]); al = np.arange(27)
    d = np.array([mn(T, ii) - mn(base, ii) for ii in B]); res['test']['mean'] = dict(new=mn(T, al), posh=mn(base, al), diff=mn(T, al) - mn(base, al), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    np.savez_compressed(f'{OUT}/hist_idridoff_perlesion.npz', hist=T); json.dump(res, open(OUTJ, 'w'), indent=1); print('PERLESIONDONE', json.dumps(res['test']))
