"""Addendum 14 (PREREGISTRATION.md): HE and EX channels of the Addendum-12 model with the Addendum-9 treatment (horizontal-flip TTA of the
tower render + mean of best.pt and latest.pt), alone (t) and with 4 additional finished networks (t+: hicomp_s1-3, 75comp_s1). Reference (r) =
Addendum-12 channels (validation HE 77.75, EX 84.36; test HE 73.55, EX 88.17). Per lesion: best of r/t/t+ on the 10 IDRiD validation images, ties
(< 0.1) to the simpler (r < t < t+); if r, nothing is rescored; otherwise scored once on the 27 test images, paired bootstrap vs PoSh-Net and vs r."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rev import build, second, tiled_probs, hist_pos_neg, load_cached, N, OUT
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
OUTJ = f'{OUT}/ENS2_IDRIDOFF.json'
if os.path.exists(OUTJ): raise SystemExit('exists, not overwritten')
EN = json.load(open(f'{OUT}/ENS_IDRIDOFF.json')); PL = json.load(open(f'{OUT}/PERLESION_IDRIDOFF.json'))
CANDS = [r for r in PL['valid'] if r != 'PoSh-Net']; POSH = [f'saoff_s{q}' for q in range(3)]
EXTRA = ['rev3offhicomp_s1', 'rev3offhicomp_s2', 'rev3offhicomp_s3', 'rev3off75comp_s1']
G = {('HE', 't'): POSH + CANDS, ('HE', 't+'): POSH + CANDS + EXTRA, ('EX', 't'): POSH + EN['top3']['EX'], ('EX', 't+'): POSH + EN['top3']['EX'] + EXTRA}
CH = {'HE': 1, 'EX': 2}; REF = {'HE': EN['valid']['a']['HE'], 'EX': EN['valid']['b']['EX']}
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
def build_avg(run):
    m = build(run); sl = m.state_dict(); sb = torch.load(f'{N}/runs/{run}/best.pt', map_location='cpu', weights_only=False)['model_state']
    m.load_state_dict({k: (0.5 * (v + sb[k]) if v.is_floating_point() else v) for k, v in sl.items()}, strict=True); return m
def run(split, groups):
    its = items(split); gts = []; acc = {k: [0] * len(its) for k in groups}
    for f, p04, pn in its:
        z = np.load(pn); C, Hn, Wn = z['shape']; gts.append(np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn))
    need = sorted({r for k in groups for r in G[k]})
    for r in need:
        m = build_avg(r).to(dev).eval(); s = scale(r); t0 = time.time()
        for i, (f, p04, pn) in enumerate(its):
            nat, _ = load_cached(pn); Hn, Wn = gts[i].shape[1:]
            img = load_cached(p04)[0] if s == 0.40 else np.array(Image.fromarray(nat).resize((round(Wn * s), round(Hn * s)), Image.LANCZOS))
            with torch.no_grad():
                up = F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
                sec = 0.5 * (second(m, 'sa', img, Hn, Wn, dev) + second(m, 'sa', np.ascontiguousarray(img[:, ::-1]), Hn, Wn, dev)[:, :, ::-1])
            P = 0.5 * up + 0.5 * sec
            for k in groups:
                if r in G[k]: acc[k][i] = acc[k][i] + P[CH[k[0]]] / len(G[k])
        del m; torch.cuda.empty_cache(); print(f'{split} {r} {time.time()-t0:.0f}s', flush=True)
    return {k: np.stack([np.stack(hist_pos_neg(acc[k][i], gts[i][CH[k[0]]])) for i in range(len(its))]) for k in groups}
ap = lambda h: 100 * ap_from_hist(h[:, 0].sum(0), h[:, 1].sum(0))
if __name__ == '__main__':
    while torch.cuda.mem_get_info()[0] / 2**30 < 3.5: print('waiting for GPU memory', flush=True); time.sleep(60)
    dev = torch.device('cuda')
    V = run('valid', list(G)); va = {f'{l}/{v}': ap(h) for (l, v), h in V.items()}; va.update({f'{l}/r': REF[l] for l in REF}); print('VALID', va, flush=True)
    sel = {}
    for l in ('HE', 'EX'):
        best = max(('r', 't', 't+'), key=lambda v: va[f'{l}/{v}'])
        for v in ('r', 't', 't+'):
            if va[f'{l}/{v}'] >= va[f'{l}/{best}'] - 0.1: best = v; break
        sel[l] = best
    print('SELECTED', sel, flush=True); res = dict(valid=va, selected=sel, test={})
    todo = [(l, sel[l]) for l in sel if sel[l] != 'r']
    if todo:
        T = run('test', todo); base = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz')['saoff'][:, :, 2]; R = np.load(f'{OUT}/hist_idridoff_ens.npz')['hist']
        rng = np.random.default_rng(0); B = [rng.integers(0, 27, 27) for _ in range(2000)]
        for (l, v), h in T.items():
            c = CH[l]; out = dict(new=ap(h))
            for nm, hb in (('vs_posh', base[:, c]), ('vs_ref', R[:, c])):
                d = np.array([ap(h[ii]) - ap(hb[ii]) for ii in B]); out[nm] = [ap(h) - ap(hb), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            res['test'][l] = out; np.savez_compressed(f'{OUT}/hist_idridoff_ens2_{l}.npz', hist=h)
    json.dump(res, open(OUTJ, 'w'), indent=1); print('ENS2DONE', json.dumps(res))
