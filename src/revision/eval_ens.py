"""Addendum 12 (PREREGISTRATION.md): ensemble of PoSh-Net (saoff_s0-2) and the Addendum-11 screen networks, HE/EX/SE separately (w 0.5
blend, same scoring). Candidates: (a) equal mean of all 16 networks; (b) equal mean of PoSh-Net 3 seeds + the top-3 screens per lesion by
Addendum-11 validation AUPR. Per lesion, best of a/b on the 10 validation images if >= PoSh-Net + 0.5 (tie < 0.1 -> b, fewer networks), else
PoSh-Net. Selected channels scored once on the 27 test images; paired bootstrap vs PoSh-Net; MA = Addendum-9 channel."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rev import build, second, tiled_probs, hist_pos_neg, load_cached, N, OUT
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
OUTJ = f'{OUT}/ENS_IDRIDOFF.json'
if os.path.exists(OUTJ): raise SystemExit('exists, not overwritten')
PL = json.load(open(f'{OUT}/PERLESION_IDRIDOFF.json'))
CANDS = [r for r in PL['valid'] if r != 'PoSh-Net']; POSH = [f'saoff_s{q}' for q in range(3)]; L = ['MA', 'HE', 'EX', 'SE']; CH = [1, 2, 3]
TOP3 = {c: sorted(CANDS, key=lambda r: -PL['valid'][r][L[c]])[:3] for c in CH}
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
def probs(run, split):
    m = build(run).to(dev).eval(); s = scale(run)
    for i, (f, p04, pn) in enumerate(items(split)):
        nat, _ = load_cached(pn); z = np.load(pn); C, Hn, Wn = z['shape']
        img = load_cached(p04)[0] if s == 0.40 else np.array(Image.fromarray(nat).resize((round(Wn * s), round(Hn * s)), Image.LANCZOS))
        with torch.no_grad():
            up = F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
            sec = second(m, 'sa', img, Hn, Wn, dev)
        yield i, (0.5 * up + 0.5 * sec)[CH].astype(np.float32)
    del m; torch.cuda.empty_cache()
def gts(split):
    out = []
    for f, p04, pn in items(split):
        z = np.load(pn); C, Hn, Wn = z['shape']; out.append(np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn))
    return out
def run(split, groups):
    """groups: name -> {c: [runs]}; returns name -> (n_img, 3, 2, 2000) histograms (channels not in a group are zero)"""
    need = sorted({r for g in groups.values() for rs in g.values() for r in rs}); n = len(items(split)); acc = {}
    for r in need:
        t0 = time.time()
        for i, P in probs(r, split):
            for g, cr in groups.items():
                for j, c in enumerate(CH):
                    if r in cr.get(c, []):
                        k = (g, i, j); acc[k] = acc.get(k, 0) + P[j] / len(cr[c])
        print(f'{split} {r} {time.time()-t0:.0f}s', flush=True)
    G = gts(split); H = {g: np.zeros((n, 3, 2, 2000), np.int64) for g in groups}
    for (g, i, j), p in acc.items(): H[g][i, j] = np.stack(hist_pos_neg(p, G[i][CH[j]]))
    return H
ap = lambda h: 100 * ap_from_hist(h[:, 0].sum(0), h[:, 1].sum(0))
if __name__ == '__main__':
    while torch.cuda.mem_get_info()[0] / 2**30 < 3.5: print('waiting for GPU memory', flush=True); time.sleep(60)
    dev = torch.device('cuda')
    groups = {'a': {c: POSH + CANDS for c in CH}, 'b': {c: POSH + TOP3[c] for c in CH}}
    V = run('valid', groups); val = {g: {L[c]: ap(V[g][:, j]) for j, c in enumerate(CH)} for g in groups}; val['PoSh-Net'] = PL['valid']['PoSh-Net']
    print('VALID', val, flush=True); sel = {}
    for c in CH:
        l = L[c]; best = 'a' if val['a'][l] > val['b'][l] + 0.1 else 'b'
        sel[l] = best if val[best][l] >= val['PoSh-Net'][l] + 0.5 else 'PoSh-Net'
    print('SELECTED', sel, 'TOP3', {L[c]: TOP3[c] for c in CH}, flush=True)
    base = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz')['saoff'][:, :, 2]; A9 = np.load(f'{OUT}/hist_idridoff_maspec3_f.npz')['hist']
    T = base.copy(); T[:, 0] = A9
    tg = {}
    for c in CH:
        if sel[L[c]] != 'PoSh-Net': tg.setdefault(sel[L[c]], {})[c] = groups[sel[L[c]]][c]
    if tg:
        TH = run('test', tg)
        for g, cr in tg.items():
            for c in cr: T[:, c] = TH[g][:, CH.index(c)]
    rng = np.random.default_rng(0); B = [rng.integers(0, 27, 27) for _ in range(2000)]; res = dict(valid=val, selected=sel, top3={L[c]: TOP3[c] for c in CH}, test={})
    for c in range(4):
        d = np.array([ap(T[ii, c]) - ap(base[ii, c]) for ii in B]); res['test'][L[c]] = dict(new=ap(T[:, c]), posh=ap(base[:, c]), diff=ap(T[:, c]) - ap(base[:, c]), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    mn = lambda X, ii: np.mean([ap(X[ii, c]) for c in range(4)]); al = np.arange(27)
    d = np.array([mn(T, ii) - mn(base, ii) for ii in B]); res['test']['mean'] = dict(new=mn(T, al), posh=mn(base, al), diff=mn(T, al) - mn(base, al), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    np.savez_compressed(f'{OUT}/hist_idridoff_ens.npz', hist=T); json.dump(res, open(OUTJ, 'w'), indent=1); print('ENSDONE', json.dumps(res['test']))
