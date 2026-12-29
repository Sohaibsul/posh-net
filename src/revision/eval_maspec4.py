"""Addendum 13 (PREREGISTRATION.md): MA channel averaged over more networks, each with horizontal-flip TTA of the point tower and the mean of
best.pt and latest.pt (the Addendum-9 treatment). Nested candidates: (a) Addendum-9 model (hicomp_s0-2, 0.55; test 55.37, not rescored);
(b) a + hicomp_s3; (c) b + 75comp_s0-1 (0.75); (d) c + saoff_s0-2 (0.40) + hicompcw5, hicomppb1, hicompwb (0.55). Equal weights per network.
Selection on the 10 official IDRiD validation images (pooled MA AUPR); best candidate, ties (< 0.1) -> fewer networks; if (a) is selected nothing is
rescored. Otherwise scored once on the 27 test images, paired bootstrap vs PoSh-Net and vs the Addendum-9 model."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rev import build, second, tiled_probs, hist_pos_neg, load_cached, N, OUT
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
OUTJ = f'{OUT}/MASPEC4_IDRIDOFF.json'
if os.path.exists(OUTJ): raise SystemExit('exists, not overwritten')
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
SC = {'idrid_only04': 0.40, 'idrid_only055': 0.55, 'idrid_only075': 0.75}
def scale(run): return SC[json.load(open(f'{N}/runs/{run}/args.json'))['cache'].rstrip('/').split('/')[-1]]
GROUPS = [('a', [f'rev3offhicomp_s{q}' for q in range(3)]), ('b', ['rev3offhicomp_s3']), ('c', ['rev3off75comp_s0', 'rev3off75comp_s1']),
          ('d', [f'saoff_s{q}' for q in range(3)] + ['rev3offhicompcw5_s0', 'rev3offhicomppb1_s0', 'rev3offhicompwb_s0'])]
def run(split, upto):
    its = items(split); acc = [0] * len(its); n = 0; H = {}; gts = []
    for f, p04, pn in its:
        z = np.load(pn); C, Hn, Wn = z['shape']; gts.append(np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)[0])
    for g, runs in GROUPS:
        for r in runs:
            m = build_avg(r).to(dev).eval(); s = scale(r); t0 = time.time()
            for i, (f, p04, pn) in enumerate(its):
                nat, _ = load_cached(pn); Hn, Wn = gts[i].shape
                img = load_cached(p04)[0] if s == 0.40 else np.array(Image.fromarray(nat).resize((round(Wn * s), round(Hn * s)), Image.LANCZOS))
                with torch.no_grad():
                    up = F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()[0]
                    sec = 0.5 * (second(m, 'sa', img, Hn, Wn, dev)[0] + second(m, 'sa', np.ascontiguousarray(img[:, ::-1]), Hn, Wn, dev)[0][:, ::-1])
                acc[i] = acc[i] + (0.5 * up + 0.5 * sec)
            n += 1; del m; torch.cuda.empty_cache(); print(f'{split} {g} {r} {time.time()-t0:.0f}s', flush=True)
        H[g] = np.stack([np.stack(hist_pos_neg(acc[i] / n, gts[i])) for i in range(len(its))])
        if g == upto: break
    return H
ap = lambda h: 100 * ap_from_hist(h[:, 0].sum(0), h[:, 1].sum(0))
if __name__ == '__main__':
    while torch.cuda.mem_get_info()[0] / 2**30 < 3.5: print('waiting for GPU memory', flush=True); time.sleep(60)
    dev = torch.device('cuda')
    V = run('valid', 'd'); va = {g: ap(h) for g, h in V.items()}; print('VALID', va, flush=True)
    order = ['a', 'b', 'c', 'd']; best = max(order, key=lambda g: va[g])
    for g in order:
        if va[g] >= va[best] - 0.1: best = g; break
    res = dict(valid=va, selected=best)
    if best == 'a': res['test'] = 'not rescored: (a) is the Addendum-9 model (test MA 55.37)'
    else:
        T = run('test', best)[best]; base = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz')['saoff'][:, 0, 2]; A9 = np.load(f'{OUT}/hist_idridoff_maspec3_f.npz')['hist']
        rng = np.random.default_rng(0); B = [rng.integers(0, 27, 27) for _ in range(2000)]; res['test_MA'] = ap(T)
        for nm, h in (('vs_posh', base), ('vs_A9', A9)):
            d = np.array([ap(T[ii]) - ap(h[ii]) for ii in B]); res[nm] = [ap(T) - ap(h), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        np.savez_compressed(f'{OUT}/hist_idridoff_maspec4_{best}.npz', hist=T)
    json.dump(res, open(OUTJ, 'w'), indent=1); print('MASPEC4DONE', json.dumps(res))
