"""Addendum 9 (PREREGISTRATION.md): inference-only MA candidates on the Addendum-4 MA-specialist (rev3offhicomp_s0-2, scale 0.55, w 0.5):
(a) reference = Addendum-4 model (test 55.06, not rescored); (d) + horizontal-flip TTA of the point tower (seg already uses flips);
(e) weights = mean of best.pt and latest.pt (float tensors; integer buffers from latest); (f) d + e.
Selection on the 10 official IDRiD validation images (pooled MA AUPR); ties (< 0.1) -> simpler (a < d, e < f). Only the selected candidate
(if not a) is scored once on the 27 test images, paired bootstrap (2000, seed 0) vs PoSh-Net and vs the Addendum-4 model."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rev import build, second, tiled_probs, hist_pos_neg, load_cached, N, OUT
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
OUTJ = f'{OUT}/MASPEC3_IDRIDOFF.json'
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
def ma(models, img, Hn, Wn, flip):
    up = 0; sec = 0
    with torch.no_grad():
        for m in models:
            up = up + F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()[0]
            s = second(m, 'sa', img, Hn, Wn, dev)[0]
            if flip: s = 0.5 * (s + second(m, 'sa', np.ascontiguousarray(img[:, ::-1]), Hn, Wn, dev)[0][:, ::-1])
            sec = sec + s
    return 0.5 * up / len(models) + 0.5 * sec / len(models)
def run(split, cands):
    H = {c: [] for c in cands}; t0 = time.time()
    for i, (f, p04, pn) in enumerate(items(split)):
        nat, _ = load_cached(pn); z = np.load(pn); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)[0]
        img = np.array(Image.fromarray(nat).resize((round(Wn * 0.55), round(Hn * 0.55)), Image.LANCZOS))
        P = {}
        for c in cands: P[c] = ma(MS if c in ('a', 'd') else MA_, img, Hn, Wn, c in ('d', 'f'))
        for c in cands: H[c].append(np.stack(hist_pos_neg(P[c], gt)))
        print(f'{split} {i+1} {time.time()-t0:.0f}s', flush=True)
    return {c: np.stack(v) for c, v in H.items()}
if __name__ == '__main__':
    while torch.cuda.mem_get_info()[0] / 2**30 < 3.5: print('waiting for GPU memory', flush=True); time.sleep(60)
    dev = torch.device('cuda'); MS = [build(f'rev3offhicomp_s{q}').to(dev).eval() for q in range(3)]; MA_ = [build_avg(f'rev3offhicomp_s{q}').to(dev).eval() for q in range(3)]
    ap = lambda h: 100 * ap_from_hist(h[:, 0].sum(0), h[:, 1].sum(0))
    lim = int(os.environ.get('LIMIT', '0'))
    if lim:  # smoke test only, nothing written
        _it = items; items = lambda s: _it(s)[:lim]; V = run('valid', ['a', 'd', 'e', 'f']); print('SMOKE', {c: ap(h) for c, h in V.items()}); raise SystemExit
    V = run('valid', ['a', 'd', 'e', 'f']); va = {c: ap(h) for c, h in V.items()}; print('VALID', va, flush=True)
    best = max(va, key=lambda c: va[c])
    if va['a'] >= va[best] - 0.1: best = 'a'
    elif best == 'f':
        alt = [c for c in ('d', 'e') if va[c] >= va['f'] - 0.1]
        if alt: best = max(alt, key=lambda c: va[c])
    res = dict(valid=va, selected=best)
    if best == 'a': res['test'] = 'not rescored: (a) is the Addendum-4 model (test MA 55.06)'
    else:
        T = run('test', [best])[best]; base = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz'); A4 = np.load(f'{OUT}/hist_idridoff_maspec.npz')
        hp = base['saoff'][:, 0, 2]; ha = A4['maspec'][:, 0, 2]; rng = np.random.default_rng(0); B = [rng.integers(0, 27, 27) for _ in range(2000)]
        res['test_MA'] = ap(T)
        for nm, h in (('vs_posh', hp), ('vs_maspec_a', ha)):
            d = np.array([ap(T[ii]) - ap(h[ii]) for ii in B]); res[nm] = [ap(T) - ap(h), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        np.savez_compressed(f'{OUT}/hist_idridoff_maspec3_{best}.npz', hist=T)
    json.dump(res, open(OUTJ, 'w'), indent=1); print('MASPEC3DONE', json.dumps(res))
