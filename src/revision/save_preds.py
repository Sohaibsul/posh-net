"""REV-P2 shared prediction dump (one implementation for L0 branch audit, §3.2 error analysis, dense FROC, figures).
For a named model set (explicit registry below; unknown name or missing checkpoint -> error) and a cohort, saves per image (float16, native
resolution): seg = segmentation probabilities with flip averaging (4 channels), seg_noflip (optional), render = MA disc render + HE/EX/SE SDF
render (towers, no flips) when the arm has towers, and the decoded MA peaks (native coordinates, radius, score). Ensembles average
probabilities (and renders) over members. Output: revision_p2_1226/preds/<set>/<cohort>/<image>.npz + manifest.json (checkpoint sha1)."""
import os, sys, json, hashlib, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lg as EL
from seg_infer_v6 import tiled_probs, load_cached, IMN, gauss
from pbr_model import decode, render
from sa_model import SegFormerSA, tiled_sa
from sa_rev import SegFormerSARev, tiled_pix2
N = EL.N; V6 = EL.V6; R = f'{N}/revision_p2_1226'
SETS = {   # name -> (list of checkpoint paths, kind)
    **{f'ddr_{a}': ([f'{N}/runs/{r}_s{s}/latest.pt' for s in range(3)], 'sa') for a, r in (('control', 'rev2ddrctl'), ('point', 'rev2ddrpt'), ('shape', 'rev2ddrsh'), ('posh', 'ddrsa'))},
    **{f'cv{k}_{a}': ([f'{N}/runs/{r}_f{k}_s0/latest.pt'], 'sa') for k in range(5) for a, r in (('control', 'rev2ctl'), ('point', 'rev2pt'), ('shape', 'rev2sh'), ('posh', 'sa'))},
    'off_control': ([f'{N}/runs/rev2offctl_s{s}/latest.pt' for s in range(3)], 'sa'), 'off_posh': ([f'{N}/runs/saoff_s{s}/latest.pt' for s in range(3)], 'sa'),
}
def cohort(c):
    if c in ('ddr_valid', 'ddr_test'):
        sp = c.split('_')[1]; DS, DN = f'{V6}/cache/ddr_seg_s0.58/{sp}', f'{V6}/cache/ddr_seg_s1.0/{sp}'
        return [(f, f'{DS}/{f}', f'{DN}/{f}') for f in sorted(os.listdir(DS)) if f.endswith('.npz') and '.tmp' not in f]
    if c.startswith('idrid_cv_f'):
        k = int(c[-1]); c4 = f'{N}/derived/idrid_cv/f{k}'
        return [(f, f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}') for f in sorted(os.listdir(f'{c4}/s04/test')) if f.endswith('.npz')]
    if c == 'idrid_off_valid':
        return [(f, f'{N}/derived/idrid_off/s04/valid/{f}', f'{N}/derived/idrid_off/native/valid/{f}') for f in sorted(os.listdir(f'{N}/derived/idrid_off/s04/valid')) if f.endswith('.npz')]
    raise ValueError(f'unknown cohort {c}')
def sha1(p):
    h = hashlib.sha1()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--set', required=True); ap.add_argument('--cohort', required=True); ap.add_argument('--noflip', action='store_true'); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    if a.set not in SETS: raise SystemExit(f'unknown model set {a.set}')
    paths, kind = SETS[a.set]; missing = [p for p in paths if not os.path.exists(p)]
    if missing: raise SystemExit(f'missing checkpoints: {missing}')
    out = f'{R}/preds/{a.set}/{a.cohort}'; os.makedirs(out, exist_ok=True); dev = torch.device('cuda')
    models = []
    for p in paths:
        m = SegFormerSA(4); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); models.append(m.to(dev).eval())
    items = cohort(a.cohort)[: a.limit or None]
    json.dump(dict(set=a.set, kind=kind, checkpoints={p: sha1(p) for p in paths}, cohort=a.cohort, n=len(items), flips_seg=True, flips_render=False), open(f'{out}/manifest.json', 'w'), indent=1)
    for i, (f, ps_, pn_) in enumerate(items):
        dst = f'{out}/{f}'
        if os.path.exists(dst): continue
        img, _ = load_cached(ps_); z = np.load(pn_); C, Hn, Wn = z['shape']; H, W = img.shape[:2]
        seg = 0; segnf = 0; rend = 0; peaks = []
        for m in models:
            p = tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev); seg = seg + F.interpolate(torch.from_numpy(p)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
            if a.noflip:
                p = tiled_probs([m], img, ps=512, overlap=0.25, flips=False, dev=dev); segnf = segnf + F.interpolate(torch.from_numpy(p)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
            _, heat, off, logr, rr = tiled_sa(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr)
            rend = rend + np.concatenate([render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)[None], F.interpolate(torch.from_numpy(rr)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()])
            sx, sy = Wn / W, Hn / H; peaks.append(np.stack([(cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5, r * np.sqrt(sx * sy), sc], 1) if len(sc) else np.zeros((0, 4)))
        n = len(models); kw = dict(seg=(seg / n).astype(np.float16), render=(rend / n).astype(np.float16), peaks=np.concatenate(peaks).astype(np.float32), n_members=n)
        if a.noflip: kw['seg_noflip'] = (segnf / n).astype(np.float16)
        np.savez_compressed(dst + '.tmp.npz', **kw); os.replace(dst + '.tmp.npz', dst)
        if (i + 1) % 25 == 0: print(f'{a.set} {a.cohort} {i+1}/{len(items)}', flush=True)
    print('PREDSDONE', a.set, a.cohort, len(items), flush=True)
