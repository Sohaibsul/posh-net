"""REV-P2 evaluator for the revision arms (same scoring as eval_lg.py: native resolution, 2000-bin histograms, segmentation with flips,
second output without flips, w grid (0, .25, .5, .75, 1) of (1 - w) seg + w second). Second output: towers ('sa': MA disc render + HE/EX/SE
SDF render) or the ordinary pixel head ('pix2'). Explicit registry: an unknown arm or a missing checkpoint raises; an existing output key is
never overwritten (stale-cache guard). Models are rebuilt from each run's args.json (SegFormerSARev switches) and loaded strictly.
usage: eval_rev.py --arm rev3pix2 --cohort idrid_cv|ddr_test|eophtha_ma|eophtha_ex|maples"""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_lg as EL
from seg_infer_v6 import tiled_probs, hist_pos_neg, load_cached, IMN, gauss
from pbr_model import decode, render
from sa_rev import SegFormerSARev, tiled_pix2
from sa_model import tiled_sa
N = EL.N; V6 = EL.V6; R = f'{N}/revision_p2_1226'; WS = (0.0, 0.25, 0.5, 0.75, 1.0); OUT = f'{R}/results/eval'
REG = {   # arm -> (kind, cv run pattern or None, ddr run pattern or None)
    'rev3pix2': ('pix2', 'rev3pix2_f{k}_s0', 'rev3ddrpix2_s{s}'), 'rev3nd': ('sa', 'rev3nd_f{k}_s0', 'rev3ddrnd_s{s}'),
    'rev3unet_ctl': ('sa', 'rev3unetctl_f{k}_s0', None), 'rev3unet_both': ('sa', 'rev3unetboth_f{k}_s0', None), 'rev3unet_bothdf': ('sa', 'rev3unetbothdf_f{k}_s0', None),
    'rev3maux_both': ('sa', None, 'rev3ddrmauxboth_s{s}'), 'rev3maux_pt': ('sa', None, 'rev3ddrmauxpt_s{s}'), 'rev3maux_sh': ('sa', None, 'rev3ddrmauxsh_s{s}')}
OFFREG = {'rev3offpt': 'rev3offpt_s{s}', 'rev3offsh': 'rev3offsh_s{s}'}   # official-split Point / Shape arms, seeds 0-2 (Addendum 1)
REG.update({k: ('sa', None, None) for k in OFFREG})
def build(run):
    a = json.load(open(f'{N}/runs/{run}/args.json'))
    if a.get('backbone', 'segformer') == 'unet_effb0':
        from sa_unet import UNetEffSA; m = UNetEffSA(4, detach=not a.get('no_detach', False), pretrained=False, detach_feat=a.get('detach_feat', False))
    else: m = SegFormerSARev(4, detach=not a.get('no_detach', False), pix2=a.get('pix2_w', 0) > 0, off_lim=a.get('off_lim', 0.75), hf=None if a.get('hf', 'none') == 'none' else a['hf'])
    m.load_state_dict(torch.load(f'{N}/runs/{run}/latest.pt', map_location='cpu', weights_only=False)['model_state'], strict=True); return m
def second(m, kind, img, Hn, Wn, dev):
    H, W = img.shape[:2]
    if kind == 'pix2': return F.interpolate(torch.from_numpy(tiled_pix2(m, img, IMN, gauss, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
    _, heat, off, logr, rr = tiled_sa(m, img, IMN, gauss, ps=512, overlap=0.25, dev=dev); cx, cy, r, sc = decode(heat, off, logr)
    return np.concatenate([render(cx, cy, r, sc, Wn / W, Hn / H, Hn, Wn)[None], F.interpolate(torch.from_numpy(rr)[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()])
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--cohort', required=True); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    if a.arm not in REG: raise SystemExit(f'unknown arm {a.arm}')
    kind, cvp, ddrp = REG[a.arm]; dev = torch.device('cuda'); os.makedirs(OUT, exist_ok=True)
    groups = []   # (output file, list of runs, list of (img_path, nat_path) or external items)
    if a.cohort == 'idrid_cv':
        if cvp is None: raise SystemExit('arm has no CV runs')
        for k in range(5):
            c4 = f'{N}/derived/idrid_cv/f{k}'; fs = sorted(f for f in os.listdir(f'{c4}/s04/test') if f.endswith('.npz'))
            groups.append((f'{OUT}/hist_idrid_f{k}.npz', [cvp.format(k=k)], [(f, f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}') for f in fs]))
    elif a.cohort == 'ddr_test':
        if ddrp is None: raise SystemExit('arm has no DDR runs')
        DS, DN = f'{V6}/cache/ddr_seg_s0.58/test', f'{V6}/cache/ddr_seg_s1.0/test'; fs = sorted(f for f in os.listdir(DS) if f.endswith('.npz') and '.tmp' not in f)
        groups.append((f'{OUT}/hist_ddr.npz', [ddrp.format(s=s) for s in range(3)], [(f, f'{DS}/{f}', f'{DN}/{f}') for f in fs]))
    elif a.cohort in ('eophtha_ma', 'eophtha_ex', 'maples'):
        if cvp is None: raise SystemExit('arm has no CV runs')
        E = EL.ext_items(a.cohort); groups.append((f'{OUT}/hist_{a.cohort}.npz', [cvp.format(k=k) for k in range(5)], [(k_, E[k_], None) for k_ in sorted(E)]))
    elif a.cohort == 'idrid_off':   # 27 official test images (IDRiD_55-81), as eval_lg.py idridoff
        if a.arm not in OFFREG: raise SystemExit('arm has no official-split runs')
        FP = {}
        for kk in range(5):
            c4 = f'{N}/derived/idrid_cv/f{kk}'
            for f in os.listdir(f'{c4}/s04/test'):
                if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: FP[f] = (f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}')
        assert len(FP) == 27, len(FP)
        groups.append((f'{OUT}/hist_idridoff.npz', [OFFREG[a.arm].format(s=s) for s in range(3)], [(f, *FP[f]) for f in sorted(FP)]))
    else: raise SystemExit(f'unknown cohort {a.cohort}')
    for outp, runs, its in groups:
        miss = [r for r in runs if not os.path.exists(f'{N}/runs/{r}/latest.pt') or not os.path.exists(f'{N}/runs/{r}/DONE')]
        if miss: raise SystemExit(f'missing or unfinished runs {miss}')
        HP = dict(np.load(outp)) if os.path.exists(outp) else {}
        if a.arm in HP: print('exists (not overwritten):', outp, a.arm); continue
        files = [x[0] for x in its][: a.limit or None]
        if 'files' in HP and list(HP['files']) != files: raise SystemExit('image order mismatch with existing output')
        models = [build(r).to(dev).eval() for r in runs]; Hh = np.zeros((len(files), 4, len(WS), 2, 2000), np.int64)
        for i, (f, p1, p2) in enumerate(its[: a.limit or None]):
            if p2 is None:   # external, eval_lg geometry
                e = p1; im = Image.open(e['img']).convert('RGB'); Wn, Hn = im.size; sc = EL.S0 * EL.D_IDRID / EL.fov(im)
                img = np.array(im.resize((max(1, round(Wn * sc)), max(1, round(Hn * sc))), Image.LANCZOS)); gt = np.zeros((4, Hn, Wn), bool)
                for c in range(4):
                    if EL.LES[c] in e: g = Image.open(e[EL.LES[c]]).convert('L'); gt[c] = np.array(g.resize((Wn, Hn), Image.NEAREST) if g.size != (Wn, Hn) else g) > 0
            else:
                img, _ = load_cached(p1); z = np.load(p2); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
            up = 0; sec = 0
            for m in models:
                up = up + F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
                sec = sec + second(m, kind, img, Hn, Wn, dev)
            up /= len(models); sec /= len(models)
            for c in (EL.scored(a.cohort) if p2 is None else range(4)):
                for j, w in enumerate(WS): Hh[i, c, j, 0], Hh[i, c, j, 1] = hist_pos_neg((1 - w) * up[c] + w * sec[c], gt[c])
            if (i + 1) % 25 == 0: print(f'  {a.arm} {i+1}/{len(files)}', flush=True)
        HP[a.arm] = Hh; HP['files'] = np.array(files); HP['ws'] = np.array(WS); HP[f'{a.arm}__runs'] = np.array(runs)
        np.savez_compressed(outp + '.tmp.npz', **HP); os.replace(outp + '.tmp.npz', outp); print('saved', outp, a.arm, flush=True); del models; torch.cuda.empty_cache()
    print('EVALREVDONE', a.arm, a.cohort)
