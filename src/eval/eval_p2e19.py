"""P2-E19 (protocol_log 2026-12-01): post-processing and 512x512 scoring for the P2-E18 picks. Per image and lesion saves
(a) native tp/fp/fn after removing components < s (S grid) at the P2-E18 validation threshold, (b) 512x512 pos/neg histograms.
usage: eval_p2e19.py --dataset idridoff|ddr --split valid|test"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_lg as E  # noqa: E402
from seg_infer_v6 import hist_pos_neg, load_cached  # noqa: E402
N = E.N; S = [0, 5, 10, 20, 50, 100, 200, 500]; LES = ['MA', 'HE', 'EX', 'SE']


def paths_of(key, ds):
    base = key.split('@')[0].split('^')[0]
    if base in E.ENS: return [f'{N}/runs/{r}_s{q}/latest.pt' for r, q in E.ENS[base]]
    return [f'{N}/runs/{base}_s{q}/latest.pt' for q in range(int(key.split('@')[1].split('^')[0]))]


def files_of(ds, split):
    FP = {}
    if ds == 'idridoff' and split == 'valid':
        for f in sorted(os.listdir(f'{N}/derived/idrid_off/s04/valid')): FP[f] = (f'{N}/derived/idrid_off/s04/valid/{f}', f'{N}/derived/idrid_off/native/valid/{f}')
    elif ds == 'idridoff':
        for k in range(5):
            c4 = f'{N}/derived/idrid_cv/f{k}'
            for f in os.listdir(f'{c4}/s04/test'):
                if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: FP[f] = (f'{c4}/s04/test/{f}', f'{c4}/nat/test/{f}')
    else:
        DS, DN = f'{E.V6}/cache/ddr_seg_s0.58/{split}', f'{E.V6}/cache/ddr_seg_s1.0/{split}'
        for f in os.listdir(DS):
            if f.endswith('.npz') and '.tmp' not in f: FP[f] = (f'{DS}/{f}', f'{DN}/{f}')
    return dict(sorted(FP.items()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True); ap.add_argument('--split', required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=f'{N}/results/posh'); a = ap.parse_args(); ds = a.dataset; dev = torch.device('cuda')
    pick = json.load(open(os.environ.get('P2E18_PICK', f'{N}/results/posh/P2E18_PICK.json')))[ds]; FP = files_of(ds, a.split); files = list(FP)[: a.limit or None]
    assert a.limit or len(files) == {('idridoff', 'valid'): 10, ('idridoff', 'test'): 27, ('ddr', 'valid'): 149, ('ddr', 'test'): 225}[(ds, a.split)]
    S2 = 0.75 if ds == 'ddr' else 0.50; keys = sorted({pick[L]['key'] for L in LES}); mk, kind, _ = E.arm_kind('saoff')
    PP = np.zeros((len(files), 4, len(S), 3), np.int64); H5 = np.zeros((len(files), 4, 2, 2000), np.int64)
    for key in keys:
        les = [c for c, L in enumerate(LES) if pick[L]['key'] == key]; models = []
        for p in paths_of(key, ds):
            m = mk(); m.load_state_dict(torch.load(p, map_location='cpu', weights_only=False)['model_state']); models.append(m.to(dev).eval())
        print(key, LES and [LES[c] for c in les], len(models), flush=True)
        for i, f in enumerate(files):
            ps_, pn_ = FP[f]; img, _ = load_cached(ps_); z = np.load(pn_); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
            up, rend = E.run_models(models, kind, None, img, Hn, Wn, dev)
            if key.endswith('^ms'):
                nat, _ = load_cached(pn_); im2 = np.array(Image.fromarray(nat).resize((round(Wn * S2), round(Hn * S2)), Image.LANCZOS))
                u2, r2 = E.run_models(models, kind, None, im2, Hn, Wn, dev); up, rend = 0.5 * (up + u2), 0.5 * (rend + r2)
            for c in les:
                p = 0.5 * up[c] + 0.5 * rend[c]; g = gt[c]; b = p >= pick[LES[c]]['thr'] / 2000.0
                lab, n = ndimage.label(b); sz = np.bincount(lab.ravel())
                for j, s in enumerate(S):
                    keep = sz >= s; keep[0] = False; bb = keep[lab]
                    tp = int((bb & g).sum()); PP[i, c, j] = (tp, int(bb.sum()) - tp, int(g.sum()) - tp)
                p5 = F.interpolate(torch.from_numpy(np.ascontiguousarray(p))[None, None].float(), size=(512, 512), mode='bilinear', align_corners=False)[0, 0].numpy()
                g5 = np.array(Image.fromarray(g.astype(np.uint8)).resize((512, 512), Image.NEAREST)).astype(bool)
                H5[i, c, 0], H5[i, c, 1] = hist_pos_neg(p5, g5)
            if (i + 1) % 25 == 0: print(f'  {i + 1}/{len(files)}', flush=True)
        del models; torch.cuda.empty_cache()
    np.savez_compressed(f'{a.out}/p2e19_{ds}_{a.split}{"_lim" if a.limit else ""}.npz', files=np.array(files), S=np.array(S), pp=PP, h512=H5); print('P2E19EVAL', ds, a.split, flush=True)


if __name__ == '__main__':
    main()
