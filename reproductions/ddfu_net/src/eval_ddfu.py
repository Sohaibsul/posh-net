"""P2-E20: score the DDFU-Net reimplementation with our histogram code. One seed (--seeds 0) or a probability-averaged ensemble
(--seeds 0 1 2). Lesion probability = softmax channel (MA 4, HE 3, EX 1, SE 2 in the paper's class order).
Writes results/ddfu/hist_{ds}_s{seeds}_{split}.npz: h512 (n, 4, 2, 2000) at 512 x 512 (nearest GT, P2-E19 b protocol) and
hnat (n, 4, 2, 2000) at native resolution (probabilities resized bilinearly into the FOV crop box, 0 outside); lesion order MA, HE, EX, SE."""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ddfu_model import DDFUNet, ARCH  # noqa: E402
from ddfu_prep import sources, N, V6  # noqa: E402
sys.path.insert(0, f'{V6}/stage_b/code')
from seg_infer_v6 import hist_pos_neg, load_cached  # noqa: E402
CH = [4, 3, 1, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--split', default='test'); ap.add_argument('--run_suffix', default=''); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--arch', default='main', choices=list(ARCH))   # run dir suffix = _{arch} unless main
    a = ap.parse_args(); dev = 'cuda'
    if a.arch != 'main': a.run_suffix = f'_{a.arch}' + a.run_suffix
    models = []
    for s in a.seeds:
        m = DDFUNet(**ARCH[a.arch]).to(dev).eval(); ck = torch.load(f'{N}/runs/ddfu_{a.ds}_s{s}{a.run_suffix}/best.pt', map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model']); models.append(m); print('seed', s, 'best epoch', ck['epoch'], 'val', ck['val_loss'], flush=True)
    base = 'idrid' if a.ds == 'idrid_rs' else a.ds   # P2-E20b: random split of the official IDRiD train + valid images
    pool = {os.path.basename(p): p for ds, sp, p in sources() if ds == base and (sp == a.split or (a.ds == 'idrid_rs' and 'test' not in (sp, a.split)))}
    d = f'{N}/derived/ddfu512/{a.ds}/{a.split}'; files = sorted(f for f in os.listdir(d) if f.endswith('.npz') and '.tmp' not in f)[: a.limit or None]
    assert a.limit or a.ds == 'idrid_rs' or len(files) == len(pool), (len(files), len(pool))
    src = {f: pool[f] for f in files}   # KeyError if a file has no native source
    H5, HN = np.zeros((len(files), 4, 2, 2000), np.int64), np.zeros((len(files), 4, 2, 2000), np.int64)
    for i, f in enumerate(files):
        z = np.load(f'{d}/{f}'); m512 = np.unpackbits(z['m512'], axis=-1)[..., :512].astype(bool)
        x = torch.from_numpy(z['img']).to(dev).permute(2, 0, 1)[None].float() / 255.0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            p = torch.stack([torch.softmax(m(x).float(), 1) for m in models]).mean(0)[0, CH]   # (4, 512, 512) MA HE EX SE
        y0, y1, x0, x1 = z['box']; Hn, Wn = z['shape']
        pn = F.interpolate(p[None], size=(int(y1 - y0), int(x1 - x0)), mode='bilinear', align_corners=False)[0].clamp(0, 1).cpu().numpy()
        p5 = p.cpu().numpy(); _, gt = load_cached(src[f]); assert gt.shape[1:] == (Hn, Wn)
        for c in range(4):
            H5[i, c] = hist_pos_neg(p5[c], m512[c])
            full = np.zeros((Hn, Wn), np.float32); full[y0:y1, x0:x1] = pn[c]; HN[i, c] = hist_pos_neg(full, gt[c])
        if (i + 1) % 25 == 0: print(f'  {i + 1}/{len(files)}', flush=True)
    os.makedirs(f'{N}/results/ddfu', exist_ok=True)
    o = f'{N}/results/ddfu/hist_{a.ds}_s{"".join(map(str, a.seeds))}{a.run_suffix}_{a.split}' + ('_lim' if a.limit else '') + '.npz'
    np.savez_compressed(o, h512=H5, hnat=HN, files=np.array(files)); print('EVALDONE', o, flush=True)


if __name__ == '__main__':
    main()
