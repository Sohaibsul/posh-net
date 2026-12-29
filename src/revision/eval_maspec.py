"""Addendum 4 (PREREGISTRATION.md, 26 Dec 2026): IDRiD official test (27 images) scored ONCE for the MA-specialist configuration
(rev3offhicomp_s0-2: training scale 0.55 + component sampler; input = native image x 0.55, LANCZOS, as the idrid_only055 cache).
Same scoring as eval_lg/eval_rev: native resolution, seg with flips, tower render without flips, w grid, 2000-bin histograms.
Writes results/eval/hist_idridoff_maspec.npz (never overwritten). Comparison (MA channel, w 0.5) against saoff (results/off/hist_idridoff_s0_latest.npz):
pooled AUPR, paired image bootstrap 2000 seed 0 -> results/eval/MASPEC_IDRIDOFF.json."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eval_rev as ER
from eval_rev import build, second, tiled_probs, hist_pos_neg, load_cached, WS, N, OUT
RUNS = [f'rev3offhicomp_s{q}' for q in range(3)]; outp = f'{OUT}/hist_idridoff_maspec.npz'
if os.path.exists(outp): raise SystemExit('exists, not overwritten: ' + outp)
assert all(os.path.exists(f'{N}/runs/{r}/DONE') for r in RUNS)
FP = {}
for kk in range(5):
    c4 = f'{N}/derived/idrid_cv/f{kk}'
    for f in os.listdir(f'{c4}/nat/test'):
        if f.endswith('.npz') and 55 <= int(f.split('_')[1].split('.')[0]) <= 81: FP[f] = f'{c4}/nat/test/{f}'
files = sorted(FP); assert len(files) == 27
base = np.load(f'{N}/results/off/hist_idridoff_s0_latest.npz'); assert list(base['files']) == files
# check the 0.55 resampling rule against the training cache (train image IDRiD_01)
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'; nat, _ = load_cached(f'{V7}/idrid_only_native/train/IDRiD_01.npz'); c55, _ = load_cached(f'{V7}/idrid_only055/train/IDRiD_01.npz')
H, W = nat.shape[:2]; r55 = np.array(Image.fromarray(nat).resize((round(W * 0.55), round(H * 0.55)), Image.LANCZOS))
print('resample check shape', r55.shape, c55.shape, 'mean abs diff', float(np.abs(r55.astype(int) - c55.astype(int)).mean()), flush=True)
while True:
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free >= 3.5: break
    print(f'waiting for GPU memory ({free:.1f} GB free)', flush=True); time.sleep(60)
dev = torch.device('cuda'); models = [build(r).to(dev).eval() for r in RUNS]; Hh = np.zeros((27, 4, len(WS), 2, 2000), np.int64); t0 = time.time()
for i, f in enumerate(files):
    nat, _ = load_cached(FP[f]); z = np.load(FP[f]); C, Hn, Wn = z['shape']; gt = np.unpackbits(z['mask'], axis=-1)[..., :Wn].astype(bool).reshape(C, Hn, Wn)
    img = np.array(Image.fromarray(nat).resize((round(Wn * 0.55), round(Hn * 0.55)), Image.LANCZOS)); up = 0; sec = 0
    with torch.no_grad():
        for m in models:
            up = up + F.interpolate(torch.from_numpy(tiled_probs([m], img, ps=512, overlap=0.25, flips=True, dev=dev))[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0].numpy()
            sec = sec + second(m, 'sa', img, Hn, Wn, dev)
    up /= 3; sec /= 3
    for c in range(4):
        for j, w in enumerate(WS): Hh[i, c, j, 0], Hh[i, c, j, 1] = hist_pos_neg((1 - w) * up[c] + w * sec[c], gt[c])
    print(f'{i+1}/27 {time.time()-t0:.0f}s', flush=True)
np.savez_compressed(outp, files=np.array(files), ws=np.array(WS), maspec=Hh, runs=np.array(RUNS))
def ap(h):
    pos, neg = h[:, 0, :].sum(0)[::-1], h[:, 1, :].sum(0)[::-1]; tp = np.cumsum(pos); fp = np.cumsum(neg)
    return float(np.sum(np.diff(np.concatenate([[0], tp / tp[-1]])) * tp / np.maximum(tp + fp, 1)))
A, B = Hh[:, 0, 2], base['saoff'][:, 0, 2]; rng = np.random.default_rng(0); d = []
for _ in range(2000):
    ii = rng.integers(0, 27, 27); d.append(ap(A[ii]) - ap(B[ii]))
d = np.array(d); res = dict(maspec_MA=100 * ap(A), posh_MA=100 * ap(B), diff=100 * (ap(A) - ap(B)), ci=[100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))],
    p_two_sided=float(min(1, 2 * min(((d <= 0).sum() + 1) / 2001, ((d >= 0).sum() + 1) / 2001))), maspec_MA_by_w=[100 * ap(Hh[:, 0, j]) for j in range(5)],
    note='other lesions unchanged from saoff by construction (Addendum 4)')
json.dump(res, open(f'{OUT}/MASPEC_IDRIDOFF.json', 'w'), indent=1); print('MASPECDONE', json.dumps(res))
