"""REV-P2: native-resolution probability maps of the DDFU-Net reimplementation (P2-E20 main arch, 3-seed softmax ensemble, best.pt as in
P2-E20), identical geometry to eval_ddfu.py (512 FOV crop -> bilinear into the crop box, 0 outside), saved like save_preds.py
(preds/ddfu_<ds>/<cohort>/<image>.npz, key 'seg' (MA, HE, EX, SE) float16; 'render' = zeros so the shared readers work; branch 'seg')."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'; sys.path.insert(0, f'{N}/code/stage_b')
from ddfu_model import DDFUNet, ARCH
from ddfu_prep import sources, V6
CH = [4, 3, 1, 2]
ds = sys.argv[1]; cohort = {'ddr': 'ddr_test', 'idrid': 'idrid_off_test'}[ds]; dev = 'cuda'; out = f'{R}/preds/ddfu_{ds}/{cohort}'; os.makedirs(out, exist_ok=True)
models = []; cks = {}
for s in range(3):
    p = f'{N}/runs/ddfu_{ds}_s{s}/best.pt'; m = DDFUNet(**ARCH['main']).to(dev).eval(); ck = torch.load(p, map_location='cpu', weights_only=False); m.load_state_dict(ck['model']); models.append(m); cks[p] = int(ck['epoch'])
d = f'{N}/derived/ddfu512/{ds}/test'; files = sorted(f for f in os.listdir(d) if f.endswith('.npz') and '.tmp' not in f)
json.dump(dict(set=f'ddfu_{ds}', checkpoints_best_epoch=cks, cohort=cohort, n=len(files), note='softmax channels MA=4, HE=3, EX=1, SE=2'), open(f'{out}/manifest.json', 'w'), indent=1)
for i, f in enumerate(files):
    dst = f'{out}/{f}'
    if os.path.exists(dst): continue
    z = np.load(f'{d}/{f}'); x = torch.from_numpy(z['img']).to(dev).permute(2, 0, 1)[None].float() / 255.0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): p = torch.stack([torch.softmax(m(x).float(), 1) for m in models]).mean(0)[0, CH]
    y0, y1, x0, x1 = z['box']; Hn, Wn = z['shape']; pn = F.interpolate(p[None], size=(int(y1 - y0), int(x1 - x0)), mode='bilinear', align_corners=False)[0].clamp(0, 1).cpu().numpy()
    full = np.zeros((4, Hn, Wn), np.float32); full[:, y0:y1, x0:x1] = pn
    np.savez_compressed(dst + '.tmp.npz', seg=full.astype(np.float16), render=np.zeros((4, 1, 1), np.float16), peaks=np.zeros((0, 4), np.float32), n_members=3); os.replace(dst + '.tmp.npz', dst)
print('DDFUDUMPDONE', ds, len(files))
