"""Stage B v6 training on DDR lesion segmentation (MA, HE, EX, SE). Every change against v5 (new_runs/stage_b/scripts/train_seg.py)
is a flag, so each one can be ablated:
  --ft_fix     Focal-Tversky with the false-NEGATIVE weight 0.7 (v5 passed alpha=0.7 on false positives, i.e. it pushed
               towards precision although the comment says recall; Abraham & Khan 2019 use 0.7 on false negatives)
  --aug        scale jitter 0.75-1.33, rotation +-30 deg, colour (brightness/contrast/saturation 0.8-1.2, gamma 0.8-1.25);
               v5 only flipped
  --hr         high-resolution refinement head (seg_model_v6.py)
  --patch      crop size (v5: 320)
Unchanged from v5: SegFormer-B2 ADE20K init, lesion-centred crops (p=0.7 on MA/HE pixels), DDR scale 0.58, CE+Dice+FT loss with
weights 0.3/0.4/0.3 and MA/HE class weights 2/1.5, AdamW lr 6e-5 wd 1e-4, cosine schedule, fp16 AMP, batch 4.
Model selection: pooled AUPR (mean of the 4 lesions) on the FULL DDR validation images (tiled, overlapping), not the v5 single
fixed crop Dice. The test split is never read. latest.pt resumes exactly.
Microaneurysm specialist (2026-10-21, all off by default): --cache (higher input scale, e.g. cache/ddr_seg_s1.0), --init (start from a
trained checkpoint), --select MA (keep the epoch with the best validation MA AUPR), --ma_focus (crop-centring probability on MA pixels
only), --class_weights (CE weights MA,HE,EX,SE)."""
import argparse, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser('~/Desktop/CUA-Net/src/stage_b_attn_unet'))
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
from seg_model_v6 import make_model, PRETRAINED  # noqa: E402
from seg_infer_v6 import tiled_probs, hist_pos_neg, ap_from_hist, load_cached, IMN  # noqa: E402

CACHE = os.path.join(HERE, '..', '..', 'cache', 'ddr_seg_s0.58'); CL = ['MA', 'HE', 'EX', 'SE']


class DDRCrops(Dataset):
    def __init__(self, files, patch, aug, p_focus=0.7, ma_focus=0.0):
        self.files, self.patch, self.aug, self.p_focus, self.ma_focus = files, patch, aug, p_focus, ma_focus

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        img, m = load_cached(self.files[i]); H, W = img.shape[:2]
        s = random.uniform(0.75, 1.33) if self.aug and random.random() < 0.8 else 1.0; c = min(int(round(self.patch * s)), H, W); half = c // 2
        pri = m[0] if (self.ma_focus and m[0].any() and random.random() < self.ma_focus) else (m[0] | m[1])
        if random.random() < max(self.p_focus, self.ma_focus) and pri.any():          # v5 DDR rule: a random MA/HE pixel, jitter +-half/2
            ys, xs = np.nonzero(pri); k = random.randrange(len(ys)); cx = int(xs[k]) + random.randint(-half // 2, half // 2); cy = int(ys[k]) + random.randint(-half // 2, half // 2)
        else:
            cx, cy = random.randint(half, max(half, W - half)), random.randint(half, max(half, H - half))
        cx = min(max(cx, half), W - (c - half)); cy = min(max(cy, half), H - (c - half)); l, t = cx - half, cy - half
        x = torch.from_numpy(img[t:t + c, l:l + c]).permute(2, 0, 1).float() / 255; y = torch.from_numpy(m[:, t:t + c, l:l + c]).float()
        if c != self.patch:
            x = F.interpolate(x[None], size=(self.patch, self.patch), mode='bilinear', align_corners=False, antialias=True)[0]
            y = (F.interpolate(y[None], size=(self.patch, self.patch), mode='area')[0] > 0.25).float()   # area + low threshold keeps tiny MA
        if random.random() < 0.5: x, y = x.flip(2), y.flip(2)
        if random.random() < 0.5: x, y = x.flip(1), y.flip(1)
        if self.aug:
            if random.random() < 0.5:
                a = random.uniform(-30, 30); x = TF.rotate(x, a, interpolation=TF.InterpolationMode.BILINEAR); y = TF.rotate(y, a, interpolation=TF.InterpolationMode.NEAREST)
            if random.random() < 0.8:
                x = TF.adjust_brightness(x, random.uniform(0.8, 1.2)); x = TF.adjust_contrast(x, random.uniform(0.8, 1.2))
                x = TF.adjust_saturation(x, random.uniform(0.8, 1.2)); x = x.clamp(0, 1) ** random.uniform(0.8, 1.25)
        return {'image': (x - IMN[0][0]) / IMN[1][0], 'mask': y}


@torch.no_grad()
def val_aupr(model, files, ps, dev):
    model.eval(); P = np.zeros((4, 2000), np.int64); N = np.zeros((4, 2000), np.int64); tp = np.zeros(4); pr = np.zeros(4); gt = np.zeros(4)
    for f in files:
        img, m = load_cached(f); p = tiled_probs([model], img, ps=ps, overlap=0.25, flips=False, dev=dev)
        for c in range(4):
            a, b = hist_pos_neg(p[c], m[c]); P[c] += a; N[c] += b; q = p[c] > 0.5; tp[c] += (q & m[c]).sum(); pr[c] += q.sum(); gt[c] += m[c].sum()
    ap = [ap_from_hist(P[c], N[c]) for c in range(4)]; return ap, (2 * tp / np.maximum(pr + gt, 1)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--repeat', type=int, default=5); ap.add_argument('--patch', type=int, default=320)
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--lr', type=float, default=6e-5); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--ft_fix', action='store_true'); ap.add_argument('--aug', action='store_true'); ap.add_argument('--hr', action='store_true')
    ap.add_argument('--arch', choices=['segformer', 'unet'], default='segformer'); ap.add_argument('--encoder', default='convnext_small.fb_in22k_ft_in1k'); ap.add_argument('--seg_pretrained', default=PRETRAINED)
    ap.add_argument('--val_every', type=int, default=2); ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0)
    ap.add_argument('--cache', default=CACHE); ap.add_argument('--init', default=''); ap.add_argument('--select', choices=['mean', 'MA'], default='mean')
    ap.add_argument('--ma_focus', type=float, default=0.0); ap.add_argument('--class_weights', default='2,1.5,1,1')
    ap.add_argument('--extra_cache', default='', help='extra TRAINING images in the same npz format (e.g. cache/fgadr_seg_s0.8); validation stays DDR'); ap.add_argument('--extra_repeat', type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(f'{a.out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{a.out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda')
    tr = sorted(os.path.join(a.cache, 'train', f) for f in os.listdir(os.path.join(a.cache, 'train')) if f.endswith('.npz') and '.tmp' not in f)
    va = sorted(os.path.join(a.cache, 'valid', f) for f in os.listdir(os.path.join(a.cache, 'valid')) if f.endswith('.npz') and '.tmp' not in f)[: a.val_limit or None]
    ex = sorted(os.path.join(d_, f) for d_ in a.extra_cache.split(',') if d_ for f in os.listdir(d_) if f.endswith('.npz') and '.tmp' not in f)   # comma-separated dirs
    if ex: print(f'extra training images: {len(ex)} from {a.extra_cache} x {a.extra_repeat}', flush=True)
    print(f'train {len(tr)} images x {a.repeat} crops/epoch | valid {len(va)} full images | flags ft_fix={a.ft_fix} aug={a.aug} hr={a.hr} patch={a.patch} arch={a.arch} {a.encoder if a.arch == "unet" else a.seg_pretrained}', flush=True)
    arch = {'name': 'unet', 'encoder': a.encoder} if a.arch == 'unet' else ({'hr': a.hr} if a.seg_pretrained == PRETRAINED else {'hr': a.hr, 'pretrained': a.seg_pretrained})
    if a.init: ck0 = torch.load(a.init, map_location='cpu', weights_only=False); arch = ck0['arch']
    model = make_model(arch).to(dev)
    if a.init: model.load_state_dict(ck0['model_state']); print('initialised from', a.init, 'arch', arch, flush=True)
    loss_fn = CombinedCEDiceFocalTverskyLoss(class_weights=torch.tensor([float(v) for v in a.class_weights.split(',')]), ft_alpha=0.3 if a.ft_fix else 0.7, ft_beta=0.7 if a.ft_fix else 0.3)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler('cuda')
    st = dict(epoch=0, best=-1.0, hist=[]); lp = f'{a.out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
        st = ck['state']; random.setstate(ck['rng_py']); torch.set_rng_state(ck['rng_cpu']); print('RESUMED after epoch', st['epoch'], flush=True)
    save = lambda path, obj: (torch.save(obj, path + '.tmp'), os.replace(path + '.tmp', path))
    for ep in range(st['epoch'], a.epochs):
        model.train(); t0 = time.time(); run = nb = 0; g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(DDRCrops(tr * a.repeat + ex * a.extra_repeat, a.patch, a.aug, ma_focus=a.ma_focus), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y = b['image'].to(dev, non_blocking=True), b['mask'].to(dev, non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item(); nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); rec = dict(epoch=ep + 1, loss=run / max(nb, 1), train_sec=time.time() - t0)
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            t1 = time.time(); apc, dice = val_aupr(model, va, a.patch, dev); score = float(apc[0]) if a.select == 'MA' else float(np.nanmean(apc)); rec.update(val_aupr=apc, val_mAUPR=score, val_dice=dice, val_sec=time.time() - t1)
            print(f"ep {ep+1}/{a.epochs} loss {rec['loss']:.4f} {rec['train_sec']:.0f}s | val mAUPR {score:.4f} " + ' '.join(f'{c} {v:.3f}' for c, v in zip(CL, apc)) + f" | dice {np.round(dice, 3).tolist()} ({rec['val_sec']:.0f}s) peakGB {torch.cuda.max_memory_allocated()/1e9:.1f}", flush=True)
            if score > st['best']:
                st['best'] = score; save(f'{a.out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)}); print(f'  -> new best val {"MA AUPR" if a.select == "MA" else "mAUPR"} {score:.4f}', flush=True)
        else: print(f"ep {ep+1}/{a.epochs} loss {rec['loss']:.4f} {rec['train_sec']:.0f}s", flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{a.out}/history.json', 'w'), indent=1)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st, 'rng_py': random.getstate(), 'rng_cpu': torch.get_rng_state()})
        if a.max_steps: break
    if not a.max_steps: open(f'{a.out}/DONE', 'w').write(str(st['best']))
    print('SEGTRAINDONE best val mAUPR', st['best'], flush=True)


if __name__ == '__main__':
    main()
