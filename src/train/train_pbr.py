"""Train B3 + Parametric Blob Rendering MA head (pbr_model.py) from the final v6 B3 checkpoint (seed 0), with the SAME recipe as the
control run of train_ma.py (ma_control_s0: B3 fine-tuned further): DDR lesion-seg train at scale 0.58, patch 512, augmentation,
MA-centred crops (p 0.5), CE weights 3 / 1.5 / 1 / 1 + Focal-Tversky, lr 3e-5 (new layers x10), 16 epochs, batch 4. Added: PBR loss
(centre focal + offset L1 + log-radius L1; targets from the NATIVE-resolution MA annotation, cache ddr_seg_s1.0) weighted by --pbr_w.
Epoch selection on DDR validation only: native-resolution MA AUPR of p = (1 - w) p_seg + w p_render, best over w in {0, .25, .5, .75, 1}.
Resumable (latest.pt). The test split is never read here.
Amendment 19 (2026-10-28): --cls_w (CE class weights MA,HE,EX,SE), --se_focus (share of crops centred on SE), --select mauprs (epoch
selection on mean of [best-w MA, HE, EX, SE] validation AUPR instead of MA alone; Amendment 23: --select he|ex|se = one-lesion specialist).
Defaults reproduce the earlier runs."""
import argparse, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/pipeline/lib'); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code')); sys.path.insert(0, os.path.expanduser('~/Desktop/CUA-Net/src/stage_b_attn_unet'))
from pbr_model import SegFormerPBR, pbr_targets, pbr_loss, tiled_pbr, decode, render, install  # noqa: E402
install()
from seg_infer_v6 import load_cached, IMN, gauss, hist_pos_neg, ap_from_hist  # noqa: E402
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
CL = ['MA', 'HE', 'EX', 'SE']; NEW = ('pbr_',); WS = (0.0, 0.25, 0.5, 0.75, 1.0)


def native_ma(path):
    z = np.load(path); C, H, W = z['shape']; return np.unpackbits(z['mask'][0], axis=-1)[:, :W].astype(bool)


class PBRCrops(Dataset):
    """v6 DDRCrops (same crop / scale / flip / rotation / colour augmentation) + PBR targets from the native-resolution MA mask of the
    same region, flipped / rotated identically."""

    def __init__(self, files, nat_dir, patch, aug, p_focus=0.7, ma_focus=0.5, se_focus=0.0):
        self.files, self.nat_dir, self.patch, self.aug, self.p_focus, self.ma_focus, self.se_focus = files, nat_dir, patch, aug, p_focus, ma_focus, se_focus

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        img, m = load_cached(self.files[i]); H, W = img.shape[:2]; man = native_ma(os.path.join(self.nat_dir, os.path.basename(self.files[i])))
        sxn, syn = man.shape[1] / W, man.shape[0] / H
        s = random.uniform(0.75, 1.33) if self.aug and random.random() < 0.8 else 1.0; c = min(int(round(self.patch * s)), H, W); half = c // 2
        pri = m[0] if (self.ma_focus and m[0].any() and random.random() < self.ma_focus) else (m[0] | m[1])
        if self.se_focus and m[3].any() and random.random() < self.se_focus: pri = m[3]
        if random.random() < max(self.p_focus, self.ma_focus) and pri.any():
            ys, xs = np.nonzero(pri); k = random.randrange(len(ys)); cx = int(xs[k]) + random.randint(-half // 2, half // 2); cy = int(ys[k]) + random.randint(-half // 2, half // 2)
        else:
            cx, cy = random.randint(half, max(half, W - half)), random.randint(half, max(half, H - half))
        cx = min(max(cx, half), W - (c - half)); cy = min(max(cy, half), H - (c - half)); l, t = cx - half, cy - half
        x = torch.from_numpy(img[t:t + c, l:l + c]).permute(2, 0, 1).float() / 255; y = torch.from_numpy(m[:, t:t + c, l:l + c]).float()
        L, T, R, B = int(round(l * sxn)), int(round(t * syn)), int(round((l + c) * sxn)), int(round((t + c) * syn))
        mn = torch.from_numpy(np.ascontiguousarray(man[T:B, L:R]))[None].float()
        if c != self.patch:
            x = F.interpolate(x[None], size=(self.patch, self.patch), mode='bilinear', align_corners=False, antialias=True)[0]
            y = (F.interpolate(y[None], size=(self.patch, self.patch), mode='area')[0] > 0.25).float()
        if random.random() < 0.5: x, y, mn = x.flip(2), y.flip(2), mn.flip(2)
        if random.random() < 0.5: x, y, mn = x.flip(1), y.flip(1), mn.flip(1)
        if self.aug:
            if random.random() < 0.5:
                a = random.uniform(-30, 30); x = TF.rotate(x, a, interpolation=TF.InterpolationMode.BILINEAR); y = TF.rotate(y, a, interpolation=TF.InterpolationMode.NEAREST)
                mn = TF.rotate(mn, a, interpolation=TF.InterpolationMode.NEAREST)
            if random.random() < 0.8:
                x = TF.adjust_brightness(x, random.uniform(0.8, 1.2)); x = TF.adjust_contrast(x, random.uniform(0.8, 1.2))
                x = TF.adjust_saturation(x, random.uniform(0.8, 1.2)); x = x.clamp(0, 1) ** random.uniform(0.8, 1.25)
        heat, peak, off, logr = pbr_targets(mn[0].numpy() > 0.5, self.patch)
        return {'image': (x - IMN[0][0]) / IMN[1][0], 'mask': y, 'heat': torch.from_numpy(heat), 'peak': torch.from_numpy(peak), 'off': torch.from_numpy(off), 'logr': torch.from_numpy(logr)}


@torch.no_grad()
def val_native(model, files, nat_dir, dev, ps=512):
    """DDR validation, native resolution: MA AUPR of the blend for each w, plus seg AUPR of the other lesions (at input scale)."""
    model.eval(); P = np.zeros((len(WS), 2000), np.int64); N = np.zeros((len(WS), 2000), np.int64); npk = 0; Po = np.zeros((3, 2000), np.int64); No = np.zeros((3, 2000), np.int64)
    for f in files:
        img, m = load_cached(f); gt = native_ma(os.path.join(nat_dir, os.path.basename(f))); Hn, Wn = gt.shape; H, W = img.shape[:2]
        seg, heat, off, logr = tiled_pbr(model, img, IMN, gauss, ps=ps, overlap=0.25, dev=dev)
        ps_ = F.interpolate(torch.from_numpy(seg[:1])[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0, 0].numpy()
        cx, cy, r, s = decode(heat, off, logr); npk += len(s); pr = render(cx, cy, r, s, Wn / W, Hn / H, Hn, Wn)
        for j, w in enumerate(WS):
            a, b = hist_pos_neg((1 - w) * ps_ + w * pr, gt); P[j] += a; N[j] += b
        for c in range(3):
            a, b = hist_pos_neg(seg[c + 1], m[c + 1]); Po[c] += a; No[c] += b
    return [ap_from_hist(P[j], N[j]) for j in range(len(WS))], npk / max(len(files), 1), [ap_from_hist(Po[c], No[c]) for c in range(3)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=None); ap.add_argument('--pbr_w', type=float, default=0.5)
    ap.add_argument('--init', default=os.path.join(V6, 'stage_b', 'checkpoints', 'b3_ftfix_aug_hr_p512', 'best.pt')); ap.add_argument('--cache', default=os.path.join(V6, 'cache', 'ddr_seg_s0.58'))
    ap.add_argument('--native', default=os.path.join(V6, 'cache', 'ddr_seg_s1.0'))
    ap.add_argument('--epochs', type=int, default=16); ap.add_argument('--repeat', type=int, default=5); ap.add_argument('--patch', type=int, default=512); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-5); ap.add_argument('--new_lr_mult', type=float, default=10.0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val_every', type=int, default=2)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cls_w', default='3,1.5,1,1'); ap.add_argument('--se_focus', type=float, default=0.0); ap.add_argument('--select', default='ma', choices=['ma', 'mauprs', 'he', 'ex', 'se'])
    ap.add_argument('--lesion_only', default='', choices=['', 'ma', 'he', 'ex', 'se'], help='Amendment 23: segmentation loss on this one lesion channel only (single-task specialist)'); a = ap.parse_args()
    out = a.out or os.path.join(V7, 'stage_b', 'checkpoints', f'ma_pbr_s{a.seed}'); os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f'{out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = sorted(os.path.join(a.cache, 'train', f) for f in os.listdir(os.path.join(a.cache, 'train')) if f.endswith('.npz') and '.tmp' not in f)
    va = sorted(os.path.join(a.cache, 'valid', f) for f in os.listdir(os.path.join(a.cache, 'valid')) if f.endswith('.npz') and '.tmp' not in f)[: a.val_limit or None]
    arch = {'hr': True, 'pbr': True}; model = SegFormerPBR(4)
    if a.init == 'none': miss, unexp = [n for n, _ in model.named_parameters() if n.startswith(NEW)], []   # ADE20K SegFormer-B2 weights only (IDRiD-only arm)
    else: miss, unexp = model.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=False)['model_state'], strict=False)
    print(f'[pbr] init {a.init} | new (not in B3): {len(miss)} tensors {sorted(set(k.split(".")[0] for k in miss))} | unexpected {len(unexp)} | train {len(tr)} x {a.repeat} | valid {len(va)}', flush=True)
    model.to(dev)
    newp = [p for n, p in model.named_parameters() if n.startswith(NEW)]; oldp = [p for n, p in model.named_parameters() if not n.startswith(NEW)]
    opt = torch.optim.AdamW([{'params': oldp, 'lr': a.lr}, {'params': newp, 'lr': a.lr * a.new_lr_mult}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    loss_fn = CombinedCEDiceFocalTverskyLoss(class_weights=None if a.lesion_only else torch.tensor([float(v) for v in a.cls_w.split(',')]), ft_alpha=0.3, ft_beta=0.7)
    LK = CL.index(a.lesion_only.upper()) if a.lesion_only else None
    st = dict(epoch=0, best=-1.0, hist=[]); lp = f'{out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); st = ck['state']
        print('RESUMED after epoch', st['epoch'], flush=True)
    save = lambda p, o: (torch.save(o, p + '.tmp'), os.replace(p + '.tmp', p))
    for ep in range(st['epoch'], a.epochs):
        model.train(); t0 = time.time(); run = np.zeros(4); nb = 0; g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(PBRCrops(tr * a.repeat, a.native + '/train', a.patch, True, ma_focus=0.5, se_focus=a.se_focus), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y = b['image'].to(dev, non_blocking=True), b['mask'].to(dev, non_blocking=True); tg = [b[k].to(dev, non_blocking=True) for k in ('heat', 'peak', 'off', 'logr')]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                seg, q = model(x)
            ls = loss_fn(seg[:, LK:LK + 1].float(), y[:, LK:LK + 1]) if LK is not None else loss_fn(seg.float(), y); lh, lo, lr_ = pbr_loss(q, *tg); loss = ls + a.pbr_w * (lh + lo + lr_)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += [loss.item(), lh.item(), lo.item(), lr_.item()]; nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); run /= max(nb, 1); rec = dict(epoch=ep + 1, loss=run[0], heat=run[1], off=run[2], logr=run[3], train_sec=time.time() - t0)
        msg = f"ep {ep+1}/{a.epochs} loss {run[0]:.4f} (heat {run[1]:.3f} off {run[2]:.3f} logr {run[3]:.3f}) {rec['train_sec']:.0f}s"
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            aps, npk, oth = val_native(model, va, a.native + '/valid', dev); j = int(np.argmax(aps)); score = float(aps[j]); rec.update(val_native_ma=aps, best_w=WS[j], peaks_per_img=npk, val_he_ex_se=oth)
            if a.select == 'mauprs': score = float(np.nanmean([aps[j]] + list(oth)))
            if a.select in ('he', 'ex', 'se'): score = float(oth[('he', 'ex', 'se').index(a.select)])   # Amendment 23: lesion specialist
            if not np.isfinite(score): score = -0.5                                       # no lesion pixels in the validation subset
            print(msg + f" | val native MA AUPR " + ' '.join(f'w{w:g} {v:.4f}' for w, v in zip(WS, aps)) + f" | HE/EX/SE {oth[0]:.4f}/{oth[1]:.4f}/{oth[2]:.4f} | peaks/img {npk:.0f}", flush=True)
            if score > st['best']: st['best'] = score; save(f'{out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)}); print(f'  -> new best val native MA AUPR {score:.4f} (w {WS[j]:g})', flush=True)
        else: print(msg, flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st})
        if a.max_steps: break
    if not a.max_steps: open(f'{out}/DONE', 'w').write(str(st['best']))
    print('PBRTRAINDONE best val native MA AUPR', st['best'], flush=True)


if __name__ == '__main__':
    main()
