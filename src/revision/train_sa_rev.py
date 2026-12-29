"""REV-P2 revision copy of code/stage_b/train_sa.py (2026-12-26; original unchanged). Added switches, all default = original behaviour:
  --pix2_w W    second ordinary pixel head (sa_rev.SegFormerSARev, pix2) trained with the segmentation loss x W (C06 averaging control)
  --no_detach   towers read non-detached logits (C15)
  --mask_aux    DDR partial labels: also drop the point loss of samples with no annotated MA and the SE shape loss of samples with no annotated SE
  --trunc T     signed-distance truncation in input pixels (lg_model.TRUNC, default 32)
  --ma_sampler  pixel (original: a random MA pixel, favours large components) | component (a random MA connected component, then its pixel
                nearest the component centroid; same number of RNG calls, same jitter / crop / augmentation)
ORIGINAL DOCSTRING: P2-E11 (protocol_log 2026-11-26): train the size-aware final model (sa_model.SegFormerSA): PBR tower on MA + one general SAC-SDR
tower on HE/EX/SE. Recipe, crops, augmentation and sampler identical to P2-E7b / P2-E8 (PBRCropsM, ADE20K init, 30 ep, lr 6e-5 with
pbr_* / lg_* x10, batch 4, seed 0). Loss = seg + pbr_w (MA PBR loss) + lg_w * sum over HE/EX/SE of (L1 + BCE + Dice), both 0.5 (each
lesion weighted as in its single-lesion run). DDR options (used only if P2-E10 adopts them): --partial (train_p2e10 masked loss),
--init (checkpoint, e.g. IDRiD control). PRIMARY = latest.pt (epoch 30); best.pt (mean validation AUPR at w 0.5) secondary. Resumable."""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
HERE = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b'; sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_pbr as T  # noqa: E402
from pbr_model import pbr_loss, decode, render  # noqa: E402
from sa_model import SegFormerSA, LARGE, tiled_sa  # noqa: E402
from lg_model import lg_loss, sdm_target  # noqa: E402
import lg_model  # noqa: E402
from sa_rev import SegFormerSARev  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
import torchvision.transforms.functional as TF  # noqa: E402
from pbr_model import pbr_targets  # noqa: E402
from train_pbr_multi import PBRCropsM, native_rows  # noqa: E402
from train_p2e10 import masked_loss, PL  # noqa: E402
from seg_infer_v6 import load_cached, IMN, gauss, hist_pos_neg, ap_from_hist  # noqa: E402
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
WS = T.WS; NEW = ('pbr_', 'lg_', 'pix2_')
MA_SAMPLER = 'pixel'; HE_CUTS = None


class SACrops(PBRCropsM):
    def __init__(self, flags, *a, sampler='pixel', he_sampler='pixel', he_cuts=None, **k): super().__init__(*a, **k); self.flags = flags; self.sampler = sampler; self.he_sampler = he_sampler; self.he_cuts = he_cuts

    def _pick(self, pri, m0_draw):
        # original rule: a random positive pixel of pri. component rule (only when pri is the MA mask): a random component, its centroid-nearest pixel.
        ys, xs = np.nonzero(pri)
        if self.sampler == 'component' and m0_draw:
            lab, n = ndi.label(pri, np.ones((3, 3))); kc = random.randrange(n); yy, xx = np.nonzero(lab == kc + 1)
            j = int(np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)); return int(xx[j]), int(yy[j])
        if self.he_sampler == 'size' and not m0_draw and getattr(self, '_he', None) is not None and self._he.any():
            # L3: HE component sampling stratified by training-derived area tertiles (input grid); MA pixels of the union keep the original rule share
            lab, n = ndi.label(self._he, np.ones((3, 3))); ar = np.bincount(lab.ravel())[1:]; t = np.digitize(ar, self.he_cuts)
            strata = [s_ for s_ in range(3) if (t == s_).any()]; s_ = strata[random.randrange(len(strata))]; ids = np.where(t == s_)[0]; kc = int(ids[random.randrange(len(ids))])
            yy, xx = np.nonzero(lab == kc + 1); j = int(np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)); return int(xx[j]), int(yy[j])
        k = random.randrange(len(ys)); return int(xs[k]), int(ys[k])

    def _base_getitem(self, i):   # = train_pbr_multi.PBRCropsM.__getitem__ with the pixel choice moved to _pick
        img, m = load_cached(self.files[i]); H, W = img.shape[:2]; npth = os.path.join(self.nat_dir, os.path.basename(self.files[i]))
        if npth not in self.nshape: self.nshape[npth] = tuple(int(v) for v in np.load(npth)['shape'][1:])
        Hn, Wn = self.nshape[npth]; sxn, syn = Wn / W, Hn / H
        s = random.uniform(0.75, 1.33) if self.aug and random.random() < 0.8 else 1.0; c = min(int(round(self.patch * s)), H, W); half = c // 2
        self._he = m[1]; ma0 = m[0]; m0_draw = bool(self.ma_focus and ma0.any() and random.random() < self.ma_focus); pri = ma0 if m0_draw else (ma0 | m[1])
        if self.se_focus and m[3].any() and random.random() < self.se_focus: pri = m[3]       # as train_pbr.PBRCrops; no RNG use when 0
        if random.random() < max(self.p_focus, self.ma_focus) and pri.any():
            px, py = self._pick(pri, m0_draw and pri is ma0); cx = px + random.randint(-half // 2, half // 2); cy = py + random.randint(-half // 2, half // 2)
        else:
            cx, cy = random.randint(half, max(half, W - half)), random.randint(half, max(half, H - half))
        cx = min(max(cx, half), W - (c - half)); cy = min(max(cy, half), H - (c - half)); l, t = cx - half, cy - half
        x = torch.from_numpy(img[t:t + c, l:l + c]).permute(2, 0, 1).float() / 255; y = torch.from_numpy(m[:, t:t + c, l:l + c]).float()
        L, Tn, R, B = int(round(l * sxn)), int(round(t * syn)), int(round((l + c) * sxn)), int(round((t + c) * syn))
        mn = torch.from_numpy(np.ascontiguousarray(native_rows(npth, Tn, B)[:, :, L:R])).float()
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
        tg = [pbr_targets(mn[k].numpy() > 0.5, self.patch) for k in range(4)]
        st = lambda j: torch.from_numpy(np.stack([g[j] for g in tg]))
        return {'image': (x - IMN[0][0]) / IMN[1][0], 'mask': y, 'heat': st(0), 'peak': st(1), 'off': st(2), 'logr': st(3)}

    def __getitem__(self, i):
        d = self._base_getitem(i); m = d['mask']
        out = {'image': d['image'], 'mask': m, 'sdm': torch.from_numpy(np.stack([sdm_target(m[c].numpy()) for c in LARGE]))}
        for k in ('heat', 'peak', 'off', 'logr'): out[k] = d[k][0]                    # MA PBR targets
        out['valid'] = torch.tensor(self.flags[os.path.basename(self.files[i])], dtype=torch.float32) if self.flags else torch.ones(4)
        return out


@torch.no_grad()
def val_sa(model, files, nat_dir, dev, ps=512):
    model.eval(); P = np.zeros((4, len(WS), 2000), np.int64); N = np.zeros((4, len(WS), 2000), np.int64)
    for f in files:
        img, m = load_cached(f); H, W = img.shape[:2]
        seg, heat, off, logr, rend = tiled_sa(model, img, IMN, gauss, ps=ps, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr)
        gt = native_rows(os.path.join(nat_dir, os.path.basename(f)), 0, None)[0]; Hn, Wn = gt.shape
        pc = F.interpolate(torch.from_numpy(seg[:1])[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0, 0].numpy(); pr = render(cx, cy, r, s, Wn / W, Hn / H, Hn, Wn)
        for j, w in enumerate(WS):
            a, b = hist_pos_neg((1 - w) * pc + w * pr, gt); P[0, j] += a; N[0, j] += b
        for i, c in enumerate(LARGE):
            for j, w in enumerate(WS):
                a, b = hist_pos_neg((1 - w) * seg[c] + w * rend[i], m[c]); P[c, j] += a; N[c, j] += b
    return [[ap_from_hist(P[c, j], N[c, j]) for j in range(len(WS))] for c in range(4)]


@torch.no_grad()
def val_pix2(model, files, dev, ps=512):
    """Validation AP of (1 - w) seg + w pix2 for all four lesions, input scale (C06 arm only)."""
    from sa_rev import tiled_pix2
    model.eval(); P = np.zeros((4, len(WS), 2000), np.int64); N = np.zeros((4, len(WS), 2000), np.int64)
    for f in files:
        img, m = load_cached(f); seg, *_ = tiled_sa(model, img, IMN, gauss, ps=ps, overlap=0.25, dev=dev); p2 = tiled_pix2(model, img, IMN, gauss, ps=ps, dev=dev)
        for c in range(4):
            for j, w in enumerate(WS):
                x_, y_ = hist_pos_neg((1 - w) * seg[c] + w * p2[c], m[c]); P[c, j] += x_; N[c, j] += y_
    return [[ap_from_hist(P[c, j], N[c, j]) for j in range(len(WS))] for c in range(4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--pbr_w', type=float, default=0.5); ap.add_argument('--lg_w', type=float, default=0.5)
    ap.add_argument('--cache', required=True); ap.add_argument('--native', required=True); ap.add_argument('--init', default='none'); ap.add_argument('--partial', action='store_true')
    ap.add_argument('--pl_ch', default='0,3'); ap.add_argument('--se_focus', type=float, default=0.0)   # P2-E15/16 (2026-11-30); defaults = P2-E11 behaviour
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--repeat', type=int, default=20); ap.add_argument('--patch', type=int, default=512); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=6e-5); ap.add_argument('--new_lr_mult', type=float, default=10.0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val_every', type=int, default=2)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--cls_w', default='3,1.5,1,1')
    ap.add_argument('--pix2_w', type=float, default=0.0); ap.add_argument('--no_detach', action='store_true'); ap.add_argument('--mask_aux', action='store_true')
    ap.add_argument('--trunc', type=float, default=32.0); ap.add_argument('--ma_sampler', default='pixel', choices=['pixel', 'component'])
    ap.add_argument('--off_lim', type=float, default=0.75); ap.add_argument('--no_se_shape', action='store_true'); ap.add_argument('--ex_boundary', type=float, default=0.0)
    ap.add_argument('--he_sampler', default='pixel', choices=['pixel', 'size']); ap.add_argument('--ma_wbce', type=float, default=0.0); ap.add_argument('--hf', default='none', choices=['none', 'haar', 'conv']); ap.add_argument('--backbone', default='segformer', choices=['segformer', 'unet_effb0']); ap.add_argument('--detach_feat', action='store_true'); a = ap.parse_args()
    lg_model.TRUNC = a.trunc   # read by sdm_target in the (forked) loader workers
    global HE_CUTS
    if a.he_sampler == 'size':   # training-derived HE component area tertiles (input grid), computed once from the training cache
        ar = []
        for f_ in sorted(os.listdir(os.path.join(a.cache, 'train'))):
            if f_.endswith('.npz') and '.tmp' not in f_:
                _, mm = load_cached(os.path.join(a.cache, 'train', f_)); lab, n = ndi.label(mm[1], np.ones((3, 3)))
                if n: ar += list(np.bincount(lab.ravel())[1:])
        HE_CUTS = list(np.quantile(ar, [1 / 3, 2 / 3])); print('[rev] HE tertile cuts (input px)', HE_CUTS, flush=True)
    assert not (a.mask_aux and not a.partial), '--mask_aux needs --partial'
    out = a.out; os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f'{out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = sorted(os.path.join(a.cache, 'train', f) for f in os.listdir(os.path.join(a.cache, 'train')) if f.endswith('.npz') and '.tmp' not in f)
    va = sorted(os.path.join(a.cache, 'valid', f) for f in os.listdir(os.path.join(a.cache, 'valid')) if f.endswith('.npz') and '.tmp' not in f)[: a.val_limit or None]
    flags = None
    if a.partial:
        flags = {}
        for f in tr:
            b = os.path.basename(f); mm = native_rows(os.path.join(a.native, 'train', b), 0, None); pl = tuple(int(v) for v in a.pl_ch.split(',')); flags[b] = [float(mm[c].any()) if c in pl else 1.0 for c in range(4)]
        json.dump(flags, open(f'{out}/train_flags.json', 'w'))
    model = SegFormerSARev(4, detach=not a.no_detach, pix2=a.pix2_w > 0, off_lim=a.off_lim, hf=None if a.hf == 'none' else a.hf) if a.backbone == 'segformer' else __import__('sa_unet').UNetEffSA(4, detach=not a.no_detach, detach_feat=a.detach_feat); arch = {'hr': True, 'sa': True, 'rev': {'detach': not a.no_detach, 'pix2': a.pix2_w > 0, 'off_lim': a.off_lim, 'hf': a.hf, 'no_se_shape': a.no_se_shape}}
    if a.init != 'none':
        miss, unexp = model.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=False)['model_state'], strict=False)
        bad = [k for k in miss if not k.startswith(NEW)]; print(f'[sa] init {a.init} | new tower tensors {len(miss) - len(bad)} | other missing {len(bad)} | unexpected {len(unexp)}', flush=True); assert not bad
    print(f'[sa] PBR on MA + general SAC-SDR on HE/EX/SE | partial {a.partial} | train {len(tr)} x {a.repeat} | valid {len(va)}', flush=True)
    model.to(dev)
    newp = [p for n, p in model.named_parameters() if n.startswith(NEW)]; oldp = [p for n, p in model.named_parameters() if not n.startswith(NEW)]
    opt = torch.optim.AdamW([{'params': oldp, 'lr': a.lr}, {'params': newp, 'lr': a.lr * a.new_lr_mult}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    cls_w = torch.tensor([float(v) for v in a.cls_w.split(',')]); loss_fn = CombinedCEDiceFocalTverskyLoss(class_weights=cls_w, ft_alpha=0.3, ft_beta=0.7)
    st = dict(epoch=0, best=-1.0, hist=[]); lp = f'{out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); st = ck['state']
        print('RESUMED after epoch', st['epoch'], flush=True)
    save = lambda p, o: (torch.save(o, p + '.tmp'), os.replace(p + '.tmp', p))
    for ep in range(st['epoch'], a.epochs):
        model.train(); t0 = time.time(); run = np.zeros(3); nb = 0; g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(SACrops(flags, tr * a.repeat, a.native + '/train', a.patch, True, ma_focus=0.5, se_focus=a.se_focus, sampler=a.ma_sampler, he_sampler=a.he_sampler, he_cuts=HE_CUTS), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y, sd, v = (b[k].to(dev, non_blocking=True) for k in ('image', 'mask', 'sdm', 'valid')); tg = [b[k].to(dev, non_blocking=True) for k in ('heat', 'peak', 'off', 'logr')]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                seg, q = model(x)
            ls = masked_loss(seg.float(), y, v, cls_w) if a.partial else loss_fn(seg.float(), y)
            if a.mask_aux:   # point loss only on samples whose image has an annotated MA; SE shape loss only where SE is annotated
                im_ = v[:, 0] > 0
                lp_ = sum(pbr_loss({k: q[k][im_] for k in ('heat', 'off', 'logr')}, *[t_[im_] for t_ in tg])) if im_.any() else seg.sum() * 0
            else:
                lh, lo, lr_ = pbr_loss({k: q[k] for k in ('heat', 'off', 'logr')}, *tg); lp_ = lh + lo + lr_
            lgl = 0.0
            for i, c in enumerate(LARGE):
                if a.no_se_shape and c == 3: continue    # L1: SE shape loss off (SE render is then not used at scoring)
                sel = (v[:, c] > 0) if (a.mask_aux and c == 3) else torch.ones_like(v[:, c], dtype=torch.bool)
                if not sel.any(): continue
                l1, bce, dc = lg_loss({'sdm': q['sdm'][sel][:, i:i + 1]}, sd[sel][:, i], y[sel][:, c]); lgl = lgl + l1 + bce + dc
            loss = ls + a.pbr_w * lp_ + a.lg_w * lgl
            if a.ex_boundary > 0:   # L2: EX-only boundary-weighted BCE on the segmentation EX logit; weight 1 + w on the 5x5 morphological-gradient band of the EX mask (input grid)
                yb = y[:, 2:3]; pool = F.max_pool2d(yb, 5, 1, 2) - (-F.max_pool2d(-yb, 5, 1, 2)); wmap = 1 + a.ex_boundary * pool
                loss = loss + 0.3 * (F.binary_cross_entropy_with_logits(seg[:, 2:3].float(), yb, reduction='none') * wmap).sum() / wmap.sum()
            if a.ma_wbce > 0:   # Addendum 9: extra MA-only weighted BCE (positive weight a.ma_wbce) + soft Dice on the segmentation MA logit, weight 0.3 (GAA-Net style)
                ym = y[:, 0:1]; zm = seg[:, 0:1].float(); pm = torch.sigmoid(zm)
                loss = loss + 0.3 * (0.5 * F.binary_cross_entropy_with_logits(zm, ym, pos_weight=torch.tensor(a.ma_wbce, device=zm.device)) + 0.5 * (1 - (2 * (pm * ym).sum() + 1) / (pm.sum() + ym.sum() + 1)))
            if a.pix2_w > 0:
                l2 = masked_loss(q['pix2'].float(), y, v, cls_w) if a.partial else loss_fn(q['pix2'].float(), y); loss = loss + a.pix2_w * l2
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += [loss.item(), lp_.item(), float(lgl)]; nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); run /= max(nb, 1); rec = dict(epoch=ep + 1, loss=run[0], pbr=run[1], sdr=run[2], train_sec=time.time() - t0)
        if dev.type == 'cuda': rec['max_mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
        msg = f"ep {ep+1}/{a.epochs} loss {run[0]:.4f} (pbr {run[1]:.3f} sdr {run[2]:.3f}) {rec['train_sec']:.0f}s mem {rec.get('max_mem_gb', 0):.1f}G"
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            aps = val_sa(model, va, a.native + '/valid', dev); j5 = WS.index(0.5); sc = [aps[c][j5] for c in range(4)]
            score = float(np.nanmean(sc)) if np.isfinite(np.nanmean(sc)) else -0.5; rec.update(val_aupr=aps)
            if a.pix2_w > 0: rec['val_pix2'] = val_pix2(model, va, dev)
            print(msg + ' | val w0/w0.5 MA ' + f'{aps[0][0]:.4f}/{aps[0][j5]:.4f} HE {aps[1][0]:.4f}/{aps[1][j5]:.4f} EX {aps[2][0]:.4f}/{aps[2][j5]:.4f} SE {aps[3][0]:.4f}/{aps[3][j5]:.4f}', flush=True)
            if score > st['best']: st['best'] = score; save(f'{out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)})
        else: print(msg, flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1, default=float)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st, 'arch': arch})
        if a.max_steps: break
    if not a.max_steps: open(f'{out}/DONE', 'w').write(str(st['best']))
    print('SADONE best', st['best'], flush=True)


if __name__ == '__main__':
    main()
