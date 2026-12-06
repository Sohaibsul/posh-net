"""P2-E10 (protocol_log 2026-11-26): DDR MA / SE with incomplete labels. Same network, data, crops and recipe as ddrctrl_s0
(train_pbr.py, SegFormerPBR, pbr_w 0, ADE20K init, 30 ep x repeat 3, lr 6e-5, batch 4, seed 0); only these change:
  --partial : partial-label loss. For MA and SE, a training image whose WHOLE native annotation of that lesion is empty is treated as
              "not annotated": its pixels are left out of that channel's CE, Dice and Focal-Tversky terms (HE and EX always count).
  --init    : checkpoint to start from (B: an IDRiD-trained control network, no DDR data in it) instead of ADE20K.
Only DDR TRAIN annotations are used for the flags; validation / test are never read for training. PRIMARY = latest.pt (epoch 30).
The fold-validation MA AUPR is still logged and best.pt saved (secondary only), exactly as train_pbr."""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr as T  # noqa: E402
from train_pbr import PBRCrops, SegFormerPBR, val_native, WS, CL  # noqa: E402
from train_pbr_multi import native_rows  # noqa: E402
PL = (0, 3)   # channels with the partial-label rule: MA, SE


def masked_loss(logits, y, v, cls_w, ft_alpha=0.3, ft_beta=0.7, ft_gamma=0.75, ce_w=0.3, dice_w=0.4, ft_w=0.3, eps=1e-6):
    """CombinedCEDiceFocalTverskyLoss (same weights / terms) with a per-sample, per-channel validity mask v (B, 4).
    With v == 1 everywhere it equals the original loss exactly (checked in the unit test)."""
    probs = torch.sigmoid(logits); V = v.view(*v.shape, 1, 1).to(logits.dtype); w = cls_w.to(logits.device).view(1, -1, 1, 1)
    ce = (F.binary_cross_entropy_with_logits(logits, y, reduction='none') * w * V).mean()
    pv, yv = probs * V, y * V; dims = (0, 2, 3)
    inter = (pv * yv).sum(dims); union = pv.sum(dims) + yv.sum(dims); dice = 1 - ((2 * inter + eps) / (union + eps)).mean()
    tp = (pv * yv).sum(dims); fp = (pv * (1 - y)).sum(dims); fn = ((1 - probs) * yv).sum(dims)
    ti = (tp + eps) / (tp + ft_alpha * fp + ft_beta * fn + eps)
    # Fix 2026-11-26 (ddrpl NaN at epoch 3): a channel masked for the whole batch gives ti == 1 and d(x**0.75)/dx = inf at x = 0 -> NaN.
    # Clamp the base; identical to the original wherever 1 - ti > 1e-6 (always the case for unmasked channels in practice).
    ft = ((1 - ti).clamp_min(1e-6) ** ft_gamma).mean()
    return ce_w * ce + dice_w * dice + ft_w * ft


class FlagCrops(PBRCrops):
    def __init__(self, flags, *a, **k): super().__init__(*a, **k); self.flags = flags

    def __getitem__(self, i):
        d = super().__getitem__(i); d['valid'] = torch.tensor(self.flags[os.path.basename(self.files[i])], dtype=torch.float32); return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--partial', action='store_true'); ap.add_argument('--init', default='none')
    ap.add_argument('--cache', required=True); ap.add_argument('--native', required=True); ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--patch', type=int, default=512); ap.add_argument('--batch', type=int, default=4); ap.add_argument('--lr', type=float, default=6e-5); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val_every', type=int, default=2); ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cls_w', default='3,1.5,1,1'); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f'{out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = sorted(os.path.join(a.cache, 'train', f) for f in os.listdir(os.path.join(a.cache, 'train')) if f.endswith('.npz') and '.tmp' not in f)
    va = sorted(os.path.join(a.cache, 'valid', f) for f in os.listdir(os.path.join(a.cache, 'valid')) if f.endswith('.npz') and '.tmp' not in f)[: a.val_limit or None]
    fp = f'{out}/train_flags.json'
    if os.path.exists(fp): flags = json.load(open(fp))
    else:
        flags = {}
        for f in tr:
            b = os.path.basename(f); m = native_rows(os.path.join(a.native, 'train', b), 0, None)
            flags[b] = [float(m[c].any()) if (a.partial and c in PL) else 1.0 for c in range(4)]
        json.dump(flags, open(fp, 'w'))
    nv = np.array(list(flags.values())); print(f'[p2e10] partial {a.partial} | images counted per channel MA/HE/EX/SE: {nv.sum(0).astype(int).tolist()} of {len(nv)}', flush=True)
    model = SegFormerPBR(4); arch = {'hr': True, 'pbr': True}
    if a.init != 'none':
        miss, unexp = model.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=False)['model_state'], strict=False); print(f'[p2e10] init {a.init} | missing {len(miss)} unexpected {len(unexp)}', flush=True)
        assert not miss and not unexp, 'init checkpoint must match SegFormerPBR exactly'
    else: print('[p2e10] init ADE20K', flush=True)
    model.to(dev)
    newp = [p for n, p in model.named_parameters() if n.startswith(T.NEW)]; oldp = [p for n, p in model.named_parameters() if not n.startswith(T.NEW)]
    opt = torch.optim.AdamW([{'params': oldp, 'lr': a.lr}, {'params': newp, 'lr': a.lr * 10.0}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    cls_w = torch.tensor([float(v) for v in a.cls_w.split(',')])
    st = dict(epoch=0, best=-1.0, hist=[]); lp = f'{out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); st = ck['state']
        print('RESUMED after epoch', st['epoch'], flush=True)
    save = lambda p, o: (torch.save(o, p + '.tmp'), os.replace(p + '.tmp', p))
    for ep in range(st['epoch'], a.epochs):
        model.train(); t0 = time.time(); run = 0.0; nb = 0; g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(FlagCrops(flags, tr * a.repeat, a.native + '/train', a.patch, True, ma_focus=0.5, se_focus=0.0), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y, v = b['image'].to(dev, non_blocking=True), b['mask'].to(dev, non_blocking=True), b['valid'].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                seg, _ = model(x)
            loss = masked_loss(seg.float(), y, v, cls_w)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item(); nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); rec = dict(epoch=ep + 1, loss=run / max(nb, 1), train_sec=time.time() - t0)
        msg = f"ep {ep+1}/{a.epochs} loss {rec['loss']:.4f} {rec['train_sec']:.0f}s"
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            aps, npk, oth = val_native(model, va, a.native + '/valid', dev); score = float(aps[0]) if np.isfinite(aps[0]) else -0.5
            rec.update(val_native_ma_seg=aps[0], val_he_ex_se=oth); print(msg + f' | val native MA seg AUPR {aps[0]:.4f} | HE/EX/SE {oth[0]:.4f}/{oth[1]:.4f}/{oth[2]:.4f}', flush=True)
            if score > st['best']: st['best'] = score; save(f'{out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)})
        else: print(msg, flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1, default=float)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st, 'arch': arch})
        if a.max_steps: break
    if not a.max_steps: open(f'{out}/DONE', 'w').write(str(st['best']))
    print('P2E10DONE', flush=True)


if __name__ == '__main__':
    main()
