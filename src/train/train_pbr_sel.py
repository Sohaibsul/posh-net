"""P2-E7b (2026-11-24): train PBR-Net with the single PBR tower on one lesion (--pbr_lesion he|ex|se|ma), pbr_model recipe.
Crops / augmentation / targets: train_pbr_multi.PBRCropsM (same as train_pbr.PBRCrops), PBR targets of the chosen lesion.
Epoch selection: fold-validation best-w AUPR of the chosen lesion (MA scored at native resolution, HE / EX / SE at input scale).
Resumable (latest.pt). The fold test images are never read here."""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr as T  # noqa: E402
from pbr_model import pbr_loss, tiled_pbr, decode, render  # noqa: E402
from pbr_sel import SegFormerPBRSel, LES  # noqa: E402
from train_pbr_multi import PBRCropsM, native_rows  # noqa: E402
from seg_infer_v6 import load_cached, IMN, gauss, hist_pos_neg, ap_from_hist  # noqa: E402
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
WS = T.WS; NEW = ('pbr_',)


@torch.no_grad()
def val_sel(model, lk, files, nat_dir, dev, ps=512):
    model.eval(); P = np.zeros((4, len(WS), 2000), np.int64); N = np.zeros((4, len(WS), 2000), np.int64); npk = 0
    for f in files:
        img, m = load_cached(f); H, W = img.shape[:2]
        seg, heat, off, logr = tiled_pbr(model, img, IMN, gauss, ps=ps, overlap=0.25, dev=dev); cx, cy, r, s = decode(heat, off, logr); npk += len(s)
        for c in range(4):
            if c == lk and c == 0:
                gt = native_rows(os.path.join(nat_dir, os.path.basename(f)), 0, None)[0]; Hn, Wn = gt.shape
                pc = F.interpolate(torch.from_numpy(seg[:1])[None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0, 0].numpy(); pr = render(cx, cy, r, s, Wn / W, Hn / H, Hn, Wn)
            else:
                gt = m[c]; pc = seg[c]; pr = render(cx, cy, r, s, 1.0, 1.0, H, W) if c == lk else None
            for j, w in enumerate(WS):
                a, b = hist_pos_neg(pc if pr is None else (1 - w) * pc + w * pr, gt); P[c, j] += a; N[c, j] += b
    return [[ap_from_hist(P[c, j], N[c, j]) for j in range(len(WS))] for c in range(4)], npk / max(len(files), 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--pbr_lesion', required=True, choices=['ma', 'he', 'ex', 'se']); ap.add_argument('--pbr_w', type=float, default=0.5)
    ap.add_argument('--cache', required=True); ap.add_argument('--native', required=True)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--repeat', type=int, default=20); ap.add_argument('--patch', type=int, default=512); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=6e-5); ap.add_argument('--new_lr_mult', type=float, default=10.0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val_every', type=int, default=2)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cls_w', default='3,1.5,1,1'); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f'{out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = sorted(os.path.join(a.cache, 'train', f) for f in os.listdir(os.path.join(a.cache, 'train')) if f.endswith('.npz') and '.tmp' not in f)
    va = sorted(os.path.join(a.cache, 'valid', f) for f in os.listdir(os.path.join(a.cache, 'valid')) if f.endswith('.npz') and '.tmp' not in f)[: a.val_limit or None]
    L = a.pbr_lesion.upper(); lk = LES.index(L); arch = {'hr': True, 'pbr': True, 'pbr_lesion': L}; model = SegFormerPBRSel(L, 4)
    print(f'[pbr_sel] PBR tower on {L} | init ADE20K | train {len(tr)} x {a.repeat} | valid {len(va)}', flush=True)
    model.to(dev)
    newp = [p for n, p in model.named_parameters() if n.startswith(NEW)]; oldp = [p for n, p in model.named_parameters() if not n.startswith(NEW)]
    opt = torch.optim.AdamW([{'params': oldp, 'lr': a.lr}, {'params': newp, 'lr': a.lr * a.new_lr_mult}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    loss_fn = CombinedCEDiceFocalTverskyLoss(class_weights=torch.tensor([float(v) for v in a.cls_w.split(',')]), ft_alpha=0.3, ft_beta=0.7)
    st = dict(epoch=0, best=-1.0, hist=[]); lp = f'{out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); st = ck['state']
        print('RESUMED after epoch', st['epoch'], flush=True)
    save = lambda p, o: (torch.save(o, p + '.tmp'), os.replace(p + '.tmp', p))
    for ep in range(st['epoch'], a.epochs):
        model.train(); t0 = time.time(); run = np.zeros(4); nb = 0; g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(PBRCropsM(tr * a.repeat, a.native + '/train', a.patch, True, ma_focus=0.5), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y = b['image'].to(dev, non_blocking=True), b['mask'].to(dev, non_blocking=True); tg = [b[k][:, lk].to(dev, non_blocking=True) for k in ('heat', 'peak', 'off', 'logr')]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                seg, q = model(x)
            ls = loss_fn(seg.float(), y); lh, lo, lr_ = pbr_loss(q, *tg); loss = ls + a.pbr_w * (lh + lo + lr_)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += [loss.item(), lh.item(), lo.item(), lr_.item()]; nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); run /= max(nb, 1); rec = dict(epoch=ep + 1, loss=run[0], heat=run[1], off=run[2], logr=run[3], train_sec=time.time() - t0)
        if dev.type == 'cuda': rec['max_mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
        msg = f"ep {ep+1}/{a.epochs} loss {run[0]:.4f} (heat {run[1]:.3f} off {run[2]:.3f} logr {run[3]:.3f}) {rec['train_sec']:.0f}s mem {rec.get('max_mem_gb', 0):.1f}G"
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            aps, npk = val_sel(model, lk, va, a.native + '/valid', dev); score = float(np.nanmax(aps[lk])); score = score if np.isfinite(score) else -0.5
            rec.update(val_aupr=aps, peaks_per_img=npk)
            print(msg + f' | val {L} AUPR ' + ' '.join(f'w{w:g} {v:.4f}' for w, v in zip(WS, aps[lk])) + ' | seg MA/HE/EX/SE ' + '/'.join(f'{v[0]:.4f}' for v in aps) + f' | peaks/img {npk:.0f}', flush=True)
            if score > st['best']: st['best'] = score; save(f'{out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)}); print(f'  -> new best val {L} AUPR {score:.4f}', flush=True)
        else: print(msg, flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st})
        if a.max_steps: break
    if not a.max_steps: open(f'{out}/DONE', 'w').write(str(st['best']))
    print('PBRSELDONE best', st['best'], flush=True)


if __name__ == '__main__':
    main()
