"""P2-E8 / Experiment B (2026-11-25): train B3 + the large-lesion SAC-SDR tower (lg_model) on ONE lesion (--lg_lesion ma|he|ex|se).
Recipe, crops, augmentation and sampler identical to train_pbr_sel (P2-E7b): PBRCropsM crops, ADE20K init, AdamW lr 6e-5 (lg_* x10),
cosine, 30 epochs, batch 4, combined CE/Dice/Focal-Tversky seg loss; tower loss weight --lg_w 0.5 (= pbr_w).
Epoch selection (secondary best.pt): fold-validation best-w AUPR of the chosen lesion (MA at native resolution, others at input scale).
PRIMARY evaluation uses latest.pt (epoch 30). Resumable. The fold test images are never read here."""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr as T  # noqa: E402
from lg_model import SegFormerLG, LES, lg_loss, sdm_target, tiled_lg  # noqa: E402
from train_pbr_multi import PBRCropsM, native_rows  # noqa: E402
from seg_infer_v6 import load_cached, IMN, gauss, hist_pos_neg, ap_from_hist  # noqa: E402
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
WS = T.WS; NEW = ('lg_',)


class LGCrops(PBRCropsM):
    """PBRCropsM (same crops / augmentation / random stream) + truncated SDM target of lesion lk at input scale."""
    def __init__(self, lk, *a, **k): super().__init__(*a, **k); self.lk = lk

    def __getitem__(self, i):
        d = super().__getitem__(i); m = d['mask'][self.lk].numpy()
        return {'image': d['image'], 'mask': d['mask'], 'sdm': torch.from_numpy(sdm_target(m))}


@torch.no_grad()
def val_lg(model, lk, files, nat_dir, dev, ps=512):
    model.eval(); P = np.zeros((4, len(WS), 2000), np.int64); N = np.zeros((4, len(WS), 2000), np.int64)
    for f in files:
        img, m = load_cached(f); H, W = img.shape[:2]
        seg, rend = tiled_lg(model, img, IMN, gauss, ps=ps, overlap=0.25, dev=dev)
        for c in range(4):
            if c == lk and c == 0:
                gt = native_rows(os.path.join(nat_dir, os.path.basename(f)), 0, None)[0]; Hn, Wn = gt.shape
                up = lambda a_: F.interpolate(torch.from_numpy(a_)[None, None], size=(Hn, Wn), mode='bilinear', align_corners=False)[0, 0].numpy()
                pc, pr = up(seg[0]), up(rend)
            else:
                gt = m[c]; pc = seg[c]; pr = rend if c == lk else None
            for j, w in enumerate(WS):
                a, b = hist_pos_neg(pc if pr is None else (1 - w) * pc + w * pr, gt); P[c, j] += a; N[c, j] += b
    return [[ap_from_hist(P[c, j], N[c, j]) for j in range(len(WS))] for c in range(4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--lg_lesion', required=True, choices=['ma', 'he', 'ex', 'se']); ap.add_argument('--lg_w', type=float, default=0.5)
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
    L = a.lg_lesion.upper(); lk = LES.index(L); arch = {'hr': True, 'lg': True, 'lg_lesion': L}; model = SegFormerLG(L, 4)
    print(f'[lg] SAC-SDR tower on {L} | init ADE20K | train {len(tr)} x {a.repeat} | valid {len(va)}', flush=True)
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
        dl = DataLoader(LGCrops(lk, tr * a.repeat, a.native + '/train', a.patch, True, ma_focus=0.5), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y, sd = b['image'].to(dev, non_blocking=True), b['mask'].to(dev, non_blocking=True), b['sdm'].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                seg, q = model(x)
            ls = loss_fn(seg.float(), y); l1, bce, dc = lg_loss(q, sd, y[:, lk]); loss = ls + a.lg_w * (l1 + bce + dc)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += [loss.item(), l1.item(), bce.item(), dc.item()]; nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); run /= max(nb, 1); rec = dict(epoch=ep + 1, loss=run[0], sdm_l1=run[1], render_bce=run[2], render_dice=run[3], train_sec=time.time() - t0)
        if dev.type == 'cuda': rec['max_mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
        msg = f"ep {ep+1}/{a.epochs} loss {run[0]:.4f} (sdm {run[1]:.3f} bce {run[2]:.3f} dice {run[3]:.3f}) {rec['train_sec']:.0f}s mem {rec.get('max_mem_gb', 0):.1f}G"
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            aps = val_lg(model, lk, va, a.native + '/valid', dev); score = float(np.nanmax(aps[lk])); score = score if np.isfinite(score) else -0.5
            rec.update(val_aupr=aps)
            print(msg + f' | val {L} AUPR ' + ' '.join(f'w{w:g} {v:.4f}' for w, v in zip(WS, aps[lk])) + ' | seg MA/HE/EX/SE ' + '/'.join(f'{v[0]:.4f}' for v in aps), flush=True)
            if score > st['best']: st['best'] = score; save(f'{out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)}); print(f'  -> new best val {L} AUPR {score:.4f}', flush=True)
        else: print(msg, flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st, 'arch': arch})
        if a.max_steps: break
    if not a.max_steps: open(f'{out}/DONE', 'w').write(str(st['best']))
    print('LGDONE best', st['best'], flush=True)


if __name__ == '__main__':
    main()
