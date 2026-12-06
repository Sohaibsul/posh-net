"""P2-E11 (protocol_log 2026-11-26): train the size-aware final model (sa_model.SegFormerSA): PBR tower on MA + one general SAC-SDR
tower on HE/EX/SE. Recipe, crops, augmentation and sampler identical to P2-E7b / P2-E8 (PBRCropsM, ADE20K init, 30 ep, lr 6e-5 with
pbr_* / lg_* x10, batch 4, seed 0). Loss = seg + pbr_w (MA PBR loss) + lg_w * sum over HE/EX/SE of (L1 + BCE + Dice), both 0.5 (each
lesion weighted as in its single-lesion run). DDR options (used only if P2-E10 adopts them): --partial (train_p2e10 masked loss),
--init (checkpoint, e.g. IDRiD control). PRIMARY = latest.pt (epoch 30); best.pt (mean validation AUPR at w 0.5) secondary. Resumable."""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import train_pbr as T  # noqa: E402
from pbr_model import pbr_loss, decode, render  # noqa: E402
from sa_model import SegFormerSA, LARGE, tiled_sa  # noqa: E402
from lg_model import lg_loss, sdm_target  # noqa: E402
from train_pbr_multi import PBRCropsM, native_rows  # noqa: E402
from train_p2e10 import masked_loss, PL  # noqa: E402
from seg_infer_v6 import load_cached, IMN, gauss, hist_pos_neg, ap_from_hist  # noqa: E402
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
WS = T.WS; NEW = ('pbr_', 'lg_')


class SACrops(PBRCropsM):
    def __init__(self, flags, *a, **k): super().__init__(*a, **k); self.flags = flags

    def __getitem__(self, i):
        d = super().__getitem__(i); m = d['mask']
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--pbr_w', type=float, default=0.5); ap.add_argument('--lg_w', type=float, default=0.5)
    ap.add_argument('--cache', required=True); ap.add_argument('--native', required=True); ap.add_argument('--init', default='none'); ap.add_argument('--partial', action='store_true')
    ap.add_argument('--pl_ch', default='0,3'); ap.add_argument('--se_focus', type=float, default=0.0)   # P2-E15/16 (2026-11-30); defaults = P2-E11 behaviour
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--repeat', type=int, default=20); ap.add_argument('--patch', type=int, default=512); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=6e-5); ap.add_argument('--new_lr_mult', type=float, default=10.0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val_every', type=int, default=2)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--cls_w', default='3,1.5,1,1'); a = ap.parse_args()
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
    model = SegFormerSA(4); arch = {'hr': True, 'sa': True}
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
        dl = DataLoader(SACrops(flags, tr * a.repeat, a.native + '/train', a.patch, True, ma_focus=0.5, se_focus=a.se_focus), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y, sd, v = (b[k].to(dev, non_blocking=True) for k in ('image', 'mask', 'sdm', 'valid')); tg = [b[k].to(dev, non_blocking=True) for k in ('heat', 'peak', 'off', 'logr')]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
                seg, q = model(x)
            ls = masked_loss(seg.float(), y, v, cls_w) if a.partial else loss_fn(seg.float(), y)
            lh, lo, lr_ = pbr_loss({k: q[k] for k in ('heat', 'off', 'logr')}, *tg); lp_ = lh + lo + lr_
            lgl = 0.0
            for i, c in enumerate(LARGE):
                l1, bce, dc = lg_loss({'sdm': q['sdm'][:, i:i + 1]}, sd[:, i], y[:, c]); lgl = lgl + l1 + bce + dc
            loss = ls + a.pbr_w * lp_ + a.lg_w * lgl
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += [loss.item(), lp_.item(), float(lgl)]; nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); run /= max(nb, 1); rec = dict(epoch=ep + 1, loss=run[0], pbr=run[1], sdr=run[2], train_sec=time.time() - t0)
        if dev.type == 'cuda': rec['max_mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
        msg = f"ep {ep+1}/{a.epochs} loss {run[0]:.4f} (pbr {run[1]:.3f} sdr {run[2]:.3f}) {rec['train_sec']:.0f}s mem {rec.get('max_mem_gb', 0):.1f}G"
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            aps = val_sa(model, va, a.native + '/valid', dev); j5 = WS.index(0.5); sc = [aps[c][j5] for c in range(4)]
            score = float(np.nanmean(sc)) if np.isfinite(np.nanmean(sc)) else -0.5; rec.update(val_aupr=aps)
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
