"""Train the Stage B MA variants (ma_model.py) from the final v6 B3 checkpoint (seed 0), identical recipe for all variants so that
the paired comparison isolates the architecture:
  control (B3 fine-tuned further) | branch (+ MA branch, no prior) | hbt (+ MA branch with the Hessian blob-tube prior, proposed)
DDR lesion-seg train split at the B3 training scale 0.58, patch 512, augmentation, Focal-Tversky fix, MA-centred crops (p 0.5),
CE weights MA 3 / HE 1.5 / EX 1 / SE 1; new layers learn 10x faster than the pretrained ones. The epoch is chosen on the DDR
validation MA AUPR (full validation images); the test split is never read here. Resumable (latest.pt)."""
import argparse, json, os, random, sys, time
import numpy as np, torch
from torch.utils.data import DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code')); sys.path.insert(0, os.path.expanduser('~/Desktop/CUA-Net/src/stage_b_attn_unet'))
from ma_model import make_model, install  # noqa: E402
install()
from train_seg_v6 import DDRCrops, val_aupr  # noqa: E402
from combined_loss import CombinedCEDiceFocalTverskyLoss  # noqa: E402
CL = ['MA', 'HE', 'EX', 'SE']; NEW = ('hbt.', 'prior.', 'ma_branch.', 'ma_out.', 'tube_w')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ma_arch', choices=['control', 'branch', 'hbt'], required=True); ap.add_argument('--out', default=None)
    ap.add_argument('--init', default=os.path.join(V6, 'stage_b', 'checkpoints', 'b3_ftfix_aug_hr_p512', 'best.pt')); ap.add_argument('--cache', default=os.path.join(V6, 'cache', 'ddr_seg_s0.58'))
    ap.add_argument('--epochs', type=int, default=16); ap.add_argument('--repeat', type=int, default=5); ap.add_argument('--patch', type=int, default=512); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-5); ap.add_argument('--new_lr_mult', type=float, default=10.0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val_every', type=int, default=2)
    ap.add_argument('--max_steps', type=int, default=0); ap.add_argument('--val_limit', type=int, default=0); a = ap.parse_args()
    out = a.out or os.path.join(V7, 'stage_b', 'checkpoints', f'ma_{a.ma_arch}_s{a.seed}'); os.makedirs(out, exist_ok=True); json.dump(vars(a), open(f'{out}/args.json', 'w'), indent=1)
    if os.path.exists(f'{out}/DONE'): print('already done'); return
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr = sorted(os.path.join(a.cache, 'train', f) for f in os.listdir(os.path.join(a.cache, 'train')) if f.endswith('.npz') and '.tmp' not in f)
    va = sorted(os.path.join(a.cache, 'valid', f) for f in os.listdir(os.path.join(a.cache, 'valid')) if f.endswith('.npz') and '.tmp' not in f)[: a.val_limit or None]
    arch = {'hr': True, 'ma_arch': a.ma_arch}; model = make_model(arch)
    miss, unexp = model.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=False)['model_state'], strict=False)
    print(f'[{a.ma_arch}] init {a.init} | new (not in B3): {len(miss)} tensors {sorted(set(k.split(".")[0] for k in miss))} | unexpected {len(unexp)} | train {len(tr)} x {a.repeat} | valid {len(va)}', flush=True)
    model.to(dev)
    newp = [p for n, p in model.named_parameters() if n.startswith(NEW)]; oldp = [p for n, p in model.named_parameters() if not n.startswith(NEW)]
    opt = torch.optim.AdamW([{'params': oldp, 'lr': a.lr}] + ([{'params': newp, 'lr': a.lr * a.new_lr_mult}] if newp else []), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    loss_fn = CombinedCEDiceFocalTverskyLoss(class_weights=torch.tensor([3.0, 1.5, 1.0, 1.0]), ft_alpha=0.3, ft_beta=0.7)
    st = dict(epoch=0, best=-1.0, hist=[]); lp = f'{out}/latest.pt'
    if os.path.exists(lp):
        ck = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(ck['model_state']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler']); st = ck['state']
        print('RESUMED after epoch', st['epoch'], flush=True)
    save = lambda p, o: (torch.save(o, p + '.tmp'), os.replace(p + '.tmp', p))
    for ep in range(st['epoch'], a.epochs):
        model.train(); t0 = time.time(); run = nb = 0; g = torch.Generator(); g.manual_seed(a.seed * 1000 + ep)
        dl = DataLoader(DDRCrops(tr * a.repeat, a.patch, True, ma_focus=0.5), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=4, generator=g,
                        worker_init_fn=lambda w: (random.seed(a.seed * 100000 + ep * 100 + w), np.random.seed(a.seed * 100000 + ep * 100 + w)))
        for b in dl:
            x, y = b['image'].to(dev, non_blocking=True), b['mask'].to(dev, non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'): loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item(); nb += 1
            if a.max_steps and nb >= a.max_steps: break
        sched.step(); rec = dict(epoch=ep + 1, loss=run / max(nb, 1), train_sec=time.time() - t0)
        if hasattr(model, 'tube_w'): rec['tube_weight'] = float(torch.nn.functional.softplus(model.tube_w))
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs or a.max_steps:
            apc, dice = val_aupr(model, va, a.patch, dev); rec.update(val_aupr=apc, val_dice=dice); score = float(apc[0])
            print(f"ep {ep+1}/{a.epochs} loss {rec['loss']:.4f} {rec['train_sec']:.0f}s | val MA AUPR {apc[0]:.4f} | " + ' '.join(f'{c} {v:.3f}' for c, v in zip(CL, apc)) + f" | dice {np.round(dice, 3).tolist()}" + (f" | tube weight {rec['tube_weight']:.3f}" if 'tube_weight' in rec else ''), flush=True)
            if score > st['best']: st['best'] = score; save(f'{out}/best.pt', {'model_state': model.state_dict(), 'arch': arch, 'epoch': ep + 1, 'val': rec, 'args': vars(a)}); print(f'  -> new best val MA AUPR {score:.4f}', flush=True)
        else: print(f"ep {ep+1}/{a.epochs} loss {rec['loss']:.4f} {rec['train_sec']:.0f}s", flush=True)
        st['hist'].append(rec); st['epoch'] = ep + 1; json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1)
        save(lp, {'model_state': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'state': st})
        if a.max_steps: break
    if not a.max_steps: open(f'{out}/DONE', 'w').write(str(st['best']))
    print('MATRAINDONE best val MA AUPR', st['best'], flush=True)


if __name__ == '__main__':
    main()
