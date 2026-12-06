"""P2-E20: train the DDFU-Net reimplementation (protocol_log P2-E20). Paper settings: 512 x 512, categorical CE (5 classes), Adam 1e-4,
batch 2, ReduceLROnPlateau(val loss, 0.1, patience 3, min 1e-9), early stop patience 10 on val loss, best weights kept.
Augmentation (online): scale {0.8..1.2 step 0.1} with centre crop / zero pad, rotation {0,90,180,270}, Gaussian noise (p 0.5, sigma U[0,0.03]).
Epoch = 12,768 (DDR) / 1,107 (IDRiD) samples, as the paper's augmented set sizes. Max 60 epochs (unstated in the paper)."""
import argparse, json, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ddfu_model import DDFUNet, ARCH  # noqa: E402
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; S = 512
EPOCH = {'ddr': 12768, 'idrid': 1107, 'idrid_rs': 1107}   # idrid_rs: P2-E20b random 49/5 split


def load_split(ds, sp):
    d = f'{N}/derived/ddfu512/{ds}/{sp}'; fs = sorted(f for f in os.listdir(d) if f.endswith('.npz') and '.tmp' not in f)
    X, Y = [], []
    for f in fs:
        z = np.load(f'{d}/{f}'); X.append(z['img']); Y.append(z['lab'])
    return np.stack(X), np.stack(Y), fs


def scale_crop(img, lab, s):
    if s == 1.0: return img, lab
    n = int(round(S * s))
    t = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    im = F.interpolate(t, size=(n, n), mode='bilinear', align_corners=False)[0]
    lb = F.interpolate(torch.from_numpy(lab)[None, None].float(), size=(n, n), mode='nearest')[0, 0]
    if n >= S:
        o = (n - S) // 2; im = im[:, o:o + S, o:o + S]; lb = lb[o:o + S, o:o + S]
    else:
        o = (S - n) // 2; im = F.pad(im, (o, S - n - o, o, S - n - o)); lb = F.pad(lb, (o, S - n - o, o, S - n - o))
    return im.permute(1, 2, 0).round().clamp(0, 255).byte().numpy(), lb.byte().numpy()


class Train(Dataset):
    def __init__(self, X, Y, n):
        self.X, self.Y, self.n = X, Y, n

    def __len__(self): return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng((torch.initial_seed() + i) % 2 ** 32)
        j = int(rng.integers(len(self.X))); img, lab = self.X[j], self.Y[j]
        img, lab = scale_crop(img, lab, float(rng.choice([0.8, 0.9, 1.0, 1.1, 1.2])))
        k = int(rng.integers(4)); img = np.rot90(img, k).copy(); lab = np.rot90(lab, k).copy()
        x = img.astype(np.float32) / 255.0
        if rng.random() < 0.5: x = np.clip(x + rng.normal(0, rng.uniform(0, 0.03), x.shape).astype(np.float32), 0, 1)
        return torch.from_numpy(x).permute(2, 0, 1), torch.from_numpy(lab.astype(np.int64))


@torch.no_grad()
def val_loss(model, X, Y, dev):
    model.eval(); tot = 0.0; n = 0
    for i in range(0, len(X), 4):
        x = torch.from_numpy(X[i:i + 4]).to(dev).permute(0, 3, 1, 2).float() / 255.0; y = torch.from_numpy(Y[i:i + 4].astype(np.int64)).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lo = model(x)
        tot += F.cross_entropy(lo.float(), y, reduction='sum').item() / (S * S); n += len(x)
    model.train(); return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True, choices=['ddr', 'idrid', 'idrid_rs']); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_epochs', type=int, default=60); ap.add_argument('--epoch_size', type=int, default=0)
    ap.add_argument('--arch', default='main', choices=list(ARCH)); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    out = f'{N}/runs/ddfu_{a.ds}_s{a.seed}' + ('' if a.arch == 'main' else f'_{a.arch}') + ('_smoke' if a.smoke else ''); os.makedirs(out, exist_ok=True); dev = 'cuda'
    X, Y, _ = load_split(a.ds, 'train'); VX, VY, _ = load_split(a.ds, 'valid')
    print('arch', a.arch, ARCH[a.arch], 'out', out, flush=True); print('train', X.shape, 'class px frac', np.bincount(Y.ravel(), minlength=5) / Y.size, 'valid', VX.shape, flush=True)
    es = a.epoch_size or EPOCH[a.ds]
    dl = DataLoader(Train(X, Y, es), batch_size=2, shuffle=False, num_workers=4, drop_last=True, persistent_workers=False,   # non-persistent: new worker seeds each epoch
                    worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2 ** 32))
    model = DDFUNet(**ARCH[a.arch]).to(dev).to(memory_format=torch.channels_last); opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.1, patience=3, min_lr=1e-9)
    best, bad, hist = float('inf'), 0, []
    st = {}
    if os.path.exists(f'{out}/latest.pt') and not a.smoke:   # resume after a crash / reboot
        st = torch.load(f'{out}/latest.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sch.load_state_dict(st['sch'])
        best, bad, hist = st['best'], st['bad'], st['hist']; print('resume epoch', st['epoch'], flush=True)
        if bad >= 10 or st['epoch'] + 1 >= a.max_epochs:   # run already finished (early stop / max epochs): do not train further
            print('TRAINDONE', a.ds, a.seed, 'best val', best, '(already finished)', flush=True); return
    for ep in range(st.get('epoch', -1) + 1, a.max_epochs):
        t0 = time.time(); run = 0.0; dl.dataset.n = es
        torch.manual_seed(a.seed * 1000 + ep)
        for it, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True).contiguous(memory_format=torch.channels_last), y.to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lo = model(x)
            loss = F.cross_entropy(lo.float(), y)
            if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss at epoch {ep} it {it}')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); run += loss.item()
            if a.smoke and it % 20 == 0: print(f'  it {it} loss {loss.item():.4f} mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G', flush=True)
        vl = val_loss(model, VX, VY, dev); sch.step(vl); lr = opt.param_groups[0]['lr']
        hist.append({'epoch': ep, 'train_loss': run / (it + 1), 'val_loss': vl, 'lr': lr, 'sec': time.time() - t0})
        if vl < best: best, bad = vl, 0; torch.save({'model': model.state_dict(), 'epoch': ep, 'val_loss': vl}, f'{out}/best.pt')
        else: bad += 1
        print(f'epoch {ep} train {run / (it + 1):.5f} val {vl:.5f} best {best:.5f} bad {bad} lr {lr:.1e} {time.time() - t0:.0f}s '
              f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'epoch': ep, 'best': best, 'bad': bad, 'hist': hist}, f'{out}/latest.pt')
        json.dump(hist, open(f'{out}/hist.json', 'w'), indent=1)
        if bad >= 10: print('early stop', flush=True); break
    print('TRAINDONE', a.ds, a.seed, 'best val', best, flush=True)


if __name__ == '__main__':
    main()
