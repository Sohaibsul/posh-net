"""P2-E20: independent reimplementation of DDFU-Net (Herrero-Tudela et al.) from the published description (text + Table 1).
Multi-task dense U-Net, Ne encoder / Nd decoder blocks (paper's final config 5 / 7), 5-class softmax (bg, EX, SE, HE, MA).
Unspecified in the paper (our choices, see protocol_log P2-E20): bottleneck = two conv3x3 (2048 filters); refinement blocks
(decoder blocks beyond Ne) use stride 1, no skip, residual h + f(h)."""
import torch, torch.nn as nn


def cbr(i, o, k):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class EncBlock(nn.Module):
    def __init__(self, cin, f):
        super().__init__()
        self.c1 = cbr(cin, f, 3); self.c2 = cbr(cin + f, f, 3); self.c3 = cbr(cin + 2 * f, f, 1)

    def forward(self, x):
        x1 = self.c1(x); x2 = self.c2(torch.cat([x, x1], 1)); return self.c3(torch.cat([x, x1, x2], 1))


class DecBlock(nn.Module):
    """up=True: transposed conv3x3 stride 2 + skip concat. up=False (refinement): conv3x3 stride 1, no skip, residual."""
    def __init__(self, cin, cskip, f=64, up=True):
        super().__init__()
        self.up = up
        self.u = nn.Sequential(nn.ConvTranspose2d(cin, f, 3, stride=2, padding=1, output_padding=1) if up else nn.Conv2d(cin, f, 3, padding=1),
                               nn.BatchNorm2d(f), nn.ReLU(inplace=True))
        self.c1 = cbr(f + cskip, f, 1); self.c2 = cbr(2 * f, f, 3); self.c3 = cbr(3 * f, f, 1)

    def forward(self, x, skip=None):
        u = self.u(x)
        x1 = self.c1(torch.cat([u, skip], 1) if skip is not None else u)
        x2 = self.c2(torch.cat([x1, u], 1)); y = self.c3(torch.cat([u, x1, x2], 1))
        return y if self.up else x + y


ARCH = {'main': {}, 'fix128': dict(base=128, fixed=True, bott=128), 'dbl128': dict(base=128, bott=0)}   # P2-E20 / P2-E20c


class DDFUNet(nn.Module):
    def __init__(self, ne=5, nd=7, base=64, dec=64, ncls=5, fixed=False, bott=None):
        # fixed: same filters in every encoder block; bott: bottleneck filters (None = base * 2^ne as in P2-E20, 0 = no bottleneck)
        super().__init__()
        assert nd >= ne
        self.enc = nn.ModuleList(); c = 3; sk = []
        for i in range(ne):
            f = base if fixed else base * 2 ** i; self.enc.append(EncBlock(c, f)); c = f; sk.append(f)
        fb = base * 2 ** ne if bott is None else bott
        self.bott = nn.Sequential(cbr(c, fb, 3), cbr(fb, fb, 3)) if fb else nn.Identity(); c = fb or c
        self.dec = nn.ModuleList()
        for d in range(nd):
            up = d < ne; self.dec.append(DecBlock(c, sk[-1 - d] if up else 0, dec, up)); c = dec
        self.head = nn.Conv2d(dec, ncls, 1); self.pool = nn.MaxPool2d(2); self.ne = ne

    def forward(self, x):
        sk = []
        for e in self.enc:
            x = e(x); sk.append(x); x = self.pool(x)
        x = self.bott(x)
        for d, blk in enumerate(self.dec):
            x = blk(x, sk[-1 - d] if d < self.ne else None)
        return self.head(x)


if __name__ == '__main__':
    m = DDFUNet(); n = sum(p.numel() for p in m.parameters()); nb = sum(b.numel() for b in m.buffers() if b.dtype.is_floating_point)
    print('params', n, 'params+BN stats (Keras-style)', n + nb, 'paper 77,414,162')
    print(m(torch.zeros(1, 3, 512, 512)).shape)
