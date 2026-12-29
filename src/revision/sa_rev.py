"""REV-P2 technical revision (2026-12-26). SegFormerSA (code/stage_b/sa_model.py, unchanged) with two switches:
  detach=False  : the towers read the segmentation logits WITHOUT stop-gradient (C15 stop-gradient study).
  pix2=True     : adds an ordinary 4-channel pixel-wise head ('pix2_') of ~0.45 M parameters (C06 averaging control). It reads the same
                  inputs a tower reads ([f, detached 4 logits], full resolution) and is trained with the segmentation loss. The towers stay in
                  the module (state-dict compatible) but get zero loss weight in that arm and their outputs are never used.
With detach=True, pix2=False the forward pass is numerically identical to SegFormerSA (unit test tests/test_rev.py)."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b')
from sa_model import SegFormerSA, LARGE  # noqa: E402
from pbr_model import cbr  # noqa: E402


class SegFormerSARev(SegFormerSA):
    def __init__(self, num_classes=4, detach=True, pix2=False, off_lim=0.75, hf=None, **k):
        super().__init__(num_classes, **k); self.detach, self.use_pix2, self.off_lim, self.hf = detach, pix2, off_lim, hf
        if hf in ('haar', 'conv'):   # E7: one small image branch into the point tower; 'haar' = Haar high-pass (LH, HL, HH) of the input, 'conv' = same branch on the raw input
            self.pbr_hfb = nn.Sequential(cbr(9 if hf == 'haar' else 3, 16), cbr(16, 16))
            self.pbr_tower[0] = cbr(32 + 1 + 16, 48)
        if pix2:   # 36 -> 96 then five 96 -> 96 conv-BN-ReLU blocks, 1x1 -> 4 logits  (~0.45 M parameters, see tests)
            self.pix2_head = nn.Sequential(cbr(32 + 4, 96), *[cbr(96, 96) for _ in range(5)]); self.pix2_out = nn.Conv2d(96, 4, 1)

    def forward(self, x, return_aux=False):
        size = x.shape[-2:]
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        if not (return_aux or self.training): return out
        od = out.detach() if self.detach else out
        zin = [f, od[:, :1]]
        if self.hf in ('haar', 'conv'): zin.append(self.pbr_hfb(haar_hp(x) if self.hf == 'haar' else x))
        z = self.pbr_tower(torch.cat(zin, 1))
        q = {'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * self.off_lim, 'logr': self.pbr_rad(z)}
        lg = F.interpolate(od[:, list(LARGE)], size=feat.shape[-2:], mode='bilinear', align_corners=False)
        g = torch.cat([self.lg_red(feat), lg], 1)
        br = [b(g) for b in self.lg_aspp] + [self.lg_pool(g).expand(-1, -1, *g.shape[-2:])]
        a = torch.softmax(self.lg_att(torch.cat(br, 1)), 1); zz = sum(a[:, i:i + 1] * b for i, b in enumerate(br))
        zz = F.interpolate(zz, size=size, mode='bilinear', align_corners=False)
        q['sdm'] = torch.tanh(self.lg_sdm(self.lg_fuse(torch.cat([zz, f], 1))))
        if self.use_pix2: q['pix2'] = self.pix2_out(self.pix2_head(torch.cat([f, out.detach()], 1)))
        return out, q


def haar_hp(x):
    """Single-level Haar detail bands (LH, HL, HH) of each input channel, upsampled back to input size (nearest) -> 9 channels."""
    a, b, c, d = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2], x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    lh, hl, hh = (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2
    return F.interpolate(torch.cat([lh, hl, hh], 1), size=x.shape[-2:], mode='nearest')


@torch.no_grad()
def tiled_pix2(model, img_u8, imn, gauss, ps=512, overlap=0.25, dev='cuda', batch=4):
    """Same tiling / Gaussian blending as sa_model.tiled_sa (no flips). Returns sigmoid of the second pixel head, (4, H, W), input scale."""
    H, W = img_u8.shape[:2]; st = max(1, int(ps * (1 - overlap)))
    ys = list(range(0, max(H - ps, 0) + 1, st)); xs = list(range(0, max(W - ps, 0) + 1, st))
    if ys[-1] + ps < H: ys.append(H - ps)
    if xs[-1] + ps < W: xs.append(W - ps)
    Hp, Wp = max(H, ps), max(W, ps); x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255
    x = ((x - imn[0]) / imn[1]).to(dev); w = gauss(ps).to(dev); acc = torch.zeros(4, Hp, Wp, device=dev); den = torch.zeros(Hp, Wp, device=dev)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]; t = torch.cat([x[:, :, y:y + ps, xx:xx + ps] for y, xx in cs])
        with torch.autocast('cuda', dtype=torch.float16, enabled=(str(dev) != 'cpu')):
            _, q = model(t, return_aux=True)
        o = torch.sigmoid(q['pix2'].float())
        for (y, xx), oo in zip(cs, o): acc[:, y:y + ps, xx:xx + ps] += oo * w; den[y:y + ps, xx:xx + ps] += w
    return (acc / den.clamp_min(1e-6))[:, :H, :W].float().cpu().numpy()
