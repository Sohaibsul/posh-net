"""P2-E7a (2026-11-24): PBR on all four lesions. PBR-Net (pbr_model.SegFormerPBR, MA tower unchanged) + one extra PBR tower per
large lesion (HE, EX, SE), each identical to the MA tower: input = shared HR decoder feature + that lesion's segmentation logit,
outputs heat / offset / log-radius. Every connected component of a lesion is one blob (centre, equal-area radius).
Checkpoints store arch = {'hr': True, 'pbr': True, 'pbr_multi': True}."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pbr_model import SegFormerPBR, cbr, decode, render  # noqa: F401
import seg_model_v6

LES = ['MA', 'HE', 'EX', 'SE']


def _tower():
    t = nn.ModuleDict(dict(tower=nn.Sequential(cbr(32 + 1, 48), cbr(48, 48), cbr(48, 32)), heat=nn.Conv2d(32, 1, 1), off=nn.Conv2d(32, 2, 1), rad=nn.Conv2d(32, 1, 1)))
    nn.init.normal_(t['heat'].weight, std=1e-3); nn.init.constant_(t['heat'].bias, -math.log(99.0))
    for m in (t['off'], t['rad']): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    nn.init.constant_(t['rad'].bias, math.log(2.0)); return t


class SegFormerPBRMulti(SegFormerPBR):
    def __init__(self, num_classes=4, pretrained=seg_model_v6.PRETRAINED):
        super().__init__(num_classes, pretrained=pretrained)
        self.pbr_x = nn.ModuleList([_tower() for _ in range(3)])          # HE, EX, SE  (name starts with 'pbr_' -> head learning rate)

    def forward(self, x, return_pbr=False):
        size = x.shape[-2:]
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        if not (return_pbr or self.training): return out
        z = self.pbr_tower(torch.cat([f, out[:, :1]], 1))
        qs = [{'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * 0.75, 'logr': self.pbr_rad(z)}]
        for c, t in enumerate(self.pbr_x, start=1):
            zc = t['tower'](torch.cat([f, out[:, c:c + 1]], 1))
            qs.append({'heat': t['heat'](zc), 'off': torch.tanh(t['off'](zc)) * 0.75, 'logr': t['rad'](zc)})
        return out, qs


@torch.no_grad()
def tiled_pbr_multi(model, img_u8, imn, gauss, ps=512, overlap=0.25, dev='cuda', batch=4):
    """As pbr_model.tiled_pbr (no flips) for all four towers. Returns seg (4, H, W) and per lesion (heat, off, logr) at input scale."""
    H, W = img_u8.shape[:2]; st = max(1, int(ps * (1 - overlap)))
    ys = list(range(0, max(H - ps, 0) + 1, st)); xs = list(range(0, max(W - ps, 0) + 1, st))
    if ys[-1] + ps < H: ys.append(H - ps)
    if xs[-1] + ps < W: xs.append(W - ps)
    Hp, Wp = max(H, ps), max(W, ps); x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255
    x = ((x - imn[0]) / imn[1]).to(dev); w = gauss(ps).to(dev); acc = torch.zeros(4 + 4 * 4, Hp, Wp, device=dev); den = torch.zeros(Hp, Wp, device=dev)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]; t = torch.cat([x[:, :, y:y + ps, xx:xx + ps] for y, xx in cs])
        with torch.autocast('cuda', dtype=torch.float16, enabled=(str(dev) != 'cpu')):
            seg, qs = model(t, return_pbr=True)
        o = torch.cat([torch.sigmoid(seg.float())] + [torch.cat([torch.sigmoid(q['heat'].float()), q['off'].float(), q['logr'].float()], 1) for q in qs], 1)
        for (y, xx), oo in zip(cs, o):
            acc[:, y:y + ps, xx:xx + ps] += oo * w; den[y:y + ps, xx:xx + ps] += w
    a = (acc / den.clamp_min(1e-6))[:, :H, :W].float().cpu().numpy()
    return a[:4], [(a[4 + 4 * c], a[5 + 4 * c:7 + 4 * c], a[7 + 4 * c]) for c in range(4)]
