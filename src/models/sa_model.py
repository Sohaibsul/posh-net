"""P2-E11 (2026-11-26): size-aware final model = B3 network + PBR tower on MA (small lesions) + ONE general SAC-SDR tower for the
three large lesions (HE, EX, SE; 3-channel signed-distance output). User design: "one general head for the 3 large lesions".
Both towers read the DETACHED lesion logits (P2-E7b pbrSE, P2-E7c pbrEX/pbrSE and P2-E6 ddrfull MA-seg collapses happened with the
non-detached PBR input; the P2-E8 SAC-SDR towers with detached input did not collapse). PBR tower layers, init and outputs are
identical to pbr_model.SegFormerPBR; SAC-SDR layers identical to lg_model.SegFormerLG except 3 input logits / 3 output channels.
Checkpoints store arch = {'hr': True, 'sa': True}."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from pbr_model import cbr  # noqa: F401
import seg_model_v6
from seg_model_v6 import SegFormerV6
import lg_model
from lg_model import _br, sdm_render

LARGE = (1, 2, 3)   # HE, EX, SE


class SegFormerSA(SegFormerV6):
    RATES = (0, 6, 12, 18)

    def __init__(self, num_classes=4, pretrained=seg_model_v6.PRETRAINED):
        super().__init__(num_classes, hr=True, pretrained=pretrained)
        self.pbr_tower = nn.Sequential(cbr(32 + 1, 48), cbr(48, 48), cbr(48, 32))
        self.pbr_heat = nn.Conv2d(32, 1, 1); self.pbr_off = nn.Conv2d(32, 2, 1); self.pbr_rad = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.pbr_heat.weight, std=1e-3); nn.init.constant_(self.pbr_heat.bias, -math.log(99.0))
        for m in (self.pbr_off, self.pbr_rad): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.constant_(self.pbr_rad.bias, math.log(2.0))
        c = self.segformer.config.decoder_hidden_size; k = 128 + len(LARGE)
        self.lg_red = nn.Sequential(nn.Conv2d(c, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.lg_aspp = nn.ModuleList([_br(k, 64, d) for d in self.RATES])
        self.lg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(k, 64, 1), nn.ReLU(inplace=True))
        self.lg_att = nn.Sequential(nn.Conv2d(64 * 5, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 5, 1))
        self.lg_fuse = nn.Sequential(cbr(64 + 32, 32), cbr(32, 32)); self.lg_sdm = nn.Conv2d(32, len(LARGE), 1)
        nn.init.zeros_(self.lg_sdm.weight); nn.init.constant_(self.lg_sdm.bias, 0.0)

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
        od = out.detach()
        z = self.pbr_tower(torch.cat([f, od[:, :1]], 1))
        q = {'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * 0.75, 'logr': self.pbr_rad(z)}
        lg = F.interpolate(od[:, list(LARGE)], size=feat.shape[-2:], mode='bilinear', align_corners=False)
        g = torch.cat([self.lg_red(feat), lg], 1)
        br = [b(g) for b in self.lg_aspp] + [self.lg_pool(g).expand(-1, -1, *g.shape[-2:])]
        a = torch.softmax(self.lg_att(torch.cat(br, 1)), 1); zz = sum(a[:, i:i + 1] * b for i, b in enumerate(br))
        zz = F.interpolate(zz, size=size, mode='bilinear', align_corners=False)
        q['sdm'] = torch.tanh(self.lg_sdm(self.lg_fuse(torch.cat([zz, f], 1)))); return out, q


@torch.no_grad()
def tiled_sa(model, img_u8, imn, gauss, ps=512, overlap=0.25, dev='cuda', batch=4):
    """tiled_pbr tiling (no flips). Returns seg (4,H,W), heat (H,W), off (2,H,W), logr (H,W), render of HE/EX/SE (3,H,W), input scale."""
    H, W = img_u8.shape[:2]; st = max(1, int(ps * (1 - overlap)))
    ys = list(range(0, max(H - ps, 0) + 1, st)); xs = list(range(0, max(W - ps, 0) + 1, st))
    if ys[-1] + ps < H: ys.append(H - ps)
    if xs[-1] + ps < W: xs.append(W - ps)
    Hp, Wp = max(H, ps), max(W, ps); x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255
    x = ((x - imn[0]) / imn[1]).to(dev); w = gauss(ps).to(dev); acc = torch.zeros(11, Hp, Wp, device=dev); den = torch.zeros(Hp, Wp, device=dev)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]; t = torch.cat([x[:, :, y:y + ps, xx:xx + ps] for y, xx in cs])
        with torch.autocast('cuda', dtype=torch.float16, enabled=(str(dev) != 'cpu')):
            seg, q = model(t, return_aux=True)
        o = torch.cat([torch.sigmoid(seg.float()), torch.sigmoid(q['heat'].float()), q['off'].float(), q['logr'].float(), sdm_render(q['sdm'].float())], 1)
        for (y, xx), oo in zip(cs, o):
            acc[:, y:y + ps, xx:xx + ps] += oo * w; den[y:y + ps, xx:xx + ps] += w
    a = (acc / den.clamp_min(1e-6))[:, :H, :W].float().cpu().numpy(); return a[:4], a[4], a[5:7], a[7], a[8:11]
