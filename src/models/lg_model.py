"""P2-E8 / Experiment B (2026-11-25): large-lesion head = Scale-Attentive Context tower with signed-distance rendering (SAC-SDR).
Counterpart of the PBR tower (small lesions: parametric blobs). One tower on ONE chosen lesion (MA, HE, EX or SE), on top of the
unchanged B3 network (SegFormerV6, hr=True). Literature basis:
  - ASPP with image-level pooling for multi-scale context (DeepLabv3; Chen, Papandreou, Schroff, Adam, arXiv:1706.05587, 2017);
  - soft per-pixel attention over scales (Attention to Scale; Chen, Yang, Wang, Xu, Yuille, CVPR 2016, pp. 3640-3649);
  - signed-distance-map regression with a Heaviside rendering to a mask (Xue et al., AAAI 2020, 34(7):12565-12572).
Attention over parallel branches of different receptive field is close to Selective Kernel Networks (Li, Wang, Hu, Yang, CVPR 2019,
pp. 510-519); it is NOT claimed as new. Own contribution: (1) [withdrawn as a novelty claim, see SKNet]; (2) the tower
renders the lesion as a region from a predicted truncated signed distance map, blended like the PBR render:
p = (1 - w) seg + w render; (3) the lesion logit enters the tower DETACHED (pre-registered, after the P2-E7b pbrSE collapse).
New modules start with 'lg_' and get the head learning rate. Checkpoints store arch = {'hr': True, 'lg': True, 'lg_lesion': X}."""
import torch, torch.nn as nn, torch.nn.functional as F
from pbr_model import cbr  # noqa: F401  (also puts the v6 code on sys.path)
import seg_model_v6
from seg_model_v6 import SegFormerV6

LES = ['MA', 'HE', 'EX', 'SE']; TRUNC = 32.0; KAPPA = 16.0   # SDM truncated at 32 input px, normalised to [-1, 1]; render = sigmoid(-KAPPA * sdm)
# Amendment 2026-11-25 (before any P2-E8 run): KAPPA 32 -> 16, SDM bias init 1 -> 0, tower loss + pixel BCE on the render.
# Reason: tower-only learnability tests (4 crops, frozen features) - with bias 1 the render started saturated at 0 and never learned
# (render AP 0.09); with L1 + Dice only, SE stuck in a plateau in 2 of 3 seeds; L1 + BCE + Dice learned in every seed (AP >= 0.986).


def _br(cin, cout, d):
    return nn.Sequential(nn.Conv2d(cin, cout, 1 if d == 0 else 3, padding=0 if d == 0 else d, dilation=max(d, 1), bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SegFormerLG(SegFormerV6):
    RATES = (0, 6, 12, 18)

    def __init__(self, lesion='HE', num_classes=4, pretrained=seg_model_v6.PRETRAINED):
        super().__init__(num_classes, hr=True, pretrained=pretrained)
        self.lk = LES.index(lesion.upper()); c = self.segformer.config.decoder_hidden_size
        self.lg_red = nn.Sequential(nn.Conv2d(c, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.lg_aspp = nn.ModuleList([_br(129, 64, d) for d in self.RATES])
        self.lg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(129, 64, 1), nn.ReLU(inplace=True))
        self.lg_att = nn.Sequential(nn.Conv2d(64 * 5, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 5, 1))
        self.lg_fuse = nn.Sequential(cbr(64 + 32, 32), cbr(32, 32)); self.lg_sdm = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.lg_sdm.weight); nn.init.constant_(self.lg_sdm.bias, 0.0)          # start at the boundary (render 0.5): gradients alive

    def forward(self, x, return_lg=False):
        size = x.shape[-2:]
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        if not (return_lg or self.training): return out
        lg = F.interpolate(out[:, self.lk:self.lk + 1].detach(), size=feat.shape[-2:], mode='bilinear', align_corners=False)
        g = torch.cat([self.lg_red(feat), lg], 1)
        br = [b(g) for b in self.lg_aspp] + [self.lg_pool(g).expand(-1, -1, *g.shape[-2:])]
        a = torch.softmax(self.lg_att(torch.cat(br, 1)), 1)                                   # per-pixel attention over the 5 scale branches
        z = sum(a[:, i:i + 1] * b for i, b in enumerate(br))
        z = F.interpolate(z, size=size, mode='bilinear', align_corners=False)
        sdm = torch.tanh(self.lg_sdm(self.lg_fuse(torch.cat([z, f], 1))))
        return out, {'sdm': sdm, 'att': a}


def sdm_render(sdm):
    return torch.sigmoid(-KAPPA * sdm)


def sdm_target(mask_np):
    """Truncated, normalised signed distance (negative inside, positive outside) of a binary mask, in [-1, 1]."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt as edt
    m = mask_np > 0.5
    if not m.any(): return np.ones(m.shape, np.float32)
    if m.all(): return -np.ones(m.shape, np.float32)
    d = edt(~m) - edt(m); return np.clip(d / TRUNC, -1, 1).astype(np.float32)


def lg_loss(q, tgt, mask):
    """L1 on the truncated SDM + pixel BCE + soft Dice of the rendered region (Heaviside rendering of the SDM, as Xue et al. 2020).
    Returns (l1, bce, dice); the tower loss is their sum."""
    s = q['sdm'].float()[:, 0]; l1 = (s - tgt).abs().mean()
    bce = F.binary_cross_entropy_with_logits(-KAPPA * s, mask.float())
    r = sdm_render(s); inter = (r * mask).sum((1, 2)); den = r.sum((1, 2)) + mask.sum((1, 2))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean(); return l1, bce, dice


@torch.no_grad()
def tiled_lg(model, img_u8, imn, gauss, ps=512, overlap=0.25, dev='cuda', batch=4):
    """tiled_pbr tiling / Gaussian blending (no flips). Returns seg probabilities (4, H, W) and the rendered region (H, W), input scale."""
    H, W = img_u8.shape[:2]; st = max(1, int(ps * (1 - overlap)))
    ys = list(range(0, max(H - ps, 0) + 1, st)); xs = list(range(0, max(W - ps, 0) + 1, st))
    if ys[-1] + ps < H: ys.append(H - ps)
    if xs[-1] + ps < W: xs.append(W - ps)
    Hp, Wp = max(H, ps), max(W, ps); x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255
    x = ((x - imn[0]) / imn[1]).to(dev); w = gauss(ps).to(dev); acc = torch.zeros(5, Hp, Wp, device=dev); den = torch.zeros(Hp, Wp, device=dev)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]; t = torch.cat([x[:, :, y:y + ps, xx:xx + ps] for y, xx in cs])
        with torch.autocast('cuda', dtype=torch.float16, enabled=(str(dev) != 'cpu')):
            seg, q = model(t, return_lg=True)
        o = torch.cat([torch.sigmoid(seg.float()), sdm_render(q['sdm'].float())], 1)
        for (y, xx), oo in zip(cs, o):
            acc[:, y:y + ps, xx:xx + ps] += oo * w; den[y:y + ps, xx:xx + ps] += w
    a = (acc / den.clamp_min(1e-6))[:, :H, :W].float().cpu().numpy(); return a[:4], a[4]
