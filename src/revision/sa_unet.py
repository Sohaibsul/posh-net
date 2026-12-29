"""REV-P2 second backbone (C20): U-Net-style decoder on an ImageNet EfficientNet-B0 encoder (timm efficientnet_b0.ra_in1k, local HF cache,
no download) with the SAME high-resolution refinement head, the same towers (point: MA, shape: HE/EX/SE, detached logits) and the same
outputs as sa_rev.SegFormerSARev, so train_sa_rev.py / tiled_sa / eval code run unchanged. Adapter: decoder features F at 1/4 resolution
(128 channels) replace the SegFormer all-MLP decoder features; a 1x1 conv on F gives the coarse logits; lg_red maps 128 -> 128 channels."""
import os, math, torch, torch.nn as nn, torch.nn.functional as F
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import timm
import sys; sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_b')
from pbr_model import cbr
from lg_model import _br
LARGE = (1, 2, 3)
class UNetEffSA(nn.Module):
    RATES = (0, 6, 12, 18)
    def __init__(self, num_classes=4, detach=True, pretrained=True, detach_feat=False):
        super().__init__(); self.detach = detach; self.detach_feat = detach_feat; self.use_pix2 = False; self.off_lim = 0.75; self.hf = None
        self.enc = timm.create_model('efficientnet_b0.ra_in1k', features_only=True, pretrained=pretrained); ch = self.enc.feature_info.channels()   # strides 2,4,8,16,32
        self.lat = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in ch[1:]])
        self.dec = nn.ModuleList([cbr(128, 128) for _ in ch[1:-1]])
        self.head4 = nn.Conv2d(128, num_classes, 1)
        self.reduce = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.stem1 = nn.Sequential(cbr(3, 32), cbr(32, 32)); self.stem2 = cbr(32, 64, 2)
        self.fuse2 = nn.Sequential(cbr(128, 64), cbr(64, 64)); self.fuse1 = nn.Sequential(cbr(96, 32), cbr(32, 32))
        self.out = nn.Conv2d(32, num_classes, 1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.pbr_tower = nn.Sequential(cbr(32 + 1, 48), cbr(48, 48), cbr(48, 32))
        self.pbr_heat = nn.Conv2d(32, 1, 1); self.pbr_off = nn.Conv2d(32, 2, 1); self.pbr_rad = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.pbr_heat.weight, std=1e-3); nn.init.constant_(self.pbr_heat.bias, -math.log(99.0))
        for m in (self.pbr_off, self.pbr_rad): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.constant_(self.pbr_rad.bias, math.log(2.0)); k = 128 + len(LARGE)
        self.lg_red = nn.Sequential(nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.lg_aspp = nn.ModuleList([_br(k, 64, d) for d in self.RATES]); self.lg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(k, 64, 1), nn.ReLU(inplace=True))
        self.lg_att = nn.Sequential(nn.Conv2d(64 * 5, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 5, 1))
        self.lg_fuse = nn.Sequential(cbr(64 + 32, 32), cbr(32, 32)); self.lg_sdm = nn.Conv2d(32, len(LARGE), 1); nn.init.zeros_(self.lg_sdm.weight); nn.init.constant_(self.lg_sdm.bias, 0.0)
    def forward(self, x, return_aux=False):
        size = x.shape[-2:]; fs = self.enc(x)[1:]; y = self.lat[-1](fs[-1])
        for i in range(len(fs) - 2, -1, -1):
            y = F.interpolate(y, size=fs[i].shape[-2:], mode='bilinear', align_corners=False) + self.lat[i](fs[i]); y = self.dec[i](y)
        feat = y; logits4 = self.head4(feat)                            # 1/4 resolution
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False); f = self.fuse2(torch.cat([f, s2], 1))
        f = F.interpolate(f, size=size, mode='bilinear', align_corners=False); f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        if not (return_aux or self.training): return out
        od = out.detach() if self.detach else out
        ft, featt = (f.detach(), feat.detach()) if self.detach_feat else (f, feat)   # C20b: towers read detached shared features
        z = self.pbr_tower(torch.cat([ft, od[:, :1]], 1)); q = {'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * self.off_lim, 'logr': self.pbr_rad(z)}
        lg = F.interpolate(od[:, list(LARGE)], size=feat.shape[-2:], mode='bilinear', align_corners=False); g = torch.cat([self.lg_red(featt), lg], 1)
        br = [b(g) for b in self.lg_aspp] + [self.lg_pool(g).expand(-1, -1, *g.shape[-2:])]
        a = torch.softmax(self.lg_att(torch.cat(br, 1)), 1); zz = sum(a[:, i:i + 1] * b for i, b in enumerate(br)); zz = F.interpolate(zz, size=size, mode='bilinear', align_corners=False)
        q['sdm'] = torch.tanh(self.lg_sdm(self.lg_fuse(torch.cat([zz, ft], 1)))); return out, q
