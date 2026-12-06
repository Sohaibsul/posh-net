"""P2-E7b (2026-11-24): PBR-Net with its single PBR tower on ONE chosen lesion (MA, HE, EX or SE) instead of always MA.
The tower is identical to the PBR-Net MA tower (input: shared HR decoder feature + that lesion's segmentation logit).
Checkpoints store arch = {'hr': True, 'pbr': True, 'pbr_lesion': 'HE'|...}."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from pbr_model import cbr  # noqa: F401  (also puts the v6 code on sys.path)
import seg_model_v6
from seg_model_v6 import SegFormerV6

LES = ['MA', 'HE', 'EX', 'SE']


class SegFormerPBRSel(SegFormerV6):
    def __init__(self, lesion='HE', num_classes=4, pretrained=seg_model_v6.PRETRAINED):
        super().__init__(num_classes, hr=True, pretrained=pretrained)
        self.lk = LES.index(lesion.upper())
        self.pbr_tower = nn.Sequential(cbr(32 + 1, 48), cbr(48, 48), cbr(48, 32))
        self.pbr_heat = nn.Conv2d(32, 1, 1); self.pbr_off = nn.Conv2d(32, 2, 1); self.pbr_rad = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.pbr_heat.weight, std=1e-3); nn.init.constant_(self.pbr_heat.bias, -math.log(99.0))
        for m in (self.pbr_off, self.pbr_rad): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.constant_(self.pbr_rad.bias, math.log(2.0))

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
        z = self.pbr_tower(torch.cat([f, out[:, self.lk:self.lk + 1]], 1))
        return out, {'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * 0.75, 'logr': self.pbr_rad(z)}
