"""Qualitative box figure (DDFU-style) for Paper 2, 1 Dec 2026. IDRiD_59 (official test), PoSh-Net 3-seed ensemble (saoff_s0-2),
probabilities p = 0.5 seg + 0.5 render, display threshold 0.5. One column per lesion: ground-truth components (green boxes) and
predicted components (blue boxes); top: whole image, bottom: zoom on the window with most annotated pixels of that lesion."""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); A = np.load(os.path.join(HERE, 'posh_arch_assets.npz'))
LES = ['MA', 'HE', 'EX', 'SE']; GTC, PRC = '#39FF14', '#1D4ED8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})


def boxes(m, pad=3, mn=10):
    lab, n = ndimage.label(m); out = []
    for sl in ndimage.find_objects(lab):
        y0, y1, x0, x1 = sl[0].start - pad, sl[0].stop + pad, sl[1].start - pad, sl[1].stop + pad
        if y1 - y0 < mn: c = (y0 + y1) / 2; y0, y1 = c - mn / 2, c + mn / 2
        if x1 - x0 < mn: c = (x0 + x1) / 2; x0, x1 = c - mn / 2, c + mn / 2
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def densest(m, S):
    c = np.cumsum(np.cumsum(np.pad(m, ((1, 0), (1, 0))).astype(np.int32), 0), 1); best = (0, 0, -1)
    for y in range(0, m.shape[0] - S, 8):
        for x in range(0, m.shape[1] - S, 8):
            s = c[y + S, x + S] - c[y, x + S] - c[y + S, x] + c[y, x]
            if s > best[2]: best = (y, x, s)
    return best[:2]


def main():
    im = np.clip(A['img'].astype(np.float32) * 1.15, 0, 255).astype(np.uint8); G = A['gt'].astype(bool); Pm = A['fin'].astype(np.float32) >= 0.5
    f, ax = plt.subplots(2, 4, figsize=(12, 6.2), gridspec_kw=dict(height_ratios=[1, 1.35]))
    for c, L in enumerate(LES):
        a = ax[0, c]; a.imshow(im); ng, npd = ndimage.label(G[c])[1], ndimage.label(Pm[c])[1]; a.set_title(f'{L}: {ng} annotated (green), {npd} predicted (blue)', fontsize=8)
        for b in boxes(G[c], pad=6, mn=24): a.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=GTC, lw=0.6))
        for b in boxes(Pm[c], pad=10, mn=32): a.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=PRC, lw=0.6))
        S = 160 if c == 0 else 320; y, x = densest(G[c], S); a.add_patch(Rectangle((x, y), S, S, fill=False, ec='white', lw=1.2, ls='--'))
        z = ax[1, c]; z.imshow(im[y:y + S, x:x + S])
        for b in boxes(G[c][y:y + S, x:x + S], pad=2, mn=6): z.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=GTC, lw=1.0))
        for b in boxes(Pm[c][y:y + S, x:x + S], pad=4, mn=9): z.add_patch(Rectangle(b[:2], b[2], b[3], fill=False, ec=PRC, lw=1.0))
        z.set_title(f'{L}, zoom on the white box', fontsize=8)
        for q in (a, z): q.set_xticks([]); q.set_yticks([])
    f.tight_layout(); [f.savefig(os.path.join(HERE, f'fig_posh_boxes.{e}'), dpi=300, bbox_inches='tight') for e in ('pdf', 'png')]; print('saved')


if __name__ == '__main__':
    main()
