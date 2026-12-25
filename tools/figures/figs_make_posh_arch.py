"""PoSh-Net architecture figure (2026-12-01), same visual language as v7 make_arch2.py (cards, pseudo-3D slabs, real examples).
Example: IDRiD_59 (official test image), PoSh-Net official-split 3-seed ensemble (saoff_s0-2, latest.pt); assets from posh_arch_assets.npz.
Display thresholds 0.5 (illustration only). Writes fig_posh_arch.{pdf,png}."""
import os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/reports/paper_figs')
import make_arch2 as M  # noqa: E402  (style helpers only)
from make_arch2 import card, pill, slab, arrow, zarrow, img, overlay, canvas, brighten, tint, INK, MUTED, PAL, LES  # noqa: E402
from matplotlib.patches import Rectangle, FancyBboxPatch  # noqa: E402
from scipy import ndimage  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__)); A = np.load(os.path.join(HERE, 'posh_arch_assets.npz'))
PT, SH, SEG = PAL['b'], '#0D9488', PAL['trn']; CL = ['MA', 'HE', 'EX', 'SE']


def densest(m, S):
    c = np.cumsum(np.cumsum(np.pad(m, ((1, 0), (1, 0))).astype(np.int32), 0), 1); best = (0, 0, -1)
    for y in range(0, m.shape[0] - S, 8):
        for x in range(0, m.shape[1] - S, 8):
            s = c[y + S, x + S] - c[y, x + S] - c[y + S, x] + c[y, x]
            if s > best[2]: best = (y, x, s)
    return best[:2]


def main():
    im = brighten(A['img'], 1.15); G = A['gt'].astype(bool); seg = A['seg'].astype(np.float32); fin = A['fin'].astype(np.float32)
    heat = A['heat'].astype(np.float32); ren = A['ren'].astype(np.float32); sdr = A['sdr'].astype(np.float32); h, w = im.shape[:2]
    my, mx, ms = [int(v) for v in A['zoom']]; ey, ex = densest(G[2], 160); es = 160
    Wc, Hc = 170, 96; f, ax = canvas(Wc, Hc)
    from matplotlib.path import Path
    from matplotlib.patches import FancyArrowPatch
    def parrow(pts, c, ls='-'):
        ax.add_patch(FancyArrowPatch(path=Path(pts), arrowstyle='-|>,head_width=0.32,head_length=0.55', color=c, lw=1.1, ls=ls, zorder=1.5, mutation_scale=10, joinstyle='round'))
    def line(pts, c, ls='-'):
        ax.plot(*zip(*pts), color=c, lw=1.1, ls=ls, zorder=1.4, solid_joinstyle='round')
    DS = (0, (3, 2))
    ax.add_patch(Rectangle((0, Hc - 6.2), 1.0, 4.6, fc=PT, ec='none')); ax.text(2.2, Hc - 3.9, 'PoSh-Net', fontsize=12.5, weight='bold', color=PT, va='center')
    ax.text(19.5, Hc - 3.9, 'Point–Shape Network: size-specific lesion representations for DR lesion segmentation', fontsize=9.5, color=INK, va='center')
    card(ax, 2, 8, 166, 80, 'Shared segmentation network, two size-specific towers, render blending', PT, tag='PoSh-Net')
    # ---------------- backbone row
    iw = 22; ih = iw * h / w; yb = 61
    img(ax, im, 4, yb, iw, ih, ec=PT, lw=1.2, cap='fundus image (512 × 512 tiles)')
    enc = [(31, yb - 1, 2.6, 17), (35.5, yb + 1, 2.6, 13), (40, yb + 3, 2.6, 9), (44.5, yb + 4.5, 2.6, 6)]
    for b in enc: slab(ax, *b, color=SEG)
    slab(ax, 50.5, yb + 1, 3.5, 13, SEG)
    ax.text(43, yb + 18.6, 'SegFormer-B2 (MiT) encoder + MLP decoder → F (1/4)', ha='center', va='bottom', fontsize=6.1, color=MUTED)
    arrow(ax, (26, yb + ih / 2), (31, yb + ih / 2), c=PT); arrow(ax, (48, yb + ih / 2), (50.5, yb + ih / 2), c=SEG)
    pill(ax, 59, yb + 1.5, 24, 11.5, 'HR refinement\nstems at full and 1/2 resolution\nfused with F → f (32 ch, full res)', SEG, fs=6.0)
    arrow(ax, (55.5, yb + ih / 2), (59, yb + ih / 2), c=SEG)
    pill(ax, 87, yb + 3, 17, 8.5, 'seg logits (4)\nCE + Dice +\nFocal-Tversky', SEG, fs=6.0)
    arrow(ax, (83, yb + ih / 2), (87, yb + ih / 2), c=SEG)
    sg = overlay(im, [((seg[i] >= 0.5) if i else ndimage.binary_dilation(seg[0] >= 0.5, iterations=2), LES[c]) for i, c in enumerate(CL)], alpha=0.7)
    img(ax, sg, 108, yb, iw, ih, ec=SEG, lw=1.1, cap='p_seg (4 lesions)')
    arrow(ax, (104, yb + ih / 2), (108, yb + ih / 2), c=SEG)
    for k, c in enumerate(CL):
        ax.add_patch(Rectangle((137 + k * 7, yb + 12), 1.6, 1.6, fc=LES[c], ec='none', zorder=3)); ax.text(139.1 + k * 7, yb + 12.8, c, fontsize=6.3, va='center', color=INK)
    # ---------------- feature bus (orange, f and F) and detached-logit bus (dashed)
    yp, ys_ = 36.5, 15.5; X0, X1 = 6.5, 9.5
    line([(71, yb + 1.5), (71, 55.2), (X0, 55.2), (X0, ys_ + 2.5)], SEG); ax.text(72, 58.3, 'f (full res), F (1/4)', fontsize=5.9, color=SEG, va='center')
    line([(95.5, yb + 3), (95.5, 53.6), (X1, 53.6), (X1, ys_ + 6.5)], MUTED, DS); ax.text(96.6, 58.3, 'stop-gradient: detached logits', fontsize=5.9, color=MUTED, va='center', style='italic')
    for y0 in (yp, ys_):
        arrow(ax, (X0, y0 + 2.5), (14, y0 + 2.5), c=SEG); arrow(ax, (X1, y0 + 6.5), (14, y0 + 6.5), c=MUTED, ls=DS)
    # ---------------- POINT branch
    ax.add_patch(FancyBboxPatch((12, yp - 4), 117, 19.5, boxstyle='round,pad=0,rounding_size=1.0', fc=tint(PT, 0.05), ec=tint(PT, 0.5), lw=0.8, zorder=0.7))
    ax.text(13.5, yp + 13.4, 'POINT branch · small lesions (MA)', fontsize=7.2, weight='bold', color=PT, va='center')
    zoom = brighten(A['img'][my:my + ms, mx:mx + ms], 1.3)
    pill(ax, 14, yp - 0.5, 26, 10, 'PBR tower: 3 × conv-BN-ReLU\n[f, MA logit] → 48 → 48 → 32\n→ centre heat · sub-pixel offset\n· log-radius', PT, fs=5.8)
    hz = np.clip(heat[my:my + ms, mx:mx + ms] / max(heat.max(), 1e-6), 0, 1) ** 0.6
    hov = np.clip(zoom.astype(np.float32) / 255 * (1 - 0.8 * hz[..., None]) + 0.8 * hz[..., None] * np.array([1, 0.92, 0]), 0, 1)
    img(ax, hz, 44, yp - 1.5, 11, 11, cmap='magma', vmin=0, vmax=1, ec=PT, cap='centre heat (zoom)')
    pill(ax, 59, yp + 0.5, 20, 8, 'peak decoding\n→ render one disk\nper MA (centre, radius)', PT, fs=5.9)
    rz = overlay(zoom, [(ndimage.binary_dilation(ren[my:my + ms, mx:mx + ms] > 0.3), LES['MA'])], alpha=0.85, contour=False)
    img(ax, rz, 83, yp - 1.5, 11, 11, ec=PT, cap='p_render (MA)')
    pill(ax, 99, yp + 0.5, 27, 8, 'loss: CenterNet focal (heat)\n+ L1 offset + L1 log-radius\n(every MA weighs 1)', PT, fs=5.8, fill=0.06)
    arrow(ax, (40, yp + 4), (44, yp + 4), c=PT); arrow(ax, (55, yp + 4), (59, yp + 4), c=PT); arrow(ax, (79, yp + 4), (83, yp + 4), c=PT)
    # ---------------- SHAPE branch
    ax.add_patch(FancyBboxPatch((12, ys_ - 4), 117, 19.5, boxstyle='round,pad=0,rounding_size=1.0', fc=tint(SH, 0.05), ec=tint(SH, 0.5), lw=0.8, zorder=0.7))
    ax.text(13.5, ys_ + 13.4, 'SHAPE branch · large lesions (HE, EX, SE), one shared tower', fontsize=7.2, weight='bold', color=SH, va='center')
    ez = brighten(A['img'][ey:ey + es, ex:ex + es], 1.2)
    pill(ax, 14, ys_ - 1.5, 26, 11.5, 'SAC-SDR tower\n[F → 128 ch, 3 lesion logits]\nASPP (1×1, rates 6/12/18) + pool\nsoftmax branch attention\n+ f → tanh SDF (3 ch)', SH, fs=5.7)
    d = sdr[1, ey:ey + es, ex:ex + es]; sd = np.clip(-np.log(np.clip(d, 1e-6, 1 - 1e-6) / np.clip(1 - d, 1e-6, 1)) / 16.0, -1, 1)
    img(ax, sd, 44, ys_ - 1.5, 11, 11, cmap='RdBu', vmin=-0.5, vmax=0.5, ec=SH, cap='signed distance d (EX, zoom)\nred = inside, blue = outside')
    pill(ax, 59, ys_ + 0.5, 20, 8, 'render region\nsigmoid(−16 · d)', SH, fs=6.0)
    ez_r = overlay(ez, [(sdr[1, ey:ey + es, ex:ex + es] > 0.5, LES['EX'])], alpha=0.75)
    img(ax, ez_r, 83, ys_ - 1.5, 11, 11, ec=SH, cap='p_render (EX)')
    pill(ax, 99, ys_ + 0.5, 27, 8, 'loss per lesion: L1 on the\ntruncated SDF + BCE + Dice\n(on the render)', SH, fs=5.8, fill=0.06)
    arrow(ax, (40, ys_ + 4), (44, ys_ + 4), c=SH); arrow(ax, (55, ys_ + 4), (59, ys_ + 4), c=SH); arrow(ax, (79, ys_ + 4), (83, ys_ + 4), c=SH)
    # ---------------- fusion + output
    pill(ax, 136, 40, 30, 12, 'render blending, each lesion\np = 0.5 · p_seg + 0.5 · p_render\nMA ← point render\nHE / EX / SE ← shape render', PT, fs=6.0, fill=0.12)
    parrow([(88.5, yp + 9.5), (88.5, yp + 12), (132, yp + 12), (132, 47.5), (136, 47.5)], PT)
    parrow([(88.5, ys_ + 9.5), (88.5, ys_ + 12), (133.8, ys_ + 12), (133.8, 43.5), (136, 43.5)], SH)
    parrow([(130, yb + ih / 2), (151, yb + ih / 2), (151, 52)], SEG)
    fo = overlay(im, [((fin[i] >= 0.5) if i else ndimage.binary_dilation(fin[0] >= 0.5, iterations=2), LES[c]) for i, c in enumerate(CL)], alpha=0.7)
    ow = 27; oh = ow * h / w; img(ax, fo, 137.5, 14, ow, oh, ec=PAL['out'], lw=1.3, cap='PoSh-Net output')
    arrow(ax, (151, 40), (151, 14 + oh), c=PAL['out'])
    ax.text(85, 4.6, 'total loss  L = L_seg + 0.5 · L_point + 0.5 · Σ over HE, EX, SE of (L1_SDF + BCE + Dice)        '
            'towers: 0.049 M (point) + 0.397 M (shape) parameters on a 27.6 M network', ha='center', fontsize=6.6, color=INK)
    ax.text(2, 1.3, 'orange = shared segmentation network   magenta = point branch   teal = shape branch   dashed = stop-gradient   '
            'example: IDRiD_59 (official test), 3-seed ensemble, display threshold 0.5', fontsize=6.0, color=MUTED)
    for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_posh_arch.{e}'), dpi=300)
    print('saved')


if __name__ == '__main__':
    main()
