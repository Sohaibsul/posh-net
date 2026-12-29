"""Fig. masks (revision 29 Dec, C21): DDR test images, Reference / Control / reproduced DDFU-Net / PoSh-Net masks.
Selection rule fixed before viewing (no cherry-picking): for each lesion c, the DDR test image with the median annotated area of c among
the images that contain c; crop = 8-px-grid window of side s with the largest annotated area of c. Thresholds: Control and PoSh-Net 0.5
(PoSh-Net = 0.5 seg + 0.5 render, 3 seeds); DDFU-Net at its validation-Dice thresholds (tables/ddr_thresholds.json, bins/2000)."""
import os, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/preds'; G = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/ddr_seg_s1.0/test'
OUT = os.path.dirname(os.path.abspath(__file__)); LES = ['MA', 'HE', 'EX', 'SE']; COL = np.array([[1, 0, 1], [1, 0.25, 0], [1, 1, 0], [0, 1, 1]], float)
THR = np.array(json.load(open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/papers/p2/tables/ddr_thresholds.json'))['thr_bins']) / 2000
files = sorted(f for f in os.listdir(f'{P}/ddfu_ddr/ddr_test') if f.endswith('.npz'))
def gt(f):
    z = np.load(f'{G}/{f}'); C, H, W = z['shape']; return z['img'], np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)
area = np.array([[gt(f)[1][c].sum() for c in range(4)] for f in files])
sel = []
for c in range(4):
    idx = np.where(area[:, c] > 0)[0]; o = idx[np.argsort(area[idx, c])]; sel.append((c, files[o[len(o) // 2]]))
def crop(m, s):
    H, W = m.shape; q = m[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8).sum((1, 3)).astype(np.float64); k = s // 8
    ii = np.cumsum(np.cumsum(np.pad(q, ((1, 0), (1, 0))), 0), 1); S = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    y, x = np.unravel_index(np.argmax(S), S.shape); return y * 8, x * 8
def over(img, M):
    o = img.astype(float) / 255 * 0.6
    for c in range(4):
        if M[c].any(): o[M[c]] = 0.35 * o[M[c]] + 0.65 * COL[c]
    return o
S = [256, 512, 512, 512]
fig, ax = plt.subplots(4, 5, figsize=(7.2, 6.2))
for r, (c, f) in enumerate(sel):
    img, g = gt(f); y, x = crop(g[c], S[c]); sl = (slice(y, y + S[c]), slice(x, x + S[c]))
    ctl = np.load(f'{P}/ddr_control/ddr_test/{f}')['seg'].astype(np.float32); zp = np.load(f'{P}/ddr_posh/ddr_test/{f}')
    po = 0.5 * zp['seg'].astype(np.float32) + 0.5 * zp['render'].astype(np.float32); dd = np.load(f'{P}/ddfu_ddr/ddr_test/{f}')['seg'].astype(np.float32)
    masks = [g, ctl > 0.5, dd > THR[:, None, None], po > 0.5]
    pans = [img[sl] / 255] + [over(img[sl], M[:, sl[0], sl[1]]) for M in masks]
    for j, p in enumerate(pans):
        ax[r, j].imshow(p); ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
        if r == 0: ax[r, j].set_title(['Image', 'Reference', 'Control', 'DDFU-Net (reprod.)', 'PoSh-Net'][j], fontsize=7.5)
    ax[r, 0].set_ylabel(f'{LES[c]} ({S[c]} px)', fontsize=7.5); print(LES[c], f, int(area[files.index(f), c]))
h = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in range(4)]; fig.legend(h, LES, loc='lower center', ncol=4, fontsize=7, frameon=False)
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(f'{OUT}/fig_masks_v2.pdf'); plt.savefig(f'{OUT}/fig_masks_v2.png', dpi=110); print('ok')
