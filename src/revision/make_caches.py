"""REV-P2 development caches (E1a, E1b, E3/E4 DDR). Built from the existing caches so that only the studied factor changes.
E1a fov  : crop each input-scale cached image to its field-of-view bounding box (red > max(15, 0.08 p99), rows/cols with > 2% FOV pixels,
           + 8 px margin), crop the native cache by the same box scaled by native/input, keep scale; box stored in the npz ('box', 'box_native').
E1b clahe: E1a + CLAHE on the L channel of LAB (clipLimit 2.0, 8x8 tiles), fixed in advance; native masks identical to E1a.
DDR 0.75 : cache_ddr_seg.py recipe (LANCZOS image, mask bilinear > 63) at scale 0.75 from the raw DDR images (train, valid).
IDRiD 0.55 already exists (CUA-Net-v7_novelty/cache/idrid_only055, same 44/10 split) and is reused."""
import os, sys, numpy as np, cv2
from multiprocessing import Pool
from PIL import Image
C7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/cache'
DDRROOT = '/mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset/lesion_segmentation'; CL = ['MA', 'HE', 'EX', 'SE']
def save(dst, **kw):
    tmp = dst + '.tmp.npz'
    with open(tmp, 'wb') as fh: np.savez(fh, **kw); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, dst)
def fov_box(img):
    r = img[:, :, 0].astype(np.float32); m = r > max(15.0, 0.08 * np.percentile(r, 99)); cols = np.where(m.mean(0) > 0.02)[0]; rows = np.where(m.mean(1) > 0.02)[0]
    H, W = r.shape
    if not len(cols) or not len(rows): return 0, 0, W, H
    return max(0, cols[0] - 8), max(0, rows[0] - 8), min(W, cols[-1] + 9), min(H, rows[-1] + 9)
def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB); lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0]); return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
def fov_job(job):
    src_in, src_nat, name, out_fov, out_cl, out_nat = job
    if all(os.path.exists(os.path.join(d, name)) for d in (out_fov, out_cl, out_nat)): return 'skip'
    z = np.load(os.path.join(src_in, name)); C, H, W = z['shape']; img = z['img']; m = np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)
    zn = np.load(os.path.join(src_nat, name)); Cn, Hn, Wn = zn['shape']; mn = np.unpackbits(zn['mask'], axis=-1)[..., :Wn].astype(bool).reshape(Cn, Hn, Wn)
    x0, y0, x1, y1 = fov_box(img); sx, sy = Wn / W, Hn / H; X0, Y0, X1, Y1 = int(round(x0 * sx)), int(round(y0 * sy)), min(Wn, int(round(x1 * sx))), min(Hn, int(round(y1 * sy)))
    ic, mc, mnc = img[y0:y1, x0:x1], m[:, y0:y1, x0:x1], mn[:, Y0:Y1, X0:X1]
    lost_in, lost_nat = int(m.sum() - mc.sum()), int(mn.sum() - mnc.sum())
    kw = dict(mask=np.packbits(mc, axis=-1), shape=np.array(mc.shape), box=np.array([x0, y0, x1, y1]), box_native=np.array([X0, Y0, X1, Y1]), orig_shape=np.array([H, W]), lost_lesion_px=np.array([lost_in, lost_nat]))
    save(os.path.join(out_fov, name), img=np.ascontiguousarray(ic), **kw); save(os.path.join(out_cl, name), img=clahe(np.ascontiguousarray(ic)), **kw)
    imn = zn['img'][Y0:Y1, X0:X1] if 'img' in zn.files else np.zeros((1, 1, 3), np.uint8)
    save(os.path.join(out_nat, name), img=np.ascontiguousarray(imn), mask=np.packbits(mnc, axis=-1), shape=np.array(mnc.shape), box_native=np.array([X0, Y0, X1, Y1]))
    return f'ok lost {lost_in} {lost_nat}'
def ddr075_job(job):
    split, fn, out = job; dst = os.path.join(out, split, os.path.splitext(fn)[0] + '.npz')
    if os.path.exists(dst): return 'skip'
    lab = os.path.join(DDRROOT, split, 'segmentation label' if split == 'valid' else 'label'); base = os.path.splitext(fn)[0]
    im = Image.open(os.path.join(DDRROOT, split, 'image', fn)).convert('RGB'); size = (round(im.size[0] * 0.75), round(im.size[1] * 0.75)); im = im.resize(size, Image.LANCZOS); ms = []
    for c in CL:
        p = os.path.join(lab, c, base + '.tif')
        ms.append(np.array(Image.open(p).convert('L').point(lambda v: 255 if v > 0 else 0).resize(size, Image.BILINEAR)) > 63 if os.path.exists(p) else np.zeros((size[1], size[0]), bool))
    save(dst, img=np.array(im, np.uint8), mask=np.packbits(np.stack(ms), axis=-1), shape=np.array(np.stack(ms).shape)); return 'ok'
if __name__ == '__main__':
    jobs = []
    for tag, si, sn in (('idrid_off', f'{C7}/idrid_only04', f'{C7}/idrid_only_native'), ('ddr', f'{V6}/ddr_seg_s0.58', f'{V6}/ddr_seg_s1.0')):
        for sp in ('train', 'valid'):
            d = [f'{OUT}/{tag}_fov/{sp}', f'{OUT}/{tag}_clahe/{sp}', f'{OUT}/{tag}_fov_native/{sp}']; [os.makedirs(x, exist_ok=True) for x in d]
            jobs += [(f'{si}/{sp}', f'{sn}/{sp}', f, *d) for f in sorted(os.listdir(f'{si}/{sp}')) if f.endswith('.npz') and '.tmp' not in f]
    with Pool(8) as p: r = p.map(fov_job, jobs, chunksize=2)
    lost = [x for x in r if x.startswith('ok') and x != 'ok lost 0 0']; print('FOV jobs', len(jobs), 'with lesion pixels outside the box:', len(lost), lost[:5], flush=True)
    j2 = []
    for sp in ('train', 'valid'):
        os.makedirs(f'{OUT}/ddr_seg_s0.75/{sp}', exist_ok=True); j2 += [(sp, f, f'{OUT}/ddr_seg_s0.75') for f in sorted(os.listdir(os.path.join(DDRROOT, sp, 'image'))) if not f.startswith('.')]
    with Pool(8) as p: r2 = p.map(ddr075_job, j2, chunksize=2)
    print('CACHESDONE', len(j2), {k: r2.count(k) for k in set(r2)}, flush=True)
