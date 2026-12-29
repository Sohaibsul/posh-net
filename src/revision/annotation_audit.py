"""REV-P2 annotation audit (section 1). DDR raw lesion masks: per split and class, image IDs with (a) mask file present and non-empty,
(b) mask file present but empty, (c) mask file missing, (d) unreadable. Duplicate image content (md5) within and across splits. IDRiD official / CV
split disjointness and out-of-fold uniqueness. External set counts. Writes results/annotation_audit.json + .md section."""
import os, glob, json, hashlib, numpy as np
from PIL import Image
from collections import Counter, defaultdict
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'; D = '/mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset/lesion_segmentation'; CL = ['MA', 'HE', 'EX', 'SE']
out = {'ddr': {}, 'dup': {}, 'idrid': {}, 'external': {}}
md5 = defaultdict(list); V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/ddr_seg_s1.0'
out['ddr']['source_note'] = ('Raw DDR label TIFFs are NOT on this machine (lesion_segmentation/{train,valid}/image only; no test images). Audit uses the native '
    'cache ddr_seg_s1.0, built by cache_ddr_seg.py, which writes an all-zero mask when a label file is missing: missing file and empty mask '
    'are indistinguishable here (status: assumed missing / unknown, not verified negative).')
for sp in ('train', 'valid', 'test'):
    fs = sorted(x for x in os.listdir(f'{V6}/{sp}') if x.endswith('.npz') and '.tmp' not in x); st = {c: Counter() for c in CL}; neg = {c: [] for c in CL}
    for x in fs:
        z = np.load(f'{V6}/{sp}/{x}'); C_, H_, W_ = z['shape']; m = np.unpackbits(z['mask'], axis=-1)[..., :W_].astype(bool).reshape(C_, H_, W_)
        md5[hashlib.md5(z['img'].tobytes()).hexdigest()].append(f'{sp}/{x[:-4]}')
        for i, c in enumerate(CL):
            k = 'nonempty' if m[i].any() else 'empty_or_missing'; st[c][k] += 1
            if k != 'nonempty': neg[c].append(x[:-4])
    out['ddr'][sp] = dict(n_images=len(fs), counts={c: dict(st[c]) for c in CL}, empty_or_missing_ids=neg, images_with_no_lesion_at_all=sorted(set.intersection(*[set(v) for v in neg.values()])))
    print(sp, len(fs), {c: dict(st[c]) for c in CL}, 'no lesion at all:', len(out['ddr'][sp]['images_with_no_lesion_at_all']), flush=True)
d = {k: v for k, v in md5.items() if len(v) > 1}; out['dup'] = dict(n_groups=len(d), cross_split=[v for v in d.values() if len({x.split('/')[0] for x in v}) > 1], all=list(d.values()))
print('DDR duplicate-content groups (native pixel md5):', len(d), 'cross-split:', len(out['dup']['cross_split']), flush=True)
# IDRiD official split and CV folds
C7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'; tr = set(os.listdir(f'{C7}/idrid_only04/train')); va = set(os.listdir(f'{C7}/idrid_only04/valid'))
test = {f'IDRiD_{i:02d}.npz' for i in range(55, 82)}; out['idrid']['official'] = dict(train=len(tr), valid=len(va), test=len(test), overlap=len((tr & va) | (tr & test) | (va & test)))
folds = {}; seen = Counter()
for k in range(5):
    c4 = f'{N}/derived/idrid_cv/f{k}'; t = set(f for f in os.listdir(f'{c4}/s04/test') if f.endswith('.npz')); v = set(f for f in os.listdir(f'{c4}/s04/valid') if f.endswith('.npz')); trn = set(f for f in os.listdir(f'{c4}/s04/train') if f.endswith('.npz'))
    folds[k] = dict(train=len(trn), valid=len(v), test=len(t), overlap=len((trn & v) | (trn & t) | (v & t)), official_test_in_fold_test=len(t & test)); seen.update(t)
out['idrid']['cv'] = dict(folds=folds, images_tested=len(seen), tested_once=all(v == 1 for v in seen.values()))
print('IDRiD', out['idrid'])
# external
import sys; sys.path.insert(0, f'{N}/code/stage_b'); import eval_lg as EL
for nm, L in (('eophtha_ma', 'MA'), ('eophtha_ex', 'EX'), ('maples', None)):
    e = EL.ext_items(nm); out['external'][nm] = dict(n=len(e), with_mask={c: sum(1 for v in e.values() if c in v) for c in (['MA', 'HE', 'EX', 'SE'] if L is None else [L])})
print('external', out['external'])
json.dump(out, open(f'{R}/results/annotation_audit.json', 'w'), indent=1); print('AUDITDONE')
