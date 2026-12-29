"""REV-P2 annotation check (point 3): does an empty MA (or SE) mask mean 'no lesion' or 'not annotated'? Evidence used: DDR DR grades
(DR_grading/{train,valid,test}.txt, same image names). By the International Clinical DR scale every grade >= 1 implies at least one MA
(grade 1 = MAs only); so an empty MA mask on a grade >= 1 image is inconsistent with complete MA annotation ('MA expected but absent'),
whereas an empty MA mask on a grade-0 image is consistent with a true negative. Grade 5 (ungradable) is reported separately. This is indirect
evidence (grading and segmentation were done separately); it cannot prove absence. SE has no grade implication -> reported descriptively."""
import os, json, numpy as np
from collections import Counter
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226'; G = '/mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset/DR_grading'
grade = {}
for sp in ('train', 'valid', 'test'):
    for line in open(f'{G}/{sp}.txt'):
        p = line.split()
        if len(p) >= 2: grade[os.path.splitext(os.path.basename(p[0]))[0]] = int(p[1])
A = json.load(open(f'{R}/results/annotation_audit.json')); out = {}
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/ddr_seg_s1.0'
for sp in ('train', 'valid', 'test'):
    names = sorted(f[:-4] for f in os.listdir(f'{V6}/{sp}') if f.endswith('.npz') and '.tmp' not in f); emp = {c: set(A['ddr'][sp]['empty_or_missing_ids'][c]) for c in ('MA', 'HE', 'EX', 'SE')}
    found = [n for n in names if n in grade]
    tab = {c: dict(empty=Counter(grade[n] for n in found if n in emp[c]), nonempty=Counter(grade[n] for n in found if n not in emp[c])) for c in ('MA', 'SE')}
    ma_inconsistent = sorted(n for n in found if n in emp['MA'] and 1 <= grade[n] <= 4)
    out[sp] = dict(n=len(names), with_grade=len(found), MA_empty_by_grade={str(k): v for k, v in sorted(tab['MA']['empty'].items())}, MA_nonempty_by_grade={str(k): v for k, v in sorted(tab['MA']['nonempty'].items())},
                   SE_empty_by_grade={str(k): v for k, v in sorted(tab['SE']['empty'].items())}, MA_empty_but_grade_1to4=len(ma_inconsistent), MA_empty_grade0=sum(1 for n in found if n in emp['MA'] and grade[n] == 0),
                   MA_empty_grade5=sum(1 for n in found if n in emp['MA'] and grade[n] == 5), ids_MA_empty_grade_1to4=ma_inconsistent)
    print(sp, {k: v for k, v in out[sp].items() if k != 'ids_MA_empty_grade_1to4'})
json.dump(out, open(f'{R}/results/annotation_grade_check.json', 'w'), indent=1)
