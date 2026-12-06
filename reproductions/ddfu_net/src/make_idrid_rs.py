"""P2-E20b: paper-style random 90/10 split of the 54 IDRiD training images (protocol_log P2-E20b).
default_rng(0) permutation of the sorted 54 names; first 5 -> valid, rest 49 -> train; test = official 27. Symlinks to derived/ddfu512/idrid."""
import json, os
import numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; S = f'{N}/derived/ddfu512/idrid'; D = f'{N}/derived/ddfu512/idrid_rs'
ls = lambda sp: sorted(f for f in os.listdir(f'{S}/{sp}') if f.endswith('.npz') and '.tmp' not in f)
pool = {f: f'{S}/{sp}/{f}' for sp in ('train', 'valid') for f in ls(sp)}
names = sorted(pool); assert len(names) == 54, len(names)
perm = np.random.default_rng(0).permutation(len(names)); nv = int(0.1 * len(names))
split = {'valid': sorted(names[i] for i in perm[:nv]), 'train': sorted(names[i] for i in perm[nv:]), 'test': ls('test')}
assert not set(split['valid']) & set(split['train']) and len(split['test']) == 27
for sp, fs in split.items():
    os.makedirs(f'{D}/{sp}', exist_ok=True)
    for f in fs:
        t = pool[f] if sp != 'test' else f'{S}/test/{f}'
        if not os.path.islink(f'{D}/{sp}/{f}'): os.symlink(t, f'{D}/{sp}/{f}')
os.makedirs(f'{N}/results/ddfu', exist_ok=True)
json.dump(split, open(f'{N}/results/ddfu/idrid_rs_split.json', 'w'), indent=1)
print({k: len(v) for k, v in split.items()}, 'valid:', split['valid'])
