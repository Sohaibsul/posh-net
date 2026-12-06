"""P2-E9 (protocol_log 2026-11-26): DDR MA AUPR on all test images vs on the MA-annotated subset; incomplete-label diagnosis."""
import json, numpy as np
import summarize_all as S
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/results'; N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'
F = {'control (v7 ens3)': f'{V7}/ma_control_ens3_ddr_test.npz', 'PBR w0.25 (v7 ens3)': f'{V7}/ma_pbr_ens3_w0.25_ddr_test.npz',
     'ddrfull w0': f'{N}/results/ddr/ddr_ddrfull_w0_idrid_test.npz', 'ddrfull w0.25': f'{N}/results/ddr/ddr_ddrfull_w0.25_idrid_test.npz'}
Z = {k: np.load(v) for k, v in F.items()}; base = lambda z: np.array([s.rsplit('.', 1)[0] for s in z['files']]); files = base(Z['control (v7 ens3)'])
assert all((base(z) == files).all() for z in Z.values())   # same images in the same order; only the extension differs (.jpg / .npz)
H = {k: np.stack([z['pos'][:, 0], z['neg'][:, 0]], 1) for k, z in Z.items()}           # (225, 2, 2000) MA
ann = H['control (v7 ens3)'][:, 0].sum(1) > 0; idx = {'all': np.arange(len(files)), 'MA-annotated': np.where(ann)[0]}
res = {'n_all': int(len(files)), 'n_annotated': int(ann.sum())}; out = []
for name, ii in idx.items():
    for k in H: res[f'{name}|{k}'] = S.ap(H[k][ii, 0].sum(0), H[k][ii, 1].sum(0)); out.append(f'{name:13s} {k:22s} MA AUPR {res[f"{name}|{k}"]:.3f}')
    for a, b in (('control (v7 ens3)', 'PBR w0.25 (v7 ens3)'), ('ddrfull w0', 'ddrfull w0.25')):
        _, _, d, ci = S.paired(H[a][ii], H[b][ii], S.boot_idx(len(ii))); res[f'{name}|{b} - {a}'] = [d, list(ci)]
        out.append(f'{name:13s} {b} - {a}: {d*100:+.1f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]')
for k in H:
    fp = H[k][:, 1, 1000:].sum(1); res[f'confFP_share_unannotated|{k}'] = float(fp[~ann].sum() / max(fp.sum(), 1))
    out.append(f'{k:22s} share of confident (p>=0.5) false-positive pixels in images without annotated MA: {res[f"confFP_share_unannotated|{k}"]*100:.0f}%')
json.dump(res, open(f'{N}/results/P2-E9_ddr_ma_subset.json', 'w'), indent=1, default=float); print('\n'.join(out))
