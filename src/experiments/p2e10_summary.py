"""P2-E10 summary (protocol_log 2026-11-26): seg AUPR (w0) vs ddrctrl on DDR test, all 225 and lesion-annotated subset, image bootstrap."""
import json, numpy as np
import summarize_all as S
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; z = np.load(f'{N}/results/p2e10/hist_ddr_s0_latest.npz'); LES = ['MA', 'HE', 'EX', 'SE']; res = {}; out = []
ref = z['ddrctrl']
for c, L in enumerate(LES):
    ann = ref[:, c, 0, 0].sum(1) > 0
    for sub, ii in (('all', np.arange(len(ann))), ('annotated', np.where(ann)[0])):
        W_ = S.boot_idx(len(ii))
        for arm in ('ddrpl', 'ddridr', 'ddrplidr'):
            if arm not in z.files: continue
            a, b, d, ci = S.paired(ref[ii, c, 0], z[arm][ii, c, 0], W_); res[f'{L}|{sub}|{arm}'] = dict(ctrl=a, arm=b, diff=d, ci=list(ci), n=int(len(ii)))
            out.append(f'{L} {sub:9s} (n={len(ii)}) {arm:9s} ctrl {a:.3f} -> {b:.3f}  diff {d*100:+.1f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}]')
json.dump(res, open(f'{N}/results/P2-E10_summary.json', 'w'), indent=1, default=float); print('\n'.join(out))
