"""P2-E15 / P2-E14b / P2-E16 summary (protocol_log 2026-11-30). Selection ONLY on validation, test scored once.
DDR: PoSh variants ddrsa (P2-E11, partial MA+SE, 0.58), ddrsama (partial MA only, 0.58), ddrsamahr (partial MA only, native scale);
     per lesion the variant with the highest epoch-30 DDR-validation AUPR (w 0.5) is the PoSh-Net DDR entry; test vs ddrctrl and ddrfull.
IDRiD official: saoff (P2-E12), saoffddr (P2-E14), saoffddr2 (P2-E14b), saoffse (P2-E16); per lesion highest mean epoch-30 validation
     AUPR over 3 seeds; test (27) vs pbroff and saoff. Paired image bootstrap 2000, seed 0. -> results/posh/P2E15_SUMMARY.md"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_pbr import WS  # noqa: E402
from seg_infer_v6 import ap_from_hist  # noqa: E402
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/results'; LES = ['MA', 'HE', 'EX', 'SE']; J = WS.index(0.5)


def val(arm, seeds):
    v = []
    for s in seeds:
        p = f'{N}/runs/{arm}_s{s}/history.json'
        if not os.path.exists(f'{N}/runs/{arm}_s{s}/DONE'): return None
        h = json.load(open(p)); v.append([h[-1]['val_aupr'][c][J] for c in range(4)])
    return 100 * np.mean(v, 0)


def block(title, hist, cands, seeds, refs, lines):
    z = np.load(hist); rng = np.random.default_rng(0); V = {a: val(a, seeds) for a in cands}; V = {a: v for a, v in V.items() if v is not None and a in z.files}
    lines += [f'## {title}', '', 'Validation AUPR (epoch 30, w 0.5): ' + '; '.join(f"{a} " + '/'.join(f'{x:.1f}' for x in v) for a, v in V.items()), '',
              '| Lesion | chosen (validation) | ' + ' | '.join(refs) + ' | PoSh test | ' + ' | '.join(f'vs {r}' for r in refs) + ' |', '|' + '---|' * (3 + 2 * len(refs))]
    n = z[cands[0]].shape[0]; idx = [rng.integers(0, n, n) for _ in range(2000)]
    A = lambda h, ii=slice(None): 100 * ap_from_hist(h[ii, 0].sum(0), h[ii, 1].sum(0))
    for c, L in enumerate(LES):
        best = max(V, key=lambda a: V[a][c]); hp = z[best][:, c, J]; row = [L, best]; dd = []
        for r in refs:
            hr = z[r][:, c, 0 if 'ctrl' in r else J]; row.append(f'{A(hr):.1f}')   # control: seg only; PBR arms store seg for non-MA at every w
            d = [A(hp, i) - A(hr, i) for i in idx]; lo, hi = np.percentile(d, [2.5, 97.5]); dd.append(f'{A(hp) - A(hr):+.1f} [{lo:+.1f}, {hi:+.1f}]' + (' *' if lo > 0 or hi < 0 else ''))
        lines.append('| ' + ' | '.join(row + [f'**{A(hp):.1f}**'] + dd) + ' |')
    lines.append('')


def main():
    L = ['# P2-E15 / P2-E14b / P2-E16 (selection on validation only; * = 95% CI excludes 0)', '']
    if os.path.exists(f'{R}/sa/hist_ddr_s0_latest.npz'):
        block('DDR test (225): PoSh-Net DDR entry', f'{R}/sa/hist_ddr_s0_latest.npz', ['ddrsa', 'ddrsama', 'ddrsamahr'], [0], ['ddrctrl', 'ddrfull'], L)
    if os.path.exists(f'{R}/off/hist_idridoff_s0_latest.npz'):
        block('IDRiD official test (27): PoSh-Net entry', f'{R}/off/hist_idridoff_s0_latest.npz', ['saoff', 'saoffddr', 'saoffddr2', 'saoffse'], [0, 1, 2], ['pbroff', 'saoff'], L)
    os.makedirs(f'{R}/posh', exist_ok=True); open(f'{R}/posh/P2E15_SUMMARY.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
