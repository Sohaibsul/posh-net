"""PoSh-Net (size-aware model, sa_model.SegFormerSA) results table, 30 Nov 2026. Reads existing eval histograms only (no inference).
Arms: ctrl = SegFormer seg (w 0); PBR = PBR-Net (MA blended at w 0.5, other lesions seg w 0); PoSh = MA PBR render + HE/EX/SE SDF render
at w 0.5. AUPR %, pooled over images; paired image bootstrap 2000, seed 0, for PoSh - ctrl and PoSh - PBR.
Output: results/posh/POSH_TABLE.md and .json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train_pbr import WS  # noqa: E402
from seg_infer_v6 import ap_from_hist  # noqa: E402
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; LES = ['MA', 'HE', 'EX', 'SE']; J = WS.index(0.5)
SETS = [('IDRiD 5-fold CV (81)', [f'{R}/sa/hist_idrid_f{k}_s0_latest.npz' for k in range(5)], ('ctrl', 'pbr', 'sa'), range(4)),
        ('IDRiD official test (27, 3 seeds)', [f'{R}/off/hist_idridoff_s0_latest.npz'], (None, 'pbroff', 'saoff'), range(4)),
        ('DDR test (225)', [f'{R}/sa/hist_ddr_s0_latest.npz'], ('ddrctrl', 'ddrfull', 'ddrsa'), range(4)),
        ('e-ophtha MA (381, external)', [f'{R}/sa/hist_eophtha_ma_s0_latest.npz'], ('ctrl', 'pbr', 'sa'), [0]),
        ('e-ophtha EX (82, external)', [f'{R}/sa/hist_eophtha_ex_s0_latest.npz'], ('ctrl', None, 'sa'), [2]),
        ('MAPLES (198, external)', [f'{R}/sa/hist_maples_s0_latest.npz'], ('ctrl', 'pbr', 'sa'), range(4))]


def get(files, arm, c, w):
    return np.concatenate([np.load(f)[arm][:, c, w] for f in files])          # (images, 2, 2000)


def main():
    rng = np.random.default_rng(0); out = {}; md = ['# PoSh-Net results (AUPR %, paired image bootstrap 95% CI)', '',
          '| Dataset | Lesion | Control | PBR-Net | **PoSh-Net** | PoSh - Control | PoSh - PBR |', '|---|---|---|---|---|---|---|']
    for name, files, (ac, ap_, as_), les in SETS:
        if not all(os.path.exists(f) for f in files): print('missing', name); continue
        for c in les:
            h = {}
            if ac: h['ctrl'] = get(files, ac, c, 0)
            if ap_: h['pbr'] = get(files, ap_, c, J if (c == 0 or ap_ == 'pbroff') else 0)
            h['posh'] = get(files, as_, c, J); n = h['posh'].shape[0]; idx = [rng.integers(0, n, n) for _ in range(2000)]
            A = lambda x, ii=slice(None): 100 * ap_from_hist(x[ii, 0].sum(0), x[ii, 1].sum(0))
            r = {k: A(v) for k, v in h.items()}
            for b in ('ctrl', 'pbr'):
                if b in h:
                    d = [A(h['posh'], i) - A(h[b], i) for i in idx]; r[f'd_{b}'] = [r['posh'] - r[b], *np.percentile(d, [2.5, 97.5])]
            out[f'{name}|{LES[c]}'] = r
            f = lambda k: f"{r[k]:.1f}" if k in r else '-'
            g = lambda k: (f"{r[k][0]:+.1f} [{r[k][1]:+.1f}, {r[k][2]:+.1f}]" + (' *' if r[k][1] > 0 or r[k][2] < 0 else '')) if k in r else '-'
            md.append(f"| {name} | {LES[c]} | {f('ctrl')} | {f('pbr')} | **{r['posh']:.1f}** | {g('d_ctrl')} | {g('d_pbr')} |"); print(md[-1], flush=True)
    md += ['', '* = 95% CI excludes 0. Official test: PBR-Net = Paper 2 3-seed PBR-Net (best.pt), PoSh = 3 seeds latest.pt; no single control there.']
    os.makedirs(f'{R}/posh', exist_ok=True); open(f'{R}/posh/POSH_TABLE.md', 'w').write('\n'.join(md) + '\n')
    json.dump(out, open(f'{R}/posh/POSH_TABLE.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
