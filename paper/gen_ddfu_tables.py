"""Paper 2 (Springer Nature version): DDFU-Net reimplementation tables, generated from the result files (PoSh-Net values copied from P2E18.md / P2E19.md and the paper table; DDFU values read from json).
Sources: results/ddfu/P2E20_*_s012*.json (DDFU reimplementation, 3-seed ensembles; hnat = native, h512 = 512x512 protocol),
results/ddfu/P2E20_boot_*.json (paired image bootstrap, PoSh-Net minus DDFU), results/posh/P2E18.md / P2E19.md values via POSH below.
Writes tab_ddfu.tex and tab_ddfu_boot.tex."""
import json, os
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; OUT = os.path.dirname(os.path.abspath(__file__))
L = ('MA', 'HE', 'EX', 'SE')
J = lambda f: json.load(open(f'{R}/ddfu/{f}'))
f1 = lambda v: '--' if v is None else f'{v:.1f}'
mean = lambda v: None if any(x is None for x in v) else sum(v) / 4

# PoSh-Net rows. 3 seeds: paper table values (POSH_TABLE.json); ensemble = P2-E18 pick; 512 = P2-E19 (ensemble only).
POSH = {
    'idrid': {'3s_nat': [53.4, 72.2, 87.5, 70.7], 'ens_nat': [54.5, 72.6, 88.0, 69.4], 'ens_512': [54.9, 72.6, 88.0, 69.4]},
    'ddr': {'3s_nat': [19.0, 55.0, 61.8, 36.6], 'ens_nat': [18.9, 54.9, 61.5, 39.9], 'ens_512': [18.5, 55.0, 61.5, 37.8]},
}
PUB = {'idrid': [39.2, 75.1, 66.1, 86.3], 'ddr': [42.5, 56.6, 64.7, 55.7]}   # DDFU-Net paper, Tables 7 and 6, as reported
VAR = {'idrid': [('64$\\to$1024 + bottleneck', 'idrid_s012', 'idrid_s012'), ('64$\\to$1024, random 90/10 split', 'idrid_rs_s012', 'idrid_rs_s012'),
                 ('fixed 128 filters', 'idrid_s012_fix128', 'idrid_s012_fix128'), ('128$\\to$2048, no bottleneck', 'idrid_s012_dbl128', 'idrid_s012_dbl128')],
       'ddr': [('64$\\to$1024 + bottleneck', 'ddr_s012', 'ddr_s012'), ('fixed 128 filters', 'ddr_s012_fix128', 'ddr_s012_fix128'),
               ('128$\\to$2048, no bottleneck', 'ddr_s012_dbl128', 'ddr_s012_dbl128')]}
NAME = {'idrid': 'IDRiD test (27 images)', 'ddr': 'DDR test (225 images)'}


def boot(ds, tag):
    return J(f'P2E20_boot_{tag}.json')


def posh_img(ds):
    b = boot(ds, VAR[ds][0][2]); return [b[f'{l}_ensemble (P2-E18)']['img'][0] for l in L], [b[f'{l}_3-seed']['img'][0] for l in L]


def fmt_block(recs):
    """recs: list of (label, values or None per column). Bold = best per column among the rows scored with our code (published row excluded)."""
    ncol = len(recs[0][1]); best = []
    for c in range(ncol):
        vals = [round(v[c], 1) for lab, v in recs if not lab.startswith('DDFU-Net, published') and v[c] is not None]
        best.append(max(vals) if vals else None)
    out = []
    for lab, v in recs:
        cells = []
        for c, x in enumerate(v):
            t = f1(x)
            if x is not None and not lab.startswith('DDFU-Net, published') and round(x, 1) == best[c]: t = '\\textbf{' + t + '}'
            cells.append(t)
        out.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
    return out


rows = []
for ds in ('idrid', 'ddr'):
    rows.append(f'\\multicolumn{{12}}{{l}}{{\\textit{{{NAME[ds]}}}}} \\\\')
    p = PUB[ds]; recs = [('DDFU-Net, published$^a$', [None] * 5 + p + [mean(p), None])]
    for name, f, _ in VAR[ds]:
        d = J(f'P2E20_{f}.json'); nat = [d['hnat'][l]['aupr'] for l in L]; r512 = [d['h512'][l]['aupr'] for l in L]; img = [d['hnat'][l]['aupr_img'] for l in L]
        recs.append((f'DDFU-Net reproduced, {name}', nat + [mean(nat)] + r512 + [mean(r512), mean(img)]))
    ie, i3 = posh_img(ds); P = POSH[ds]
    recs.append(('PoSh-Net, 3 seeds (ours)', P['3s_nat'] + [mean(P['3s_nat'])] + [None] * 5 + [mean(i3)]))
    recs.append(('PoSh-Net, validation-selected ensemble (ours)', P['ens_nat'] + [mean(P['ens_nat'])] + P['ens_512'] + [mean(P['ens_512']), mean(ie)]))
    rows += fmt_block(recs)
    if ds == 'idrid': rows.append('\\midrule')
open(f'{OUT}/tab_ddfu.tex', 'w').write('\n'.join(rows) + '\n')

# one "reproduced" row for the published-comparison tables (main variant, three seeds, native; IoU / Dice at the validation threshold)
for ds in ('idrid', 'ddr'):
    d = J(f'P2E20_{VAR[ds][0][1]}.json')['hnat']; cells = []
    for m in ('aupr', 'iou', 'dice'):
        v = [d[l][m] for l in L]; cells += [f1(x) for x in v] + [f1(mean(v))]
    open(f'{OUT}/row_ddfu_{ds}.tex', 'w').write('DDFU-Net, reproduced by us (3 seeds)$^\\ddagger$ & ' + ' & '.join(cells) + ' \\\\\n')

# bootstrap: PoSh-Net ensemble minus each DDFU reimplementation, pooled AUPR (native)
br = []
for ds in ('idrid', 'ddr'):
    for name, _, tag in VAR[ds]:
        b = boot(ds, tag); cells = []
        for l in L:
            v = b[f'{l}_ensemble (P2-E18)']['pooled']; d, lo, hi = v[2], v[3], v[4]
            t = f'{d:+.1f} [{lo:+.1f}, {hi:+.1f}]'; sig = lo > 0 or hi < 0
            cells.append(('\\textbf{' + t + '}$^*$') if sig else t)
        br.append(f"{'IDRiD' if ds == 'idrid' else 'DDR'} & {name} & " + ' & '.join(cells) + ' \\\\')
    if ds == 'idrid': br.append('\\midrule')
open(f'{OUT}/tab_ddfu_boot.tex', 'w').write('\n'.join(br) + '\n')
print(open(f'{OUT}/tab_ddfu.tex').read()); print(open(f'{OUT}/tab_ddfu_boot.tex').read())
