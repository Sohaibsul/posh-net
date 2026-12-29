"""REV-P2 statistics (section 6). Same histograms and resampling as code/review/p2/p2_table.py (original: rng = default_rng(0) created ONCE
and shared across all datasets/lesions in table order; p = min(1, 2 min(P(d<=0), P(d>=0))) without +1). Here, per pre-registration:
(1) reproduce the original estimates exactly (same RNG stream) and report the original p; (2) report the corrected p = min(1, 2 min((b_le+1)/(B+1),
(b_ge+1)/(B+1))); (3) Holm over F18 (all 18 Both-Control) and F14 (F18 without DDR, re-applied); (4) secondary exploratory contrasts on the
same resamples: Both-Point, Both-Shape, interaction (Both-Point)-(Shape-Control); (5) comparisons with Holm p in [0.01, 0.1] re-run with 10,000
resamples (default_rng(1)). Pooled AP is recomputed on every resample; percentile 95% CI; unit = image (no patient IDs available)."""
import sys, json, csv, numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'); from seg_infer_v6 import ap_from_hist
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results'; NEW = f'{R}/review/P2'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/revision_p2_1226/results'
LES = ['MA', 'HE', 'EX', 'SE']; WS = (0.0, 0.25, 0.5, 0.75, 1.0); J = 2
def W(arm, c): return {'ctl': 0, 'pt': J if c == 0 else 0, 'sh': 0 if c == 0 else J, 'both': J}[arm]
SETS = [('IDRiD CV', {a: ([f'{NEW}/hist_idrid_f{k}_s0_latest.npz' for k in range(5)], f'rev2{a}') for a in ('ctl', 'pt', 'sh')} | {'both': ([f'{R}/sa/hist_idrid_f{k}_s0_latest.npz' for k in range(5)], 'sa')}, range(4)),
        ('DDR', {a: ([f'{NEW}/hist_ddr_s0_latest.npz'], f'rev2ddr{a}@3') for a in ('ctl', 'pt', 'sh')} | {'both': ([f'{R}/sa/hist_ddr_s0_latest.npz'], 'ddrsa@3')}, range(4)),
        ('IDRiD official', {'ctl': ([f'{NEW}/hist_idridoff_s0_latest.npz'], 'rev2offctl'), 'both': ([f'{R}/off/hist_idridoff_s0_latest.npz'], 'saoff')}, range(4)),
        ('e-ophtha-MA', {a: ([f'{NEW}/hist_eophtha_ma_s0_latest.npz'], f'rev2{a}') for a in ('ctl', 'pt', 'sh')} | {'both': ([f'{R}/sa/hist_eophtha_ma_s0_latest.npz'], 'sa')}, [0]),
        ('e-ophtha-EX', {a: ([f'{NEW}/hist_eophtha_ex_s0_latest.npz'], f'rev2{a}') for a in ('ctl', 'pt', 'sh')} | {'both': ([f'{R}/sa/hist_eophtha_ex_s0_latest.npz'], 'sa')}, [2]),
        ('MAPLES-DR', {a: ([f'{NEW}/hist_maples_s0_latest.npz'], f'rev2{a}') for a in ('ctl', 'pt', 'sh')} | {'both': ([f'{R}/sa/hist_maples_s0_latest.npz'], 'sa')}, range(4))]
def get(files, key, c, w): return np.concatenate([np.load(f)[key][:, c, w] for f in files])
def ap(h): return 100 * ap_from_hist(h[:, 0].sum(0), h[:, 1].sum(0))
def files_of(files): return np.concatenate([np.load(f)['files'] for f in files])
def pvals(d):
    B = len(d); le, ge = int((d <= 0).sum()), int((d >= 0).sum())
    return min(1.0, 2 * min(le / B, ge / B)), min(1.0, 2 * min((le + 1) / (B + 1), (ge + 1) / (B + 1))), le, ge
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); mx = 0
    for r, i in enumerate(o): mx = max(mx, min(1, (len(ps) - r) * ps[i])); adj[i] = mx
    return adj
rng = np.random.default_rng(0); rows = []; sec = []; cache = {}
for name, arms, les in SETS:
    fl = {a: files_of(v[0]) for a, v in arms.items()}; assert all((fl[a] == fl['ctl']).all() for a in fl), name   # identical image order across arms
    n = len(fl['ctl']); Bs = [rng.integers(0, n, n) for _ in range(2000)]; cache[name] = (n, Bs)
    for c in les:
        H = {a: get(f, k, c, W(a, c)) for a, (f, k) in arms.items()}; P = {a: ap(h) for a, h in H.items()}
        D = {a: np.array([ap(H[a][i]) for i in Bs]) for a in H}
        d = D['both'] - D['ctl']; po, pc, le, ge = pvals(d)
        rows.append(dict(comparison_id=f'F18-{name}-{LES[c]}', dataset=name, lesion=LES[c], n_images=n, both=P['both'], control=P['ctl'], delta=P['both'] - P['ctl'],
                         ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)), p_original=po, p_corrected=pc, n_le0=le, n_ge0=ge, resamples=2000))
        if 'pt' in H:
            for lab, dd in (('Both-Point', D['both'] - D['pt']), ('Both-Shape', D['both'] - D['sh']), ('Interaction (Both-Point)-(Shape-Control)', (D['both'] - D['pt']) - (D['sh'] - D['ctl'])),
                            ('Point-Control', D['pt'] - D['ctl']), ('Shape-Control', D['sh'] - D['ctl'])):
                est = {'Both-Point': P['both'] - P['pt'], 'Both-Shape': P['both'] - P['sh'], 'Interaction (Both-Point)-(Shape-Control)': (P['both'] - P['pt']) - (P['sh'] - P['ctl']),
                       'Point-Control': P['pt'] - P['ctl'], 'Shape-Control': P['sh'] - P['ctl']}[lab]
                _, pc2, _, _ = pvals(dd); sec.append(dict(comparison_id=f'SEC-{name}-{LES[c]}-{lab}', family='secondary exploratory (no correction)', dataset=name, lesion=LES[c], contrast=lab,
                                                         delta=est, ci_lo=float(np.percentile(dd, 2.5)), ci_hi=float(np.percentile(dd, 97.5)), p_corrected=pc2, n_images=n, resamples=2000))
    print(name, 'done', flush=True)
po = np.array([r['p_original'] for r in rows]); pc = np.array([r['p_corrected'] for r in rows]); h_o = holm(po); h_c = holm(pc)
idx14 = [i for i, r in enumerate(rows) if r['dataset'] != 'DDR']; h14 = holm(pc[idx14])
for i, r in enumerate(rows): r['holm_F18_original_p'] = h_o[i]; r['holm_F18_corrected_p'] = h_c[i]; r['holm_F14_corrected_p'] = ''
for j, i in enumerate(idx14): rows[i]['holm_F14_corrected_p'] = h14[j]
for r in rows: r['direction'] = 'Both better' if r['delta'] > 0 else 'Control better'
# Monte Carlo stability near the cutoff
for i, r in enumerate(rows):
    if 0.01 <= r['holm_F18_corrected_p'] <= 0.1 or (r['holm_F14_corrected_p'] != '' and 0.01 <= r['holm_F14_corrected_p'] <= 0.1):
        name = r['dataset']; c = LES.index(r['lesion']); arms = [s for s in SETS if s[0] == name][0][1]; n = r['n_images']; g = np.random.default_rng(1)
        Hb, Hc = get(*arms['both'], c, W('both', c)), get(*arms['ctl'], c, 0); d = np.array([ap(Hb[q]) - ap(Hc[q]) for q in (g.integers(0, n, n) for _ in range(10000))])
        r['p_corrected_10k'] = pvals(d)[1]; r['ci_10k'] = f'[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]'
for fn, R_ in (('statistics_F18_F14.csv', rows), ('statistics_secondary.csv', sec)):
    keys = sorted({k for r in R_ for k in r}, key=lambda k: list(R_[0]).index(k) if k in R_[0] else 99)
    with open(f'{OUT}/{fn}', 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(R_)
sig = lambda col: (sum(1 for r in rows if r[col] != '' and r[col] < 0.05 and r['delta'] > 0), sum(1 for r in rows if r[col] != '' and r[col] < 0.05 and r['delta'] < 0))
print('F18 original-p Holm: gains/losses', sig('holm_F18_original_p'), '| F18 corrected:', sig('holm_F18_corrected_p'), '| F14 corrected:', sig('holm_F14_corrected_p'))
print('STATSDONE')
