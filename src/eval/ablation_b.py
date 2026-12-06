"""Stage B Amendment 18 (2026-10-27): component ablation of the PBR head from evaluations already on disk (no new training, no test
re-use for any choice: every w / scale below was fixed on validation earlier).
Each step adds one component; paired image bootstrap (2000) of pooled MA AUPR against the previous step.
  DDR test (225), all models trained on DDR only:
    B3 (Thesis-1 / v6 ens3) -> control (B3 fine-tuned further with the PBR recipe, no PBR head) -> + PBR head as auxiliary loss
    (MA from the segmentation channel, w 0) -> + rendered MA blended (w 0.25, validation choice) -> rendered map alone (w 1) ->
    + vessel prior (VA-PBR, w 0.25)
  IDRiD test (27), IDRiD-only training (fair arm), seed 0 single models and 3-seed ensembles:
    control s0 -> PBR s0, w 0 -> PBR s0, w 0.75 ; PBR ens3 0.27 w 0 -> w 0.5 ; PBR ens3 0.40 w 0 -> w 0.5 (headline)
Writes stage_b/results/ABLATION_B.md."""
import os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); CL = ['MA', 'HE', 'EX', 'SE']


def ap(p, n):
    p, n = p[::-1].cumsum(), n[::-1].cumsum(); prec = p / np.maximum(p + n, 1); rec = p / max(p[-1], 1); return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def row(f):
    z = np.load(os.path.join(R, f), allow_pickle=True); pos, neg, cnt = z['pos'], z['neg'], z['cnt']; t = cnt.sum(0)
    aup = [ap(pos[:, c].sum(0), neg[:, c].sum(0)) for c in range(4)]; iou = t[:, 0] / np.maximum(t[:, 0] + t[:, 1] + t[:, 2], 1); dice = 2 * t[:, 0] / np.maximum(2 * t[:, 0] + t[:, 1] + t[:, 2], 1)
    return dict(pos=pos, neg=neg, aupr=aup, iou=iou, dice=dice, files=list(z['files']))


def paired(a, b, n=2000):
    assert a['files'] == b['files']; N = len(a['files']); rng = np.random.default_rng(0); d = []
    for _ in range(n):
        ix = rng.integers(0, N, N); d.append(ap(a['pos'][ix, 0].sum(0), a['neg'][ix, 0].sum(0)) - ap(b['pos'][ix, 0].sum(0), b['neg'][ix, 0].sum(0)))
    return a['aupr'][0] - b['aupr'][0], np.percentile(d, [2.5, 97.5])


def table(title, steps):
    L = [f'## {title}', '', '| Step | MA AUPR | Δ MA AUPR vs previous [95% CI] | MA Dice@0.5 | MA IoU@0.5 | HE / EX / SE AUPR | mAUPR |', '|---|---|---|---|---|---|---|']; prev = None
    rs = []
    for k, st in enumerate(steps):
        name, f = st[:2]; ref = st[2] if len(st) > 2 else k - 1; r = row(f); rs.append(r); prev = rs[ref] if ref >= 0 else None
        if prev is None: dd = '–'
        else: d, ci = paired(r, prev); dd = f'{100 * d:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]' + (f' (vs {steps[ref][0][:28]})' if ref != k - 1 else '')
        L.append(f'| {name} | {100 * r["aupr"][0]:.1f} | {dd} | {100 * r["dice"][0]:.1f} | {100 * r["iou"][0]:.1f} | ' + ' / '.join(f'{100 * x:.1f}' for x in r['aupr'][1:]) + f' | {100 * np.mean(r["aupr"]):.1f} |')
    return L + ['']


def main():
    L = ['# Stage B Amendment 18: PBR component ablation (from saved evaluations; Dice / IoU pooled at 0.5)', '']
    L += table('DDR test (225 images), DDR-only training, 3-seed ensembles', [
        ('B3 (Thesis-1 model)', 'les_b3_ens3_w0_ddr_test.npz'), ('Control: B3 fine-tuned further, no PBR head', 'ma_control_ens3_ddr_test.npz'),
        ('+ PBR head as auxiliary loss (MA from segmentation, w 0)', 'ma_pbr_ens3_w0_ddr_test.npz'), ('+ rendered MA blended (w 0.25, validation)', 'ma_pbr_ens3_w0.25_ddr_test.npz'),
        ('Rendered MA only (w 1)', 'ma_pbr_ens3_w1_ddr_test.npz', 3), ('+ vessel prior (VA-PBR, w 0.25)', 'ma_vapbr_ens3_w0.25_ddr_test.npz', 3)])
    L += table('IDRiD test (27 images), IDRiD-only training, single models (seed 0)', [
        ('Control (no PBR head)', 'idronly_ctrl_w0_idrid_test.npz'), ('+ PBR head as auxiliary loss (w 0)', 'idronly_pbr_w0_idrid_test.npz'),
        ('+ rendered MA blended (w 0.75, validation)', 'idronly_pbr_w0.75_idrid_test.npz')])
    L += table('IDRiD test (27 images), IDRiD-only training, 3-seed ensembles', [
        ('PBR ens3, scale 0.27, w 0', 'idronly_pbr_ens3_w0_idrid_test.npz'), ('+ rendered MA (w 0.5)', 'idronly_pbr_ens3_w0.5_idrid_test.npz'),
        ('Scale 0.40, w 0', 'idronly04_pbr_ens3_w0_idrid_test.npz', 0), ('+ rendered MA (w 0.5) = headline', 'idronly04_pbr_ens3_w0.5_idrid_test.npz')])
    L += ['Dice / IoU here are at a fixed 0.5 threshold; ensembles average the MA discs and fall below 0.5, so the headline Dice uses the thresholds chosen on validation (thr_idrid_val.py).']
    open(os.path.join(R, 'ABLATION_B.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
