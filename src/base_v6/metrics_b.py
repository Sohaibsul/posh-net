"""Extra segmentation metrics for Stage B from the saved evaluation files (stage_b/results/<name>_ddr_{valid,test}.npz; CPU only):
per lesion and mean over the four lesions
  AUPR (pooled), AUC-ROC (pooled), at threshold 0.5: Dice / F-score (pooled 2TP/(2TP+FP+FN), as in HRDecoder / DDFU-Net), IoU (pooled),
  sensitivity, precision; per-image mean Dice (images containing the lesion); Dice / IoU at the threshold that maximises pooled Dice on the
  VALIDATION split (applied unchanged to test). Image-bootstrap 95% CI for the means and a paired bootstrap against the v5 ensemble.
Writes stage_b/results/metrics_b.json and metrics_b.txt."""
import json, os
import numpy as np
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); R = os.path.join(V6, 'stage_b', 'results'); CL = ['MA', 'HE', 'EX', 'SE']
MODELS = {'v5 ensemble (previous)': 'b0_v5ens3', 'B2 ensemble (no HR head)': 'b2_ftfix_aug_p512_ens3', 'B3 ensemble (final)': 'b3_ftfix_aug_hr_p512_ens3'}
NB = 2000; T05 = NB // 2


def auc_roc(pos, neg):
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0: return float('nan')
    tpr = np.concatenate([[0.0], np.cumsum(pos[::-1]) / P]); fpr = np.concatenate([[0.0], np.cumsum(neg[::-1]) / N]); return float(np.trapezoid(tpr, fpr))


def ap(pos, neg):
    tp = np.cumsum(pos[::-1]); fp = np.cumsum(neg[::-1]); P = pos.sum()
    return float('nan') if P == 0 else float(np.sum(np.diff(np.concatenate([[0.0], tp / P])) * (tp / np.maximum(tp + fp, 1))))


def at_bin(pos, neg, t):
    tp, fp = pos[t:].sum(), neg[t:].sum(); fn = pos.sum() - tp
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1), sens=tp / max(tp + fn, 1), prec=tp / max(tp + fp, 1))


def best_bin(pos, neg):
    tp = np.cumsum(pos[::-1])[::-1]; fp = np.cumsum(neg[::-1])[::-1]; fn = pos.sum() - tp; d = 2 * tp / np.maximum(2 * tp + fp + fn, 1); return int(np.argmax(d))


def lesion_metrics(z, ix, thr):
    out = {}
    for c, nm in enumerate(CL):
        pos, neg = z['pos'][ix, c].sum(0), z['neg'][ix, c].sum(0); a = at_bin(pos, neg, T05); b = at_bin(pos, neg, thr[c])
        out[nm] = dict(aupr=ap(pos, neg), auc=auc_roc(pos, neg), dice=a['dice'], iou=a['iou'], sens=a['sens'], prec=a['prec'], img_dice=float(np.nanmean(z['dice'][ix, c])),
                       dice_vt=b['dice'], iou_vt=b['iou'])
    out['mean'] = {k: float(np.mean([out[nm][k] for nm in CL])) for k in out['MA']}
    return out


def main():
    res = {}; Z = {}
    for lab, pre in MODELS.items():
        zv, zt = np.load(f'{R}/{pre}_ddr_valid.npz'), np.load(f'{R}/{pre}_ddr_test.npz'); Z[lab] = zt
        thr = [best_bin(zv['pos'][:, c].sum(0), zv['neg'][:, c].sum(0)) for c in range(len(CL))]
        n = len(zt['files']); r = dict(threshold_from_valid=[t / NB for t in thr], test=lesion_metrics(zt, np.arange(n), thr))
        rng = np.random.default_rng(0); B = [lesion_metrics(zt, rng.integers(0, n, n), thr)['mean'] for _ in range(300)]
        r['ci'] = {k: [float(np.percentile([b[k] for b in B], 2.5)), float(np.percentile([b[k] for b in B], 97.5))] for k in ('aupr', 'auc', 'dice', 'iou', 'dice_vt', 'iou_vt')}
        r['thr'] = thr; res[lab] = r
    # paired bootstrap, final vs previous, on the mean metrics
    a_, b_ = Z['v5 ensemble (previous)'], Z['B3 ensemble (final)']; assert (a_['files'] == b_['files']).all(); n = len(a_['files']); rng = np.random.default_rng(1); D = []
    for _ in range(300):
        ix = rng.integers(0, n, n); ma = lesion_metrics(a_, ix, res['v5 ensemble (previous)']['thr'])['mean']; mb = lesion_metrics(b_, ix, res['B3 ensemble (final)']['thr'])['mean']; D.append({k: mb[k] - ma[k] for k in ma})
    full_a, full_b = res['v5 ensemble (previous)']['test']['mean'], res['B3 ensemble (final)']['test']['mean']
    paired = {k: [float(full_b[k] - full_a[k]), float(np.percentile([d[k] for d in D], 2.5)), float(np.percentile([d[k] for d in D], 97.5))] for k in ('aupr', 'auc', 'dice', 'iou', 'sens', 'prec', 'img_dice', 'dice_vt', 'iou_vt')}
    for r in res.values(): r.pop('thr')
    out = dict(models=res, paired_final_minus_v5=paired); json.dump(out, open(f'{R}/metrics_b.json', 'w'), indent=1)
    L = ['Stage B extra metrics, DDR test (225 images, native resolution). Dice/IoU/sens/prec pooled at threshold 0.5; *_vt at the threshold chosen on validation.', '']
    for lab, r in res.items():
        L.append(f"{lab} (validation thresholds {', '.join(f'{t:.3f}' for t in r['threshold_from_valid'])})")
        for nm in CL + ['mean']:
            m = r['test'][nm]; L.append(f"  {nm:4s} AUPR {100*m['aupr']:5.1f}  AUC {100*m['auc']:5.1f}  Dice {100*m['dice']:5.1f}  IoU {100*m['iou']:5.1f}  Sens {100*m['sens']:5.1f}  Prec {100*m['prec']:5.1f}  imgDice {100*m['img_dice']:5.1f}  | val-thr Dice {100*m['dice_vt']:5.1f} IoU {100*m['iou_vt']:5.1f}")
        L.append('  CI(mean): ' + '  '.join(f"{k} [{100*v[0]:.1f}, {100*v[1]:.1f}]" for k, v in r['ci'].items()))
    L += ['', 'Paired (B3 final - v5), mean over lesions, points: ' + '  '.join(f"{k} {100*v[0]:+.1f} [{100*v[1]:+.1f}, {100*v[2]:+.1f}]" for k, v in paired.items())]
    open(f'{R}/metrics_b.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
