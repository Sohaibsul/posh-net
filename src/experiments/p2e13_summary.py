"""P2-E13 summary: per-lesion selection on validation (native AUPR), then test once; secondary 512x512 (DDFU protocol)."""
import json, numpy as np
import summarize_all as S
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; L = ['MA', 'HE', 'EX', 'SE']
V = np.load(f'{N}/results/p2e13/hist_val.npz'); T = np.load(f'{N}/results/p2e13/hist_test.npz'); C = list(V['cands']); P = list(V['prot'])
ap = lambda H, p, j, c: S.ap(H[:, p, j, c, 0].sum(0), H[:, p, j, c, 1].sum(0)); res = {}; W = S.boot_idx(T['hist'].shape[0])
print('validation (native):'); [print(' ', L[c], ' '.join(f'{C[j]} {ap(V["hist"],0,j,c)*100:.1f}' for j in range(len(C)))) for c in range(4)]
for c in range(4):
    j = int(np.argmax([ap(V['hist'], 0, j, c) for j in range(len(C))])); res[L[c]] = dict(chosen=C[j])
    a, b, d, ci = S.paired(T['hist'][:, 0, 0, c], T['hist'][:, 0, j, c], W)
    res[L[c]].update(test_F=a, test_chosen=b, diff=d, ci=list(ci), test_512=[ap(T['hist'], p, j, c) for p in (1, 2)], test_F_512=[ap(T['hist'], p, 0, c) for p in (1, 2)])
    print(f"{L[c]}: chosen {C[j]} | test native F {a*100:.1f} -> {b*100:.1f} ({d*100:+.1f} [{ci[0]*100:+.1f},{ci[1]*100:+.1f}]) | 512 nearest/any: F {res[L[c]]['test_F_512'][0]*100:.1f}/{res[L[c]]['test_F_512'][1]*100:.1f} chosen {res[L[c]]['test_512'][0]*100:.1f}/{res[L[c]]['test_512'][1]*100:.1f}")
print('all candidates on test (native):'); [print(' ', L[c], ' '.join(f'{C[j]} {ap(T["hist"],0,j,c)*100:.1f}' for j in range(len(C)))) for c in range(4)]
json.dump(res, open(f'{N}/results/P2-E13_summary.json', 'w'), indent=1, default=float)
