"""P2-E15c (protocol_log 2026-11-30): pick ONE DDR PoSh-Net variant for seeds 1-2 = highest mean epoch-30 DDR-validation AUPR (w 0.5) over
the four lesions among ddrsa / ddrsama / ddrsamahr (ties -> earlier). Prints '<variant> <train_sa args of seed 0 except out/seed>'."""
import json, sys
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; J = 2   # WS = (0, .25, .5, .75, 1)
best = None
for v in ('ddrsa', 'ddrsama', 'ddrsamahr'):
    try: h = json.load(open(f'{N}/runs/{v}_s0/history.json'))[-1]
    except FileNotFoundError: continue
    if 'val_aupr' not in h: continue
    m = sum(h['val_aupr'][c][J] for c in range(4)) / 4
    print(f'# {v} epoch {h["epoch"]} val mean {100 * m:.2f} per lesion ' + '/'.join(f"{100 * h['val_aupr'][c][J]:.1f}" for c in range(4)), file=sys.stderr)
    if h['epoch'] == 30 and (best is None or m > best[1]): best = (v, m)
a = json.load(open(f'{N}/runs/{best[0]}_s0/args.json'))
x = f"--cache {a['cache']} --native {a['native']} --epochs 30 --repeat {a['repeat']} --lr {a['lr']}" + (f" --partial --pl_ch {a.get('pl_ch', '0,3')}" if a['partial'] else '')
print(best[0], x)
