"""P2-E11 rule (protocol_log 2026-11-26): DDR options for the size-aware run from the P2-E10 result. Among ddrpl / ddridr / ddrplidr,
take the arm whose MA annotated-subset difference vs ddrctrl has a 95% CI lower bound > 0, highest difference first; none -> plain.
Prints the extra train_sa.py arguments."""
import json, os
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; p = f'{N}/results/P2-E10_summary.json'; INIT = f'{N}/runs/cv_f0_ctrl_s0/latest.pt'
opt = {'ddrpl': '--partial', 'ddridr': f'--init {INIT}', 'ddrplidr': f'--partial --init {INIT}'}; best = None
if os.path.exists(p):
    R = json.load(open(p))
    for arm in opt:
        r = R.get(f'MA|annotated|{arm}')
        if r and r['ci'][0] > 0 and (best is None or r['diff'] > best[1]): best = (arm, r['diff'])
print(opt[best[0]] if best else '')
