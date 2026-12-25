"""REV P2 2x2 tower ablation + IDRiD official control (protocol_log 2026-12-23). usage: <worker> <n_workers>"""
import os, sys, subprocess, time
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; C7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'
PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'
while os.path.exists(f'{N}/P2_STOP'): time.sleep(600)   # user 25 Dec: P2 paused until the thesis is done; delete P2_STOP to resume
ARMS = {'ctl': ('0', '0'), 'pt': ('0.5', '0'), 'sh': ('0', '0.5')}
J = []
for a, (pw, lw) in ARMS.items():
    for k in range(5):
        J.append((f'rev2{a}_f{k}_s0', ['--cache', f'{N}/derived/idrid_cv/f{k}/s04', '--native', f'{N}/derived/idrid_cv/f{k}/nat', '--epochs', '30', '--repeat', '20', '--lr', '6e-5', '--seed', '0', '--pbr_w', pw, '--lg_w', lw]))
    for s in range(3):
        J.append((f'rev2ddr{a}_s{s}', ['--cache', f'{V6}/cache/ddr_seg_s0.58', '--native', f'{V6}/cache/ddr_seg_s1.0', '--epochs', '30', '--repeat', '3', '--lr', '6e-5', '--seed', str(s), '--partial', '--pbr_w', pw, '--lg_w', lw]))
for s in range(3):
    J.append((f'rev2offctl_s{s}', ['--cache', f'{C7}/idrid_only04', '--native', f'{C7}/idrid_only_native', '--epochs', '30', '--repeat', '20', '--lr', '6e-5', '--seed', str(s), '--pbr_w', '0', '--lg_w', '0']))
w, W = int(sys.argv[1]), int(sys.argv[2])
for j, (tag, args) in enumerate(J):
    if j % W != w: continue
    o = f'{N}/runs/{tag}'
    for t in range(3):
        if os.path.exists(f'{o}/DONE'): break
        r = subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=8G', '-p', 'MemorySwapMax=0', PY, 'train_sa.py', '--out', o] + args,
                           cwd=f'{N}/code/stage_b', stdout=open(f'{o}.log', 'a'), stderr=subprocess.STDOUT)
        if r.returncode == 0 and os.path.exists(f'{o}/latest.pt'): open(f'{o}/DONE', 'w').close()
        if not os.path.exists(f'{o}/DONE'): time.sleep(120)
print('REVP2TRAINDONE', w)
