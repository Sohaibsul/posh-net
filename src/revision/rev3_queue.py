"""REV-P2 technical revision GPU queue (PREREGISTRATION.md, 26 Dec 2026). usage: rev3_queue.py <worker> <n_workers>
Each job is claimed once (atomic mkdir lock); a job with DONE is skipped; waits for >= 7 GB free GPU memory; 8 GB RAM cap; 3 attempts.
Status is appended to revision_p2_1226/logs/queue_status.csv."""
import os, sys, subprocess, time, json
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; C7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'
PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'
CV = lambda k: ['--cache', f'{N}/derived/idrid_cv/f{k}/s04', '--native', f'{N}/derived/idrid_cv/f{k}/nat', '--repeat', '20']
DDR = ['--cache', f'{V6}/cache/ddr_seg_s0.58', '--native', f'{V6}/cache/ddr_seg_s1.0', '--repeat', '3', '--partial']
OFF = ['--cache', f'{C7}/idrid_only04', '--native', f'{C7}/idrid_only_native', '--repeat', '20']
J = []   # priority order
J += [(f'rev3pix2_f{k}_s0', CV(k) + ['--seed', '0', '--pbr_w', '0', '--lg_w', '0', '--pix2_w', '0.5'], 'PIX2', 'C06') for k in range(5)]
J += [(f'rev3ddrpix2_s{s}', DDR + ['--seed', str(s), '--pbr_w', '0', '--lg_w', '0', '--pix2_w', '0.5'], 'PIX2', 'C06') for s in range(3)]
J += [(f'rev3nd_f{k}_s0', CV(k) + ['--seed', '0', '--no_detach'], 'ND', 'C15') for k in range(5)]
J += [(f'rev3ddrnd_s{s}', DDR + ['--seed', str(s), '--no_detach'], 'ND', 'C15') for s in range(3)]
for arm, pw, lw in (('both', '0.5', '0.5'), ('pt', '0.5', '0'), ('sh', '0', '0.5')):
    J += [(f'rev3ddrmaux{arm}_s{s}', DDR + ['--seed', str(s), '--mask_aux', '--pbr_w', pw, '--lg_w', lw], 'MAUX', 'C01;C11') for s in range(3)]
J += [('rev3offtr16_s0', OFF + ['--seed', '0', '--trunc', '16'], 'TR', 'C15'), ('rev3offtr64_s0', OFF + ['--seed', '0', '--trunc', '64'], 'TR', 'C15')]
J += [('rev3offcomp_s0', OFF + ['--seed', '0', '--ma_sampler', 'component'], 'E2', 'C10;C16'), ('rev3offcompctl_s0', OFF + ['--seed', '0', '--ma_sampler', 'component', '--pbr_w', '0', '--lg_w', '0'], 'E2', 'C10;C16'),
      ('rev3ddrcomp_s0', DDR + ['--seed', '0', '--ma_sampler', 'component'], 'E2', 'C10;C16')]
COMMON = ['--epochs', '30', '--lr', '6e-5']
def free_gb():
    o = subprocess.run(['nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split(',')
    return (float(o[0]) - float(o[1])) / 1024
def log(*x):
    open(f'{R}/logs/queue_status.csv', 'a').write(','.join(str(v) for v in (time.strftime('%Y-%m-%d %H:%M:%S'),) + x) + '\n')
if __name__ == '__main__':
    if sys.argv[1] == 'list': json.dump([dict(tag=t, args=a + COMMON, study=g, comments=c) for t, a, g, c in J], open(f'{R}/logs/jobs.json', 'w'), indent=1); sys.exit()
    w, W = int(sys.argv[1]), int(sys.argv[2])
    for tag, args, study, com in J:
        o = f'{N}/runs/{tag}'
        if os.path.exists(f'{o}/DONE'): continue
        try: os.makedirs(f'{R}/logs/claims/{tag}')
        except FileExistsError: continue
        log(tag, 'claimed', f'worker{w}')
        for t in range(3):
            while free_gb() < 7.0: time.sleep(60)
            log(tag, 'start', f'attempt{t+1}')
            r = subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=8G', '-p', 'MemorySwapMax=0', PY, 'train_sa_rev.py', '--out', o] + args + COMMON,
                               cwd=f'{R}/code', stdout=open(f'{o}.log', 'a'), stderr=subprocess.STDOUT)
            if r.returncode == 0 and os.path.exists(f'{o}/DONE'): log(tag, 'done', f'attempt{t+1}'); break
            log(tag, 'failed', f'rc{r.returncode}'); time.sleep(180)
    log('worker', 'finished', f'worker{w}'); print('REV3QUEUEDONE', w)
