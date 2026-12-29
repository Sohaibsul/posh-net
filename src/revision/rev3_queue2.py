"""REV-P2 queue part 2 (Addendum 1). Same claim/lock/memory rules as rev3_queue.py; the job list is re-read from logs/jobs_extra.json before
every job so later additions are picked up. usage: rev3_queue2.py <worker>"""
import os, sys, json, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev3_queue import N, R, PY, COMMON, free_gb, log
w = int(sys.argv[1])
while True:
    J = json.load(open(sys.argv[2] if len(sys.argv) > 2 else f'{R}/logs/jobs_extra.json')); todo = [j for j in J if not os.path.exists(f"{N}/runs/{j['tag']}/DONE") and not os.path.exists(f"{R}/logs/claims/{j['tag']}")]
    if not todo: break
    j = todo[0]; tag = j['tag']; o = f'{N}/runs/{tag}'
    try: os.makedirs(f'{R}/logs/claims/{tag}')
    except FileExistsError: continue
    log(tag, 'claimed', f'q2worker{w}')
    for t in range(3):
        while free_gb() < 7.0: time.sleep(60)
        log(tag, 'start', f'attempt{t+1}')
        r = subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=8G', '-p', 'MemorySwapMax=0', PY, 'train_sa_rev.py', '--out', o] + j['args'] + COMMON,
                           cwd=f'{R}/code', stdout=open(f'{o}.log', 'a'), stderr=subprocess.STDOUT)
        if r.returncode == 0 and os.path.exists(f'{o}/DONE'): log(tag, 'done', f'attempt{t+1}'); break
        log(tag, 'failed', f'rc{r.returncode}'); time.sleep(180)
log('q2worker', 'finished', f'q2worker{w}'); print('REV3Q2DONE', w)
