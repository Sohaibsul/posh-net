"""REV-P2 point 5: (a) every REUSE_DONE registry row has DONE + latest.pt + 30 logged epochs and the arm settings the plan assumes;
(b) no planned new job has the same semantic training configuration as any completed run (defaults filled, script name ignored)."""
import csv, json, os
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'
D = dict(partial=False, pbr_w=0.5, lg_w=0.5, pix2_w=0.0, no_detach=False, mask_aux=False, trunc=32.0, ma_sampler='pixel', se_focus=0.0, off_lim=0.75, no_se_shape=False, ex_boundary=0.0,
         he_sampler='pixel', hf='none', backbone='segformer', epochs=30, lr=6e-5, init='none', pl_ch='0,3', repeat=20, seed=0, patch=512, batch=4, cls_w='3,1.5,1,1', new_lr_mult=10.0)
def sem(a):
    s = {k: a.get(k, v) for k, v in D.items()}
    for k in ('pbr_w', 'lg_w', 'pix2_w', 'trunc', 'se_focus', 'off_lim', 'ex_boundary', 'lr', 'new_lr_mult'): s[k] = float(s[k])
    for k in ('repeat', 'seed', 'epochs', 'patch', 'batch'): s[k] = int(s[k])
    s['cache'] = os.path.normpath(a.get('cache', '')); s['native'] = os.path.normpath(a.get('native', '')); return json.dumps(s, sort_keys=True)
def argv2dict(argv):
    d = {}; i = 0
    while i < len(argv):
        k = argv[i][2:]
        if i + 1 < len(argv) and not argv[i + 1].startswith('--'): d[k] = argv[i + 1]; i += 2
        else: d[k] = True; i += 1
    return d
EXPECT = {'rev2ctl': (0.0, 0.0, False), 'rev2pt': (0.5, 0.0, False), 'rev2sh': (0.0, 0.5, False), 'sa_f': (0.5, 0.5, False), 'rev2ddrctl': (0.0, 0.0, True), 'rev2ddrpt': (0.5, 0.0, True),
          'rev2ddrsh': (0.0, 0.5, True), 'ddrsa_s': (0.5, 0.5, True), 'rev2offctl': (0.0, 0.0, False), 'saoff_s': (0.5, 0.5, False), 'saoffse': (0.5, 0.5, False)}
reg = list(csv.DictReader(open(f'{R}/experiment_registry.csv'))); bad = []; ok = 0
for r in reg:
    if r['status'] != 'REUSE_DONE': continue
    d = f"{N}/runs/{r['run_id']}"; a = json.load(open(f'{d}/args.json')); h = json.load(open(f'{d}/history.json'))
    exp = next((v for k, v in EXPECT.items() if r['run_id'].startswith(k)), None)
    checks = dict(done=os.path.exists(f'{d}/DONE'), ckpt=os.path.exists(f'{d}/latest.pt'), epochs30=len(h) == 30 and int(a.get('epochs', 0)) == 30,
                  arm=exp is None or (float(a['pbr_w']), float(a['lg_w']), bool(a.get('partial'))) == exp)
    if all(checks.values()): ok += 1
    else: bad.append((r['run_id'], checks))
uniq = len({r['run_id'] for r in reg if r['status'] == 'REUSE_DONE'})
print(f'REUSE_DONE rows {sum(r["status"] == "REUSE_DONE" for r in reg)}, distinct runs {uniq}, all checks passed {ok}, failed {bad}')
hist = {}
for d in os.listdir(f'{N}/runs'):
    p = f'{N}/runs/{d}/args.json'
    if os.path.exists(f'{N}/runs/{d}/DONE') and os.path.exists(p):
        a = json.load(open(p)); a = a.get('args', a)
        if 'pbr_w' in a: hist.setdefault(sem(a), []).append(d)
dups = []
for j in json.load(open(f'{R}/logs/jobs.json')) + json.load(open(f'{R}/logs/jobs_extra.json')):
    s = sem(argv2dict(j['args'])); 
    if s in hist and not any(x == j['tag'] for x in hist[s]): dups.append((j['tag'], hist[s]))
print('planned jobs whose configuration matches a completed run:', dups if dups else 'none')
json.dump(dict(reuse_ok=ok, reuse_bad=bad, duplicates=dups), open(f'{R}/results/verify_reuse.json', 'w'), indent=1)
