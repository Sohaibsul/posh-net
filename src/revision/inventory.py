"""REV-P2 preflight inventory: every runs/<tag> with args.json -> training key (sha1 of the training-relevant args + training-script name),
status (DONE / epochs logged / running), timings from history.json. Writes logs/historical_runs.csv (used by experiment_registry.csv)."""
import os, json, hashlib, csv, glob, subprocess, time
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'
SKIP = {'out', 'workers', 'val_every', 'val_limit', 'max_steps'}
def tkey(a, script):
    d = {k: v for k, v in sorted(a.items()) if k not in SKIP}; d['_script'] = script
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]
ps = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
rows = []
for d in sorted(glob.glob(f'{N}/runs/*/')):
    tag = os.path.basename(d.rstrip('/')); ap = f'{d}args.json'
    if not os.path.exists(ap): continue
    a = json.load(open(ap)); a = a.get('args', a)
    script = 'train_sa_rev.py' if tag.startswith('rev3') else ('train_sa.py' if ('lg_w' in a and 'pbr_w' in a) else 'other')
    h = []; hp = f'{d}history.json'
    if os.path.exists(hp):
        try:
            h = json.load(open(hp)); h = h if isinstance(h, list) else h.get('hist', [])
        except Exception: h = []
    secs = [e.get('train_sec', 0) for e in h if isinstance(e, dict)]
    st = 'DONE' if os.path.exists(f'{d}DONE') else ('RUNNING' if f'--out {d.rstrip("/")}' in ps else ('PARTIAL' if h else 'EMPTY'))
    ck = f'{d}latest.pt'
    rows.append(dict(run_id=tag, status=st, training_key=tkey(a, script), script=script, epochs_logged=len(h), epochs_target=a.get('epochs', ''), train_hours=round(sum(secs) / 3600, 3),
                     sec_per_epoch=round(sum(secs) / max(len(secs), 1), 1), seed=a.get('seed', ''), cache=os.path.basename(str(a.get('cache', ''))), partial=a.get('partial', ''),
                     pbr_w=a.get('pbr_w', ''), lg_w=a.get('lg_w', ''), pix2_w=a.get('pix2_w', ''), no_detach=a.get('no_detach', ''), mask_aux=a.get('mask_aux', ''),
                     trunc=a.get('trunc', ''), ma_sampler=a.get('ma_sampler', ''), se_focus=a.get('se_focus', ''), repeat=a.get('repeat', ''),
                     latest_ckpt=ck if os.path.exists(ck) else '', latest_mtime=time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(ck))) if os.path.exists(ck) else ''))
with open(f'{R}/logs/historical_runs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), 'runs with args.json;', Counter(r['status'] for r in rows))
for r in rows:
    if r['run_id'].startswith(('rev2', 'rev3', 'sa_f', 'saoff', 'ddrsa_', 'ddrctrl', 'ddrfull', 'ddrpl_', 'saoffse')): pass
keys = Counter(r['training_key'] for r in rows if r['status'] == 'DONE'); print('duplicate training keys among DONE:', [k for k, v in keys.items() if v > 1][:10])
