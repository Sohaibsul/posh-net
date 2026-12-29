"""REV-P2 dry plan: required configurations x dataset x fold x seed -> reuse / running / new / conditional; GPU-hour estimates from
historical history.json timings (logs/historical_runs.csv, solo-equivalent medians). Writes experiment_registry.csv, gpu_plan.csv."""
import csv, os, time, json
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'
H = {r['run_id']: r for r in csv.DictReader(open(f'{R}/logs/historical_runs.csv'))}
EST = {'cv_both': 1.96, 'cv_ctl': 1.68, 'off_both': 1.52, 'off_ctl': 0.93, 'ddr_both': 1.63, 'ddr_ctl': 1.25, 'cv_unet': 1.5, 'off_hi': 1.75, 'ddr_hi': 1.9}
J = []
def add(job, study, comments, ds, fold, seed, kind, run_id, status=None, est=0.0, note=''):
    st = status or (('REUSE_DONE' if H.get(run_id, {}).get('status') == 'DONE' else ('RUNNING' if H.get(run_id, {}).get('status') == 'RUNNING' else 'NEW')))
    J.append(dict(job_id=job, study=study, comments=comments, dataset=ds, fold=fold, seed=seed, kind=kind, run_id=run_id, status=st,
                  training_key=H.get(run_id, {}).get('training_key', 'planned'), epochs_done=H.get(run_id, {}).get('epochs_logged', 0),
                  est_solo_gpu_h=0.0 if st == 'REUSE_DONE' else est, evidence_path=f'runs/{run_id}' if run_id in H else '', note=note))
# section 4 four-arm (historical, reused)
for a, b in (('ctl', 'Control'), ('pt', 'Point'), ('sh', 'Shape')):
    for k in range(5): add(f'S4-CV-{b}-f{k}', 'four-arm', 'C01;C03;C04', 'IDRiD CV', k, 0, 'train', f'rev2{a}_f{k}_s0')
    for s in range(3): add(f'S4-DDR-{b}-s{s}', 'four-arm', 'C01;C03;C04', 'DDR', '', s, 'train', f'rev2ddr{a}_s{s}')
for k in range(5): add(f'S4-CV-Both-f{k}', 'four-arm', 'C04', 'IDRiD CV', k, 0, 'train', f'sa_f{k}_s0')
for s in range(3):
    add(f'S4-DDR-Both-s{s}', 'four-arm', 'C04', 'DDR', '', s, 'train', f'ddrsa_s{s}'); add(f'S4-OFF-Control-s{s}', 'four-arm', 'C07', 'IDRiD official', '', s, 'train', f'rev2offctl_s{s}')
    add(f'S4-OFF-Both-s{s}', 'four-arm', 'C07;C08', 'IDRiD official', '', s, 'train', f'saoff_s{s}')
    add(f'S4-OFF-SEfocus-s{s}', 'L1 reuse', 'C11', 'IDRiD official', '', s, 'train', f'saoffse_s{s}', note='P2-E16 se_focus 0.3, reused for L1')
for b in ('Point', 'Shape'):
    for s in range(3): add(f'S4-OFF-{b}-s{s}', 'four-arm official (if feasible)', 'C04', 'IDRiD official', '', s, 'train', f'rev3off{ {"Point": "pt", "Shape": "sh"}[b]}_s{s}', est=EST['off_both'])
# new matched controls
for k in range(5):
    add(f'PIX2-CV-f{k}', 'ordinary 2nd head', 'C06', 'IDRiD CV', k, 0, 'train', f'rev3pix2_f{k}_s0', est=EST['cv_both']); add(f'ND-CV-f{k}', 'stop-gradient off', 'C15', 'IDRiD CV', k, 0, 'train', f'rev3nd_f{k}_s0', est=EST['cv_both'])
    for arm in ('Control', 'Both'): add(f'BB-UNetEffB0-{arm}-f{k}', 'second backbone', 'C20', 'IDRiD CV', k, 0, 'train', f'rev3unet{ {"Control": "ctl", "Both": "both"}[arm]}_f{k}_s0', est=EST['cv_unet'], note='U-Net + timm efficientnet_b0.ra_in1k (cached); timing provisional')
for s in range(3):
    add(f'PIX2-DDR-s{s}', 'ordinary 2nd head', 'C06', 'DDR', '', s, 'train', f'rev3ddrpix2_s{s}', est=EST['ddr_both']); add(f'ND-DDR-s{s}', 'stop-gradient off', 'C15', 'DDR', '', s, 'train', f'rev3ddrnd_s{s}', est=EST['ddr_both'])
    for arm in ('both', 'pt', 'sh'): add(f'MAUX-DDR-{arm}-s{s}', 'DDR all-loss masking', 'C01;C11', 'DDR', '', s, 'train', f'rev3ddrmaux{arm}_s{s}', est=EST['ddr_both'])
add('MAUX-DDR-Control', 'DDR all-loss masking', 'C01', 'DDR', '', '0-2', 'train', 'rev2ddrctl_s0', status='REUSE_DONE', note='Control has no auxiliary loss -> identical under both policies')
add('MAUX-DDR-PIX2', 'DDR all-loss masking', 'C06', 'DDR', '', '0-2', 'train', 'rev3ddrpix2_s0', status='REUSE_PLANNED', note='pix2 loss is the masked segmentation loss -> identical under both policies')
for t in (16, 64): add(f'TR{t}-OFF-s0', 'SDF truncation', 'C15', 'IDRiD official', '', 0, 'train', f'rev3offtr{t}_s0', est=EST['off_both'])
for o in ('0.5', '1.0'): add(f'OFFLIM{o}-OFF-s0', 'offset limit', 'C15;C17', 'IDRiD official', '', 0, 'train', f'rev3offlim{o.replace(".", "")}_s0', est=EST['off_both'])
add('INF-offset0-radiusfix', 'inference perturbation', 'C15', 'IDRiD official valid', '', '0-2', 'inference', 'saoff_s0-2', status='INFERENCE_ONLY')
# 5A
for ds, both, ctl, hi in (('IDRiD official', 'off_both', 'off_ctl', 'off_hi'), ('DDR', 'ddr_both', 'ddr_ctl', 'ddr_hi')):
    p = 'off' if ds.startswith('IDRiD') else 'ddr'
    add(f'E0-{p}', 'E0 baseline', 'C10', ds, '', 0, 'train', 'saoff_s0' if p == 'off' else 'ddrsa_s0')
    add(f'E2-{p}-Both', 'E2 component sampler', 'C10;C16', ds, '', 0, 'train', f'rev3{p}comp_s0', est=EST[both]); add(f'E2-{p}-Control', 'E2 component sampler', 'C10', ds, '', 0, 'train', f'rev3{p}compctl_s0', est=EST[ctl])
    add(f'E1a-{p}', 'E1a FOV crop', 'C10', ds, '', 0, 'train', f'rev3{p}fov_s0', est=EST[both], note='needs FOV-cropped cache (CPU prep)')
    add(f'E1b-{p}', 'E1b FOV crop + CLAHE', 'C10', ds, '', 0, 'train', f'rev3{p}clahe_s0', est=EST[both], note='needs CLAHE cache (CPU prep)')
    add(f'E3-{p}', 'E3 higher scale', 'C10', ds, '', 0, 'train', f'rev3{p}hi_s0', est=EST[hi], note='scale 0.55 IDRiD / 0.75 DDR cache (CPU prep)')
    add(f'E4-{p}', 'E4 higher scale + component', 'C10', ds, '', 0, 'train', f'rev3{p}hicomp_s0', est=EST[hi])
    add(f'E7-{p}-HF', 'E7 high-frequency MA path', 'C10', ds, '', 0, 'train', f'rev3{p}hf_s0', est=EST[both]); add(f'E7-{p}-conv', 'E7 matched conv branch', 'C10', ds, '', 0, 'train', f'rev3{p}hfconv_s0', est=EST[both])
    add(f'L1-{p}-noSEshape', 'L1 SE shape off', 'C11', ds, '', 0, 'train', f'rev3{p}nose_s0', est=EST[both])
    if p == 'ddr': add('L1-ddr-SEfocus', 'L1 SE-focused sampling', 'C11', ds, '', 0, 'train', 'rev3ddrsefocus_s0', est=EST[both])
    add(f'L2-{p}-EXboundary', 'L2 EX boundary loss', 'C05', ds, '', 0, 'train', f'rev3{p}exb_s0', est=EST[both]); add(f'L3-{p}-HEsize', 'L3 HE size-stratified sampling', 'C05', ds, '', 0, 'train', f'rev3{p}hes_s0', est=EST[both])
    for k in range(4): add(f'E5-{p}-OOF{k}', 'E5/E6 out-of-fold models (training images only)', 'C10', ds, f'inner{k}', 0, 'train', f'rev3{p}oof{k}_s0', status='CONDITIONAL', est=EST[both])
    add(f'E5-{p}', 'E5 hard negatives', 'C10', ds, '', 0, 'train', f'rev3{p}hneg_s0', status='CONDITIONAL', est=EST[both]); add(f'E6-{p}', 'E6 candidate verifier', 'C10', ds, '', 0, 'train', f'rev3{p}verif_s0', status='CONDITIONAL', est=0.3)
    add(f'L4-{p}-combo', 'L4 joint candidate', 'C05', ds, '', 0, 'train', f'rev3{p}combo_s0', status='CONDITIONAL', est=EST[both])
    for s in (1, 2): add(f'CONF-{p}-s{s}', 'confirmation of selected recipe', 'C19', ds, '', s, 'train', f'rev3{p}sel_s{s}', status='CONDITIONAL', est=EST[both])
for a in ('ctl', 'pt', 'sh', 'both'):
    for k in range(5):
        for s in (1, 2): add(f'CVSEED-{a}-f{k}-s{s}', 'extra CV seeds (where feasible)', 'C19', 'IDRiD CV', k, s, 'train', f'rev3cv{a}_f{k}_s{s}', status='CONDITIONAL', est=EST['cv_both'])
with open(f'{R}/experiment_registry.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(J[0])); w.writeheader(); w.writerows(J)
from collections import Counter, defaultdict
c = Counter(j['status'] for j in J); hrs = defaultdict(float)
for j in J: hrs[j['status']] += j['est_solo_gpu_h']
print(c); print({k: round(v, 1) for k, v in hrs.items()})
with open(f'{R}/gpu_plan.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['status', 'jobs', 'est_solo_gpu_hours'])
    for k in c: w.writerow([k, c[k], round(hrs[k], 1)])
json.dump(dict(counts=c, hours=hrs), open(f'{R}/logs/plan_summary.json', 'w'), default=float, indent=1)
