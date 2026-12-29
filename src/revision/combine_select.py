"""REV-P2 point 7 (Addendum 1 + 3 rule): validation-only screening of the individual development variants and construction of ONE combination
run per dataset. Validation AP = final-epoch (30) training-time validation (history.json), w 0.5 (for L1 'nose' the SE score uses w 0 = segmentation
only, because the SE render is switched off). Pass rule: target lesion >= +1.0 point vs E0 (same seed) and no other lesion drops > 1.0 point.
Conflicts (same factor) resolved by the pre-specified order E2/E4 > E3 > E1 > E7 > L1 > L2 > L3, then by the larger target gain. Writes
results/screen_<p>.json; if >= 2 variants pass, appends rev3<p>combo_s0 to logs/jobs_extra.json (queue part 2 picks it up). Prints decisions."""
import json, os, sys
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R = f'{N}/revision_p2_1226'; LES = ['MA', 'HE', 'EX', 'SE']
V = {   # variant -> (run tag pattern, target lesion, factor group, args delta)
    'E1a': ('rev3{p}fov_s0', 'MA', 'cache', ['FOV']), 'E1b': ('rev3{p}clahe_s0', 'MA', 'cache', ['CLAHE']), 'E2': ('rev3{p}comp_s0', 'MA', 'sampler', ['--ma_sampler', 'component']),
    'E3': ('rev3{p}hi_s0', 'MA', 'cache', ['HI']), 'E4': ('rev3{p}hicomp_s0', 'MA', 'cache+sampler', ['HI', '--ma_sampler', 'component']), 'E7': ('rev3{p}hf_s0', 'MA', 'hf', ['--hf', 'haar']),
    'L1': ('rev3{p}nose_s0', 'SE', 'se', ['--no_se_shape']), 'L1f': ('rev3{p}sefocus_s0', 'SE', 'se', ['--se_focus', '0.3']), 'L2': ('rev3{p}exb_s0', 'EX', 'ex', ['--ex_boundary', '2']),
    'L3': ('rev3{p}hes_s0', 'HE', 'he', ['--he_sampler', 'size'])}
ORDER = ['E4', 'E2', 'E3', 'E1b', 'E1a', 'E7', 'L1', 'L1f', 'L2', 'L3']
def val(run, nose=False):
    h = json.load(open(f'{N}/runs/{run}/history.json')); e = [x for x in h if 'val_aupr' in x][-1]; assert e['epoch'] == 30
    return [100 * e['val_aupr'][c][0 if (nose and c == 3) else 2] for c in range(4)]
def main(p):
    e0 = {'off': 'saoff_s0', 'ddr': 'ddrsa_s0'}[p]; base = val(e0); res = {'E0': dict(run=e0, val=base)}; passed = []
    for k, (pat, tgt, grp, delta) in V.items():
        run = pat.format(p=p)
        if p == 'off' and k == 'L1f': run = 'saoffse_s0'
        if not os.path.exists(f'{N}/runs/{run}/DONE'): res[k] = dict(run=run, status='not finished'); continue
        v = val(run, nose=(k == 'L1')); d = [v[c] - base[c] for c in range(4)]; t = LES.index(tgt)
        ok = d[t] >= 1.0 and all(d[c] >= -1.0 for c in range(4) if c != t); res[k] = dict(run=run, val=v, delta=d, target=tgt, passed=ok)
        if ok: passed.append(k)
    chosen, groups = [], set()
    for k in sorted(passed, key=lambda k: (ORDER.index(k), -res[k]['delta'][LES.index(res[k]['target'])])):
        g = set(V[k][2].split('+'))
        if g & groups: continue
        chosen.append(k); groups |= g
    res['passed'] = passed; res['combination'] = chosen
    json.dump(res, open(f'{R}/results/screen_{p}.json', 'w'), indent=1); print(p, 'passed', passed, 'combination', chosen)
    if len(chosen) >= 1:   # 2+ -> one combination run (seed 0, screened again later); exactly 1 -> that variant is confirmed directly with seeds 1, 2 (5C)
        J = json.load(open(f'{R}/logs/jobs_extra.json')); tag = f'rev3{p}combo_s0' if len(chosen) >= 2 else f'rev3{p}sel_s1'
        if any(j['tag'] == tag for j in J): print('combination already queued'); return
        C7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache'; CC = f'{R}/cache'
        deltas = sum((V[k][3] for k in chosen), [])
        if p == 'off':
            cache = f'{C7}/idrid_only055' if 'HI' in deltas else (f'{CC}/idrid_off_clahe' if 'CLAHE' in deltas else (f'{CC}/idrid_off_fov' if 'FOV' in deltas else f'{C7}/idrid_only04'))
            nat = f'{CC}/idrid_off_fov_native' if ('FOV' in deltas or 'CLAHE' in deltas) else f'{C7}/idrid_only_native'; args = ['--cache', cache, '--native', nat, '--repeat', '20', '--seed', '0']
        else:
            cache = f'{CC}/ddr_seg_s0.75' if 'HI' in deltas else (f'{CC}/ddr_clahe' if 'CLAHE' in deltas else (f'{CC}/ddr_fov' if 'FOV' in deltas else f'{V6}/ddr_seg_s0.58'))
            nat = f'{CC}/ddr_fov_native' if ('FOV' in deltas or 'CLAHE' in deltas) else f'{V6}/ddr_seg_s1.0'; args = ['--cache', cache, '--native', nat, '--repeat', '3', '--partial', '--seed', '0']
        args += [x for x in deltas if x not in ('HI', 'FOV', 'CLAHE')]
        if len(chosen) >= 2: J.insert(0, dict(tag=tag, args=args, study='L4 combination', components=chosen))
        else:
            for sd in (1, 2): J.insert(0, dict(tag=f'rev3{p}sel_s{sd}', args=[x if x != '0' or args[i - 1] != '--seed' else str(sd) for i, x in enumerate(args)], study='5C confirmation', components=chosen))
        json.dump(J, open(f'{R}/logs/jobs_extra.json', 'w'), indent=1); print('queued', [j['tag'] for j in J[:2]], args)
if __name__ == '__main__':
    main(sys.argv[1])
