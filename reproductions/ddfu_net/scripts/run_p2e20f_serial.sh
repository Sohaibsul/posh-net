#!/usr/bin/bash
# P2-E20f, 5 Dec ~19:00 (user request): back to ONE job at a time, as before. Replaces run_p2e20f_par.sh (two workers, ~18:00), because the asl server is gone after the reboot and
# ~9.5 GB is free next to dbl128 s1. Same commands, thresholds and outputs as run_p2e20f(_resume).sh; only the scheduling changes.
#   worker A: dbl128 s1 (the running process is left alone; when it exits, train_ddfu is called again: its resume guard returns at once
#             if the run finished, or resumes from latest.pt if it did not), eval; then dbl128 s2, eval
#   worker B: fix128 s2, eval
# then the s012 ensembles + bootstrap for both archs. Memory checks share the flock, as in P2-E20e.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
LOCK=$N/logs/.p2e20e.lock
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
grab() { exec 9>$LOCK; flock 9; until [ $(free_mb) -ge $1 ]; do sleep 120; done; }
rel() { flock -u 9; exec 9>&-; }
job() {   # arch seed MB
  local k=0
  until [ $k -ge 20 ]; do
    grab $3; echo "start ddr $1 s$2 try $k $(date) free $(free_mb) MB"
    $PY train_ddfu.py --ds ddr --seed $2 --arch $1 9>&- >> $N/logs/p2e20f_ddr_$1_s$2.log 2>&1 & local pid=$!; sleep 240; rel
    wait $pid && break; k=$((k + 1)); echo "TRY_FAILED ddr $1 s$2 $k $(date)"; sleep 600
  done
  [ $k -ge 20 ] && { echo "GAVE_UP ddr $1 s$2"; return 1; }
  local ok=1; for sp in valid test; do grab 4000; $PY eval_ddfu.py --ds ddr --seeds $2 --arch $1 --split $sp 9>&- >> $N/logs/p2e20f_eval.log 2>&1 || ok=0; rel; done
  [ $ok = 1 ] && $PY ddfu_summary.py ddr s$2_$1 >> $N/logs/p2e20f_eval.log 2>&1 && echo "P2E20F_ddr_$1_s$2 $(date)" || echo "FAILED eval ddr $1 s$2"
}
echo "SERIAL start $(date)"
while pgrep -f 'train_ddfu.py --ds ddr --seed 1 --arch dbl128' > /dev/null; do sleep 60; done
echo "dbl128 s1 process ended $(date)"
job dbl128 1 10000   # finished run: resume guard returns at once, then eval; unfinished: resumes from latest.pt
job fix128 2 7600    # resumes from latest.pt (epoch 0, saved 18:37)
job dbl128 2 10000
for ar in fix128 dbl128; do ok=1
  for sp in valid test; do grab 4000; $PY eval_ddfu.py --ds ddr --seeds 0 1 2 --arch $ar --split $sp 9>&- >> $N/logs/p2e20f_eval.log 2>&1 || ok=0; rel; done
  [ $ok = 1 ] && $PY ddfu_summary.py ddr s012_$ar >> $N/logs/p2e20f_eval.log 2>&1 && $PY p2e20_boot.py ddr s012_$ar >> $N/logs/p2e20f_eval.log 2>&1 \
    && echo "P2E20F_ens_ddr_$ar $(date)" || echo "FAILED ens ddr $ar"
done
echo "P2E20FDONE $(date)"
