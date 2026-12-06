#!/usr/bin/bash
# P2-E20f resume after the 5 Dec reboot (training stopped ~07:15, machine back 16:35). Same commands as run_p2e20f.sh for the jobs
# not finished yet: dbl128 s1 (resumes from latest.pt, epoch 21), fix128 s2, dbl128 s2, then s012 ensembles + bootstrap.
# Only change: training logs are appended (>>), so the dbl128 s1 log keeps its first 22 epochs.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
LOCK=$N/logs/.p2e20e.lock
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
grab() { exec 9>$LOCK; flock 9; until [ $(free_mb) -ge $1 ]; do sleep 120; done; }
rel() { flock -u 9; exec 9>&-; }
echo "RESUME after reboot $(date)"
for j in "dbl128 1 10000" "fix128 2 7600" "dbl128 2 10000"; do set -- $j; k=0
  until [ $k -ge 20 ]; do
    grab $3; echo "start ddr $1 s$2 try $k $(date) free $(free_mb) MB"
    $PY train_ddfu.py --ds ddr --seed $2 --arch $1 9>&- >> $N/logs/p2e20f_ddr_$1_s$2.log 2>&1 & pid=$!; sleep 240; rel
    wait $pid && break; k=$((k + 1)); echo "TRY_FAILED ddr $1 s$2 $k $(date)"; sleep 600
  done
  [ $k -ge 20 ] && { echo "GAVE_UP ddr $1 s$2"; continue; }
  ok=1; for sp in valid test; do grab 4000; $PY eval_ddfu.py --ds ddr --seeds $2 --arch $1 --split $sp 9>&- >> $N/logs/p2e20f_eval.log 2>&1 || ok=0; rel; done
  [ $ok = 1 ] && $PY ddfu_summary.py ddr s$2_$1 >> $N/logs/p2e20f_eval.log 2>&1 && echo "P2E20F_ddr_$1_s$2 $(date)" || echo "FAILED eval ddr $1 s$2"
done
for ar in fix128 dbl128; do ok=1
  for sp in valid test; do grab 4000; $PY eval_ddfu.py --ds ddr --seeds 0 1 2 --arch $ar --split $sp 9>&- >> $N/logs/p2e20f_eval.log 2>&1 || ok=0; rel; done
  [ $ok = 1 ] && $PY ddfu_summary.py ddr s012_$ar >> $N/logs/p2e20f_eval.log 2>&1 && $PY p2e20_boot.py ddr s012_$ar >> $N/logs/p2e20f_eval.log 2>&1 \
    && echo "P2E20F_ens_ddr_$ar $(date)" || echo "FAILED ens ddr $ar"
done
echo "P2E20FDONE $(date)"
