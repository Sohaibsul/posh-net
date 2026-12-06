#!/usr/bin/bash
# P2-E20f (protocol_log 2026-12-03 ~11:55): DDFU fix128 / dbl128 on DDR, seeds 0-2, then s012 ensembles + bootstrap. After P2-E20e.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
LOCK=$N/logs/.p2e20e.lock
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
echo "wait for P2-E20e $(date)"; while systemctl --user is-active -q cuanet-p2e20e; do sleep 300; done
grab() { exec 9>$LOCK; flock 9; until [ $(free_mb) -ge $1 ]; do sleep 120; done; }
rel() { flock -u 9; exec 9>&-; }
for ar in fix128 dbl128; do   # smoke test
  grab 10000; $PY train_ddfu.py --ds ddr --seed 0 --arch $ar --smoke --epoch_size 20 --max_epochs 1 9>&- && \
  $PY eval_ddfu.py --ds ddr --seeds 0 --arch $ar --run_suffix _smoke --split test --limit 2 9>&- || { rel; echo "SMOKE_FAILED $ar"; exit 1; }
  rel; rm -rf $N/runs/ddfu_ddr_s0_${ar}_smoke; rm -f $N/results/ddfu/hist_ddr_s0_${ar}_smoke_test_lim.npz; echo "SMOKE_OK $ar"
done
for j in "fix128 0 7600" "dbl128 0 10000" "fix128 1 7600" "dbl128 1 10000" "fix128 2 7600" "dbl128 2 10000"; do set -- $j; k=0
  until [ $k -ge 20 ]; do
    grab $3; echo "start ddr $1 s$2 try $k $(date) free $(free_mb) MB"
    $PY train_ddfu.py --ds ddr --seed $2 --arch $1 9>&- > $N/logs/p2e20f_ddr_$1_s$2.log 2>&1 & pid=$!; sleep 240; rel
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
