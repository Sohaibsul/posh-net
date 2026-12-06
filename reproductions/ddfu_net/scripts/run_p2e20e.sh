#!/usr/bin/bash
# P2-E20e (protocol_log 2026-12-03 ~11:35): seeds 1, 2 of the DDFU variants idrid_rs (main arch), fix128, dbl128; then per-seed and
# s012 ensemble eval (valid + test), summaries and the pre-registered bootstrap. Two workers on the shared GPU; the memory check + start
# is serialised by a lock (held 4 min after a start so the new run has allocated before the other worker checks). Crash -> resume.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
LOCK=$N/logs/.p2e20e.lock
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
ARCHARG() { [ $1 = main ] && echo "" || echo "--arch $1"; }
train() {   # ds arch seed MB  (seen peaks: main 5.9G, fix128 5.1G, dbl128 7.8G torch-allocated; MB adds context + margin)
  local k=0
  until [ $k -ge 20 ]; do
    exec 9>$LOCK; flock 9
    until [ $(free_mb) -ge $4 ]; do sleep 120; done
    echo "start $1 $2 s$3 try $k $(date) free $(free_mb) MB"
    $PY train_ddfu.py --ds $1 --seed $3 $(ARCHARG $2) 9>&- > $N/logs/p2e20e_$1_$2_s$3.log 2>&1 &
    local pid=$!; sleep 240; flock -u 9; exec 9>&-
    wait $pid && { echo "TRAINED $1 $2 s$3 $(date)"; return 0; }
    k=$((k + 1)); echo "TRY_FAILED $1 $2 s$3 $k $(date)"; sleep 600
  done
  echo "GAVE_UP $1 $2 s$3"; return 1
}
evalrun() {   # ds arch seeds...
  local ds=$1 ar=$2; shift 2
  for sp in valid test; do
    exec 9>$LOCK; flock 9; until [ $(free_mb) -ge 4000 ]; do sleep 120; done
    $PY eval_ddfu.py --ds $ds --seeds $@ $(ARCHARG $ar) --split $sp 9>&- >> $N/logs/p2e20e_eval.log 2>&1 &
    local pid=$!; sleep 60; flock -u 9; exec 9>&-; wait $pid || { echo "EVAL_FAILED $ds $ar $@ $sp"; return 1; }
  done
}
tagof() { [ $1 = main ] && echo "s$2" || echo "s$2_$1"; }
worker() {   # list of "ds arch seed MB"
  for j in "$@"; do set -- $j; train $1 $2 $3 $4 && evalrun $1 $2 $3 && $PY ddfu_summary.py $1 $(tagof $2 $3) >> $N/logs/p2e20e_eval.log 2>&1 \
    && echo "P2E20E_$1_$2_s$3 $(date)" || echo "FAILED $1 $2 s$3"; done
}
echo "P2-E20e start $(date)"
worker "idrid_rs main 1 7600" "idrid_rs main 2 7600" "idrid dbl128 1 10000" > >(sed 's/^/[A] /') &
sleep 30
worker "idrid fix128 1 7000" "idrid fix128 2 7000" "idrid dbl128 2 10000" > >(sed 's/^/[B] /') &
wait
for v in "idrid_rs main" "idrid fix128" "idrid dbl128"; do set -- $v
  evalrun $1 $2 0 1 2 && $PY ddfu_summary.py $1 $(tagof $2 012) >> $N/logs/p2e20e_eval.log 2>&1 \
    && $PY p2e20_boot.py $1 $(tagof $2 012) >> $N/logs/p2e20e_eval.log 2>&1 && echo "P2E20E_ens_$1_$2 $(date)" || echo "FAILED ens $1 $2"
done
echo "P2E20EDONE $(date)"
