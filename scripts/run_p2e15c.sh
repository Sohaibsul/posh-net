#!/bin/bash
# P2-E15c (protocol_log 2026-11-30): seeds 1-2 of the DDR PoSh-Net variant picked on DDR validation (p2e15c_pick.py), same args as its
# seed 0; then the 3-seed ensemble on the DDR test (and the 1-seed arms for reference).
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until grep -q P2E15DONE $N/logs/p2e15.log 2>/dev/null; do sleep 300; done
read V X <<< "$($PY p2e15c_pick.py 2>> $N/logs/p2e15c.log)"
echo "start $(date) picked $V | $X" >> $N/logs/p2e15c.log; echo $V > $N/results/sa/P2E15C_PICK.txt
for s in 1 2; do o=$N/runs/${V}_s$s
  retry $o $PY train_sa.py --out $o $X --seed $s >> $o.log 2>&1
done
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset ddr --seed 0 --ckpt latest.pt --arms ${V}@3 --out $N/results/sa >> $N/logs/p2e15c.log 2>&1
echo P2E15CDONE >> $N/logs/p2e15c.log
