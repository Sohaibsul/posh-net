#!/bin/bash
# P2-E16 (protocol_log 2026-11-30): PoSh-Net on the IDRiD official split with 30% SE-centred crops (saoff recipe otherwise), seeds 0-2;
# then the official-test eval of all PoSh variants (after P2-E14 and P2-E14b have trained) and the selection summary.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; D=$N/derived/idrid_off; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until grep -q P2E14DONE $N/logs/p2e14.log 2>/dev/null; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e16.log
for s in 0 1 2; do o=$N/runs/saoffse_s$s
  retry $o $PY train_sa.py --out $o --cache $D/s04 --native $D/native --epochs 30 --repeat 20 --lr 6e-5 --seed $s --se_focus 0.3 >> $o.log 2>&1
done
until grep -q P2E14BTRAINED $N/logs/p2e14b.log 2>/dev/null; do sleep 300; done
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset idridoff --ckpt latest.pt --arms pbroff,saoff,saoffddr,saoffddr2,saoffse --out $N/results/off >> $N/logs/p2e16.log 2>&1
until grep -q P2E15DONE $N/logs/p2e15.log 2>/dev/null; do sleep 300; done
$PY p2e15_summary.py >> $N/logs/p2e16.log 2>&1
echo P2E16DONE >> $N/logs/p2e16.log
