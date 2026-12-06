#!/bin/bash
# P2-E12 (protocol_log 2026-11-26): size-aware final model on the IDRiD OFFICIAL split (44 train / 10 valid, as Paper 2), seeds 0-2;
# 3-seed ensemble tested ONCE on the 27 official test images next to the Paper 2 PBR-Net 3-seed ensemble (same eval script).
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; V7=/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until grep -q "fold 4 done" $N/logs/p2e11.log 2>/dev/null; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e12.log
for s in 0 1 2; do o=$N/runs/saoff_s$s
  retry $o $PY train_sa.py --out $o --cache $V7/idrid_only04 --native $V7/idrid_only_native --epochs 30 --repeat 20 --lr 6e-5 --seed $s >> $o.log 2>&1
done
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset idridoff --ckpt latest.pt --arms pbroff,saoff --out $N/results/off >> $N/logs/p2e12.log 2>&1
echo P2E12DONE >> $N/logs/p2e12.log
