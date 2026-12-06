#!/bin/bash
# P2-E14 (protocol_log 2026-11-30): DDR-pretrained size-aware model fine-tuned on the IDRiD OFFICIAL split (44 train / 10 valid), seeds 0-2.
# Identical to P2-E12 saoff (train_sa.py, same args) except --init = ddrsa_s0/latest.pt (P2-E11 DDR model, epoch 30, partial-label loss).
# Cache: derived/idrid_off = the v7 idrid_only04 / idrid_only_native split with symlinks re-pointed to the /mnt/cuanet mount (same files).
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; D=$N/derived/idrid_off; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until [ -f $N/runs/ddrsa_s0/DONE ]; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e14.log
for s in 0 1 2; do o=$N/runs/saoffddr_s$s
  retry $o $PY train_sa.py --out $o --cache $D/s04 --native $D/native --init $N/runs/ddrsa_s0/latest.pt --epochs 30 --repeat 20 --lr 6e-5 --seed $s >> $o.log 2>&1
done
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset idridoff --ckpt latest.pt --arms pbroff,saoff,saoffddr --out $N/results/off >> $N/logs/p2e14.log 2>&1
$PY p2e14_summary.py >> $N/logs/p2e14.log 2>&1
echo P2E14DONE >> $N/logs/p2e14.log
