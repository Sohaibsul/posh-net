#!/bin/bash
# P2-E14b (protocol_log 2026-11-30): IDRiD official-split fine-tune from ddrsama_s0 (DDR PoSh-Net, partial-label on MA only), seeds 0-2.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; D=$N/derived/idrid_off; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until [ -f $N/runs/ddrsama_s0/DONE ]; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e14b.log
for s in 0 1 2; do o=$N/runs/saoffddr2_s$s
  retry $o $PY train_sa.py --out $o --cache $D/s04 --native $D/native --init $N/runs/ddrsama_s0/latest.pt --epochs 30 --repeat 20 --lr 6e-5 --seed $s >> $o.log 2>&1
done
echo P2E14BTRAINED >> $N/logs/p2e14b.log
