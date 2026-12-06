#!/bin/bash
# P2-E8 lane A (protocol_log 2026-11-25): Experiment B large-lesion SAC-SDR tower, IDRiD CV folds 0-2 x {MA,HE,EX,SE}, seed 0.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until grep -q P2E7BDONE $N/logs/p2e7b.log 2>/dev/null; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e8a.log
for k in 0 1 2; do C=$N/derived/idrid_cv/f$k
  for les in ma he ex se; do o=$N/runs/lg${les}_f${k}_s0
    retry $o $PY train_lg.py --out $o --lg_lesion $les --cache $C/s04 --native $C/nat --epochs 30 --repeat 20 --lr 6e-5 --lg_w 0.5 --seed 0 >> $o.log 2>&1
  done
  until [ $(freegb) -ge 4 ]; do sleep 120; done
  $PY eval_lg.py --dataset idrid --fold $k --seed 0 --ckpt latest.pt --arms ctrl,pbr,pbrhe,pbrex,pbrse,lgma,lghe,lgex,lgse >> $N/logs/p2e8a.log 2>&1
  echo "fold $k done $(date)" >> $N/logs/p2e8a.log
done
echo P2E8ADONE >> $N/logs/p2e8a.log
