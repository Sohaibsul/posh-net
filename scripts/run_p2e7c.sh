#!/bin/bash
# P2-E7c (protocol_log 2026-11-25): single-lesion PBR on DDR (HE/EX/SE), seed 0; eval on final-epoch weights vs ddrfull_s0.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; V6=/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until grep -q P2E4BDONE $N/logs/p2e6.log 2>/dev/null; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e7c.log
for les in he ex se; do o=$N/runs/ddrpbr${les}_s0
  retry $o $PY train_pbr_sel.py --out $o --pbr_lesion $les --cache $V6/cache/ddr_seg_s0.58 --native $V6/cache/ddr_seg_s1.0 --epochs 30 --repeat 3 --lr 6e-5 --pbr_w 0.5 --seed 0 >> $o.log 2>&1
done
until [ $(freegb) -ge 4 ]; do sleep 120; done
[ -f $N/results/pbrsel/hist_ddr_s0_latest.npz ] || $PY eval_pbrsel.py --dataset ddr --seed 0 --ckpt latest.pt --arms ddrfull,ddrpbrhe,ddrpbrex,ddrpbrse >> $N/logs/p2e7c.log 2>&1
echo P2E7CDONE >> $N/logs/p2e7c.log
