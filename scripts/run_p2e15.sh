#!/bin/bash
# P2-E15 (protocol_log 2026-11-30): PoSh-Net on DDR with the partial-label rule on MA only, at 0.58 and at native scale; then DDR test eval.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; V6=/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
echo "start $(date)" >> $N/logs/p2e15.log
o=$N/runs/ddrsama_s0;   retry $o $PY train_sa.py --out $o --cache $V6/cache/ddr_seg_s0.58 --native $V6/cache/ddr_seg_s1.0 --epochs 30 --repeat 3 --lr 6e-5 --seed 0 --partial --pl_ch 0 >> $o.log 2>&1
o=$N/runs/ddrsamahr_s0; retry $o $PY train_sa.py --out $o --cache $V6/cache/ddr_seg_s1.0 --native $V6/cache/ddr_seg_s1.0 --epochs 30 --repeat 3 --lr 6e-5 --seed 0 --partial --pl_ch 0 >> $o.log 2>&1
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset ddr --seed 0 --ckpt latest.pt --arms ddrctrl,ddrfull,ddrsa,ddrsama,ddrsamahr --out $N/results/sa >> $N/logs/p2e15.log 2>&1
$PY p2e15_summary.py >> $N/logs/p2e15.log 2>&1
echo P2E15DONE >> $N/logs/p2e15.log
