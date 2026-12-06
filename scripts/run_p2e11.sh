#!/bin/bash
# P2-E11 (protocol_log 2026-11-26): size-aware final model (PBR on MA + one general SAC-SDR head on HE/EX/SE), IDRiD CV 5 folds,
# external zero-shot (5-fold mean), DDR (options from P2-E10 by the pre-registered rule). latest.pt primary.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; V6=/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
freegb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
retry() { d=$1; shift; for t in 1 2 3 4; do [ -f $d/DONE ] && return 0; until [ $(freegb) -ge 6 ]; do sleep 120; done; "$@"; [ -f $d/DONE ] && return 0; echo "$(date) attempt $t failed for $d, retry in 10 min" >> $N/logs/retries.log; sleep 600; done; }
until grep -q P2E8ADONE $N/logs/p2e8a.log 2>/dev/null; do sleep 300; done
echo "start $(date)" >> $N/logs/p2e11.log
for k in 0 1 2 3 4; do C=$N/derived/idrid_cv/f$k; o=$N/runs/sa_f${k}_s0
  retry $o $PY train_sa.py --out $o --cache $C/s04 --native $C/nat --epochs 30 --repeat 20 --lr 6e-5 --seed 0 >> $o.log 2>&1
  until [ $(freegb) -ge 4 ]; do sleep 120; done
  $PY eval_lg.py --dataset idrid --fold $k --seed 0 --ckpt latest.pt --arms ctrl,pbr,sa --out $N/results/sa >> $N/logs/p2e11.log 2>&1
  echo "fold $k done $(date)" >> $N/logs/p2e11.log
done
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset eophtha_ma --ckpt latest.pt --arms ctrl,pbr,sa --out $N/results/sa >> $N/logs/p2e11.log 2>&1
$PY eval_lg.py --dataset eophtha_ex --ckpt latest.pt --arms ctrl,sa --out $N/results/sa >> $N/logs/p2e11.log 2>&1
$PY eval_lg.py --dataset maples --ckpt latest.pt --arms ctrl,pbr,sa --out $N/results/sa >> $N/logs/p2e11.log 2>&1
until grep -q P2E10DONE $N/logs/p2e10.log 2>/dev/null; do sleep 300; done
X=$($PY p2e11_ddr_options.py); echo "DDR options from P2-E10 rule: '$X'" >> $N/logs/p2e11.log
o=$N/runs/ddrsa_s0; retry $o $PY train_sa.py --out $o --cache $V6/cache/ddr_seg_s0.58 --native $V6/cache/ddr_seg_s1.0 --epochs 30 --repeat 3 --lr 6e-5 --seed 0 $X >> $o.log 2>&1
until [ $(freegb) -ge 4 ]; do sleep 120; done
$PY eval_lg.py --dataset ddr --seed 0 --ckpt latest.pt --arms ddrctrl,ddrfull,ddrsa --out $N/results/sa >> $N/logs/p2e11.log 2>&1
echo P2E11DONE >> $N/logs/p2e11.log
