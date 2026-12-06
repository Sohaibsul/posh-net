#!/bin/bash
# P2-E7a (pre-registered 2026-11-24 in protocol_log.md): PBR on all four lesions, IDRiD CV folds 0-4, seed 0; paired eval vs ctrl/pbr s0.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "start $(date)" >> $N/logs/p2e7a.log
for k in 0 1 2 3 4; do o=$N/runs/pbrall_f${k}_s0
  [ -f $o/DONE ] || $PY train_pbr_multi.py --out $o --cache $N/derived/idrid_cv/f$k/s04 --native $N/derived/idrid_cv/f$k/nat --epochs 30 --repeat 20 --lr 6e-5 --pbr_w 0.5 --seed 0 >> $o.log 2>&1
done
for k in 0 1 2 3 4; do
  [ -f $N/results/pbrall/hist_f${k}_s0.npz ] || $PY eval_pbrall.py --fold $k --seed 0 >> $N/logs/p2e7a.log 2>&1
done
echo P2E7ADONE >> $N/logs/p2e7a.log
