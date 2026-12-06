#!/bin/bash
# P2-E7b (protocol_log 2026-11-24 23:30): single PBR tower on HE / EX / SE, IDRiD CV folds 0-4, seed 0, fold-major; eval on final-epoch weights.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "start $(date)" >> $N/logs/p2e7b.log
for k in 0 1 2 3 4; do
  for les in he ex se; do o=$N/runs/pbr${les}_f${k}_s0
    [ -f $o/DONE ] || $PY train_pbr_sel.py --out $o --pbr_lesion $les --cache $N/derived/idrid_cv/f$k/s04 --native $N/derived/idrid_cv/f$k/nat --epochs 30 --repeat 20 --lr 6e-5 --pbr_w 0.5 --seed 0 >> $o.log 2>&1
  done
  [ -f $N/results/pbrsel/hist_f${k}_s0_latest.npz ] || $PY eval_pbrsel.py --fold $k --seed 0 --ckpt latest.pt >> $N/logs/p2e7b.log 2>&1
  echo "fold $k done $(date)" >> $N/logs/p2e7b.log
done
echo P2E7BDONE >> $N/logs/p2e7b.log
