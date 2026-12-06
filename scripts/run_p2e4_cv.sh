#!/bin/bash
# P2-E4 IDRiD 5-fold CV: control (pbr_w 0) vs PBR-Net (pbr_w 0.5), 3 seeds, scale 0.40, v7 IDRiD-only recipe. Resumable.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
$PY eval_pbr_v9.py --dataset idrid --cv_fold 0 --checkpoint $N/runs/smoke/best.pt --scale 0.4 --ws 0,0.5 --out smoke --res $N/runs/smoke 2>&1 | grep -E "MA:|PBREVALDONE|Error|error" 
for k in 0 1 2 3 4; do
  for s in 0 1 2; do for arm in ctrl pbr; do
    w=0.0; [ $arm = pbr ] && w=0.5; o=$N/runs/cv_f${k}_${arm}_s${s}
    [ -f $o/DONE ] && continue
    $PY train_pbr.py --out $o --init none --cache $N/derived/idrid_cv/f$k/s04 --native $N/derived/idrid_cv/f$k/nat --epochs 30 --repeat 20 --lr 6e-5 --pbr_w $w --seed $s > $o.log 2>&1 && touch $o/DONE
  done; done
  for arm in ctrl pbr; do
    [ -f $N/results/cv/cv_f${k}_${arm}_wgrid.json ] || $PY eval_pbr_v9.py --dataset idrid --cv_fold $k --checkpoint $N/runs/cv_f${k}_${arm}_s{0,1,2}/best.pt --scale 0.4 --ws 0,0.25,0.5,0.75,1 --lesion --out cv_f${k}_${arm} --res $N/results/cv > $N/logs/eval_f${k}_${arm}.log 2>&1
  done
done
echo P2E4ALLDONE
