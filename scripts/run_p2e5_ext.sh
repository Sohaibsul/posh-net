#!/bin/bash
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; CK=/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/checkpoints; cd $N/code/stage_b
C2="$(for s in 0 1 2 3 4; do echo -n "$CK/idronly04_pbr_s$s/best.pt "; done)$(for s in 0 1 2; do echo -n "$CK/idrse04_pbr_s$s/best.pt "; done)"; M55="$(for s in 0 1 2; do echo -n "$CK/idronly055_pbr_s$s/best.pt "; done)"
for D in maples eophtha; do
  $PY eval_ext.py --ext $D --dataset idrid --checkpoint $CK/idronly04_ctrl_s{0,1,2}/best.pt --scale 0.4 --ws 0 --lesion --out ext_${D}_ctrl --res $N/results/ext > $N/logs/ext_${D}_ctrl.log 2>&1
  $PY eval_ext.py --ext $D --dataset idrid --checkpoint $CK/idronly04_pbr_s{0,1,2}/best.pt --scale 0.4 --ws 0,0.5 --lesion --out ext_${D}_pbr --res $N/results/ext > $N/logs/ext_${D}_pbr.log 2>&1
  $PY eval_ext.py --ext $D --dataset idrid --checkpoint $C2 --checkpoint2 $M55 --scale2 0.55 --ms_all --scale 0.4 --ws 0.5 --lesion --out ext_${D}_final --res $N/results/ext > $N/logs/ext_${D}_final.log 2>&1
done
echo P2E5DONE > $N/logs/p2e5.done
