#!/bin/bash
# rerun MAPLES PBR + final after the GT-path fix (bug: GT not loaded for --ext without --ext_fold)
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; CK=/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_b/checkpoints; cd $N/code/stage_b
until [ -f $N/logs/p2e5.done ]; do sleep 120; done
C2="$(for s in 0 1 2 3 4; do echo -n "$CK/idronly04_pbr_s$s/best.pt "; done)$(for s in 0 1 2; do echo -n "$CK/idrse04_pbr_s$s/best.pt "; done)"; M55="$(for s in 0 1 2; do echo -n "$CK/idronly055_pbr_s$s/best.pt "; done)"
$PY eval_ext.py --ext maples --dataset idrid --checkpoint $CK/idronly04_pbr_s{0,1,2}/best.pt --scale 0.4 --ws 0,0.5 --lesion --out ext_maples_pbr --res $N/results/ext > $N/logs/ext_maples_pbr.log 2>&1
$PY eval_ext.py --ext maples --dataset idrid --checkpoint $C2 --checkpoint2 $M55 --scale2 0.55 --ms_all --scale 0.4 --ws 0.5 --lesion --out ext_maples_final --res $N/results/ext > $N/logs/ext_maples_final.log 2>&1
echo FIXDONE > $N/logs/p2e5fix.done
