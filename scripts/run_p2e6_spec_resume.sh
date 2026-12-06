#!/bin/bash
# Resume of run_p2e6_spec.sh after the 2026-11-24 16:39 session logout: DDR part already done (P2E6DONE in log); skip finished specialist evals; append to log.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "resume $(date)" >> $N/logs/p2e6.log
for k in 0 1 2 3 4; do for les in he se; do for s in 0 1 2; do o=$N/runs/cvspec_f${k}_${les}_s$s; [ -f $o/DONE ] && continue
  $PY train_pbr.py --out $o --init none --cache $N/derived/idrid_cv/f$k/s04 --native $N/derived/idrid_cv/f$k/nat --epochs 30 --repeat 20 --lr 6e-5 --pbr_w 0.0 --seed $s --lesion_only $les --select $les >> $o.log 2>&1 && touch $o/DONE
  done
  [ -f $N/results/cv/cvspec_f${k}_${les}_idrid_valid_wgrid.json ] || $PY eval_pbr_v9.py --dataset idrid --cv_fold $k --checkpoint $N/runs/cvspec_f${k}_${les}_s{0,1,2}/best.pt --scale 0.4 --ws 0 --out cvspec_f${k}_${les} --res $N/results/cv >> $N/logs/p2e6.log 2>&1
done; done
echo P2E4BDONE >> $N/logs/p2e6.log
