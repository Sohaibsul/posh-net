#!/bin/bash
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; V6=/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
until [ -f $N/logs/p2e5fix.done ] && ! pgrep -f p1e1_duke_unet.py >/dev/null; do sleep 300; done
echo "start $(date)" > $N/logs/p2e6.log
for arm in ddrfull ddrma; do LO=""; [ $arm = ddrma ] && LO="--lesion_only ma"
  for s in 0 1 2; do o=$N/runs/${arm}_s$s; [ -f $o/DONE ] && continue
    $PY train_pbr.py --out $o --init none --cache $V6/cache/ddr_seg_s0.58 --native $V6/cache/ddr_seg_s1.0 --epochs 30 --repeat 3 --lr 6e-5 --pbr_w 0.5 --seed $s $LO > $o.log 2>&1 && touch $o/DONE
  done
  $PY eval_ext.py --cache_eval $N/derived/ddr_test --dataset idrid --split test --checkpoint $N/runs/${arm}_s{0,1,2}/best.pt --scale 0.58 --ws 0,0.25,0.5 --out ddr_${arm} --res $N/results/ddr >> $N/logs/p2e6.log 2>&1
done
echo P2E6DONE >> $N/logs/p2e6.log
for k in 0 1 2 3 4; do for les in he se; do for s in 0 1 2; do o=$N/runs/cvspec_f${k}_${les}_s$s; [ -f $o/DONE ] && continue
  $PY train_pbr.py --out $o --init none --cache $N/derived/idrid_cv/f$k/s04 --native $N/derived/idrid_cv/f$k/nat --epochs 30 --repeat 20 --lr 6e-5 --pbr_w 0.0 --seed $s --lesion_only $les --select $les > $o.log 2>&1 && touch $o/DONE
  done
  $PY eval_pbr_v9.py --dataset idrid --cv_fold $k --checkpoint $N/runs/cvspec_f${k}_${les}_s{0,1,2}/best.pt --scale 0.4 --ws 0 --out cvspec_f${k}_${les} --res $N/results/cv >> $N/logs/p2e6.log 2>&1
done; done
echo P2E4BDONE >> $N/logs/p2e6.log
