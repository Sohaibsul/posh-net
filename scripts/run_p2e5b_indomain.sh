#!/bin/bash
# P2-E5b queue: starts only after IDRiD CV (P2-E4), zero-shot tests (P2-E5) and the Duke U-Net seeds have finished.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
until grep -q P2E4ALLDONE $N/logs/p2e4_cv.log 2>/dev/null && [ -f $N/logs/p2e5.done ] && ! pgrep -f p1e1_duke_unet.py >/dev/null && grep -q EXTCACHEDONE $N/logs/ext_caches.log; do sleep 300; done
echo "start $(date)" > $N/logs/p2e5b.log
for D in maples eophtha; do
  NF=1; REP=7; LO=""; [ $D = eophtha ] && { NF=5; REP=3; LO="--lesion_only ma"; }
  for ((k=0; k<NF; k++)); do
    for s in 0 1 2; do for arm in ctrl pbr; do
      w=0.0; [ $arm = pbr ] && w=0.5; o=$N/runs/${D}_f${k}_${arm}_s${s}; [ -f $o/DONE ] && continue
      $PY train_pbr.py --out $o --init none --cache $N/derived/${D}_cv/f$k/s04 --native $N/derived/${D}_cv/f$k/nat --epochs 30 --repeat $REP --lr 6e-5 --pbr_w $w --seed $s $LO > $o.log 2>&1 && touch $o/DONE
    done; done
    for arm in ctrl pbr; do
      ws=0; [ $arm = pbr ] && ws=0,0.5
      $PY eval_ext.py --ext $D --ext_fold $k --dataset idrid --checkpoint $N/runs/${D}_f${k}_${arm}_s{0,1,2}/best.pt --scale 0.4 --ws $ws --lesion --out ind_${D}_f${k}_${arm} --res $N/results/indomain >> $N/logs/p2e5b.log 2>&1
    done
  done
done
echo P2E5BDONE >> $N/logs/p2e5b.log
