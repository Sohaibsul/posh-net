#!/usr/bin/bash
# P2-E20 reorder (user request 2 Dec 21:00, for the 3 Dec meeting): after DDR seed 1 is trained AND evaluated, stop the main P2-E20
# queue before DDR seed 2 trains, let P2-E20b (random split) and P2-E20c (fix128, dbl128) run on the GPU, then resume the rest of the
# main queue here: DDR seed 2 train + eval, DDR 3-seed ensemble eval. Same commands as run_p2e20.sh; only the order changes.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
L=$N/logs/p2e20.log
echo "reorder wait for DDR s1 $(date)"
until grep -q '^P2E20_ddr_s1 ' $L; do
  systemctl --user is-active -q cuanet-p2e20 || { echo "ABORT main queue stopped before DDR s1 finished $(date)"; exit 1; }
  sleep 20
done
systemctl --user stop cuanet-p2e20; sleep 5
pgrep -f 'train_ddfu.py --ds ddr' > /dev/null && { echo "ABORT a DDR training process is still alive $(date)"; exit 1; }
# DDR s2 had at most a few seconds (data loading): no checkpoint can exist yet; keep the dir if one somehow does (resume guard handles it)
if [ -d $N/runs/ddfu_ddr_s2 ] && [ ! -f $N/runs/ddfu_ddr_s2/latest.pt ]; then rm -rf $N/runs/ddfu_ddr_s2; fi
echo "main queue paused after DDR s1 $(date); P2-E20b/c now run"
echo "PAUSED by run_p2e20r.sh after DDR s1 $(date) (rest continues in logs/p2e20r.log)" >> $L
sleep 60
while systemctl --user is-active -q cuanet-p2e20b || systemctl --user is-active -q cuanet-p2e20c; do sleep 300; done
echo "P2-E20b/c finished (b: $(grep -c P2E20BDONE $N/logs/p2e20b.log), c: $(grep -c P2E20CDONE $N/logs/p2e20c.log)) $(date)"
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
k=0
until [ $k -ge 20 ]; do   # shared GPU: wait for memory; a crash is retried from latest.pt (resume guard stops a finished run)
  until [ $(free_mb) -ge 8000 ]; do sleep 300; done
  echo "start DDR s2 try $k $(date) free $(free_mb) MB"
  $PY train_ddfu.py --ds ddr --seed 2 && break
  k=$((k + 1)); echo "TRY_FAILED DDR s2 $k $(date)"; sleep 600
done
[ $k -ge 20 ] && { echo "GAVE_UP DDR s2"; exit 1; }
for sp in valid test; do until [ $(free_mb) -ge 4000 ]; do sleep 120; done; $PY eval_ddfu.py --ds ddr --seeds 2 --split $sp || exit 1; done
echo "P2E20_ddr_s2 $(date)"
for sp in valid test; do until [ $(free_mb) -ge 4000 ]; do sleep 120; done; $PY eval_ddfu.py --ds ddr --seeds 0 1 2 --split $sp || exit 1; done
echo "P2E20DONE $(date)"; echo "P2E20DONE (via run_p2e20r.sh) $(date)" >> $L
