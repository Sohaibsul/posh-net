#!/usr/bin/bash
# P2-E20c (protocol_log 2026-12-02): DDFU-Net encoder-filter variants on IDRiD (official split), seed 0. Runs after P2-E20b.
# Shared GPU: each start waits for enough free memory; a crash (e.g. OOM) is retried from latest.pt (train_ddfu resumes), max 20 tries.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
# gpu_ok MB: enough free memory AND not in a gap of the main P2-E20 queue (between its DDR train / eval steps memory is briefly
# free; starting then would OOM the next DDR training and stop the main queue). Safe = main queue finished, or its DDR training is running.
gpu_ok() { [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge $1 ] || return 1
  systemctl --user is-active -q cuanet-p2e20 || return 0; pgrep -f "train_ddfu.py --ds ddr" > /dev/null; }
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
echo "wait for P2-E20b $(date)"; while systemctl --user is-active -q cuanet-p2e20b; do sleep 300; done   # done or failed: do not block on it
grep -q P2E20BDONE $N/logs/p2e20b.log || echo "NOTE P2-E20b did not finish (see logs/p2e20b.log); continuing"
run() {   # arch, MB free needed
  local k=0
  until gpu_ok $2; do sleep 300; done   # smoke test first (1 short epoch + 2-image eval), outputs deleted
  $PY train_ddfu.py --ds idrid --seed 0 --arch $1 --smoke --epoch_size 20 --max_epochs 1 || { echo "SMOKE_FAILED $1"; exit 1; }
  $PY eval_ddfu.py --ds idrid --seeds 0 --arch $1 --run_suffix _smoke --split test --limit 2 || { echo "SMOKE_FAILED $1"; exit 1; }
  rm -rf $N/runs/ddfu_idrid_s0_$1_smoke; rm -f $N/results/ddfu/hist_idrid_s0_$1_smoke_test_lim.npz; echo "SMOKE_OK $1"
  until [ $k -ge 20 ]; do
    until gpu_ok $2; do sleep 300; done
    echo "start $1 try $k $(date) free $(free_mb) MB"
    $PY train_ddfu.py --ds idrid --seed 0 --arch $1 && break
    k=$((k + 1)); echo "TRY_FAILED $1 $k $(date)"; sleep 600
  done
  [ $k -ge 20 ] && { echo "GAVE_UP $1"; exit 1; }
  for sp in valid test; do until gpu_ok 4000; do sleep 120; done; $PY eval_ddfu.py --ds idrid --seeds 0 --arch $1 --split $sp || exit 1; done
  $PY ddfu_summary.py idrid s0_$1 || exit 1; echo "P2E20C_$1 $(date)"
}
run fix128 8000
run dbl128 12500
echo "P2E20CDONE $(date)"
