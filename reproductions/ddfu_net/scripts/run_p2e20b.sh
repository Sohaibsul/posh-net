#!/usr/bin/bash
# P2-E20b (protocol_log 2026-12-01): DDFU-Net on the paper-style random 49/5 IDRiD split, seed 0. Waits for the P2-E20 IDRiD ensemble eval.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
# gpu_ok MB: enough free memory AND not in a gap of the main P2-E20 queue (between its DDR train / eval steps memory is briefly
# free; starting then would OOM the next DDR training and stop the main queue). Safe = main queue finished, or its DDR training is running.
gpu_ok() { [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge $1 ] || return 1
  systemctl --user is-active -q cuanet-p2e20 || return 0; pgrep -f "train_ddfu.py --ds ddr" > /dev/null; }
echo "wait start $(date)"
until [ -f $N/results/ddfu/hist_idrid_s012_test.npz ]; do sleep 300; done
# shared GPU: wait until >= 7.5 GB is free (1st start 2 Dec 12:40 hit OOM when another user started a 4.9 GB server)
until gpu_ok 7680; do sleep 300; done
echo "start $(date)"
$PY train_ddfu.py --ds idrid_rs --seed 0 || exit 1
for sp in valid test; do $PY eval_ddfu.py --ds idrid_rs --seeds 0 --split $sp || exit 1; done
$PY ddfu_summary.py idrid_rs s0 || exit 1
echo "P2E20BDONE $(date)"
