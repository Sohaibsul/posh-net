#!/usr/bin/bash
# P2-E20 (protocol_log 2026-12-01): DDFU-Net reimplementation, parallel to the PoSh-Net queue. Seed 0 both datasets first.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "start $(date)"
tr() { $PY train_ddfu.py --ds $1 --seed $2 || exit 1; for sp in valid test; do $PY eval_ddfu.py --ds $1 --seeds $2 --split $sp || exit 1; done; echo "P2E20_$1_s$2 $(date)"; }
tr idrid 0; tr ddr 0
tr idrid 1; tr idrid 2
for sp in valid test; do $PY eval_ddfu.py --ds idrid --seeds 0 1 2 --split $sp || exit 1; done
tr ddr 1; tr ddr 2
for sp in valid test; do $PY eval_ddfu.py --ds ddr --seeds 0 1 2 --split $sp || exit 1; done
echo "P2E20DONE $(date)"
