#!/usr/bin/bash
# P2-E17 (protocol_log 2026-12-01): DDR validation selection of test-time input scale for the per-image MA row, then one test scoring.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "start $(date)"
$PY eval_lg.py --dataset ddr --split valid --arms 'ddrsa@3^ms' --out $N/results/sa || exit 1
$PY p2e17_pick.py || exit 1
K=$(cut -d' ' -f1 $N/results/sa/P2E17_PICK.txt)
[ "$K" != "ddrsa@3" ] && { $PY eval_lg.py --dataset ddr --arms 'ddrsa@3^ms' --out $N/results/sa || exit 1; }
$PY p2e17_pick.py --test || exit 1
echo "P2E17DONE $(date)"
