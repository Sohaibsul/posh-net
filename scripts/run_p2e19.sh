#!/usr/bin/bash
# P2-E19 (protocol_log 2026-12-01): post-processing + 512x512 scoring of the P2-E18 picks.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "start $(date)"; until grep -q P2E18DONE $N/logs/p2e18.log 2>/dev/null; do sleep 120; done; echo "P2-E18 done $(date)"
for ds in idridoff ddr; do for sp in valid test; do $PY eval_p2e19.py --dataset $ds --split $sp || exit 1; done; done
$PY p2e19_summary.py || exit 1
echo "P2E19DONE $(date)"
