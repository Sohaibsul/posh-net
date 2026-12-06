#!/usr/bin/bash
# P2-E18 (protocol_log 2026-12-01): larger PoSh-Net ensembles chosen on validation, test once.
N=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32; PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; cd $N/code/stage_b
echo "start $(date)"; until grep -q P2E17DONE $N/logs/p2e17.log 2>/dev/null; do sleep 120; done; echo "P2-E17 done $(date)"
$PY eval_lg.py --dataset idridoff --split valid --arms 'poshE3^ms,poshE6^ms' --out $N/results/off || exit 1
$PY eval_lg.py --dataset ddr --split valid --arms 'ddrposh4^ms' --out $N/results/sa || exit 1
$PY p2e18_pick.py || exit 1
$PY eval_lg.py --dataset idridoff --arms 'poshE3^ms,poshE6^ms' --out $N/results/off || exit 1
grep -q '"ddrposh4' $N/results/posh/P2E18_PICK.json && { $PY eval_lg.py --dataset ddr --arms 'ddrposh4^ms' --out $N/results/sa || exit 1; }
$PY p2e18_pick.py --test || exit 1
echo "P2E18DONE $(date)"
