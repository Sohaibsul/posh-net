# Absolute paths used by the scripts

The research scripts were run on one workstation and keep its absolute paths. Rewrite them with
`python tools/set_paths.py --map OLD=NEW` (one `--map` per root). Roots and how often they occur:

| Path | Occurrences |
|---|---|
| `/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32` | 60 |
| `/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026` | 33 |
| `/home/sohaib/fedrated/folder1` | 31 |
| `~/Desktop/CUA-Net` | 19 |
| `/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty` | 16 |
| `/mnt/cuanet/folder2/disk2/data` | 9 |
| `/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31` | 3 |
| `/media/sohaibsuleman/disk2/CUA-Net-v6_2026` | 1 |
| `/media/sohaibsuleman/disk2/CUA-Net-v7_novelty` | 1 |

Roots: `/mnt/cuanet/folder2/disk2` (current data and runs), `/media/sohaibsuleman/disk2` (the same disk under its former mount point, used by the oldest scripts), `~/Desktop/CUA-Net` (raw datasets), `/home/sohaib/fedrated/folder1/dr_fl_lora/venv` (Python environment).
