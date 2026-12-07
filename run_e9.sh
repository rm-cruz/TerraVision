#!/bin/bash
# E9: change detection on the before/after scenes in data/scenes/ (run from repo root).
# One-time: pip install tifffile imagecodecs
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
for ck in e5_resnet18_128 e6_resnet18_ms_rgb; do
  python experiments/change_detection.py --checkpoint results/$ck \
    --before data/scenes/Amazon_2020_RGB.tif --after data/scenes/Amazon_2025_RGB.tif \
    --worldcover data/scenes/Amazon_WorldCover_2021.tif --hansen data/scenes/Amazon_Hansen_2025.tif \
    --loss-years 21 25 --name Amazon --out reports/e9
  python experiments/change_detection.py --checkpoint results/$ck \
    --before data/scenes/Inland_2020_RGB.tif --after data/scenes/Inland_2025_RGB.tif \
    --worldcover data/scenes/Inland_WorldCover_2021.tif --name InlandEmpire --out reports/e9
done
echo "ALL DONE"
