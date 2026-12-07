#!/bin/bash
# E6: RGB vs RGB+NIR, both from the multispectral data, same split, ResNet-18 pretrained.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate

echo "=== E6a: RGB (3 bands from EuroSAT MS) ==="
python experiments/transfer_learning.py --arch resnet18 --pretrained --bands rgb --out results/e6_resnet18_ms_rgb

echo "=== E6b: RGB + NIR (4 bands) ==="
python experiments/transfer_learning.py --arch resnet18 --pretrained --bands rgbn --out results/e6_resnet18_ms_rgbn

echo "ALL DONE"
