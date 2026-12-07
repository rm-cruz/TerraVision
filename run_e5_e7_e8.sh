#!/bin/bash
# Runs E5, E7, E8 from the repo root. Stops at the first failure.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate

echo "=== E5: ResNet-18 @ 128px ==="
python experiments/transfer_learning.py --arch resnet18 --pretrained --img-size 128 --out results/e5_resnet18_128

echo "=== E7: SimpleCNN, no augmentation ==="
python experiments/simple_cnn.py --no-augment --split results/simple_cnn/split.json --out results/e7_simple_cnn_noaug

for n in 100 500 1000; do
  echo "=== E8: ResNet-18, $n per class ==="
  python experiments/transfer_learning.py --arch resnet18 --pretrained --limit-per-class $n --out results/e8_resnet18_n$n
done

echo "ALL DONE"
