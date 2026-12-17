#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:45:00
#SBATCH -J tp7-ex4
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh

echo "=== Référence ImageNet ==="
python -u train_cub.py --tag imagenet --loss none

echo "=== Entraînement Triplet Loss ==="
python -u train_cub.py --tag triplet --loss triplet --margin 0.2

echo "=== Entraînement ArcFace ==="
python -u train_cub.py --tag arcface --loss arcface --arc-s 30 --arc-m 0.3

echo "=== Exercice 4 terminé ==="
