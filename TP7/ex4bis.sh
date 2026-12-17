#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:30:00
#SBATCH -J tp7-ex4bis
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh

# Deuxième seed
python -u train_cub.py --tag triplet-s1 --loss triplet --seed 1
python -u train_cub.py --tag arcface-s1 --loss arcface --seed 1

# Autre marge ArcFace
python -u train_cub.py --tag arcface-m05 --loss arcface --arc-m 0.5

# Learning rate encodeur plus faible
python -u train_cub.py --tag triplet-lr3e5 --loss triplet --lr 3e-5
python -u train_cub.py --tag arcface-lr3e5 --loss arcface --lr 3e-5
