#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH -J tp8-ex6
#SBATCH -o logs/%x-%j.out

set -euo pipefail

source tp8_env.sh

# Popularité avec coupure temporelle globale
python -u baselines.py --model pop --split global --tag pop-global

# Meilleur Two-Tower : Softmax + logQ
python -u train.py --tag sm-logq-global --loss softmax --logq --split global --max-minutes 4

# SASRec avec coupure temporelle globale
python -u train_sasrec.py --tag ce-global --split global --max-minutes 5
