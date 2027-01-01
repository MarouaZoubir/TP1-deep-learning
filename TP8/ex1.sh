#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex1
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh

python -u prepare_ml1m.py --split llo
python -u prepare_ml1m.py --split global
python -u prepare_ml1m.py --split llo --min-rating 4 --out data_r4
