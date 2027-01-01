#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH -J tp8-ex2
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp8_env.sh

python -u baselines.py --model pop
python -u baselines.py --model pop --no-filter
python -u baselines.py --model const
python -u baselines.py --model const --ties optimistic

# Bonus EASE (facultatif)
# python -u baselines.py --model ease

