#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:05:00
#SBATCH -J tp9-ex4
#SBATCH -o logs/%x-%A_%a.out
#SBATCH --array=0-11%1

set -euo pipefail

source tp9_env.sh

MODELS=(dlinear lstm tcn patchtst)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 3))]}
FOLD=$((SLURM_ARRAY_TASK_ID % 3 + 1))

echo "Modèle : $MODEL | Pli : $FOLD"
STEPS=${TP9_STEPS:-2000}
python -u train.py --model "$MODEL" --fold "$FOLD" --steps "$STEPS"
