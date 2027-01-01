#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:05:00
#SBATCH -J tp9-ex4b
#SBATCH -o logs/%x-%A_%a.out
#SBATCH --array=0-1%1

set -euo pipefail

source tp9_env.sh

LEAKS=(scaler windows)
LEAK=${LEAKS[$SLURM_ARRAY_TASK_ID]}

echo "Expérience de fuite : $LEAK | Modèle : DLinear | Pli : 1"

python -u train.py \
    --model dlinear \
    --fold 1 \
    --steps 2000 \
    --leak "$LEAK"
