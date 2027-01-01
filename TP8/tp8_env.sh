source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

export TP8_SHARED=${TP8_SHARED:-/mnt/hdd/homes/jromero/tp8}
export TP8_RAW=${TP8_RAW:-$TP8_SHARED/ml-1m}
export TP8_DATA=${TP8_DATA:-./data}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

mkdir -p logs checkpoints "$TP8_DATA"
