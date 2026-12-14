#!/bin/bash
# One volume on one node with 6 GPUs. Submit with:
#   sbatch scripts/segment_slurm.sh /path/rock.npy /path/labels.npy
# For many volumes, use a job array (one volume per node), e.g.:
#   sbatch --array=0-9 scripts/segment_slurm.sh list.txt
# with INPUT/OUTPUT taken from line $SLURM_ARRAY_TASK_ID of list.txt.
#
# Adjust partition, account, GPU type and module names to your cluster.
#SBATCH --job-name=snow-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=32
#SBATCH --mem=0                 # all node RAM (the output is memory-mapped)
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    read -r INPUT OUTPUT < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")
else
    INPUT=$1; OUTPUT=$2
fi

# module load cuda/12.x            # if your cluster uses modules
# source /path/to/venv/bin/activate

nvidia-smi --query-gpu=index,name,memory.total --format=csv

# --slabs: start with 6 (one per GPU). If a GPU runs out of memory, raise it
#          (12, 18, ...): extra slabs queue up and run as GPUs free up.
# --halo:  must exceed the largest pore in voxels; the run warns if it looks
#          too small (rule of thumb: 1.5 x the largest distance-map value).
srun snow-gpu segment "$INPUT" "$OUTPUT" \
    --slabs 6 --halo 64 \
    --r-max 4 --sigma 0.4 \
    --table "${OUTPUT%.*}_pores.csv" \
    --verbose
