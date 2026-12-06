#!/bin/bash
#SBATCH --job-name=athena-task2-qlora
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=task2-qlora-%j.log
set -euo pipefail
cd "$HOME/Athena-task2"
source "$HOME/athena-task2-env/bin/activate"
export HF_HOME="/scratch-shared/$USER/athena-task2/hf"
export HF_DATASETS_CACHE="/scratch-shared/Athena/hf_cache"
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 TASK2_GPU_FAMILY=A100
export TRITON_DEFAULT_FP_FUSION=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m part3.task2.matched_qlora --reference "$TASK2_REFERENCE" --output "$TASK2_OUTPUT" --budget-seconds 10560
