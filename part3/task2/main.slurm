#!/bin/bash
#SBATCH --job-name=athena-task2-cv
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:35:00
#SBATCH --no-requeue
#SBATCH --output=task2-cv-%j.log
set -euo pipefail
cd "${TASK2_REPO:-$HOME/Athena-task2}"
source "$HOME/athena-task2-env/bin/activate"
export HF_HOME="/scratch-shared/$USER/athena-task2/hf"
export HF_DATASETS_CACHE="/scratch-shared/Athena/hf_cache"
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0
export TASK2_GPU_FAMILY=A100
export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
python -m part3.task2.suite --pilots "$TASK2_PILOTS" --data-dir "$TASK2_DATA" --output "$TASK2_OUTPUT" --budget-seconds 5400
python -m part3.task2.audit --runs "$TASK2_OUTPUT" --data-dir "$TASK2_DATA" --require-complete-cv
python -m part3.task2.report --runs "$TASK2_OUTPUT" --output "$TASK2_OUTPUT/report"
