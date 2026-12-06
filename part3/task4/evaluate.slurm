#!/bin/bash
#SBATCH --job-name=athena-task4-eval
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=task4-eval-%j.log
# Scores the four LLM systems on every Task 4 test set that exists; sets already scored are skipped, so submit it
# again after paraphrase.slurm has finished and only the paraphrase set runs.
# Quick check first: sbatch --time=00:20:00 part3/task4/evaluate.slurm --limit 8
set -euo pipefail
cd "${ATHENA_REPO:-$HOME/Athena}"
source "${ATHENA_ENV:-$HOME/athena-task2-env}/bin/activate"
export HF_HOME="${QWEN_HF_HOME:-/scratch-shared/$USER/athena-task2/hf}"   # Task 2's model cache (Qwen3.5 0.8B, 2B)
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
python -m part3.task4.evaluate --task2-runs "${TASK2_RUNS:-$HOME/Athena-task2-artifacts/20261205/retry-a100-v4/main}" "$@"
