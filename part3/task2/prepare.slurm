#!/bin/bash
#SBATCH --job-name=athena-task2-data
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=task2-prepare-%j.log
set -euo pipefail
cd "${TASK2_REPO:-$HOME/Athena-task2}"
source "$HOME/athena-task2-env/bin/activate"
export HF_HOME="/scratch-shared/$USER/athena-task2/hf"
export HF_DATASETS_CACHE="/scratch-shared/Athena/hf_cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
python -m unittest discover -s part3/task2/tests -v
python -m part3.task2.prepare --data-dir "${TASK2_DATA}" --max-length 1024
