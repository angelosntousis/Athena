#!/bin/bash
#SBATCH --job-name=athena-task4-paraphrase
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=task4-paraphrase-%j.log
# Paraphrases the 500 held-out IMDb reviews with DIPPER (T5-XXL, 11B). Resumable: if it runs out of time,
# submit it again and it continues where it stopped. Quick check: sbatch --time=00:30:00 ... --limit 2
set -euo pipefail
cd "${ATHENA_REPO:-$HOME/Athena}"
source "${ATHENA_ENV:-$HOME/athena-task2-env}/bin/activate"
python -c "import sentencepiece, nltk" || { echo "Install first: pip install sentencepiece nltk"; exit 1; }
# The course's copy of DIPPER and NLTK data (used by the tutorial's paraphrase.sh). If DIPPER is not there,
# set DIPPER_HF_HOME to a folder of your own on /scratch-shared and allow downloads (about 45 GB).
export HF_HOME="${DIPPER_HF_HOME:-/projects/0/gusr0466/eilia/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export NLTK_DATA="${NLTK_DATA:-/projects/0/gusr0466/eilia/nltk_data}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
python -m part3.task4.paraphrase "$@"
