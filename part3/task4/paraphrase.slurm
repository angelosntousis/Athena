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

# DIPPER is read straight from its snapshot folder: the course's cache if readable, otherwise our own download in
# $HF_HOME/hub. Our Hugging Face home stays separate from the course cache, whose settings files we cannot read.
COURSE_CACHE="${DIPPER_CACHE:-/projects/0/gusr0466/eilia/hf_cache}"
export HF_HOME="${TASK4_HF_HOME:-/scratch-shared/$USER/athena-task4/hf}"
mkdir -p "$HF_HOME"
export HF_HUB_OFFLINE=1
export NLTK_DATA="${NLTK_DATA:-/scratch-shared/$USER/athena-task4/nltk_data}"   # the course copy is not readable
python -c "import nltk; nltk.data.find('tokenizers/punkt_tab/english/')" 2>/dev/null || {
  echo "NLTK punkt_tab missing. On the login node run: python -m nltk.downloader -d $NLTK_DATA punkt_tab"; exit 1; }
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# newest local snapshot of a model repo that holds the given file, in the course cache or our own
snapshot() {
  for hub in "$COURSE_CACHE/hub" "$COURSE_CACHE" "$HF_HOME/hub"; do
    for s in $(ls -dt "$hub/models--$1/snapshots/"*/ 2>/dev/null); do
      [ -r "$s/$2" ] && { echo "$s"; return; }
    done
  done
}
MODEL=$(snapshot kalpeshk2011--dipper-paraphraser-xxl config.json)
TOKENIZER=$(snapshot google--t5-v1_1-xxl spiece.model)
[ -n "$MODEL" ] || { echo "DIPPER not found under $COURSE_CACHE or $HF_HOME/hub"; exit 1; }
[ -n "$TOKENIZER" ] || { echo "T5 tokenizer not found. On the login node run:"
  echo "  HF_HOME=$HF_HOME python -c \"from transformers import T5Tokenizer; T5Tokenizer.from_pretrained('google/t5-v1_1-xxl')\""
  exit 1; }
echo "DIPPER:    $MODEL"
echo "tokenizer: $TOKENIZER"
python -m part3.task4.paraphrase --model "$MODEL" --tokenizer "$TOKENIZER" "$@"
