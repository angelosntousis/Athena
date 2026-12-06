#!/bin/bash
#SBATCH --job-name=athena-task2-pilot
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=task2-pilot-%j.log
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
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
mkdir -p "${TASK2_OUTPUT}"
python -m pip freeze > "${TASK2_OUTPUT}/environment.txt"
for model in 0.8b 2b; do
    for method in lora qlora; do
        python -m part3.task2.run --data-dir "${TASK2_DATA}" \
          --output "${TASK2_OUTPUT}/${model}-${method}" --model "$model" --method "$method" \
          --steps 4 --microbatch 2 --effective-batch 16 --eval-batch 8 --validation-size 64 --pilot
        python -m part3.task2.verify_adapter --run "${TASK2_OUTPUT}/${model}-${method}"
    done
done

python -m part3.task2.audit --runs "$TASK2_OUTPUT" --data-dir "$TASK2_DATA"
