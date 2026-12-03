#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=install_env_%A.out


cd "$HOME/Athena"

source activate athena
pip install -r requirements.txt

python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"