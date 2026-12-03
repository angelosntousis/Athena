#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --cpus-per-task=9
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=install_env_%A.out

module purge
module load 2025
module load Anaconda3/2025.06-1

cd "$HOME/Athena"

# first time only
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

conda create -y -n athena python=3.14
source activate athena
pip install -r requirements.txt

python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"