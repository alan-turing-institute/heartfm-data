#!/bin/bash
# vim: et:ts=4:sts=4:sw=4

#SBATCH --qos turing
#SBATCH --account vjgo8416-heartfm
#SBATCH --time 01:00:0
#SBATCH --nodes 1 
#SBATCH --gpus-per-node 4
#SBATCH --cpus-per-gpu 36
#SBATCH --mem 32G
#SBATCH --ntasks-per-node 1
#SBATCH --job-name cinema_pretrain
#SBATCH --output logs_slurm/cinema_pretrain_%j.log
# #SBATCH --reservation vjgo8416-heartfm

echo "--------------------------------------"
echo 
echo 
echo "New job: ${SLURM_JOB_ID}"
echo "--------------------------------------"

module purge
module load baskerville
module load Python CUDA

# for hpc training, set cache dirs as part of project folder
export PIP_CACHE_DIR=/bask/projects/v/vjgo8416-heartfm/.cache/pip
export HF_HOME=/bask/projects/v/vjgo8416-heartfm/.cache/huggingface

python -m venv venv_a100
source venv_a100/bin/activate
echo $(which python)

python -m pip install -e .

# Run CineMA pretraining
python heartfm/cinema_scripts/cinema_pretrain.py \
    --config-name cinema_pretrain_debug \
    data.root=/bask/projects/v/vjgo8416-heartfm/data/MnM_processed/

echo "--------------------------------------"
echo "Job completed: ${SLURM_JOB_ID}"
echo "--------------------------------------"
