#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=plantxai
#SBATCH --output=/home/usd.local/santosh.luitel/plant_xai/logs/slurm_%j.out
NB="$1"
module load python/3.11.9-gcc-14.2.0 2>/dev/null
source ~/jupyter_env/bin/activate
cd ~/plant_xai
echo "Job $SLURM_JOB_ID on $(hostname) started $(date) running $NB"
jupyter nbconvert --to notebook --execute "$NB" --output "run_${SLURM_JOB_ID}_$(basename "$NB")" --ExecutePreprocessor.timeout=-1 --allow-errors
echo "Finished $(date)"
