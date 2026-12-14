#!/bin/bash
#SBATCH --job-name=<job_name>
#SBATCH --account=<your_account>
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.log

# Example:
#   mkdir -p logs
#   sbatch --job-name=candid_seg slurm/example.sbatch candid_seg start 100
#   sbatch --job-name=candid_seg slurm/example.sbatch candid_seg resume 100
# Experiments: candid_seg, candid_cls_seg, candid_loc_seg, candid_cls_loc_seg
# A run that hits the time limit continues with "resume".
set -euo pipefail

experiment="${1:?experiment name}"
mode="${2:?start or resume}"
seed="${3:?seed}"

cd "$SLURM_SUBMIT_DIR"
nvidia-smi
bash "experiment_scripts/$experiment/${mode}_${experiment}.sh" "$seed"
