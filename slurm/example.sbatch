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
#   sbatch --job-name=multi_cls slurm/example.sbatch multi_cls start 100 --eval_split test
# Experiments: the folder names in experiment_scripts/ (candid_*, multi_*, all_datasets)
# Options after the seed (start only): --smoke, --eval_split val|test, --ema_momentum_schedule
# A run that hits the time limit continues with "resume".
set -euo pipefail

experiment="${1:?experiment name}"
mode="${2:?start or resume}"
seed="${3:?seed}"
shift 3

cd "$SLURM_SUBMIT_DIR"
nvidia-smi
bash "experiment_scripts/$experiment/${mode}_${experiment}.sh" "$seed" "$@"
