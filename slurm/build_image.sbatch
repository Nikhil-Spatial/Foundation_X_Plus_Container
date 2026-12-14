#!/bin/bash
#SBATCH --job-name=build_fxplus_image
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.log

# Builds containers/nvidia/nvidia.sif from containers/nvidia/apptainer.def, then checks it on the GPU.
# Run from the root of the repository:
#   mkdir -p logs
#   sbatch -A <your_account> slurm/build_image.sbatch
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-/scratch/$USER/apptainer/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-/scratch/$USER/apptainer/tmp}
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

IMAGE=containers/nvidia/nvidia.sif
NEW_IMAGE=containers/nvidia/nvidia.sif.building
rm -f "$NEW_IMAGE"

# Build without fakeroot first; use fakeroot if that is not allowed
if ! apptainer build "$NEW_IMAGE" containers/nvidia/apptainer.def; then
    echo "Build failed, retrying with --fakeroot"
    rm -f "$NEW_IMAGE"
    apptainer build --fakeroot "$NEW_IMAGE" containers/nvidia/apptainer.def
fi
mv -f "$NEW_IMAGE" "$IMAGE"

echo "Checking the image"
nvidia-smi
./nvidia.sh python -c "import torch, torchvision, MultiScaleDeformableAttention; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
./nvidia.sh python -c "import os; print('CANDID-PTX images visible:', len(os.listdir('/data/jliang12/shared/dataset/CANDID-PTX/dataset')))"
echo "IMAGE READY: $IMAGE"
