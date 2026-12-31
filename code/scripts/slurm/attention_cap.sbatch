#!/bin/bash
# E5, the attention cap. Argument: first | attack | summary; attack needs --array=0-7.
# sbatch --exclude=xgpe2,xgpe6,xgpd2,xgpe4 code/scripts/slurm/attention_cap.sbatch first

#SBATCH --job-name=fyp-e5cap
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

set -e

REPO="${FYP_REPO:-$HOME/fyp}"
VENV="${FYP_VENV:-$HOME/fyp-venv}"

. "$VENV/bin/activate"
cd "$REPO"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export FYP_IMAGENET100="$REPO/code/data/imagenet100"

mkdir -p "$TMPDIR"
test -d "$FYP_IMAGENET100/val" || { echo "ERROR: missing $FYP_IMAGENET100/val"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# A node whose driver torch cannot use would otherwise run the whole job on CPU.
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: torch sees no CUDA device')"

RUN="python code/scripts/attention_cap.py"
case "$1" in
  first)
    $RUN check
    srun $RUN clean
    srun $RUN signs
    srun $RUN replay camo_e1_dev_100u camo_e1_dev_100s camo_e1_dev_400u camo_e1_dev_400s ;;
  attack)
    GRAD=(correct ignore weights transfer)
    START=("" "--smooth-init")
    srun $RUN attack --grad "${GRAD[$((SLURM_ARRAY_TASK_ID / 2))]}" ${START[$((SLURM_ARRAY_TASK_ID % 2))]} ;;
  summary)
    $RUN summary ;;
  *) echo "ERROR: argument must be first, attack or summary"; exit 1 ;;
esac
