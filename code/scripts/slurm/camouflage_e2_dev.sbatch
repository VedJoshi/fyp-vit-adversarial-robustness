#!/bin/bash
# E2 replay of the E1 development patches, then the E1 and E2 stage summaries.
# sbatch --exclude=xgpe2,xgpe6,xgpd2,xgpe4 code/scripts/slurm/camouflage_e2_dev.sbatch

#SBATCH --job-name=fyp-e2dev
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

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

R=code/results
RUNS="camo_e1_dev_100u camo_e1_dev_100s camo_e1_dev_400u camo_e1_dev_400s"
srun python code/scripts/camouflage_replay.py $RUNS
python code/scripts/camouflage_summary.py camo_e1_dev_summary $(for r in $RUNS; do echo $R/$r.json; done)
python code/scripts/camouflage_summary.py camo_e2_dev_summary $(for r in $RUNS; do echo $R/${r}_e2.json; done)
