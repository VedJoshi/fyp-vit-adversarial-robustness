#!/bin/bash
# E4a and E4b replays under the block-1 defence, E4b under block 0, summaries and E3.
# sbatch --exclude=xgpe2,xgpe6,xgpd2,xgpe4 code/scripts/slurm/camouflage_e4_replay_dev.sbatch

#SBATCH --job-name=fyp-e4rep
#SBATCH --time=04:00:00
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
E1="camo_e1_dev_100u camo_e1_dev_100s camo_e1_dev_400u camo_e1_dev_400s"
E4="camo_e4_dev_100u camo_e4_dev_100s camo_e4_dev_400u camo_e4_dev_400s"
# E4a: block-0-only patches under the block-1 defence. E4b: two-block patches under both defences.
srun python code/scripts/camouflage_replay.py --freeze-at 1 $E1 $E4
srun python code/scripts/camouflage_replay.py $E4
python code/scripts/camouflage_summary.py camo_e4a_dev_summary $(for r in $E1; do echo $R/${r}_e2f1.json; done)
python code/scripts/camouflage_summary.py camo_e4_dev_summary $(for r in $E4; do echo $R/$r.json; done)
python code/scripts/camouflage_summary.py camo_e4b_dev_summary $(for r in $E4; do echo $R/${r}_e2f1.json; done)
python code/scripts/camouflage_summary.py camo_e4b_f0_dev_summary $(for r in $E4; do echo $R/${r}_e2.json; done)
srun python code/scripts/camouflage_layers.py camo_e4_e3_dev $E4
