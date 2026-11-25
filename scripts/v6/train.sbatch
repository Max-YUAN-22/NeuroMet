#!/usr/bin/env bash
#SBATCH --job-name=metacompass-v6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "${V6_REPO:?Set V6_REPO to the absolute checkout}"
PYTHON="${V6_PYTHON:-$V6_REPO/.venv/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export PYTHONUNBUFFERED=1
case "${1:-}" in
  pretrain) entry=(-m metacompass.v6_pretrain) ;;
  develop|forecast) entry=(-m metacompass.v6_experiment "$1") ;;
  *) echo 'Expected pretrain, develop, or forecast as the first argument' >&2; exit 2 ;;
esac
shift
"$PYTHON" -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable in this allocation"; print(torch.cuda.get_device_name())'
exec "$PYTHON" "${entry[@]}" "$@" --device cuda --threads "$OMP_NUM_THREADS"
