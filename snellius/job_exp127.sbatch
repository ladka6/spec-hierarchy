#!/usr/bin/env bash
#SBATCH --job-name=exp127
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=03:00:00
#SBATCH --output=exp127-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null \
  || { module load 2023 && module load Python/3.11.3-GCCcore-12.3.0; }
source "${HSPEC_VENV:-$HOME/venvs/hspec}/bin/activate"
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
data=${QWEN_DATA:-/scratch-shared/$USER/hspec_lagft/data}
out="results/exp127_${SLURM_JOB_ID}"
mkdir -p "$out"
compgen -G "$data/shard*.pt" >/dev/null || { echo "Missing shards in $data"; exit 1; }
run_arm() {
    echo "Running $1 with $2"
    python -u scripts/exp127_boundary.py --data "$data" --draft "$2" \
        --anchors "${ANCHORS:-2000}" --out "$out/$1.json"
}
run_arm orig z-lab/Qwen3-8B-DFlash-b16
lag=${LAG_DRAFT:-$HOME/hspec_ckpt/drafter_lag16_fp32}
if [[ -f "$lag/config.json" ]]; then
    run_arm lag "$lag"
else
    echo "Skipped lag arm, missing $lag/config.json. Set LAG_DRAFT to override."
fi
echo "Results in $out"
