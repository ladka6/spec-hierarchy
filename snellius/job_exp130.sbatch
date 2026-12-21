#!/usr/bin/env bash
#SBATCH --job-name=exp130
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=08:00:00
#SBATCH --output=exp130-%j.out
set -euo pipefail
module purge
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null \
  || { module load 2023 && module load Python/3.11.3-GCCcore-12.3.0; }
source "${HSPEC_VENV:-$HOME/venvs/hspec}/bin/activate"
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}}
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
root=${EXP130_ROOT:-/scratch-shared/$USER/exp130}
if [[ ${1:-} == --prepare ]]; then
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
    mkdir -p "$root"
    python - <<'PY'
from huggingface_hub import snapshot_download
for name in ['Qwen/Qwen3-8B', 'z-lab/Qwen3-8B-DFlash-b16']:
    print(snapshot_download(name))
PY
    run=$(mktemp -d "$root/run.XXXXXXXX")
    python -u scripts/exp130.py prepare "$run" --train "${TRAIN:-1536}" --test "${TEST:-96}"
    echo "Run directory $run"
    echo "To submit manually: sbatch snellius/job_exp130.sbatch '$run'"
    if [[ ${2:-} == --submit ]]; then sbatch snellius/job_exp130.sbatch "$run"; fi
    exit 0
fi
run=${1:?Pass the prepared run directory}
test -s "$run/prompts.json"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "Run directory $run"
exec 9>"$run/job.lock"
flock -n 9 || { echo "Run already active"; exit 1; }
python -u scripts/exp130.py generate "$run"
for arm in 16 96; do
    if [[ ! -s "$run/train$arm.json" || ! -s "$run/lag$arm/config.json" || ! -s "$run/lag$arm/model.safetensors" ]]; then
        python -u scripts/exp130.py "$arm" "$run"
    fi
done
python -u scripts/exp130.py eval "$run"
out="results/exp130_${SLURM_JOB_ID}"
mkdir -p "$out"
cp "$run"/{paired.json,train16.json,train96.json} "$out/"
echo "Saved $out/paired.json"
