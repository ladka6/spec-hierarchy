#!/usr/bin/env bash
#SBATCH --job-name=exp129
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=03:00:00
#SBATCH --output=exp129-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
lag=${LAG_DRAFT:-$HOME/hspec_ckpt/drafter_lag16_fp32}
cache=${CACHE:-$HOME/seqs.pt}
for f in "$lag/config.json" "$lag/model.safetensors" "$cache"; do
    [[ -s "$f" && -r "$f" ]] || { echo "Missing or unreadable: $f"; exit 1; }
done
bash snellius/job_exp127.sbatch --check | sed '/^Exploratory original DFlash only/d'
if [[ ${1:-} == --check ]]; then echo "Exp129 uses BOTH models. Found cache and lag files"; exit 0; fi
module purge
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null \
  || { module load 2023 && module load Python/3.11.3-GCCcore-12.3.0; }
source "${HSPEC_VENV:-$HOME/venvs/hspec}/bin/activate"
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}}
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="results/exp129_${SLURM_JOB_ID}"
mkdir -p "$out"
python -u scripts/exp129_loop.py --lag "$lag" --cache "$cache" --out "$out/loop.json" \
    --per-seq "${PER_SEQ:-6}" --seqs "${SEQS:-48}"
echo "Saved $out/loop.json"
