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
data=${QWEN_DATA:-${LAGFT_DIR:-/scratch-shared/$USER/hspec_lagft}/data}
if compgen -G "$data/shard*.pt" >/dev/null; then
    source_args=(--data "$data")
else
    cache=${CACHE:-$HOME/seqs.pt}
    if [[ -z "${CACHE:-}" && ! -s "$cache" ]]; then cache="/scratch-shared/$USER/seqs.pt"; fi
    if [[ ! -s "$cache" || ! -r "$cache" || ! -f "$cache" ]]; then
        echo "No shards in $data or usable seqs.pt. Searching for candidate paths (no job needed)."
        find "$HOME" "/scratch-shared/$USER" -maxdepth 6 -type f \
            \( -name 'shard*.pt' -o -name 'seqs.pt' \) -printf '%h/%f\n' 2>/dev/null | sed -E 's@/shard[^/]*.pt$@@' | sort -u || true
        exit 1
    fi
    echo "Exploratory original DFlash only. Confirm cache is Qwen3-8B greedy data. Lag split unavailable."
    source_args=(--cache "$cache")
fi
echo "Input: ${source_args[*]}"
mode=${1:-run}
case "$mode" in
    --prepare|--check) ;;
    run) cd "${SLURM_SUBMIT_DIR:?Use sbatch to run the experiment}" ;;
    *) echo "Use --prepare or --check on the login node"; exit 2 ;;
esac
module purge
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null \
  || { module load 2023 && module load Python/3.11.3-GCCcore-12.3.0; }
source "${HSPEC_VENV:-$HOME/venvs/hspec}/bin/activate"
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}}
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
echo "Checking model files in $HF_HUB_CACHE"
if [[ $mode == --prepare ]]; then
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    mkdir -p "$HF_HUB_CACHE"
fi
python - "$mode" <<'PY'
import json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download, try_to_load_from_cache

def cached(repo, name):
    f = try_to_load_from_cache(repo, name, cache_dir=os.environ["HF_HUB_CACHE"])
    return Path(f) if isinstance(f, str) and Path(f).is_file() and Path(f).stat().st_size else None

def ready(repo):
    if not cached(repo, "config.json"):
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        if cached(repo, name):
            return True
        index = cached(repo, name + ".index.json")
        if index:
            parts = set(json.loads(index.read_text())["weight_map"].values())
            return bool(parts) and all(cached(repo, f) for f in parts)
    return False

missing = []
for repo in ("Qwen/Qwen3-8B", "z-lab/Qwen3-8B-DFlash-b16"):
    if not ready(repo) and sys.argv[1] == "--prepare":
        print("Fetching missing files for", repo, flush=True)
        snapshot_download(repo, cache_dir=os.environ["HF_HUB_CACHE"])
    if ready(repo):
        print("Found config and weights:", repo, flush=True)
    else:
        missing.append(repo)
if missing:
    sys.exit("Incomplete cache for " + ", ".join(missing) + ". Run bash snellius/job_exp127.sbatch --prepare on the login node.")
PY
if [[ $mode != run ]]; then exit 0; fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="results/exp127_${SLURM_JOB_ID}"
mkdir -p "$out"
run_arm() {
    echo "Running $1 with $2"
    python -u scripts/exp127_boundary.py "${source_args[@]}" --draft "$2" \
        --anchors "${ANCHORS:-2000}" --out "$out/$1.json"
}
run_arm orig z-lab/Qwen3-8B-DFlash-b16
lag=${LAG_DRAFT:-$HOME/hspec_ckpt/drafter_lag16_fp32}
if [[ ${source_args[0]} == --cache ]]; then
    echo "Lag arm disabled for cache input."
elif [[ -f "$lag/config.json" ]]; then
    run_arm lag "$lag"
else
    echo "Skipped lag arm, missing $lag/config.json. Set LAG_DRAFT to override."
fi
echo "Results in $out"
