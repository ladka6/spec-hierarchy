#!/usr/bin/env bash
#SBATCH --job-name=exp132_135
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=18
#SBATCH --time=04:00:00
#SBATCH --output=exp132_135-%j.out
set -euo pipefail
module purge
module load 2024 2>/dev/null && module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null \
  || { module load 2023 && module load Python/3.11.3-GCCcore-12.3.0; }
source "${HSPEC_VENV:-$HOME/venvs/hspec}/bin/activate"
export HF_HOME=${HF_HOME:-/scratch-shared/$USER/hf}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}}
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
run=${RUN130:-/scratch-shared/$USER/exp130/run.3QcdZYxz}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for f in "$run"/{prompts,paired}.json "$run"/lag{16,96}/{config.json,model.safetensors}; do
    [[ -s "$f" ]] || { echo "Missing $f"; exit 1; }
done
python - "$run" <<'PY'
from pathlib import Path
import sys,json
sys.path.insert(0,'scripts')
from exp130 import read_split,digest,TARGET,DRAFT
from transformers import AutoConfig
root=Path(sys.argv[1])
src=json.loads((root/'paired.json').read_text())
if digest(read_split(root,'test'))!=src['test_hash']:
    sys.exit('Exp130 test data changed')
for m in (TARGET,DRAFT):
    AutoConfig.from_pretrained(m,local_files_only=True)
print('Exp130 test hash verified, paired windows:',len(src['rows']))
PY
if [[ ${1:-} == --check ]]; then exit 0; fi
out="results/exp132_135_${SLURM_JOB_ID}"
mkdir -p "$out"
python -u scripts/exp132_135.py "$run" "$out/diagnostics.json"
echo "Saved $out/diagnostics.json"
