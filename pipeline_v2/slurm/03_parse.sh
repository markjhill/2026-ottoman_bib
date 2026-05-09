#!/bin/bash
#SBATCH --job-name=ottoman_parse
#SBATCH --output=logs/parse_vol%a_%j.out
#SBATCH --error=logs/parse_vol%a_%j.err
#SBATCH --time=20:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --array=1-5

# Stage 03: Parse OCR text with Qwen3 LLM
#
# Array job: one task per volume (1–5), all run in parallel.
# Throughput estimate on a V100/A100: ~5–15 s/entry.
# ~5,800 entries/volume → 8–24 hours worst case; 20 h limit is safe.
#
# Resume: script skips already-parsed entries automatically (matched by
# entry_img filename in the output CSV). Resubmit the array if interrupted.
#
# Submit:
#   mkdir -p logs
#   sbatch slurm/03_parse.sh
#
# Re-run a single volume (e.g. volume 3 only):
#   sbatch --array=3 slurm/03_parse.sh

set -e

VOLUME=$SLURM_ARRAY_TASK_ID
PROJECT_DIR="/scratch/users/$USER/ottoman/pipeline_v2"

echo "======================================================================"
echo "STAGE 03 — PARSE OCR TEXT — VOLUME $VOLUME"
echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Array ID:  $SLURM_ARRAY_TASK_ID"
echo "Node:      $SLURM_NODELIST"
echo "GPU:       $CUDA_VISIBLE_DEVICES"
echo "Started:   $(date)"
echo "======================================================================"

# ── Modules ────────────────────────────────────────────────────────────────
module purge
module load cuda
module load anaconda3

# ── Activate environment ───────────────────────────────────────────────────
# Try micromamba first (used in previous HPC runs), fall back to conda
if command -v micromamba &>/dev/null; then
    eval "$( /scratch/users/$USER/bin/micromamba shell hook --shell bash )"
    micromamba activate ottoman_v2
else
    eval "$(conda shell.bash hook)" 2>/dev/null || true
    source activate ottoman_v2
fi

# ── Environment variables ──────────────────────────────────────────────────
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# HF/Torch caches — parse.py auto-redirects these if /scratch/users/$USER exists,
# but set them explicitly here as well for clarity.
export HF_HOME="/scratch/users/$USER/.cache/huggingface"
export TORCH_HOME="/scratch/users/$USER/.cache/torch"

mkdir -p "$HF_HOME" "$TORCH_HOME"

# ── Run ────────────────────────────────────────────────────────────────────
cd "$PROJECT_DIR"

echo ""
echo "Parsing volume $VOLUME..."
echo "Model: Qwen/Qwen3-8B"
echo ""

python 03_parse/parse.py \
    --volumes "$VOLUME" \
    --model Qwen/Qwen3-8B \
    --device cuda \
    --save-frequency 50

echo ""
echo "======================================================================"
echo "STAGE 03 COMPLETE — VOLUME $VOLUME"
echo "Ended: $(date)"
echo ""
echo "Output: $PROJECT_DIR/output/parsed_vol${VOLUME}.csv"
echo "======================================================================"
