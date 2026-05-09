# HPC Quick Start — Pipeline v2

## What runs on HPC

Only **Stage 03 (parse)** needs HPC. Stages 01 (segment) and 02 (OCR) are already
complete locally. The parse script takes OCR text CSVs as input — no images needed.

---

## 1. Upload files

From your local machine, upload only what Stage 03 needs:

```bash
HPC="k2476383@hpc.create.kcl.ac.uk"
HPC_DIR="/scratch/users/k2476383/ottoman/pipeline_v2"

# Create remote directory structure
ssh $HPC "mkdir -p $HPC_DIR/03_parse $HPC_DIR/config $HPC_DIR/output $HPC_DIR/slurm $HPC_DIR/logs"

# Stage 03 script and config
rsync -avz pipeline_v2/03_parse/parse.py         $HPC:$HPC_DIR/03_parse/
rsync -avz pipeline_v2/config/pipeline_config.yaml $HPC:$HPC_DIR/config/
rsync -avz pipeline_v2/slurm/03_parse.sh          $HPC:$HPC_DIR/slurm/
rsync -avz pipeline_v2/hpc_environment.yml         $HPC:$HPC_DIR/

# OCR input CSVs (the only data Stage 03 reads)
rsync -avz --progress pipeline_v2/output/ocr_vol*.csv $HPC:$HPC_DIR/output/
```

Total upload size: ~50–100 MB (5 OCR CSVs, no images).

---

## 2. Set up environment (run once on HPC)

```bash
ssh k2476383@hpc.create.kcl.ac.uk
cd /scratch/users/k2476383/ottoman/pipeline_v2

# Check CUDA version and update hpc_environment.yml if needed
module load cuda && nvcc --version

# Create environment (micromamba preferred)
micromamba env create -f hpc_environment.yml

# Or with conda:
# module load anaconda3
# conda env create -f hpc_environment.yml

# Verify CUDA is visible
micromamba activate ottoman_v2
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.version.cuda)"
```

---

## 3. Pre-download model weights (optional but recommended)

Model weights (~16 GB bfloat16) will be downloaded on first run to
`/scratch/users/k2476383/.cache/huggingface`. Pre-downloading avoids
timeouts during the batch job:

```bash
# In an interactive GPU session (srun or interactive partition)
srun --gres=gpu:1 --mem=32G --time=1:00:00 --pty bash

cd /scratch/users/k2476383/ottoman/pipeline_v2
micromamba activate ottoman_v2
export HF_HOME="/scratch/users/k2476383/.cache/huggingface"

python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
AutoTokenizer.from_pretrained('Qwen/Qwen3-8B')
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-8B', torch_dtype=torch.bfloat16)
print('Download complete.')
"
exit
```

---

## 4. Submit the parse job

```bash
cd /scratch/users/k2476383/ottoman/pipeline_v2
mkdir -p logs

# Submit all 5 volumes in parallel
sbatch slurm/03_parse.sh

# Monitor
squeue -u k2476383
tail -f logs/parse_vol1_*.out
```

Each volume is an independent array task — they run simultaneously and each
writes to its own `output/parsed_vol{N}.csv`. If one task fails or is
preempted, resubmit only that volume:

```bash
sbatch --array=3 slurm/03_parse.sh   # re-run volume 3 only
```

Resume is automatic: already-parsed entries are skipped (matched by `entry_img`).

---

## 5. Retrieve results

```bash
# From your local machine:
HPC="k2476383@hpc.create.kcl.ac.uk"
rsync -avz $HPC:/scratch/users/k2476383/ottoman/pipeline_v2/output/parsed_*.csv \
    pipeline_v2/output/
```

Then merge (or let `parse.py` merge on a local re-run with `--volumes 1 2 3 4 5`):

```bash
# Quick merge locally
python -c "
import pandas as pd, glob
dfs = [pd.read_csv(f, encoding='utf-8-sig') for f in sorted(glob.glob('pipeline_v2/output/parsed_vol*.csv'))]
pd.concat(dfs, ignore_index=True).to_csv('pipeline_v2/output/parsed_all.csv', index=False, encoding='utf-8-sig')
print('Merged:', sum(len(d) for d in dfs), 'rows')
"
```

---

## Expected throughput

| GPU | ~s/entry | 5,800 entries/vol |
|---|---|---|
| V100 16 GB | 5–10 s | 8–16 h |
| A100 40 GB | 3–6 s | 5–10 h |
| Older P100 | 10–20 s | 16–32 h |

All 5 volumes run in parallel (array job), so wall-clock time = single-volume time.
The SLURM time limit is set to 20 h; adjust `--time` in `slurm/03_parse.sh` if needed.

---

## Troubleshooting

**CUDA out of memory**
→ Qwen3-8B in bfloat16 needs ~16 GB. Request `--mem=32G` and ensure you have a
  16 GB+ GPU (V100, A100). If unavailable, use `Qwen/Qwen3-4B` via `--model`.

**Module load errors**
→ Replace `module load cuda` / `module load anaconda3` in `03_parse.sh` with
  whatever your HPC uses (`module avail cuda` to check).

**HuggingFace download fails (firewall)**
→ Some HPCs block outbound connections from compute nodes but allow them from
  login nodes. Pre-download the weights in an interactive login-node session
  with `HF_HOME` pointing to scratch.

**Job preempted / time limit hit**
→ Resume by resubmitting. The script skips already-parsed entries automatically.
