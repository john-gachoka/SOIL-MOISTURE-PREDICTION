#!/bin/bash
#SBATCH --job-name=sm_obj2_train
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300000
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/lustre/users/johngachoka/SOIL-MOISTURE-PREDICTION/outputs/logs/slurm_%x_%j.out
#SBATCH --error=/scratch/lustre/users/johngachoka/SOIL-MOISTURE-PREDICTION/outputs/logs/slurm_%x_%j.err

# --- Working Directory Setup ---
PROJECT_DIR=/scratch/lustre/users/johngachoka/SOIL-MOISTURE-PREDICTION
cd "$PROJECT_DIR" || exit 1
export PYTHONPATH="${PYTHONPATH}:${PROJECT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

# --- Environment Setup ---
module purge
module load applications/eng/gpu/python/conda-26.1.0-python-3.12-vLLM
source /scratch/lustre/apps/eng/gpu/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/lustre/users/$USER/envs/mkfe_env

# --- Diagnostics ---
echo "Job started on: $(date)"
echo "Running on node: $(hostname)"
echo "Running from: $(pwd)"
echo "Using python: $(which python)"

# --- Output Directory Creation ---
mkdir -p outputs/logs
mkdir -p outputs/figures
mkdir -p outputs/metrics
mkdir -p models
mkdir -p data/predictions

# ======================================================================
# RUN THE PIPELINE
# ======================================================================

echo "=================================================="
echo "STAGE 1: Training Random Forest Baseline..."
echo "=================================================="
python -u -m src.train --config src/configs/rf_baseline.yaml --stride 2

echo "=================================================="
echo "STAGE 2: Training Tuned XGBoost..."
echo "=================================================="
python -u -m src.train --config src/configs/xgb_tuned.yaml --stride 2

echo "=================================================="
echo "STAGE 3: Training Final Hindcast Model..."
echo "=================================================="
python -u -m src.train --config src/configs/hindcast.yaml --stride 2

echo "=================================================="
echo "ALL STAGES COMPLETE"
echo "Job finished on: $(date)"
echo "=================================================="