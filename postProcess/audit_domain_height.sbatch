#!/bin/bash
#SBATCH --job-name=audit_domain_height
#SBATCH --account=f202511947cpcaa2x
#SBATCH --partition=normal-x86
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=audit_domain_height_%j.out

# Usage (from the folder holding this script and audit_domain_height.py):
#   sbatch audit_domain_height.sbatch [dataset_root] [out_dir]
DATASET=${1:-/home/souravsudhakaran/dataset/1_CFD_Dataset}
OUT=${2:-$SLURM_SUBMIT_DIR/domain_height_audit_$SLURM_JOB_ID}

module purge
module load Python 2>/dev/null || echo "no Python module, using system python3"
module load matplotlib 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
python3 --version

python3 audit_domain_height.py "$DATASET" -o "$OUT" -j "${SLURM_CPUS_PER_TASK:-1}"
