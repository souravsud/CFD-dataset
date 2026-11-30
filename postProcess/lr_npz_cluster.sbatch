#!/bin/bash
# LR (4x) post-processing on Deucalion: OpenFOAM cases -> maps.npz + fields.npz.
#
# Runs postProcess/batch_process_npz_lr.py (LR defaults: nz 61, aoi 0.17391,
# fixed_nk 48; HR batch_process_npz.py underneath, with the terrain-map transpose
# fix) over every finished case in the LR cluster tree. Cases that already have
# dataset/data/<case>/fields.npz are skipped, so it can be resubmitted as more
# cases finish.
#
# One-time: copy the three scripts next to this file on the cluster:
#   rsync -a postProcess/{batch_process_npz_lr.py,batch_process_npz.py,log_features.py,lr_npz_cluster.sbatch} \
#       deucalion:/projects/F202511947CPCAA2/2_CFD_Dataset_LR/postProcess/
# Submit from that directory:
#   cd /projects/F202511947CPCAA2/2_CFD_Dataset_LR/postProcess && sbatch lr_npz_cluster.sbatch
# Extra arguments go to batch_process_npz_lr.py, e.g. to skip cases still solving:
#   sbatch lr_npz_cluster.sbatch --exclude case_00051 case_00792 case_00794
#
#SBATCH --job-name=lr_npz
#SBATCH --account=f202511947cpcaa2x
#SBATCH --partition=normal-x86
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=lr_npz_%j.log
#SBATCH --error=lr_npz_%j.log

set -euo pipefail

source /projects/F202511947CPCAA2/0_venv/ml_env/bin/activate

LR_ROOT="/projects/F202511947CPCAA2/2_CFD_Dataset_LR"
CASES_DIR="$LR_ROOT"                 # case_* dirs; dataset/ and postProcess/ are ignored (no time dirs)
OUTPUT_DIR="$LR_ROOT/dataset"        # npz go to $OUTPUT_DIR/data/<case>/
SCRIPT_DIR="$LR_ROOT/postProcess"

echo "Starting LR post-processing: $(date)"
echo "Cases dir:  $CASES_DIR"
echo "Output dir: $OUTPUT_DIR/data"

python "$SCRIPT_DIR/batch_process_npz_lr.py" "$CASES_DIR" --output "$OUTPUT_DIR" "$@"

echo "Finished: $(date)"
