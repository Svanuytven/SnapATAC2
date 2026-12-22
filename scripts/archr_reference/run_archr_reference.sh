#!/bin/bash
# Runs both reference scripts as one Slurm job. Submit from the folder that holds them:
#
#   sbatch run_archr_reference.sh
#
# Settings can be changed below or passed in, for example:
#   sbatch --export=ALL,ARCHR_SRC=$VSC_DATA/ArchR,MACS=$VSC_DATA/miniforge3/envs/atac/bin/macs2 run_archr_reference.sh
#
#SBATCH --job-name=archr_reference
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=archr_reference_%j.log
# Add what your cluster requires, for example on the VSC KU Leuven clusters:
##SBATCH --clusters=wice
##SBATCH --account=CHANGE_ME

set -euo pipefail

SCRIPT_DIR="${SCRIPT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
OUT="${OUT:-${VSC_SCRATCH:-$HOME}/archr_reference_$(date +%Y%m%d)}"
ARCHR_SRC="${ARCHR_SRC:-${VSC_DATA:-$HOME}/ArchR}"         # your clone of Svanuytven/ArchR
CONDA_BASE="${CONDA_BASE:-${VSC_DATA:-$HOME}/miniforge3}"   # leave empty if R is not in conda
R_ENV="${R_ENV:-archr}"                                     # conda environment with R and ArchR
MACS="${MACS:-}"                                            # macs2 or macs3; empty: search PATH

# Modules can put libraries on LD_LIBRARY_PATH that break MACS2
# ("undefined symbol: __log_finite"), so start from a clean environment.
module purge 2>/dev/null || true
if [[ -n "$CONDA_BASE" ]]; then
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$R_ENV"
fi

if [[ -z "$MACS" ]]; then MACS="$(command -v macs2 || command -v macs3 || true)"; fi
if [[ -z "$MACS" ]]; then echo "MACS2 or MACS3 not found; set MACS=<path>" >&2; exit 1; fi
if ! "$MACS" callpeak -h 2>&1 | grep -q -- "--shift SHIFT"; then
  echo "$MACS does not run or has no --shift option" >&2; exit 1
fi

echo "Scripts:   $SCRIPT_DIR"
echo "Output:    $OUT"
echo "ArchR src: $ARCHR_SRC ($(git -C "$ARCHR_SRC" rev-parse --short HEAD 2>/dev/null || echo 'not a git clone'))"
echo "MACS:      $MACS ($("$MACS" --version 2>&1))"
echo "R:         $(command -v Rscript)"

Rscript "$SCRIPT_DIR/01_pseudobulk_rules.R" --out "$OUT"
# 02 writes everything, then exits with status 1 if one of its own checks failed.
status=0
Rscript "$SCRIPT_DIR/02_archr_reference.R" --out "$OUT" --macs "$MACS" --archr_src "$ARCHR_SRC" || status=$?

# Independent check in Python (numpy, pandas, scipy); skipped if they are missing.
PYTHON="${PYTHON:-python3}"
FRAGMENTS="$(Rscript -e 'cat(system.file("testdata", "PBSmall.tsv.gz", package = "ArchR"))')"
if "$PYTHON" -c "import numpy, pandas, scipy" 2>/dev/null; then
  "$PYTHON" -I "$SCRIPT_DIR/03_check_reference.py" --reference "$OUT/reference" --fragments "$FRAGMENTS" \
    | tee "$OUT/check_report.txt" || status=1
else
  echo "Skipped 03_check_reference.py: set PYTHON to an interpreter with numpy, pandas and scipy." >&2
fi

echo "Copy $OUT/reference into the SnapATAC2 fork; $OUT/work is not needed there."
exit "$status"
