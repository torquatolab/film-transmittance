#!/bin/bash
#SBATCH --job-name=solver-options
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# -boundary, -real_fields, -unit_cell and the reference settings check.
# Submit from the repository root; optional env: CODE, WORK (new output directory).
set -euo pipefail
export PATH=${FILM_MEEP_BIN:-/scratch/gpfs/TORQUATO/sd2402/conda_envs/film-meep/bin}:$PATH
CODE=${CODE:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}
python "$CODE/tests/test_solver_options.py" "${WORK:-$PWD/solver-options-$SLURM_JOB_ID}" --jobs "$SLURM_CPUS_PER_TASK"
