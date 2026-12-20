#!/bin/bash
#SBATCH --job-name=film-voxel
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:30:00
#SBATCH --constraint=amd
#SBATCH --output=film-voxel-%j.out
#SBATCH --error=film-voxel-%j.err
# Voxel film (.npz/.tif), sized for one 256^3 structure at RES=100 and MAXT=200: measured
# peak 20 GB, about 1.2 h expected. --time is twice that because node speed varies
# and a timed-out run is lost. It grows with MAXT. Other sizes, as options to sbatch:
#   64x64x256 unit cell: --ntasks=8 --mem-per-cpu=1G --time=00:30:00
#   4 DarkGreen crops, MAXT=2000 NCROPS=4: --mem-per-cpu=1G --time=12:00:00
#   512^3:               --ntasks=32 --mem-per-cpu=8G --time=10:00:00
# More ranks finish sooner but use more core-hours (README.md, Della section).
# Only spectra are written. NO_FIELDS=0 also saves the fields, which needs far more memory
# and disk (about 56 GB extra of each for 256^3).
#   INPUT=/path/film.npz VOXEL_SIZE=0.01 MAXT=200 RUN_DIR=/path/out sbatch della_voxel.slurm
# Set variables in front of sbatch, as above: --export=ALL,CROP=... breaks CROP at its commas.
# NCROPS=N averages N lateral crops of a non-periodic stack with run_crops.sh; the crops run
# one after another, so multiply --time by N.

set -eo pipefail
: "${INPUT:?set INPUT to the .npz or .tif file}"
: "${VOXEL_SIZE:?set VOXEL_SIZE (micrometers per voxel)}"
: "${MAXT:?set MAXT (see the family table in README.md)}"
: "${RUN_DIR:?set RUN_DIR to a new output directory}"
cd "${SLURM_SUBMIT_DIR:?Submit from the package directory}"
module purge
module load anaconda3/2026.7
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${FILM_ENV:-film-meep}"
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export NP="$SLURM_NTASKS" INPUT VOXEL_SIZE MAXT NO_FIELDS="${NO_FIELDS:-1}"
if [[ -n ${NCROPS:-} ]]; then
    bash ./run_crops.sh "$INPUT" "$NCROPS" "$RUN_DIR"
else
    bash ./run_spectrum.sh "$RUN_DIR"
fi
