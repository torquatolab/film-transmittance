# Transmittance through a patterned film

This package uses 3D Meep FDTD to calculate broadband power transmittance (plus
signed reflectance, and optionally absorption) of a finite-thickness film
patterned with a periodic 2D array of disks or squares. The pattern is extruded
along z through the film thickness. Boundaries are periodic in x/y, with PML in
z; a normally incident plane wave travels toward negative z. Particles may be
metals (Ag, Au, Cu) or dielectrics. It models an infinite periodic film, not an
isolated object. A 3D voxel array (`.npz` or `.tif`) can also be used as the
film; see "Voxel input" below.

| File | Purpose |
|---|---|
| `film_transmittance.py` | The simulation: reference or sample run, spectrum and field output |
| `film_fdtd_utils.py` | Helpers: pattern-file readers, geometry, materials, Courant factor, stopping condition |
| `run_spectrum.sh` | Runs the reference and sample stages with shared settings |
| `della.slurm` | Princeton Della batch template for `run_spectrum.sh` |
| `della_voxel.slurm` | The same for a full-size voxel film (16 ranks, spectra only), optionally crop-averaged |
| `voxel_io.py` | Voxel input: reads `.npz`/`.tif` arrays, checks JSON sidecar fractions |
| `voxel_geometry.py` | Voxel input: axis orientation, crop, MaterialGrid film, grid alignment |
| `voxel_crop.py` | Chooses lateral crops of a non-periodic stack with well-matching faces |
| `run_crops.sh` | Voxel input: runs `run_spectrum.sh` on several crops of one stack and averages them |
| `average_spectra.py` | Mean and crop-to-crop spread of several spectrum tables, plus band averages |
| `reflectance_colour.py` | Colour of a reflectance spectrum: CIE XYZ, chromaticity, luminous reflectance, sRGB, half-reflectance edge |
| `tests/` | Validation scripts and Della job files used to check the voxel input (see `tests/README.md`) |
| `examples/one_disk.txt` | Example pattern: one disk per square unit cell |
| `patches/` | Optional Meep patch and installer needed for checkpoint/restart |
| `environment.yml` | Conda environment with MPI-enabled Meep 1.31.0 |

These two Python files were previously named `2D_plasmonic_film.py` and
`shared_FDTD.py`. Meep prefixes flux files with the script name, so reference
flux files written by the old script (`2D_plasmonic_film-*refl-flux.h5` and its
`.meta.json`) are not found by the renamed script. Rerun the reference stage,
or rename those two files to the `film_transmittance-` prefix.

## Install and run

Use Linux or WSL and Conda. Meep is **pymeep**, not the unrelated pip package
named `meep`. The environment pins a version covered by the included patch.

```bash
conda env create -f environment.yml
conda activate film-meep
bash run_spectrum.sh results
# Optional parallel run in a NEW directory:
NP=4 bash run_spectrum.sh results-mpi
```

The example is one silver cylinder per 0.2 by 0.2 micrometer unit cell, area
fraction 0.2, thickness 0.1 micrometer, x polarization, wavelengths 0.8–1.2
micrometers. `film_fdtd_utils.py` is the only local Python dependency. NumPy and Meep
(including its material library) are required; matplotlib supports optional plots.
`reflectance_colour.py` also needs colour-science (in `environment.yml`; in an existing
environment, `pip install colour-science`).

## Why two runs?

1. **Reference run (`-ref`):** removes the entire film, including its matrix,
   and measures the incident spectrum in vacuum. It also saves the incident
   reflection-monitor DFT fields for subtraction in the sample run.
2. **Sample run:** loads that reference, simulates the film, and divides the
   transmitted flux by the incident flux. Subtracting incident fields at the
   upper monitor separates reflection from illumination.

The wrapper runs both stages in order with identical settings. Preserve the
reference files together in the run directory: `incident_inc_flux.npy`,
`film_transmittance-incidentrefl-flux.h5`, and its `.meta.json` (the stem is
`-tempname`, here `incident`).
Use the same geometry input (even for `-ref`), cell, resolution, source,
frequencies, monitor layout, Meep build, and MPI rank count for both stages.
The sample run refuses a reference written with a different rank count, structure, cell,
resolution, wavelength range, polarization, z spacing, boundary, or field type. The Meep
build and `-eps`/`-eps_ref` are not checked.
Use a new directory whenever parameters change; do not run two jobs in one directory.

## Output and customization

`results/sample_trans-x.txt` has four columns (comment lines begin with `#`):

| Column | Meaning |
|---|---|
| 1 | Vacuum wavelength in micrometers |
| 2 | Power transmittance T |
| 3 | Signed reflected/incident flux ratio; physical reflectance is its negative |
| 4 | Signed incident flux (normally negative because illumination travels −z) |

Wavelengths appear in descending order. Multiply T by 100 for percent.
The script also saves field arrays and coordinate/weight arrays; it is not a
flux-only solver. For `-saveas sample` these are `sample_{x,y,z,w}.npy` and, per
frequency, `sample__ka-<k>-<component>.npy`, where `<k>` is the angular
wavenumber rounded to four decimals. `-JouleHeating` adds absorption A as column 4, moving incident
flux to column 5, and saves additional fields; the run exits nonzero (after
writing the table) if max |T + |R| + A − 1| reaches 0.05. Without it, A can be
estimated as 1 − T + (column 3), since column 3 is the negative of the physical
reflectance, after verifying numerical convergence. The comment header records
the file, `dsrc`, `ddet`, `dpml`, and the stopping settings.

Edit the shared `common` array in `run_spectrum.sh` to change the calculation.
Lengths use 1 micrometer as the unit; resolution is pixels per micrometer.
`-ks` takes two angular wavenumbers: k = 2π / wavelength (micrometers), with
kmin first. Use at least two frequencies. Keep `dsrc > ddet > 0` so the
reflection monitor is between the source and film. Invalid frequency settings
are rejected at startup; a violated monitor order only prints a warning,
because the script's own defaults (`-dsrc 0.3 -ddet 0.3`) violate it. Select
polarization x or y; any other value (including the script's default, `z`) runs
an Ex source with a warning.
`-eps` accepts Ag, Au, Cu, Ag_Drude, or a numeric dielectric constant;
`-eps_ref` sets the film matrix, while the exterior remains vacuum.

`examples/one_disk.txt` is a tab-separated point file: dimension 2, two lattice
basis rows, then x/y positions in the uncentered cell. Use an axis-aligned
rectangular cell. With `-is_point`, `-phi` sets particle area fraction. Packing
files without `-is_point` instead require the radius in the fifth column of
each particle row. `-particle` selects `disk` (default; becomes a cylinder),
`square`, or `diamond` (a square rotated 45°); squares become blocks.
An empty `-load` gives vacuum, not a uniform film. `-Z2` and polygonal
`.Dispersion` packings are not implemented and are rejected.

`RES=120` changes example resolution; `EPS=4` selects a dielectric example.
The supplied resolution is a starting point, not a convergence claim. Do not
lower it for silver: the script uses Courant factor 0.5 for these materials,
and the Ag example diverged (`simulation fields are NaN or Inf`) at `RES` 40,
50, and 60, while 70 and 80 ran. At `RES=40`, Courant 0.4 was stable. Refine
resolution, PML/separations, and DFT tolerance until the spectrum is stable.
`MAXT=200` (the non-voxel example's default) is a **simulation-time ceiling**, not seconds of wall time; reaching
it produces output without proving convergence. The log then contains a
`WARNING: run reached the -maxt ... ceiling` line; increase the ceiling if so.

## Voxel input

`-load` with a `.npz` (array under `-voxel_key`, default `g`), `.tif`, or `.tiff`
file uses a 3D binary array as the whole film instead of an extruded pattern.
Nonzero voxels are solid (`-eps`); zero voxels are the matrix (`-eps_ref`);
outside the film is vacuum. `-voxel_size` (micrometers per voxel) is required.
The film normal is stored axis `-normal_axis` (default 0, the frame axis of a
TIFF stack); the other two axes become y and x in stored order. Lx, Ly, and the
thickness come from the array, so `-tfilm`, `-phi`, `-is_point`, and
`-scale2sim` do not apply. `-crop z0:z1,y0:y1,x0:x1` (stored axis order,
half-open) simulates a sub-block. A JSON sidecar next to an `.npz` is checked:
the solid fraction must match `phi1_realized`, or else `phi2_realized`.

```bash
INPUT=path/structure.npz VOXEL_SIZE=0.01 MAXT=<family value> bash run_spectrum.sh results-voxel
INPUT=stack.tif VOXEL_SIZE=0.01 MAXT=<family value> CROP=0:258,0:57,16:134 bash run_spectrum.sh results-tif
```

The voxel example in `run_spectrum.sh` uses the production settings: `-res 100`,
`-tpml 1.5 -pml_stretch 3` (PML 1.17 micrometers thick), 201 frequencies over 380–780 nm
(`NFREQS` overrides), `-dsrc 0.4 -ddet 0.2 -dpml 0.3`, and `-dft_tol 1e-8
-dft_nconsec 3`. `MAXT` has no default for voxel input: these structures
generally do not meet the DFT stopping criterion and stop at the ceiling, so the
ceiling is a fixed value per structure family, taken from convergence runs.
`-pml_stretch` defaults to 3 for any voxel input and to 1 otherwise; the non-voxel
example is unchanged.

| Family (voxel size 10 nm, n = 1.55, res 100) | `MAXT` | Settled by (run length) |
|---|---|---|
| SHU packings (`data/shu`, 256³) | 200 | t = 150 (dense, φ₂ = 0.45), 50 (dilute, φ₂ = 0.05) (400) |
| GRF, 256³ | 200 | 125 (800) |
| DHU and DRM, 192³ | 200 | 150 and 100 (400) |
| MRJ, 512³ | 350 | 250 (500) |
| Periodic: gyroid, Schwarz P and D, square channel | 2500 | 575–1950 (2000–4000), see below |
| Periodic: circular channel | 2800 | 2250 (4000) |
| TIFF stacks, crop-averaged spectrum | 2000 | 1600 for the average of 4 DarkGreen crops (3000) |

"Settled" means that from that time to the end of a much longer run, every
20-band average of T and R changed by at most 0.01, the median per-wavelength
change of T was at most 0.002, and the band-averaged T + |R| − 1 was within
0.01; `MAXT` is that time rounded up to a multiple of 50 and multiplied by 1.25, then
rounded up for the table.
Single periodic structures settled at: gyroid 1950, 1200, 575 (φ₂ = 0.3, 0.5, 0.7), Schwarz P
750, Schwarz D 900, square channel 1525, 900, 1000 (φ₂ = 0.3, 0.5, 0.7).

Single wavelengths on narrow resonances settle much later. After 1.25 times its own settled
time, T or R of a periodic film still moved by up to 0.12 (circular channel, 689 nm), and by
more than 0.01 at 1–11% of wavelengths; for the SHU, GRF, DHU and DRM films it moved by at most
0.03. Three of the four single DarkGreen crops did not settle by t = 3000: one resonance at 677 nm decays with a time constant of about 4700, and T + |R|
there is still 0.23 below 1 (energy stored in the film, not growth). For band averages of T
and R alone the 4-crop average is within 0.01 from t = 50; the energy balance is what needs 1600.
The table rests on one or two files per family; check a new family with `-snapshot_dt`
before a campaign.

The voxel spectrum header records how the run ended: `# stopped: maxt ceiling`
or `# stopped: dft converged`.

`-snapshot_dt DT` (sample runs with `-ScattPower`; ignored for `-ref`; not with
`-JouleHeating`) writes the spectrum table every DT simulation time units to
`<saveas>_snapshots/trans-<pol>-t<time>.txt`, from the flux data accumulated so
far, with the same columns, format, and computation as the final table (the
snapshot header has no `stopped:` line). The final table is unchanged by the
option. Comparing snapshots shows when T and R stop changing, which is how a
family's `MAXT` is chosen.

Two options make voxel runs cheaper. `run_spectrum.sh` turns both on for voxel input;
`REAL_FIELDS=0` or `UNIT_CELL=0` turns one off:

- `-real_fields` uses real instead of complex time-domain fields. On one gyroid unit cell
  it was 2.5 times faster (1.9 times for a 256³ film on 32 ranks), and T differed by at most 9e-5 at t = 1000. In a run stopped
  while the film still rings the two differ more (0.008 at t = 50), but by far less than
  the error from stopping early.
- `-unit_cell` simulates one lateral period when the array repeats exactly along x or y
  (16 times fewer cells for the 256³ benchmarks with four periods per side). Arrays that do
  not repeat are unchanged.

The voxel spectrum header also records how many wavelengths have T or R outside [0, 1]
and, for lossless films, the energy balance; the run prints a warning if either is off by
more than 0.01. A balanced spectrum is not proof of accuracy: reflections from the z
boundary conserve energy too.

The array is placed with `mp.MaterialGrid`, one sample per voxel, and wraps around at the
lateral cell edges. The film is raised by 1e-8 pixel so that exactly one of its two outer
faces counts as film. Before December 2026 rounding decided this, and some combinations of
thickness, `-tpml`, and `-ks` gave a film one E_z layer too thick. Use
`-res` equal to an integer multiple of `1/voxel_size`: the lateral block centre
and the film z position are shifted by at most half a pixel so voxel faces lie
midway between grid nodes (the log prints the shift). Keep
`-interface_averaging` off; it was less accurate in every test. The x/y
boundaries are periodic, so the array is treated as one period of an infinite
film. For stacks that are not periodic, `voxel_crop.best_crop()` finds the
lateral crop whose opposite faces match best, and `voxel_crop.select_crops()`
returns several low-seam crops whose lateral offsets differ by at least 25% of
the smaller lateral extent on one axis (they may overlap). `-no_fields` skips the volume
field arrays (spectra only); `-field_wavelengths` saves them only at listed
wavelengths. Reference and sample runs must use the same file, crop, voxel
size, and normal axis; the sample run refuses a reference that differs.

For a TIFF stack, report the spectrum averaged over several crops rather than
one crop:

```bash
VOXEL_SIZE=0.01 MAXT=<family value> BANDS=20 bash run_crops.sh stack.tif 5 results-crops
DRY=1 VOXEL_SIZE=0.01 MAXT=<family value> bash run_crops.sh stack.tif 5 results-crops  # print only
```

`run_crops.sh STACK N OUTDIR` selects up to N crops with
`python voxel_crop.py STACK --n N` (one `-crop` string per line; `--json` saves
the scores; `MIN_OFFSET_SEP` / `--min_offset_sep` lowers the required offset
difference when a small stack yields fewer than N crops), runs `run_spectrum.sh` for each into `OUTDIR/crop_<i>` one after
another with the same environment, then runs
`python average_spectra.py OUTDIR/mean_trans-x.txt OUTDIR/crop_*/sample_trans-x.txt`.
The mean table has, per wavelength, mean and standard deviation over crops of T
and of the signed reflectance, the mean of T + |R| − 1, and the number of
crops; its header lists the inputs and flags those that stopped at the `MAXT`
ceiling. `BANDS=K` (`--bands K`) adds `mean_trans-x_bands.txt`: K contiguous
frequency bands, each with the mean and spread over crops of the band-averaged
T and R, for single-number or colour use. The crops overlap, so their spread
indicates the sensitivity to the crop choice, not an independent error bar.

**Known limitations.**
For cells whose lateral period exceeds the wavelength, the former z padding
(`-tpml 0.5`) was not adequate: a periodic unit cell gave an unphysical
T = -0.052 near a diffraction cutoff, and a TIFF crop grew without bound after
t ~ 250; the voxel example now uses `-tpml 1.5`. Runs of these
structures do not meet the DFT stopping criterion and stop at `MAXT`, so the
ceiling must be chosen and checked per structure family. Spectra of one cropped
non-periodic stack depend on the lateral boundary treatment by about 0.02 in T
on average (up to about 0.2 at sharp resonances), which is why TIFF spectra are
averaged over crops; 101 frequencies under-resolved their narrow features,
hence 201.

**Late-time growth and the stretched PML.** When the lateral period exceeds the
wavelength, the PML alone could feed energy back into the film, and the spectrum grew
exponentially at late times (SchoenG, 641.6 nm: T = −2.18 at t = 2000 with
`-tpml 1.5`). Voxel runs now use `-pml_stretch 3`, which acts like a PML three times
thicker at no extra cost. With it that run gives T = 0.985 at t = 2000 with an energy
balance error of 0.008, the same T as PMLs up to 3.9 micrometers thick at t = 1000.
Growth in 2D slabs of permittivity 1.1–2.4 (54 cases): 22 with `-tpml 0.5`, 13 with
`-tpml 1.5`, none with `-tpml 1.5 -pml_stretch 3`. A thin PML with stretching, or
with a wider air gap, only delays the growth. `-boundary absorber` never grows but reflects
diffracted orders (T off by 0.005 in the median and up to 0.17); it is kept for comparison
only. Disk and metal runs keep the unstretched PML unless `-pml_stretch` is given.
No late growth appeared in 15 voxel films and 4 TIFF crops run to t = 400–4000 with the new
setting: the change between snapshots kept falling in all of them.

**Accuracy against independent solutions** (RCWA; normal incidence):

- Away from diffraction thresholds the largest error in T falls as 1/res² (disk film,
  n = 2: 0.21, 0.051, 0.022 at res 50, 100, 150). It sits on narrow resonances, whose
  wavelengths are shifted by about 0.06% at res 100; their heights are right.
- Voxel films are simulated slightly blurred: the permittivity is interpolated between voxel
  centres, so refining `-res` converges to the blurred film, not to sharp cubes. For 10 nm
  voxels at n = 1.55 the two differ by up to 0.05 in T on a grating and by more on narrow
  resonances of a film with fine detail (RCWA of both: up to 0.21, 0.006 on average).
- Against the blurred film, what remains is again a small shift of steep resonances. It does
  not fall steadily with `-res`: for a film of four different layers (0.47–0.51 micrometers,
  10 nm voxels, t = 220) the largest error in T was 0.039, 0.030, 0.007 at res 100, 200, 300,
  and the shift had opposite signs at 100 and 200. Odd and even numbers of pixels per voxel
  probably converge separately, so test convergence at res 100 and 300, or 200 and 400, and
  not at 100 and 200.
- Within about 1% of a threshold λ = L/√(m² + n²), T can be wrong by 0.03–0.07 at any
  resolution. Orders leaving almost parallel to the film are hardly absorbed by a PML of
  any thickness; treat these wavelengths as uncertain.
- Published resonances are reproduced: Bykov & Doskolovich, PRA 92, 013845 (frequency
  within 6e-5 relative, width within 0.14% at 160 pixels per period), and Dossou et al.,
  JOSA A 29, 817 (frequencies within 0.0005 in period/wavelength).

Voxel spectra computed before December 2026 also had a seam error when the material did
not match across the lateral cell edges (T changed by up to 0.53 when a periodic grating
was shifted sideways). It is fixed; recompute such spectra.

## Colour from a reflectance spectrum

`reflectance_colour.py` turns spectrum tables into colours. It reads a
`*_trans-<pol>.txt` table, a `-snapshot_dt` snapshot, or a crop mean from
`average_spectra.py`, and takes the physical reflectance as the negative of the
signed reflectance column (`reflectance`, or `R_mean` in a mean table).

```bash
python reflectance_colour.py results/sample_trans-x.txt
python reflectance_colour.py results-crops/mean_trans-x.txt other/sample_trans-x.txt \
    --names "Film A" "Film B" --csv colours.csv --plot colours.png
```

For each table it prints, and with `--csv` saves:

| Column | Meaning |
|---|---|
| `Y` | Luminous reflectance (0 to 1; 1 for a perfect reflector) |
| `x`, `y` | CIE 1931 chromaticity |
| `X`, `Z` | The other two tristimulus values, on the same scale as `Y` |
| `sRGB` | Display colour as `#rrggbb` (clipped to the sRGB gamut) |
| `edge_nm` | Half-reflectance edge: where the 11-sample running mean of R first falls to half its 400–480 nm mean; `inf` if it never does, `nan` if R is zero over 400–480 nm |

Colours use the CIE 1931 2° observer and the D65 illuminant, with R clipped to
[0, 1] and interpolated onto 5 nm steps; the table must cover 380–780 nm (the
voxel example's range). `--plot` draws a swatch per table and their positions
on the chromaticity diagram. Average crops with `average_spectra.py` first: the
colour of a crop mean is not the mean of crop colours. The edge locates the
long-wavelength fall of a broad blue or green reflection in a speckled
single-configuration spectrum; it cannot be found within five samples (about
20 nm) of 780 nm.

## Checkpoints: continue an interrupted calculation

Checkpoints save the simulation state and accumulated Fourier fields so a long
run can resume without starting over. They are different from reference files:
a checkpoint resumes time evolution; a reference normalizes the spectrum.

Checkpointing is off by default. For this script, use the included Meep
checkpoint patch before enabling it, including for dielectric runs because it
also repairs DFT restoration; without the patch `-checkpoint` is refused. Dispersive metals require their auxiliary
polarization state to be saved. See `patches/README.md` for patch details.
The included installer targets a Linux Conda MPI environment and replaces its
libmeep after making a backup; it needs compilers, Autotools, make, patch,
libtool, and the Meep dependency headers. Build on an allocated compute node
on Della, not as a long-running login-node task.

```bash
# In the activated environment, after installing build prerequisites:
bash patches/install_patched_libmeep.sh --prefix "$CONDA_PREFIX"
bash patches/install_patched_libmeep.sh --verify-only
CHECKPOINT=1 CHECKPOINT_HOURS=0.5 bash run_spectrum.sh results-checkpoint
# If interrupted, repeat exactly the same command to resume.
```

Use `-dft_nconsec 3` (already set by the wrapper): the stock single-check mode
cannot preserve this helper's convergence history, so `-checkpoint` with
`-dft_nconsec 1` is rejected at startup. Periodic dumps occur every
0.5 wall-clock hours in this example, plus a final dump before analysis.
Separate `reference_checkpoints/` and `sample_checkpoints/` contain structure,
fields, convergence history, and a completion marker. Keep each directory
intact, along with reference flux files, and retain identical parameters and
MPI layout when resuming. A partial `.writing` directory is not a checkpoint;
`.old` can recover an interrupted rename. Resubmission is manual; no Slurm
requeue or last-second signal dump is installed. Recent progress since the
last complete checkpoint may be lost. Completed checkpoints are retained.

## Princeton Della

Create `film-meep` on Della using the environment file, then submit from this
package directory on a shared filesystem:

```bash
sbatch della.slurm
# Only after installing and verifying the checkpoint patch:
sbatch --export=ALL,CHECKPOINT=1,RUN_DIR="$PWD/results-checkpoint" della.slurm
```

The script requests one AMD CPU node, eight MPI ranks, 4 GB per rank, and four
hours; no GPU or explicit QOS is needed. Adjust memory/time after a small run.
It uses the Conda environment's matching MPICH launcher. Do not load a different
MPI module on top of it. For optimized multi-node production, ask Princeton
Research Computing to build Meep against the site's MPI and adapt the launcher.
Check the available Anaconda module if the pinned module name is unavailable.
If the environment was created by path rather than by name, set `FILM_ENV` to that path.

For a voxel film, set the variables in front of `sbatch` (`--export` would split `CROP` at
its commas), and scale `--time` with `MAXT`:

```bash
INPUT=/path/film.npz VOXEL_SIZE=0.01 MAXT=200 RUN_DIR=/path/out sbatch della_voxel.slurm
```

The job writes spectra only (`NO_FIELDS=1`). `run_spectrum.sh` on its own saves the fields at
every frequency unless `NO_FIELDS=1` is set; for 256³ voxels that is about 56 GB (calculated),
in memory and again on disk.

Measured requests (AMD EPYC 9654, one node, 10 nm voxels, res 100, real fields, spectra only).
Times include the reference run:

| Film | Ranks | `--mem-per-cpu` | Peak memory | Wall time per unit of `MAXT` | Expected at `MAXT=200` |
|---|---|---|---|---|---|
| 64×64×256 unit cell | 8 | 1G | 2.5 GB | 2.4 s | 0.15 h, 1.2 core-h (one complete run) |
| One DarkGreen crop (258×57×118) | 16 | 1G | 6 GB | 1.7–3.5 s (eight complete runs) | at `MAXT=2000`: 1.4 h, 22 core-h |
| 256³ | 16 | 2G | 20 GB | 15–23 s (three complete runs) | 1.2 h, 20 core-h |
| 256³, faster | 64 | 2G | 54 GB | 9.4 s | 0.6 h, 37 core-h |
| 512³ | 32 | 8G | 178 GB | 79–80 s (one complete run) | 4.7 h, 151 core-h |
| 512³, fewest core-hours tried | 16 | 8G | 108 GB | 156 s (one complete run) | 9 h, 145 core-h |

The 64-rank row comes from timed runs of 200–1,000 steps, scaled to `MAXT`.
Request twice the expected time: node speed varies, and without the checkpoint patch a run
that times out is lost. Memory peaks after the last time step. For other sizes,
`core-hours = 3.7e-9 × C × (MAXT + 8.4) × (ranks/32)^0.54` with
`C = 1e6 × Lx × Ly × (h + 3.54)` cells (micrometers, res 100); 25 complete 16-rank runs cost
0.7–1.5 times this. More than 96 ranks did not speed up 256³ films.
Core binding and cost-based domain splitting made no measurable difference; Intel Cascade Lake
nodes were 1.5 times slower.

Setup references (consulted September 16, 2026):
- [Della](https://researchcomputing.princeton.edu/systems/della)
- [Princeton Python guide](https://researchcomputing.princeton.edu/support/knowledge-base/python)
- [Princeton MPI guidance](https://researchcomputing.princeton.edu/support/knowledge-base/mpi4py)
- [Meep installation](https://meep.readthedocs.io/en/latest/Installation/)

## Validation

Earlier local checks with Meep 1.31.0 (patched libmeep): shell/Python syntax, a
serial dielectric run, a two-rank silver run, and two-rank checkpoint
write/reload. Both reference and sample resumed; the maximum change in the
saved spectrum table after resuming was 3e-7.

Della compute nodes, Meep 1.31.0 from `environment.yml` with stock libmeep:
the wrapper with Ag (1 and 2 ranks) and with `EPS=4`, a `-JouleHeating` Ag run,
a packing-file run, each compared with
the preceding version of the code at `RES=80`. Transmittance, reflectance,
incident flux, field arrays, and flux HDF5 datasets were identical; the
absorption column changed by 2.3e-6 relative when ω stopped being rounded to four
decimals, and the sum-rule error was 5.0e-3. After the file renames, the same
runs plus square and diamond particles gave numerically identical outputs; only
the flux-file prefix and the header text changed. These are workflow checks, not a resolution-convergence study;
`della.slurm` has since been run on Della (December 2026).

An earlier version of this section counted a dielectric checkpoint resume with stock
libmeep as passing. It was not valid: the resumed table was reproducible but wrong (T near
0, signed R near +1, which still satisfies T + |R| = 1). Stock Meep loses part of the
Fourier monitors on resume, so `-checkpoint` now exits at startup unless libmeep is patched.

Voxel input (Della, Meep 1.31.0, stock libmeep; job files in `tests/slurm/`):
all 660 files in the target data set load and match an independent loader voxel
for voxel; the epsilon grid reproduces the voxel layout for odd and even sizes;
a uniform slab and a 7-layer voxel stack match the analytic results to 0.005 at
`-res 100` and 0.0012/0.0005 at `-res 200`; a voxelized `one_disk.txt` matches the
disk path to 0.003, 0.0008, and 0.00013 in T at 20, 10, and 5 nm voxels. With no
voxel input or new flag, every output of the existing examples is identical to
the previous version. MPI rank count, x/y polarization of symmetric cells, and
2x2 lateral tiling give identical spectra.

Production defaults, snapshots and crop averaging (Della, `tests/slurm/d1_*.slurm`):
with no voxel input and no `-snapshot_dt`, every output of the existing examples is
again identical to the previous version. On a 20x16x16 voxel film at 1, 2 and 4
MPI ranks, the final table with `-snapshot_dt` is byte-identical to the table
without it, snapshot files appear at every multiple of DT up to the stop time, and
the snapshot at the stop time equals the final table; the three rank counts give
identical tables. `select_crops` and `average_spectra.py` match independent
reference implementations on synthetic data. On `DarkGreen.tif` (lateral 75 x 145
voxels) the default offset separation (18 voxels) admits 4 crops;
`MIN_OFFSET_SEP=17` gives 5.

Convergence runs for `MAXT` (Della, December 2026, 16 ranks, `-snapshot_dt 25`, all other
settings as the voxel example with `-no_fields`): the 14 films other than the φ₂ = 0.5 gyroid and
the four DarkGreen crops, for the times in the table. None met the DFT stopping criterion.

Colour (`tests/test_reflectance_colour.py`, pytest with Hypothesis, no Meep): a perfect
reflector gives Y = 1 and the D65 white point; XYZ agrees within 0.001 with a direct
sum over the CIE tables, scales linearly with R and changes by less than 0.002 between 201 and 1001 samples; a
narrow band at 550 nm lies within 0.01 of the spectral locus; both table formats and
the `-JouleHeating` layout read back to the table's precision. On 128 spectra from the December 2026
structural-colour runs, the colours equal those of the analysis scripts the module was
taken from; the half-reflectance edge differs on two (see `DEFECTS.md`, D-002).
