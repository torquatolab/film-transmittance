# Defect log

## D-001 — half-reflectance edge aborts on a spectrum with no 400-480 nm reflectance
- **Found:** 2026-12-25, by a Hypothesis test of the structural-colour analysis scripts (flat R = 0); recorded here 2026-12-26 when that code was moved into `reflectance_colour.py`
- **Status:** fixed
- **Where:** reflectance_colour.py (`half_reflectance_edge`, `assert plateau > 0`)
- **Symptom:** `AssertionError: no reflectance in 400-480 nm` instead of a result, so one such table stops a whole multi-table run
- **Repro:** `half_reflectance_edge(wl, np.zeros_like(wl))` on the solver's 201-point 380-780 nm grid
- **Impact:** no real spectrum is affected (R > 0 throughout 400-480 nm in every run so far)
- **Regression test:** tests/test_reflectance_colour.py::test_regression_D001_zero_plateau_edge_undefined
- **Fix:** `half_reflectance_edge` returns NaN (edge undefined) when the 400-480 nm mean is not positive; the CSV writes `nan` and the summary line says `undefined`. Property test: tests/test_reflectance_colour.py::test_flat_spectrum_properties (`@example(0.0)`)

## D-002 — half-reflectance edge reports a false edge near 770 nm
- **Found:** 2026-12-26, while moving the colour code into `reflectance_colour.py`
- **Status:** fixed
- **Where:** reflectance_colour.py (`half_reflectance_edge`, `np.convolve(..., mode="same")`)
- **Symptom:** the running mean is zero-padded past the last sample, so within `width // 2` samples of 780 nm it falls by up to half even when R does not. The `wl < max - 5 nm` guard covers only about one sample there (the solver's samples are about 4 nm apart near 780 nm), so a spectrum whose red-end R stays above half the plateau gets an edge near 770 nm instead of none (inf)
- **Repro:** R = 1 below 700 nm and 0.6 above, on the solver's 201-point grid → `767.9`, expected `inf`
- **Impact:** spectra whose R over the last ~20 nm stays between 0.5 and about 0.69 times the plateau. Of 128 spectra from the December 2026 structural-colour runs, two single DB crops (crop 2: 763.9 nm, crop 3: 771.9 nm) change to no edge; neither edge was reported (edges were reported for SHU spectra only, and none of those changes). The copy in the structural-colour analysis scripts (outside this repository) still has the defect
- **Regression test:** tests/test_reflectance_colour.py::test_regression_D002_no_false_edge_at_red_end
- **Fix:** the running mean is taken only over full windows (`mode="valid"`), so the last `width // 2` samples are never reported; the 5 nm guard is gone. Property test: tests/test_reflectance_colour.py::test_no_edge_while_above_half (`@example(700.0, 1.0, 0.6)`)
