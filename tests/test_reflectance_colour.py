#!/usr/bin/env python3

"""
Tests for reflectance_colour.py: reading, colour, edge, CSV, plot and CLI.

Pure Python with colour-science, Hypothesis and pytest; no Meep and no data
set, so it runs on a login node in a minute:

    python -m pytest -q tests/test_reflectance_colour.py

Sam, with Claude Code
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import csv
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Tuple

# ----- numerics -----
import numpy as np

# ----- testing -----
import pytest
from hypothesis import example, given, strategies as st
from hypothesis.extra import numpy as hnp

# ----- colour science -----
import colour

# ----- local modules -----
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import reflectance_colour as rc  # noqa: E402

# ============================================================
# CONSTANTS AND HELPERS
# ============================================================

# the solver's default sampling: 201 frequencies evenly spaced over 380-780 nm
SOLVER_WL = np.sort(1000.0 / np.linspace(1.0 / 0.78, 1.0 / 0.38, 201))
D65_XY = (0.3127, 0.3290)          # CIE D65 white point, 2-degree observer
LOCUS_550 = (0.3016, 0.6923)       # CIE 1931 spectral locus at 550 nm
RAW_COLUMNS = "wavelength[1000nm]\ttransmittance\treflectance\tIncidentPower[a.u.]"
JOULE_COLUMNS = ("wavelength[1000nm]\ttransmittance\treflectance\tAbsorbance\t"
                 "IncidentPower[a.u.]")


def write_raw_table(path: Path, wl_nm: np.ndarray, refl: np.ndarray,
                    columns: str = RAW_COLUMNS) -> None:
    """A table in film_transmittance.py's layout: descending wavelength, signed R."""
    order = np.argsort(-wl_nm)
    wl_um = wl_nm[order] / 1000.0
    signed = -refl[order]
    cols = [wl_um, 1.0 - refl[order], signed]
    if "Absorbance" in columns:
        cols.append(np.zeros_like(wl_um))
    cols.append(-np.ones_like(wl_um))
    head = ("Transmittance through a film patterned with a voxel array\n"
            "\targs.dsrc = 4.00e-01\nstopped: maxt ceiling\n" + columns)
    np.savetxt(path, np.column_stack(cols), fmt="%1.6e", delimiter="\t", header=head)


def oracle_xyz(refl_on_grid: np.ndarray) -> np.ndarray:
    """XYZ by a plain weighted sum over the 5 nm CIE tables (Y = 1 for R = 1)."""
    grid = rc.GRID_NM
    cmfs = colour.MSDS_CMFS[rc.OBSERVER][grid]
    illum = colour.SDS_ILLUMINANTS[rc.ILLUMINANT][grid]
    weights = illum[:, None] * cmfs
    return (refl_on_grid[:, None] * weights).sum(axis=0) / weights[:, 1].sum()


def run_cli(*argv: str) -> Tuple[int, str]:
    """Run reflectance_colour.py as a script; return (exit code, stdout + stderr)."""
    proc = subprocess.run([sys.executable, str(CODE / "reflectance_colour.py"), *argv],
                          capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout + proc.stderr


def step(wl_nm: np.ndarray, at_nm: float, high: float, low: float) -> np.ndarray:
    """R = high below ``at_nm`` and ``low`` from there on."""
    return np.where(wl_nm < at_nm, high, low)

# ============================================================
# STRATEGIES
# ============================================================

# subnormals excluded: scaling one (e.g. 5e-324 * 0.5) underflows to an exact zero,
# which changes the spectrum rather than testing the arithmetic
unit = st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False, allow_subnormal=False)
spectra = hnp.arrays(np.float64, SOLVER_WL.size, elements=unit)
wide = hnp.arrays(np.float64, SOLVER_WL.size,
                  elements=st.floats(-0.5, 1.5, allow_nan=False, allow_infinity=False,
                                     allow_subnormal=False))


@st.composite
def ordered_pairs(draw) -> Tuple[np.ndarray, np.ndarray]:
    """Two spectra in [0, 1] with the first nowhere above the second."""
    low = draw(spectra)
    extra = draw(spectra)
    return low, low + extra * (1.0 - low)

# ============================================================
# READING
# ============================================================

def test_read_raw_table_sorts_and_flips_sign(tmp_path: Path) -> None:
    """A solver table comes back ascending in nm with physical (positive) R."""
    refl = np.linspace(0.1, 0.4, SOLVER_WL.size)
    path = tmp_path / "sample_trans-x.txt"
    write_raw_table(path, SOLVER_WL, refl)
    wl_nm, got = rc.read_reflectance(path)
    assert np.all(np.diff(wl_nm) > 0)
    np.testing.assert_allclose(wl_nm, SOLVER_WL, rtol=1e-6)
    np.testing.assert_allclose(got, refl, rtol=1e-6, atol=1e-7)


def test_read_joule_heating_table(tmp_path: Path) -> None:
    """The five-column -JouleHeating layout still reads R from column 3."""
    refl = np.full(SOLVER_WL.size, 0.25)
    path = tmp_path / "joule.txt"
    write_raw_table(path, SOLVER_WL, refl, columns=JOULE_COLUMNS)
    np.testing.assert_allclose(rc.read_reflectance(path)[1], refl, rtol=1e-6)


def test_read_average_spectra_table(tmp_path: Path) -> None:
    """An average_spectra.py table gives the negative of its R_mean column."""
    refl = [np.full(SOLVER_WL.size, 0.2), np.full(SOLVER_WL.size, 0.4)]
    paths = [tmp_path / f"crop{i}.txt" for i in range(2)]
    for path, r in zip(paths, refl, strict=True):
        write_raw_table(path, SOLVER_WL, r)
    out = tmp_path / "mean_trans-x.txt"
    proc = subprocess.run([sys.executable, str(CODE / "average_spectra.py"), str(out),
                           *map(str, paths)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    np.testing.assert_allclose(rc.read_reflectance(out)[1], 0.3, rtol=1e-6)


@pytest.mark.parametrize("header", ["wavelength\ttransmittance\tsomething",
                                    "wavelength\treflectance\tR_mean"])
def test_read_rejects_unknown_or_ambiguous_columns(tmp_path: Path, header: str) -> None:
    """A table without exactly one reflectance column is refused."""
    path = tmp_path / "bad.txt"
    np.savetxt(path, np.ones((5, 3)), header=header, delimiter="\t")
    with pytest.raises(ValueError, match="expected one column"):
        rc.read_reflectance(path)


@given(spectra)
def test_read_round_trip(refl: np.ndarray) -> None:
    """R written in the solver's format reads back with only %1.6e rounding."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "t.txt"
        write_raw_table(path, SOLVER_WL, refl)
        wl_nm, got = rc.read_reflectance(path)
    np.testing.assert_allclose(wl_nm, SOLVER_WL, rtol=1e-6)
    np.testing.assert_allclose(got, refl, rtol=1e-6, atol=1e-12)

# ============================================================
# COLOUR: EXAMPLES
# ============================================================

def test_perfect_reflector_is_d65_white() -> None:
    """R = 1 gives Y = 1, the D65 white point and sRGB white."""
    col = rc.spectrum_colour(SOLVER_WL, np.ones_like(SOLVER_WL))
    assert col["Y"] == pytest.approx(1.0, abs=1e-3)
    np.testing.assert_allclose(col["xy"], D65_XY, atol=2e-4)
    np.testing.assert_allclose(col["rgb"], 1.0, atol=2e-3)
    assert rc.srgb_hex(col["rgb"]) == "#ffffff"


def test_black_spectrum() -> None:
    """R = 0 gives zero tristimulus values and sRGB black."""
    col = rc.spectrum_colour(SOLVER_WL, np.zeros_like(SOLVER_WL))
    np.testing.assert_allclose(col["XYZ"], 0.0, atol=1e-12)
    assert rc.srgb_hex(col["rgb"]) == "#000000"


def test_narrow_band_sits_near_spectral_locus() -> None:
    """A 10 nm band at 550 nm lies close to the published locus point at 550 nm."""
    wl = np.linspace(380.0, 780.0, 801)
    refl = ((wl >= 545.0) & (wl <= 555.0)).astype(float)
    np.testing.assert_allclose(rc.spectrum_colour(wl, refl)["xy"], LOCUS_550, atol=0.01)


def test_blue_reflector_is_violet() -> None:
    """Reflecting only below 480 nm gives violet: blue dominant, green zero.

    The red channel is not zero: the CIE red matching function has a lobe
    below 480 nm.
    """
    rgb = rc.spectrum_colour(SOLVER_WL, step(SOLVER_WL, 480.0, 0.6, 0.0))["rgb"]
    assert np.argmax(rgb) == 2 and rgb[1] == 0.0 and rgb[0] > 0.0


@pytest.mark.parametrize("wl, refl, match", [
    (np.linspace(400.0, 780.0, 50), np.zeros(50), "must cover"),
    (np.linspace(380.0, 700.0, 50), np.zeros(50), "must cover"),
    (SOLVER_WL[::-1], np.zeros(201), "strictly increasing"),
    (SOLVER_WL, np.zeros(200), "equal length"),
    (SOLVER_WL, np.full(201, np.nan), "finite"),
    (np.array([380.0]), np.array([0.5]), "equal length"),
])
def test_colour_rejects_bad_spectra(wl: np.ndarray, refl: np.ndarray,
                                    match: str) -> None:
    """Unusable spectra raise ValueError with a message naming the problem."""
    with pytest.raises(ValueError, match=match):
        rc.spectrum_colour(wl, refl)


@pytest.mark.parametrize("rgb", [[0.0, 0.5], [1.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
def test_srgb_hex_rejects_out_of_range(rgb: list) -> None:
    """Only three values in [0, 1] make a hex colour."""
    with pytest.raises(ValueError):
        rc.srgb_hex(np.array(rgb))

# ============================================================
# COLOUR: PROPERTIES
# ============================================================

@given(spectra)
def test_colour_bounds(refl: np.ndarray) -> None:
    """Y, sRGB and xy stay in their ranges for any R in [0, 1]."""
    col = rc.spectrum_colour(SOLVER_WL, refl)
    assert -1e-9 <= col["Y"] <= 1.0 + 1e-3
    assert np.all((col["rgb"] >= 0.0) & (col["rgb"] <= 1.0))
    assert np.all(col["xy"] >= -1e-9) and col["xy"].sum() <= 1.0 + 1e-9


@given(spectra)
def test_colour_matches_plain_weighted_sum(refl: np.ndarray) -> None:
    """XYZ agrees with a direct sum over the 5 nm CIE tables (oracle)."""
    xyz = rc.spectrum_colour(SOLVER_WL, refl)["XYZ"]
    expected = oracle_xyz(np.interp(rc.GRID_NM, SOLVER_WL, refl))
    np.testing.assert_allclose(xyz, expected, atol=1e-3)


@given(spectra, unit)
def test_colour_is_linear_in_reflectance(refl: np.ndarray, scale: float) -> None:
    """Scaling R scales XYZ and leaves the chromaticity unchanged."""
    xyz0 = rc.spectrum_colour(SOLVER_WL, refl)["XYZ"]
    xyz1 = rc.spectrum_colour(SOLVER_WL, scale * refl)["XYZ"]
    np.testing.assert_allclose(xyz1, scale * xyz0, atol=1e-9)


@given(ordered_pairs())
def test_luminance_is_monotone(pair: Tuple[np.ndarray, np.ndarray]) -> None:
    """A spectrum nowhere darker than another has at least its Y."""
    low, high = pair
    assert rc.spectrum_colour(SOLVER_WL, low)["Y"] <= (
        rc.spectrum_colour(SOLVER_WL, high)["Y"] + 1e-12)


@given(wide)
def test_colour_clips_unphysical_values(refl: np.ndarray) -> None:
    """R outside [0, 1] counts as the nearest physical value."""
    got = rc.spectrum_colour(SOLVER_WL, refl)["XYZ"]
    clipped = rc.spectrum_colour(SOLVER_WL, np.clip(refl, 0.0, 1.0))["XYZ"]
    np.testing.assert_allclose(got, clipped, atol=1e-12)


@given(st.floats(0.0, 1.0), st.floats(0.0, 2.0 * np.pi), st.floats(0.0, 0.5))
def test_colour_independent_of_sampling(phase: float, angle: float, amp: float) -> None:
    """A smooth spectrum gives the same colour on 201 and on 1001 samples."""
    def smooth(wl: np.ndarray) -> np.ndarray:
        return 0.5 + amp * np.sin(angle + wl / 40.0) * (0.5 + 0.5 * phase)
    fine = np.linspace(380.0, 780.0, 1001)
    a = rc.spectrum_colour(SOLVER_WL, smooth(SOLVER_WL))["XYZ"]
    b = rc.spectrum_colour(fine, smooth(fine))["XYZ"]
    np.testing.assert_allclose(a, b, atol=2e-3)

# ============================================================
# HALF-REFLECTANCE EDGE
# ============================================================

def test_edge_of_a_step_is_at_the_step() -> None:
    """R falling from 0.8 to 0.1 at 600 nm has its edge on the next sample (602 nm).

    Half of 0.8 is reached when 7 of the 11 samples of the centred window are
    low, one sample past the step.
    """
    edge = rc.half_reflectance_edge(SOLVER_WL, step(SOLVER_WL, 600.0, 0.8, 0.1))
    assert edge == SOLVER_WL[int(np.searchsorted(SOLVER_WL, 600.0)) + 1]


def test_edge_of_flat_spectrum_is_none() -> None:
    """A flat spectrum never falls to half: the edge is inf."""
    assert np.isinf(rc.half_reflectance_edge(SOLVER_WL, np.full(201, 0.3)))


@pytest.mark.parametrize("width", [0, 4, 203])
def test_edge_rejects_bad_width(width: int) -> None:
    """The running-mean width must be odd, positive and no longer than the spectrum."""
    with pytest.raises(ValueError, match="width"):
        rc.half_reflectance_edge(SOLVER_WL, np.full(201, 0.3), width=width)


def test_regression_D001_zero_plateau_edge_undefined() -> None:
    """D-001: R = 0 over 400-480 nm gives an undefined (NaN) edge, not an error."""
    assert np.isnan(rc.half_reflectance_edge(SOLVER_WL, np.zeros_like(SOLVER_WL)))
    # edge of the same failure: R only in the red, none in the reference band
    red_only = step(SOLVER_WL, 600.0, 0.0, 0.5)
    assert np.isnan(rc.half_reflectance_edge(SOLVER_WL, red_only))


def test_regression_D002_no_false_edge_at_red_end() -> None:
    """D-002: R that stays above half the plateau has no edge, also near 780 nm."""
    repro = step(SOLVER_WL, 700.0, 1.0, 0.6)
    assert np.isinf(rc.half_reflectance_edge(SOLVER_WL, repro))
    # edge of the same failure: the drop to 0.51 of the plateau in the last samples
    last_samples = step(SOLVER_WL, 770.0, 1.0, 0.51)
    assert np.isinf(rc.half_reflectance_edge(SOLVER_WL, last_samples))


@given(st.floats(0.0, 1.0))
@example(0.0)
def test_flat_spectrum_properties(level: float) -> None:
    """Generalizes D-001: flat R = c has Y = c; its edge is NaN for c = 0, else inf."""
    refl = np.full_like(SOLVER_WL, level)
    assert rc.spectrum_colour(SOLVER_WL, refl)["Y"] == pytest.approx(level, abs=1e-3)
    edge = rc.half_reflectance_edge(SOLVER_WL, refl)
    assert np.isnan(edge) if level == 0.0 else np.isinf(edge)


# a ratio of exactly 0.5 ties with the threshold and rounding decides it, so the
# strategy keeps clear of it
@given(st.floats(500.0, 770.0), st.floats(0.05, 1.0), st.floats(0.52, 1.0))
@example(700.0, 1.0, 0.6)
def test_no_edge_while_above_half(at_nm: float, high: float, ratio: float) -> None:
    """Generalizes D-002: a step down to at least half the plateau has no edge."""
    refl = step(SOLVER_WL, at_nm, high, high * ratio)
    assert np.isinf(rc.half_reflectance_edge(SOLVER_WL, refl))


# steps within half a window of 780 nm cannot be found (the window would leave the
# spectrum), so they stop at 730 nm
@given(st.floats(500.0, 730.0), st.floats(0.05, 1.0), st.floats(0.0, 0.45))
def test_edge_brackets_a_step_down(at_nm: float, high: float, ratio: float) -> None:
    """A step below half the plateau puts the edge within half a window of the step."""
    refl = step(SOLVER_WL, at_nm, high, high * ratio)
    edge = rc.half_reflectance_edge(SOLVER_WL, refl)
    first_low = int(np.searchsorted(SOLVER_WL, at_nm))
    half = rc.EDGE_WIDTH // 2
    assert SOLVER_WL[first_low - half] <= edge <= SOLVER_WL[first_low + half]


@given(spectra, st.floats(0.01, 10.0))
def test_edge_is_scale_invariant(refl: np.ndarray, scale: float) -> None:
    """Multiplying R by a constant does not move the edge."""
    a = rc.half_reflectance_edge(SOLVER_WL, refl)
    b = rc.half_reflectance_edge(SOLVER_WL, scale * refl)
    assert (np.isnan(a) and np.isnan(b)) or a == b

# ============================================================
# CSV, PLOT AND COMMAND LINE
# ============================================================

def _two_tables(tmp_path: Path) -> Tuple[Path, Path]:
    """A blue-reflecting and a grey table in the solver's format."""
    blue, grey = tmp_path / "blue.txt", tmp_path / "grey.txt"
    write_raw_table(blue, SOLVER_WL, step(SOLVER_WL, 500.0, 0.6, 0.05))
    write_raw_table(grey, SOLVER_WL, np.full_like(SOLVER_WL, 0.4))
    return blue, grey


def _read_csv(path: Path) -> list:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_cli_prints_and_writes_csv_and_plot(tmp_path: Path) -> None:
    """The script prints a line per table and writes the CSV and PNG it is asked for."""
    blue, grey = _two_tables(tmp_path)
    out_csv, out_png = tmp_path / "colours.csv", tmp_path / "colours.png"
    code, log = run_cli(str(blue), str(grey), "--names", "Blue film", "Grey",
                        "--csv", str(out_csv), "--plot", str(out_png), "--dpi", "50")
    assert code == 0, log
    assert "Blue film: Y = " in log and "Grey: Y = " in log
    rows = _read_csv(out_csv)
    assert [r["name"] for r in rows] == ["Blue film", "Grey"]
    assert list(rows[0]) == rc.CSV_FIELDS
    assert float(rows[1]["Y"]) == pytest.approx(0.4, abs=1e-3)
    assert rows[1]["edge_nm"] == "inf"
    assert out_png.stat().st_size > 1000 and out_png.read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize("extra, message", [
    (["--names", "only-one"], "--names needs 2 labels"),
    (["--dpi", "0"], "--dpi must be positive"),
])
def test_cli_rejects_bad_options(tmp_path: Path, extra: list, message: str) -> None:
    """Mismatched --names and a non-positive --dpi are usage errors."""
    blue, grey = _two_tables(tmp_path)
    code, log = run_cli(str(blue), str(grey), *extra)
    assert code == 2 and message in log


def test_cli_reports_unreadable_table(tmp_path: Path) -> None:
    """A missing file or an uncovered spectrum exits nonzero with an ERROR line."""
    short = tmp_path / "short.txt"
    write_raw_table(short, np.linspace(450.0, 780.0, 50), np.full(50, 0.3))
    for path in (tmp_path / "missing.txt", short):
        code, log = run_cli(str(path))
        assert code == 1 and "ERROR:" in log


def test_csv_row_formats_undefined_edge() -> None:
    """An undefined edge is written as nan, a missing one as inf."""
    col = rc.spectrum_colour(SOLVER_WL, np.zeros_like(SOLVER_WL))
    rows = [rc.csv_row({"name": n, "colour": col, "edge_nm": e})
            for n, e in (("a", float("nan")), ("b", float("inf")))]
    assert rows[0]["edge_nm"] == "nan" and rows[1]["edge_nm"] == "inf"
    assert "undefined" in rc.summary_line({"name": "a", "colour": col,
                                           "edge_nm": float("nan")})


def test_describe_defaults_name_to_file_stem(tmp_path: Path) -> None:
    """Without a name a result is labelled by the table's file stem."""
    blue, _ = _two_tables(tmp_path)
    result = rc.describe(blue)
    assert result["name"] == "blue" and 0.0 < result["colour"]["Y"] < 1.0

