#!/usr/bin/env python3

"""
Colour of a film from its reflectance spectrum.

Reads spectrum tables written by film_transmittance.py (``*_trans-<pol>.txt``,
including ``-snapshot_dt`` snapshots) or by average_spectra.py, and reports
for each the CIE 1931 2-degree tristimulus values XYZ under the D65
illuminant, the chromaticity (x, y), the luminous reflectance Y (0 to 1), the
sRGB colour, and the half-reflectance edge lambda_1/2 (where the running mean
of R first falls to half its 400-480 nm mean). Physical reflectance is the
negative of the signed reflectance column of both table formats.

    python reflectance_colour.py TABLE [TABLE ...] [--names ...]
        [--csv OUT.csv] [--plot OUT.png] [--dpi 600]

The spectrum must cover 380-780 nm. Needs colour-science
(``pip install colour-science``) and, for ``--plot``, matplotlib.

Sam, with Claude Code
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

# ----- numerics -----
import numpy as np

# ----- colour science -----
import colour

# ----- local modules -----
sys.path.insert(0, str(Path(__file__).resolve().parent))
from average_spectra import read_table  # noqa: E402

# ============================================================
# CONSTANTS
# ============================================================

OBSERVER = "CIE 1931 2 Degree Standard Observer"
ILLUMINANT = "D65"
VISIBLE_NM: Tuple[float, float] = (380.0, 780.0)
COVER_TOL_NM = 1.0
GRID_NM = np.arange(VISIBLE_NM[0], VISIBLE_NM[1] + 1.0, 5.0)
PLATEAU_NM: Tuple[float, float] = (400.0, 480.0)
EDGE_WIDTH = 11
# column name of the signed reflectance in each table format
R_COLUMNS = ("reflectance", "R_mean")
CSV_FIELDS = ["name", "Y", "x", "y", "X", "Z", "sRGB", "edge_nm"]
STYLE = {
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 14,
    "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,
}

# ============================================================
# READING
# ============================================================

def read_reflectance(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Return (wavelength in nm, physical reflectance), sorted by wavelength.

    Parameters
    ----------
    path : Path
        A film_transmittance.py table (column ``reflectance``) or an
        average_spectra.py table (column ``R_mean``); both hold the signed
        reflectance, whose negative is the physical reflectance.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Wavelengths in nm (ascending) and R at those wavelengths.
    """
    data, comments = read_table(str(path))
    if not comments:
        raise ValueError(f"{path}: no column-name header line")
    names = comments[-1].split("\t")
    found = [i for i, name in enumerate(names) if name.strip() in R_COLUMNS]
    if len(found) != 1:
        raise ValueError(f"{path}: expected one column named {' or '.join(R_COLUMNS)}, "
                         f"got header {comments[-1]!r}")
    col = found[0]
    if col >= data.shape[1]:
        raise ValueError(f"{path}: header names {len(names)} columns, "
                         f"table has {data.shape[1]}")
    order = np.argsort(data[:, 0], kind="stable")
    wl_nm = data[order, 0] * 1000.0
    refl = -data[order, col]
    assert wl_nm.shape == refl.shape, "wavelength and reflectance differ in length"
    return wl_nm, refl

# ============================================================
# COLOUR
# ============================================================

def check_spectrum(wl_nm: np.ndarray, refl: np.ndarray) -> None:
    """Raise ValueError unless (wl_nm, refl) is a usable visible spectrum."""
    if wl_nm.ndim != 1 or wl_nm.shape != refl.shape or wl_nm.size < 2:
        raise ValueError(f"need two 1-D arrays of equal length >= 2, got shapes "
                         f"{wl_nm.shape} and {refl.shape}")
    if not (np.all(np.isfinite(wl_nm)) and np.all(np.isfinite(refl))):
        raise ValueError("wavelengths and reflectance must be finite")
    if np.any(np.diff(wl_nm) <= 0.0):
        raise ValueError("wavelengths must be strictly increasing")
    if (wl_nm[0] > VISIBLE_NM[0] + COVER_TOL_NM
            or wl_nm[-1] < VISIBLE_NM[1] - COVER_TOL_NM):
        lo, hi = VISIBLE_NM
        raise ValueError(f"spectrum must cover {lo:.0f}-{hi:.0f} nm, "
                         f"got {wl_nm[0]:.1f}-{wl_nm[-1]:.1f} nm")


def spectrum_colour(wl_nm: np.ndarray, refl: np.ndarray) -> Dict:
    """CIE 1931 2-degree XYZ, xy, luminous reflectance Y and sRGB under D65.

    Parameters
    ----------
    wl_nm : np.ndarray
        Strictly increasing wavelengths in nm covering 380-780 nm.
    refl : np.ndarray
        Physical reflectance at those wavelengths; values outside [0, 1]
        (numerical error) are clipped first.

    Returns
    -------
    Dict
        ``XYZ`` (Y = 1 for a perfect reflector), ``xy``, ``Y`` and ``rgb``
        (sRGB, clipped to [0, 1]).
    """
    check_spectrum(wl_nm, refl)
    values = np.interp(GRID_NM, wl_nm, np.clip(refl, 0.0, 1.0))
    sd = colour.SpectralDistribution(dict(zip(GRID_NM, values, strict=True)))
    cmfs = colour.MSDS_CMFS[OBSERVER]
    xyz = colour.sd_to_XYZ(sd, cmfs=cmfs, illuminant=colour.SDS_ILLUMINANTS[ILLUMINANT])
    xyz = np.asarray(xyz, dtype=float) / 100.0
    rgb = np.clip(colour.XYZ_to_sRGB(xyz), 0.0, 1.0)
    xy = np.asarray(colour.XYZ_to_xy(xyz), dtype=float)
    assert xyz.shape == (3,) and rgb.shape == (3,), "unexpected colour shapes"
    return {"XYZ": xyz, "xy": xy, "Y": float(xyz[1]), "rgb": rgb}


def srgb_hex(rgb: np.ndarray) -> str:
    """``#rrggbb`` string of an sRGB triple in [0, 1]."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.shape != (3,) or np.any(rgb < 0.0) or np.any(rgb > 1.0):
        raise ValueError(f"need three values in [0, 1], got {rgb}")
    return "#" + "".join(f"{int(round(255.0 * v)):02x}" for v in rgb)


def half_reflectance_edge(wl_nm: np.ndarray, refl: np.ndarray,
                          width: int = EDGE_WIDTH) -> float:
    """Wavelength where running-mean R first falls to half its 400-480 nm mean.

    A robust long-wavelength edge for speckled single-configuration spectra,
    whose maximum is mostly noise. The running mean is centred, over
    ``width`` samples (not a fixed span in nm), and taken only where the
    whole window lies inside the spectrum, so the last ``width // 2``
    samples are never reported as the edge.

    Parameters
    ----------
    wl_nm : np.ndarray
        Strictly increasing wavelengths in nm covering 380-780 nm.
    refl : np.ndarray
        Physical reflectance at those wavelengths.
    width : int
        Odd number of samples in the running mean.

    Returns
    -------
    float
        The edge in nm; inf if R never falls to half the plateau; NaN
        (undefined) if the 400-480 nm mean is not positive (D-001).
    """
    check_spectrum(wl_nm, refl)
    if width < 1 or width % 2 != 1 or width > wl_nm.size:
        raise ValueError(f"width must be odd, positive and at most {wl_nm.size}, "
                         f"got {width}")
    plateau = refl[(wl_nm >= PLATEAU_NM[0]) & (wl_nm <= PLATEAU_NM[1])].mean()
    if not plateau > 0.0:
        return float("nan")
    # full windows only: a zero-padded mean falls near 780 nm when R does not (D-002)
    smooth = np.convolve(refl, np.ones(width) / width, mode="valid")
    centres = wl_nm[width // 2: wl_nm.size - width // 2]
    assert centres.shape == smooth.shape, "running-mean centres misaligned"
    below = np.nonzero((centres > PLATEAU_NM[1]) & (smooth < plateau / 2.0))[0]
    return float(centres[below[0]]) if below.size else float("inf")


def describe(path: Path, name: Optional[str] = None) -> Dict:
    """Colour and edge of one table, keyed for the CSV and the plot."""
    wl_nm, refl = read_reflectance(path)
    col = spectrum_colour(wl_nm, refl)
    edge = half_reflectance_edge(wl_nm, refl)
    label = name if name is not None else Path(path).stem
    assert label, "empty name"
    return {"name": label, "colour": col, "edge_nm": edge}

# ============================================================
# OUTPUT
# ============================================================

def csv_row(result: Dict) -> Dict[str, str]:
    """One CSV row (strings) of a ``describe`` result."""
    col = result["colour"]
    xyz = col["XYZ"]
    row = {"name": result["name"], "Y": f"{col['Y']:.6f}", "x": f"{col['xy'][0]:.6f}",
           "y": f"{col['xy'][1]:.6f}", "X": f"{xyz[0]:.6f}", "Z": f"{xyz[2]:.6f}",
           "sRGB": srgb_hex(col["rgb"]), "edge_nm": f"{result['edge_nm']:.1f}"}
    assert list(row) == CSV_FIELDS, "CSV fields out of order"
    return row


def write_csv(results: Sequence[Dict], out: Path) -> None:
    """Write the ``describe`` results to ``out`` as CSV."""
    assert results, "nothing to write"
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow(csv_row(result))


def plot_colours(results: Sequence[Dict], out: Path, dpi: int) -> None:
    """Swatches (a) and CIE 1931 xy chromaticities (b) of the results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assert results, "nothing to plot"
    assert dpi > 0, f"dpi must be positive, got {dpi}"
    plt.rcParams.update(STYLE)
    n = len(results)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, max(6.0, 0.62 * n)),
                             gridspec_kw={"width_ratios": [0.7, 1.1]})
    # ----- (a) swatches -----
    ax = axes[0]
    for i, res in enumerate(results):
        ax.add_patch(plt.Rectangle((0, -i - 0.4), 0.8, 0.8, color=res["colour"]["rgb"]))
        ax.text(1.0, -i, f"{res['name']}\nY = {res['colour']['Y']:.2f}", va="center")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(-n + 0.4, 0.6)
    ax.axis("off")
    ax.set_title(f"(a) colour under {ILLUMINANT}")
    # ----- (b) chromaticity diagram -----
    ax = axes[1]
    cmfs = colour.MSDS_CMFS[OBSERVER]
    visible = (cmfs.wavelengths >= VISIBLE_NM[0]) & (cmfs.wavelengths <= 700.0)
    locus = colour.XYZ_to_xy(cmfs.values[visible])
    ax.plot(np.r_[locus[:, 0], locus[0, 0]], np.r_[locus[:, 1], locus[0, 1]],
            color="0.6", lw=1.0)
    white = spectrum_colour(GRID_NM, np.ones_like(GRID_NM))["xy"]
    ax.plot(*white, "+", color="black", ms=12, label=f"{ILLUMINANT} white")
    pts = np.array([res["colour"]["xy"] for res in results] + [white])
    lo, hi = pts.min(axis=0) - 0.03, pts.max(axis=0) + 0.03
    span = max(hi - lo)
    # labels in a column right of the points, top to bottom, at least `gap` apart
    gap, label_x, last_y = 0.045 * span, pts[:, 0].max() + 0.02, np.inf
    for idx in np.argsort(-pts[:-1, 1]):
        res = results[idx]
        ax.plot(*pts[idx], "o", ms=8, mec="black", mfc=res["colour"]["rgb"], zorder=3)
        label_y = min(pts[idx, 1], last_y - gap)
        ax.annotate(res["name"], pts[idx], xytext=(label_x, label_y), fontsize="small",
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": "0.6", "lw": 0.6})
        last_y = label_y
    span += 0.05
    ax.set_xlim(lo[0], lo[0] + span)
    ax.set_ylim(lo[1], lo[1] + span)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Chromaticity, $x$")
    ax.set_ylabel(r"Chromaticity, $y$")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(b) CIE 1931 chromaticity")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def summary_line(result: Dict) -> str:
    """One human-readable line of a ``describe`` result."""
    col = result["colour"]
    edge = result["edge_nm"]
    edge_txt = f"{edge:.0f} nm" if np.isfinite(edge) else ("none" if np.isinf(edge)
                                                            else "undefined")
    return (f"{result['name']}: Y = {col['Y']:.4f}  x = {col['xy'][0]:.4f}  "
            f"y = {col['xy'][1]:.4f}  sRGB {srgb_hex(col['rgb'])}  edge {edge_txt}")


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])

    # ----- inputs -----
    parser.add_argument("tables", nargs="+", type=Path, help="spectrum tables")
    parser.add_argument("--names", nargs="+", default=None,
                        help="one label per table (default: file stem)")

    # ----- outputs -----
    parser.add_argument("--csv", type=Path, default=None, help="write results as CSV")
    parser.add_argument("--plot", type=Path, default=None,
                        help="write a PNG of the colours")
    parser.add_argument("--dpi", type=int, default=600)

    args = parser.parse_args()
    if args.names is not None and len(args.names) != len(args.tables):
        parser.error(f"--names needs {len(args.tables)} labels, got {len(args.names)}")
    if args.dpi <= 0:
        parser.error(f"--dpi must be positive, got {args.dpi}")
    names = args.names if args.names is not None else [None] * len(args.tables)

    # =========================================================
    # COLOURS
    # =========================================================
    try:
        results = [describe(path, name) for path, name in
                   zip(args.tables, names, strict=True)]
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
    for result in results:
        print(summary_line(result), flush=True)

    # =========================================================
    # OUTPUT FILES
    # =========================================================
    if args.csv is not None:
        write_csv(results, args.csv)
        print(f"wrote {args.csv}", flush=True)
    if args.plot is not None:
        plot_colours(results, args.plot, args.dpi)
        print(f"wrote {args.plot}", flush=True)
