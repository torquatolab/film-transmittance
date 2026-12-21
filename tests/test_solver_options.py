"""-boundary, -real_fields, -unit_cell and the reference/sample settings check.

usage: python tests/test_solver_options.py WORKDIR [--jobs N]
Runs small serial simulations (N at a time) in WORKDIR, a new directory. Exits nonzero on failure.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "film_transmittance.py")
BASE = ["-voxel_size", "0.02", "-eps", "2.4025", "-eps_ref", "1", "-polarization", "x", "-res", "50",
        "-ks", "8.0553657784", "16.5346981768", "-nfreqs", "41", "-dsrc", "0.4", "-ddet", "0.2", "-dpml", "0.3",
        "-tpml", "1.0", "-ScattPower", "-comp", "Ex", "-dft_nconsec", "3", "-dft_tol", "1e-8", "-maxt", "40",
        "-tempname", "incident", "-no_fields"]
failures = []


def check(ok, text):
    print("{0}: {1}".format("PASS" if ok else "FAIL", text), flush=True)
    if not ok:
        failures.append(text)


def run(folder, *extra):
    os.makedirs(folder, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, SCRIPT] + BASE + list(extra), cwd=folder, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout


def pair(folder, *extra):
    """Reference then sample; returns the spectrum table and the sample log."""
    for stage in (["-ref", "-saveas", "reference"], ["-saveas", "sample"]):
        rc, log = run(folder, *(list(extra) + stage))
        if rc:
            raise RuntimeError("{0} {1} rc={2}\n{3}".format(folder, stage, rc, log[-2000:]))
    return np.loadtxt(os.path.join(folder, "sample_trans-x.txt")), log


def unit_period():
    sys.path.insert(0, REPO)
    import voxel_geometry
    rng = np.random.default_rng(1)
    a = rng.random((6, 4, 5)) < .5
    a[0, 0], a[1, 0] = True, False                  # no shorter period by accident
    t = np.tile(a, (2, 3, 1))
    check(voxel_geometry.lateral_period(t) == voxel_geometry.lateral_period(a), "period of a tiled array == period of its tile")
    px, py = voxel_geometry.lateral_period(t)
    check(np.array_equal(np.tile(t[:px, :py], (t.shape[0]//px, t.shape[1]//py, 1)), t), "tiling the detected cell rebuilds the array")
    t[0, 0, 0] ^= True
    check(voxel_geometry.lateral_period(t) == t.shape[:2], "one flipped voxel: no reduction")


def spectrum_check():
    sys.path.insert(0, REPO)
    import film_transmittance as ft
    wl = np.array([.4, .5, .6])
    good = ft._spectrum_problems(wl, np.array([.9, .8, .7]), np.array([-.1, -.2, -.3]), True)
    check(good[1] is None and "0 of 3" in good[0], "physical spectrum: no warning")
    for name, T, R, lossless in (("T < 0", [.9, -2.2, .7], [-.1, -.2, -.3], False), ("R > 1", [.9, .1, .7], [-.1, -1.3, -.3], False),
                                 ("signed R > 0", [.9, 1., .7], [-.1, .3, -.3], False), ("NaN", [.9, np.nan, .7], [-.1, -.2, -.3], False),
                                 ("energy missing", [.9, .5, .7], [-.1, -.2, -.3], True)):
        w = ft._spectrum_problems(wl, np.array(T), np.array(R), lossless)[1]
        check(w is not None and w.startswith("WARNING: 1 of 3"), "{0} is flagged".format(name))
    check(ft._spectrum_problems(wl, np.array([.9, .5, .7]), np.array([-.1, -.2, -.3]), False)[1] is None, "absorbing film: T + R < 1 is allowed")


def checkpointing(work, options, expected):
    """Patched libmeep: an early stop plus a resume reproduces the full run.  Stock: refused."""
    import film_transmittance as ft
    source, library = os.path.join(work, "fake.c"), os.path.join(work, "fake.so")
    with open(source, "w") as fh:
        fh.write("void %s(void) {}\n" % ft.PATCH_SYMBOL)
    try:
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", library, source], check=True)
        check(ft._meep_restores_checkpoints(library), "patch detection finds the symbol in a library that has it")
    except (OSError, subprocess.CalledProcessError) as exc:
        print("SKIP: patch detection positive control, no C compiler ({0})".format(exc))
    folder = os.path.join(work, "real")
    opts = options + ["-checkpoint", "-checkpoint_interval", "1000", "-saveas", "resumed"]
    rc, log = run(folder, *(opts + ["-maxt", "8"]))
    if not ft._meep_restores_checkpoints():
        check(rc != 0 and "-checkpoint needs the patched libmeep" in log and "Initializing structure" not in log
              and not os.path.exists(os.path.join(folder, "resumed_checkpoints")), "stock libmeep: -checkpoint refused before the run")
        return
    rc2, log = run(folder, *opts)
    d = float(np.max(np.abs(np.loadtxt(os.path.join(folder, "resumed_trans-x.txt"))[:, 1:3] - expected[:, 1:3])))
    check(rc == 0 and rc2 == 0 and "resuming from checkpoint" in log and d < 1e-5, "resumed run == full run: {0:.2e}".format(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    unit_period()
    spectrum_check()
    cell = np.random.default_rng(7).random((12, 10, 8)) < .5      # stored z, y, x: no symmetry
    one, two = os.path.join(work, "cell.npz"), os.path.join(work, "tiled.npz")
    np.savez(one, g=cell)
    np.savez(two, g=np.tile(cell, (1, 2, 2)))
    wide = os.path.join(work, "wide.npz")                        # 0.8 um period: diffracted orders
    np.savez(wide, g=np.repeat(np.repeat(cell[:, :5, :4], 2, 1), 10, 2))
    jobs = {"pml": ["-load", one, "-boundary", "pml"], "absorber": ["-load", one, "-boundary", "absorber"],
            "real": ["-load", one, "-boundary", "pml", "-real_fields"],
            "wide_pml": ["-load", wide, "-boundary", "pml"], "wide_abs": ["-load", wide, "-boundary", "absorber"],
            "stretch1": ["-load", one, "-pml_stretch", "1"], "stretch3": ["-load", one, "-pml_stretch", "3"],
            "tiled": ["-load", two, "-boundary", "pml"], "unit": ["-load", two, "-boundary", "pml", "-unit_cell"]}
    with ThreadPoolExecutor(args.jobs) as pool:
        out = dict(zip(jobs, pool.map(lambda k: pair(os.path.join(work, k), *jobs[k]), jobs)))
    T = {k: v[0] for k, v in out.items()}

    def diff(a, b):
        return float(np.max(np.abs(T[a][:, 1:3] - T[b][:, 1:3])))
    check(0.02 < np.ptp(T["pml"][:, 1]), "test film has a structured spectrum (T range {0:.3f})".format(np.ptp(T["pml"][:, 1])))
    check(diff("real", "pml") < 1e-4, "-real_fields vs complex: max|dT|,|dR| = {0:.2e}".format(diff("real", "pml")))
    check(diff("unit", "pml") == 0, "-unit_cell on a 2x2 tiling == its unit cell")
    check(diff("tiled", "pml") < 1e-4, "2x2 tiling vs unit cell: {0:.2e}".format(diff("tiled", "pml")))
    check(diff("stretch3", "pml") == 0, "voxel default is -pml_stretch 3")
    check(0 < diff("stretch1", "pml") < 5e-3, "-pml_stretch 1 vs 3 at subwavelength period: {0:.2e}".format(diff("stretch1", "pml")))
    check(diff("absorber", "pml") < 5e-3, "absorber vs PML at subwavelength period: {0:.2e}".format(diff("absorber", "pml")))

    check(1e-7 < diff("wide_abs", "wide_pml") < 2e-2, "absorber vs PML with diffracted orders: differ, but only by {0:.2e}".format(diff("wide_abs", "wide_pml")))

    ref = os.path.join(work, "pml")
    good = jobs["pml"] + ["-saveas", "bad"]
    for name, extra in (("-res", ["-res", "100"]), ("-nfreqs", ["-nfreqs", "31"]), ("-ks", ["-ks", "8.1", "16.5"]),
                        ("-tpml", ["-tpml", "1.1"]), ("-dsrc", ["-dsrc", "0.5"]), ("-polarization", ["-polarization", "y"]),
                        ("-boundary", ["-boundary", "absorber"]), ("-real_fields", ["-real_fields"]),
                        ("-pml_stretch", ["-pml_stretch", "1"])):
        rc, log = run(ref, *(good + extra))
        check(rc != 0 and "REFUSING" in log and name[1:] in log, "sample with a different {0} is refused".format(name))
    checkpointing(work, jobs["real"], T["real"])
    print("{0} failure(s)".format(len(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
