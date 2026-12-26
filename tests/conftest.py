#!/usr/bin/env python3

"""
Pytest configuration: Hypothesis profiles for the pytest tests in tests/.

Only test_reflectance_colour.py is a pytest module; the other tests/ files are
plain scripts run through Slurm (see tests/README.md). Select a profile with
``--hypothesis-profile=ci`` or ``--hypothesis-profile=thorough``.

Sam, with Claude Code
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from pathlib import Path

# ----- testing -----
from hypothesis import HealthCheck, settings

# ============================================================
# COLLECTION
# ============================================================

# pytest modules; every other test_*.py here is a Slurm validation script
PYTEST_MODULES = {"test_reflectance_colour.py"}
collect_ignore = sorted(p.name for p in Path(__file__).parent.glob("test_*.py")
                        if p.name not in PYTEST_MODULES)

# ============================================================
# HYPOTHESIS PROFILES
# ============================================================

settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile("ci", max_examples=300, derandomize=True, print_blob=True,
                          deadline=None)
settings.register_profile("thorough", max_examples=5000, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("dev")
