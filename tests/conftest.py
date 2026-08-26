"""Shared fixtures and the reference-runs discovery used by the parity tests."""
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# scripts/ is not a package; the config and parity tests import from it.
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

# Reference training runs from the published NF work. Not shipped with the
# repo — they are ~25 GB — so tests that need them skip when absent rather
# than failing. Point NFML_REFERENCE_RUNS elsewhere to relocate them.
DEFAULT_REFERENCE_RUNS = (
    "/mnt/c/Users/orang/OneDrive - University of Leeds/"
    "research_computational/lcdl/runs/nf_paper_final"
)

REFERENCE_RUNS = Path(os.environ.get("NFML_REFERENCE_RUNS", DEFAULT_REFERENCE_RUNS))

REFERENCE_RUNS_AVAILABLE = REFERENCE_RUNS.is_dir()

requires_reference_runs = pytest.mark.skipif(
    not REFERENCE_RUNS_AVAILABLE,
    reason=(
        f"reference runs not available at {REFERENCE_RUNS} "
        "(set NFML_REFERENCE_RUNS to enable parity checks)"
    ),
)


def reference_run_dirs():
    """Every reference run directory that saved test predictions."""
    if not REFERENCE_RUNS_AVAILABLE:
        return []
    return sorted(
        d for d in REFERENCE_RUNS.iterdir()
        if d.is_dir() and (d / "test_predictions.json").exists()
    )


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT
