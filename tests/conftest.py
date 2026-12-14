"""Shared setup of the test suite.

* JAX on the CPU (``JAX_PLATFORMS=cpu`` unless set: ``JAX_PLATFORMS=cuda,cpu`` for the ``gpu`` tests), with
  ``jax_enable_x64`` on *before* SkewerJAX is imported (so that a test can opt into float64);
* the package's precision policy for the whole run from ``SKEWERJAX_PRECISION`` ("float32", the package default, or
  "float64"): the suite runs in both; a test that needs float64 opts in with
  ``helpers.float64_only``, and ``helpers.tol`` gives a tolerance per precision;
* the markers of ``pyproject.toml`` (``slow``, ``tng``, ``gpu``): the tests that need what this machine
  lacks are skipped with the reason (``MARKER_REQUIREMENTS``); ``slow`` tests are deselected by the default
  ``-m "not slow"`` of ``pyproject.toml``;
* ``--figures`` (or ``SKEWERJAX_TEST_FIGURES=1``): the physics tests save their diagnostic figures in
  ``tests/_figures/<run>/`` (``diagnostic_figures``); off by default, and no test's outcome depends on it;
* JAX's caches (compiled functions, and the arrays they hold) are cleared after each test file: without it the
  fast suite grows to 7.3 GB, more than the 7 GB of GitHub's runners for private repositories (5.6 GB with it).
"""

import gc
import logging
import os
from functools import cache

os.environ.setdefault("JAX_PLATFORMS", "cpu")
logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import pytest  # noqa: E402

import skewerjax.config  # noqa: E402

skewerjax.config.set_precision(os.environ.get("SKEWERJAX_PRECISION", "float32"))  # the run's precision (default: the package's)

from skewerjax.utils.paths import snapshot_dir  # noqa: E402

TNG_SNAPSHOTS = (25, 33)  # the TNG50-4 snapshots the tests read ($SKEWERJAX_DATA/TNG50-4)


@cache
def tng_available() -> bool:
    return all((snapshot_dir("TNG50-4") / f"snapdir_{s:03d}").is_dir() for s in TNG_SNAPSHOTS)


@cache
def gpu_available() -> bool:
    try:
        return any(d.platform == "gpu" for d in jax.devices())
    except RuntimeError:
        return False


MARKER_REQUIREMENTS = {
    "tng": (tng_available, f"needs the TNG50-4 snapshots {TNG_SNAPSHOTS} in {snapshot_dir('TNG50-4')} ($SKEWERJAX_DATA)"),
    "gpu": (gpu_available, "needs a GPU visible to JAX (run with JAX_PLATFORMS=cuda,cpu)"),
}


def skip_reason(marker_names) -> str:
    """Why a test with these markers cannot run here ('' if it can): the first missing requirement."""
    for name in marker_names:
        if name in MARKER_REQUIREMENTS and not MARKER_REQUIREMENTS[name][0]():
            return MARKER_REQUIREMENTS[name][1]
    return ""


def pytest_addoption(parser):
    parser.addoption(
        "--figures",
        action="store_true",
        default=False,
        help="save the diagnostic figures of the physics tests in tests/_figures/<run>/ (or SKEWERJAX_TEST_FIGURES=1)",
    )


def pytest_configure(config):
    import diagnostic_figures

    on = config.getoption("--figures") or diagnostic_figures.env_requests()
    diagnostic_figures.configure(on, skewerjax.config.get_precision())


def pytest_terminal_summary(terminalreporter):
    import diagnostic_figures

    for line in diagnostic_figures.summary():
        terminalreporter.write_line(line)


def pytest_runtest_teardown(item, nextitem):
    if nextitem is None or nextitem.module is not item.module:  # the last test of a file
        jax.clear_caches()
        gc.collect()


def pytest_collection_modifyitems(config, items):
    for item in items:
        reason = skip_reason([m.name for m in item.iter_markers()])
        if reason:
            item.add_marker(pytest.mark.skip(reason=reason))
