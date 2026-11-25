"""SkewerJAX: absorption along skewers (tau, F = exp(-tau)) for many transitions, from toy fields and simulation
snapshots, in JAX.

The core and the gas sources, with dependencies in one direction only (``tests/test_core.py`` checks it):

* ``skewerjax.core``: lines, cosmology, the paths (``SkewerBundle``, lattices of skewers through a box:
  ``lattice_columns``, ``lattice_points``, ``hubble_velocity``), the gas cells (``Cells``), the deposition, line
  profiles and the tau integral; self-contained.
* ``skewerjax.simulations``: the gas: toy fields (``PowerLawGRF``, ``ToyBoxes``) and hydrodynamical (or N-body)
  snapshots, turned into the inputs of the core; the streaming route for many skewers (``stream``).
* ``skewerjax.utils``: the shared figure style and the figures of the notebooks (``plotting``), the architecture as data
  (``dag``), the data paths (``paths``).

The summary statistics, the comparison with fake_spectra and the production runs are the sibling repositories
SkewerJAX-stats (``skewerjax_stats``), SkewerJAX-fake_spectra (``skewerjax_fs``) and SkewerJAX-convergence
(``skewerjax_convergence``), built on this package. The subpackages are imported lazily (PEP 562):
``skewerjax.simulations`` and ``from skewerjax import simulations`` load that subpackage on access.

Debugging: ``core.check_skewers`` (independent checks of the pieces and of tau for a set of skewers), the
``return_info=True`` option of the entry points (``select_cells``, ``simulations.select_cells_near_paths``,
``cell_pieces``, ``compute_optical_depth``) and the package's log messages (``logging.getLogger("skewerjax")``,
silent by default; ``core.enable_logging()`` shows them).

Precision and devices: ``skewerjax.config`` (docs/precision.md). float32 by default, ``config.set_precision("float64")``
for validation (it turns ``jax_enable_x64`` on); the device kernels follow the policy, the host geometry, the cosmology
a(s), the Hubble velocities of the line centres and the per-cell gas physics are float64 whatever it is.
``config.configure_devices`` (before JAX starts) and ``config.devices("cpu" | "gpu")`` give the ``devices=`` of
``core.compute_optical_depth``; ``config.configure_parallel`` is the one switch over the parallel settings (one process
on the CPU or a GPU, or MPI ranks over several nodes: ``simulations.distributed``).
"""

import importlib as _importlib
import logging as _logging

_SUBPACKAGES = ("core", "simulations", "utils", "config")

__version__ = "0.1.0"
_logging.getLogger("skewerjax").addHandler(_logging.NullHandler())  # silent unless configured (core.enable_logging)

__all__ = ["__version__", *_SUBPACKAGES]


def __getattr__(name: str):
    """Import a subpackage on first access (PEP 562): ``skewerjax.core``, ``skewerjax.simulations``, ..."""
    if name in _SUBPACKAGES:
        module = _importlib.import_module(f"skewerjax.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'skewerjax' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_SUBPACKAGES))
