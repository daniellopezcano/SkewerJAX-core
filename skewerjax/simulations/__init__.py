"""Block B, the field sources: everything that produces the gas cells of the core (``core.Cells``).

Toy fields: ``grf`` (``PowerLawGRF``, Gaussian random fields with optional anisotropy and BAO), ``toy_cells``
(``grf_cells``: the realisation on the cells of its grid, cubes centred on the nodes) and ``toy_boxes`` (``ToyBoxes``: many
realisations regenerated from their seeds and their gas, recomputed at every call; SkewerJAX-stats, notebooks 01 and 02). The skewers
through them are ``skewerjax.core`` (``lattice_columns``, ``lattice_points``) and their statistics are SkewerJAX-stats.

Snapshots: read hydro (or FGPA-painted N-body) snapshots and turn them into the gas cells of the core. Layers:
``readers`` (HDF5 I/O, NumPy) -> ``gas_cells`` (``GasCells``: the raw per-cell data of the snapshot) -> ``gas_physics``
(n, T, ion fractions; JAX) -> ``core.Cells`` (positions, volumes and, per ion, the comoving density, temperature and
peculiar velocity: the same container as the toy fields), either for a region of the box (``snapshot_cells``, no
skewers) or for the cells within reach of a set of skewers (``selection``, streamed from disk;
``SimulationSkewers.to_cells``). ``snapshot_skewers`` (``SimulationSkewers``) then runs the core's route (deposition,
``core.absorbers``, ``core.compute_optical_depth``) for any options; ``maps`` projects slabs of the gas, cuts the Voronoi cells by a plane and projects cells towards any camera, for figures.
``stream`` is the route for many axis-aligned skewers (one pass over the snapshot, then tiles of skewers), and ``modes``
its configurations: the default, and fake_spectra's (the matched mode, following fake_spectra bee01c8; matched_v0, the
same before its PR 77, 2aebe44). The production runs (many skewers stored on
disk, read back later) are SkewerJAX-convergence, which composes these public functions.

Depends on ``skewerjax.core`` only (``tests/test_core.py`` checks the import graph); the boundary with the core is
``core.Cells``.
"""

from skewerjax.simulations.gas_cells import GasCells
from skewerjax.simulations.gas_physics import HI, CloudyIonTable, Ion, ion_from_species, ion_properties
from skewerjax.simulations.grf import PowerLawGRF
from skewerjax.simulations.maps import camera_basis, projected_column, slab_projection, voronoi_slice
from skewerjax.simulations.modes import (
    DEFAULT_CELLS,
    FAKE_SPECTRA,
    MATCHED_CELLS,
    MATCHED_V0_CELLS,
    matched_tau,
    midpoint_accuracy,
    mode_cells,
    mode_options,
    nested_grid,
    reference_index,
)
from skewerjax.simulations.readers import TNG_COSMOLOGY, ArepoHDF5Reader, SnapshotHeader
from skewerjax.simulations.selection import select_cells_near_paths
from skewerjax.simulations.snapshot_cells import GAS_SPECIES, gas_to_cells, select_cells_in_region, snapshot_cells
from skewerjax.simulations.snapshot_skewers import ExtractionOptions, IntegrationOptions, SimulationSkewers
from skewerjax.simulations.stream import (
    StreamStore,
    box_skewers,
    choose_strategy,
    snapshot_optical_depth,
    stream_cells,
    tile_skewers,
    tiles_optical_depth,
)
from skewerjax.simulations.toy_boxes import LINE_IDS, ToyBoxes
from skewerjax.simulations.toy_cells import grf_cells, interpolate_periodic

__all__ = [n for n in dir() if not n.startswith("_")]
