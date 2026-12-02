# Changelog

## Unreleased

- `stream.tile_skewers` never puts more than `tile_size` skewers in a tile. Its G x G grid is sized for skewers over
  the whole box, so skewers clustered in part of it (a band, a corner, one pass of the skewers that extend a lattice)
  fell in a few squares of many times `tile_size`: one tile of 21,845 skewers (tile_size 1024) in a pass extending
  TNG50-2 from 512^2 to 1024^2, whose cuFFT scratch (4.1 GB) overflowed the GPU. A square above `tile_size` is now cut
  into ceil(count / tile_size) compact pieces (halved at the median of its wider side, recursively; `stream._bisect`),
  with consecutive ids. The tiles of an n x n lattice with tile_size 4^k (the default 1024) are unchanged; tau does not
  depend on the tiles (`test_tau_of_clustered_skewers_does_not_depend_on_their_tiles`).
- `plotting.plot_gas_cells` and `plot_deposition_cells` (`_draw_cells_3d`) no longer fail at random with matplotlib
  >= 3.11 ("Axis limits cannot be NaN or Inf"): the 3D cells are added with `autolim=False` (the limits are set
  explicitly), since matplotlib 3.11 autoscales over the faces padded with uninitialised memory when they have
  different numbers of vertices (the Voronoi polyhedra). The figures are unchanged.
- The stream route's memory (tau unchanged: bit-identical on the CPU, default and matched modes, float32 and
  float64; the GPU's tau is not bit-reproducible from run to run, before as after). Peak memory, TNG50-2 along y: 87 ->
  53 GB at 512^2 skewers, 60 -> 38-39 GB at 256^2, 27 -> 19-21 GB at 128^2 (CPU and GPU); at 512^2 TNG50-3 35 -> 13 GB,
  TNG50-4 33 -> 5 GB (all three out of memory at 1024^2 before, from the reach test's pairs).
  - The pass's reach test keeps the tiles of every cell directly (`core.crossings`' kernel `axis_tiles`,
    `stream._Buckets.tiles`): no (cell, skewer) pair is written (32 bytes per pair on each of the 32 threads before);
    `stream._cell_tiles` removed. Each block frees its whole-row arrays before reading the other datasets.
  - The store: the velocity along the skewers' axis only (`StreamStore.vel` (n,), `StreamStore.axis`,
    `StreamStore.velocities`; `cells()` gives the vector with zeros across the axis, the same line-of-sight velocity
    bit for bit); the snapshot ids only with `stream_cells(keep_ids=True)` (`StreamStore.ids` None otherwise; the MPI
    route keeps them to order its cells); `tile_cells` int32 below 2^31 cells: 32 bytes per cell (48 before) and 4 per
    (cell, tile) pair (8). Its assembly writes every block's pairs straight into the tiles' lists (no global copy and
    sort of the pairs); `distributed.exchange_chunks` sends the one velocity.
  - The tiles: the contributions are built from the cells that the skewers cross only (`store.cells` of those, in the
    same order), not from every candidate of the tile; `crossings.line_pairs` copies the positions only when it
    shifts them and sorts the pairs by path one array at a time.
- `tiles_optical_depth(prep_workers=None)`: `stream.PREP_WORKERS`, 3 host threads with the engine on the CPU (as
  before), 4 when every engine runs on a GPU. With the
  changes above, wall time on TNG50-2 along y: 512^2 527 -> 453 s (CPU), 477 -> 347 s (GPU); 256^2 220 -> 179 s,
  225 -> 162 s; no measured configuration slower.

- Continuous integration: `.github/workflows/ci.yml` (every push and pull request) runs the pre-commit hooks,
  `tests/check.py`, the fast suite in float32 and float64 (a matrix) and an MPI job (2 ranks on a toy snapshot, and
  `scripts/cluster/validate_parallel.py --toy`), and keeps the diagnostic figures as artifacts; `full.yml` (on demand
  only, self-hosted runner with a GPU and the snapshots) runs the slow, TNG50-4, GPU and MPI tests, the cluster
  validation on TNG50-4 and optionally the notebooks. Pre-commit: file checks (large files, YAML / TOML / JSON, end of
  file, whitespace, shebangs, workflows' schema) besides ruff and nbstripout, with the package data excluded; ruff
  v0.17.3 as in environment.yml. Data files and LICENSE are no longer executable; the scripts with a shebang are.
- Tests: `pytest --figures` (or `SKEWERJAX_TEST_FIGURES=1`) saves diagnostic figures of the physics tests (result,
  reference, residual, a takeaway title) in `tests/_figures/<run>/` (`tests/diagnostic_figures.py`; off by default, no
  outcome depends on it). The MPI tests take a toy snapshot as well as TNG50-4
  (`test_mpi_ranks_reproduce_one_process_on_a_toy_snapshot`, no data); their inputs are `helpers.mpi_inputs`; `mpirun`
  is also found on `$PATH`.
- Notebook 00_quickstart rewritten as the presentation of the package: a 16 x 16 lattice of TNG50-4 skewers by the
  stream pipeline and a curved skewer by the gather pipeline, four figures (`plotting.plot_quickstart_box`,
  `plot_quickstart_spectrum`, `plot_quickstart_lattice`, `plot_quickstart_curved`); a synthetic snapshot without the
  data. README: a Quick start section, CI, pre-commit and the figures; docs/testing.md: the details.
- Parallel settings: `skewerjax.config.configure_parallel(setting)` ("auto", the default and the earlier behaviour;
  "cpu"; "gpu"; "mpi-cpu"; "mpi-gpu"), also `$SKEWERJAX_PARALLEL`; `parallel_info`, `SETTINGS`; an opt-in persistent
  JAX compilation cache (`compilation_cache=`). New `skewerjax.simulations.distributed`: the stream route on MPI ranks
  (the tiles dealt to the ranks, the blocks of the pass too, one all-to-all of the needed cells; each rank's tiles get
  exactly their one-process cells, so tau is bit-identical on the CPU), `tile_owners`, `exchange_chunks`, `gather_rows`.
  `stream.stream_cells(comm=, owner=)`, `tiles_optical_depth(tiles=)` (info["skewers"]), `snapshot_optical_depth` and
  `stream_optical_depth(parallel=)` (the gather route: a contiguous share of the skewers per rank, equal to rounding);
  `SkewerBundle.take`; `SkewerBundle.host` keeps x0. Optional extra `mpi` (mpi4py; environment.yml: openmpi, mpi4py);
  marker `mpi`; `tests/test_parallel.py` (1, 2 and 4 ranks on localhost) and its worker `tests/mpi_worker.py`.
- The engine's host side: `tau_engine.wing_levels` is one numba loop (40x faster, the same levels; the NumPy passes kept
  as `_wing_levels_numpy`, the test's reference); the window and per-cell kernels take one packed float array and one
  integer array per chunk (one transfer each instead of ten and four). The pass deduplicates the (cell, tile) pairs
  per cell in a numba loop and reuses the reach counts (the same store, 11% faster at 128^2 TNG50-4 skewers).
- Removed `tau_engine.warm_up` (no caller but its test; on the CPU it compiled the GPU's kernel).
- References to the pipeline notebooks follow their new numbers 07, 08, 09 (and 10 for the visualizations) in the
  package, the tests, the docs, the README and the notebooks. docs/performance.md section 5: the four settings, how to
  run them, their measured scaling on one node; corrected claims about the threads of the pass (bound by the memory and
  the disk beyond ~8 threads) and about the GPU entry's host side.

- Notebooks `10_pipeline_stream`, `11_pipeline_gather` and `12_pipeline_matched`: the three pipelines step by step, as
  narrative documents with the same sections (the plan, then one section per stage), every concept introduced where it
  is first needed, and figures of how the calculation proceeds on one skewer (the reach test, the lower envelope, the
  cells in 3D, the contributions, the integrated profile, the windows, the far wings by FFT, the sum, the periodic wrap,
  the spectra in three frames). They replace the deposition and performance notebooks, whose content they absorb.
- `skewerjax/utils/pipeline_plots.py` (new): the figures of notebooks 10-12, shared and parameterised by pipeline; the
  figure functions of the replaced notebooks are removed from `skewerjax/utils/plotting.py`, with their smoke tests
  (`tests/test_utils.py`: new smoke tests for every function of `pipeline_plots`); `plot_deposition_cells` draws the
  box faces of a skewer along any axis.
- `core.tau_engine.contribution_profiles` and `far_series`: read-only diagnostics for the figures (each contribution, and
  each far-wing series, alone), tested against the engine.
- `simulations.modes.nested_grid(n, box, *, offset=0.5)`: the lattice of skewers at (i + 1/2) L / n by default, centred in
  the box and in the buckets of the reach test (`offset=0`: the old lattice at i L / n, still used where the nested
  lattices must share skewers or the reference skewer must sit at (L/4, L/4): `modes.midpoint_accuracy` and the
  SkewerJAX-fake_spectra scaling, memory and timing code). The followed skewer of notebooks 10-12 is now 320.
- The gather route of `stream.snapshot_optical_depth` always deposits on the pieces of the dual segments of the sampling
  points (`stream.GATHER_DEPOSITION = "voronoi_segments"`), for straight skewers too; the stream route keeps the exact
  crossings. On straight skewers the two agree within the sampling: rms dF of Lyα 6e-7 at 20 km/s sampling, 1e-7 at
  0.25 km/s (TNG50-4); `test_the_two_routes_agree` checks that convergence. `compute_optical_depth`'s own default is
  unchanged.
- `core.tau_engine.engine_profiles`: each contribution exactly as the windowed engine adds it (window, far series, wrap),
  for the figures; it sums to the engine (tested).
- Notebooks 10-12, second revision: sections 7-8 derive the sum the engine evaluates as a sequence of equations (the
  exact integral, the crossings or pieces or chords, what varies inside them, the tilt, the stored quantities, the
  windows, the far-wing FFT, the per-cell walk of the matched pipeline), with figures on the pixels; new figures of the
  periodic wrap as the pipeline computes it (`pipeline_plots.plot_wrap`, `plot_wrap_ring`); the Voronoi cells, pieces
  and rings with the pieces (`plotting.plot_deposition_pieces`, restored) move to notebook 11, drawn with the engine's
  optical depths.

## 0.1.0 — 2026-11-23

First version of SkewerJAX-core, split from SkewerJAX at commit `92a5196` (2026-11-23), the single repository that held
the core, the summary statistics, the comparison with fake_spectra and the production runs.

**From SkewerJAX:**

- `skewerjax/config.py`, `skewerjax/core/` (19 modules and `lines_table.dat`) and `skewerjax/simulations/` (13 modules):
  unchanged, except the docstrings that pointed to the other parts (now "SkewerJAX-stats, notebook 10", ...) and
  `simulations.gas_physics.cloudy_table_dir` (a path relative to the module instead of `importlib.resources`).
- `skewerjax/simulations/cloudy_tables/`: the files read at run time (`ion_out_photo_atten/cloudy_table.npz`,
  `UVB_tables/TREECOOL_fg_dec11`) and their READMEs, as package data instead of the git submodule (NOTICE).
- `skewerjax/simulations/modes.py` (new): the default and matched configurations of the streaming route, the nested
  lattices and the accuracy of the midpoint option (`midpoint_accuracy`, and `midpoint_accuracy_process` in a fresh
  process), from `comparison.scaling` and `comparison.benchmark`.
- `skewerjax/utils/plotting.py`: the style and the figures of notebooks 00–07 and 15 (the other figures moved to the
  sibling repositories); `plot_toy_box` draws without the P1D panel when given no statistics; `register_themed` lets
  the siblings' figure modules follow `use_style`; `plot_dag(spec=)` draws any `DagSpec`.
- `skewerjax/utils/dag.py`: the architecture as a `DagSpec` (`CORE_DAG`: lines, cosmology, skewers, the gas sources, the
  deposition, the profiles, τ), which the siblings extend; `readme_blocks` for this README.
- `skewerjax/utils/paths.py`: `DATA_DIR` (`$SKEWERJAX_DATA`) only.
- Notebooks 00_quickstart (steps 1–4), 00_quickstart_step_by_step (§1–5), 01–07, and 15 (§1–5 and the putting together,
  everything live on TNG50-4: the accuracy of the midpoint option, the window sizes, the CPU / GPU / matched τ times and
  the JIT are measured, not read from records). The statistics of 00 and 00_step_by_step are SkewerJAX-stats,
  notebook 00_quickstart_statistics; the sections of 15 that need fake_spectra are SkewerJAX-fake_spectra, notebook
  15_why_skewerjax_beats_fake_spectra.
- Tests: the core and simulations tests, the configuration, the import graph and the figures of these notebooks, merged
  into five modules by topic; `scripts/checks/*` became `tests/check.py`; the README-diagram and markdown-math checks of
  `scripts/dev` became tests. The regression references (stored arrays) were not carried over.
- Docs: `docs/performance.md` (the design, D1–D5, the routes, CPU and GPU, the limits) and `docs/precision.md`.
