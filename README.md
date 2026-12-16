<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/skewerjax_icons/skewerjax-readme-banner-dark.png">
  <img alt="SkewerJAX: the name threaded on a sightline, above the Lyman-alpha forest it absorbs" src="docs/skewerjax_icons/skewerjax-readme-banner-light.png" width="100%">
</picture>

# SkewerJAX-core

<p align="center">
  <b>Absorption along skewers, in JAX.</b> <i>Read the universe one line at a time.</i><br>
  <a href="#quick-start">Quick start</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#notebooks">Notebooks</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#references">References</a>
</p>

SkewerJAX computes the optical depth τ(v) and the transmitted flux F = e^{−τ} of the Lyman-α forest and of metal lines
(Si III λ1206, Si II λ1193 and λ1190, and any other transition of its line table, any number at once) along arbitrary
skewers through the gas of toy fields (Gaussian random fields, with optional Kaiser-like anisotropy, Fingers of God and
a BAO feature) and of hydrodynamical simulations (Arepo / IllustrisTNG HDF5 snapshots). Every source of gas becomes one
container, Voronoi gas cells (`core.Cells`), and one route takes them to τ: the cells within reach of each skewer, their
exact crossings with it (or sampled pieces), each absorbing with its Voigt profile integrated over the line centres it
spans, summed by a windowed engine with the far Lorentz wings by FFT. The light-cone geometry is exact (a(x) integrated
along each skewer, exact detuning), and every choice of fake_spectra is an option (top-hat chords, its frame, its
constants, its per-cell early stop), so that the two codes can be compared one switch at a time. The matched mode
(`simulations.modes`), every option at fake_spectra's value, follows a stated version of fake_spectra: `"matched"`
follows bee01c8 (its pull request 77: the whole column of each chord on a trapezoid of `absorber_ngrid` points, the
species masses A m_u, the self-shielding fit at 0.76 ρ/m_p, `tautail` / 1000 for the metal lines), and `"matched_v0"`
keeps 2aebe44, the version before it, so that earlier results stay reproducible.

It is written in JAX: the containers are pytrees, the τ sum works under `jit`, `vmap` and `grad`, on CPUs and GPUs,
float32 by default and float64 on request (`docs/precision.md`). For many skewers through a snapshot, a streaming route
reads the snapshot once and computes the skewers in tiles (`docs/performance.md`). This repository is the core of four:
the summary statistics, the comparison with fake_spectra and the production runs and convergence studies build on it
(see *Sibling repositories*).

## Quick start

After installing (below), run **`notebooks/00_quickstart.ipynb`** first: the package on one page, in about 20 seconds on
a CPU. It sends a 16 × 16 lattice of straight skewers through the TNG50-4 snapshot at z = 3 with the stream pipeline
and one curved skewer with the gather pipeline (Lyα and Si III 1206), and draws where the skewers run, one spectrum
line by line, the whole lattice, and the curved skewer over the gas it crosses. It needs snapshot 25 of TNG50-4 in
`$SKEWERJAX_DATA/TNG50-4/snapdir_025/` (*Data and paths*); without it, it says what is missing and runs on a small
synthetic snapshot instead. The two calls at its heart:

```python
from skewerjax.core import LineBundle, SkewerBundle
from skewerjax.simulations import ArepoHDF5Reader, stream

reader = ArepoHDF5Reader("/path/to/TNG50-4", 25)  # a snapshot, read in place
lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
lattice = SkewerBundle.axis_aligned(cofm, 2, L, 0.05, reader.header.cosmology(), a_ref=reader.header.a)  # along y
tau = stream.snapshot_optical_depth(reader, lattice, v, lines)  # straight skewers: the stream pipeline
tau_c = stream.snapshot_optical_depth(reader, curved, v_c, lines)  # any path: the gather pipeline
```

## Installation

Linux, Python 3.11, conda. From the repository root:

```bash
conda env create -f environment.yml        # the environment sjx-core, with this repository installed editable (-e .)
conda activate sjx-core
python -m ipykernel install --user --name sjx-core --display-name sjx-core    # the notebooks' kernel
```

`environment.yml` pins the validated versions (JAX 0.6.2 with the CUDA 12 plugin, numba, NumPy 1.26, and openmpi with
mpi4py for several processes). A GPU is optional: the notebooks, the tests and `check.py` run JAX on the CPU unless
`JAX_PLATFORMS=cuda,cpu` is set, while a script of your own uses the GPU whenever JAX sees one. Without conda, in a
Python 3.11 environment:

```bash
pip install -e .                          # the package (JAX on the CPU)
pip install -e ".[gpu]"                   # + the CUDA 12 build of JAX (NVIDIA GPUs)
pip install -e ".[mpi]" openmpi           # + mpi4py and Open MPI from PyPI, for several processes (on a cluster: its own MPI)
pip install -e ".[dev,notebooks]"         # + pytest, ruff, pre-commit, nbstripout; Jupyter
```

## Running: one machine or a cluster

One switch, before JAX starts, chooses how a run uses the hardware: `skewerjax.config.configure_parallel(setting)` (or
`$SKEWERJAX_PARALLEL`) with `"auto"` (the default: one process, JAX's devices), `"cpu"`, `"gpu"`, `"mpi-cpu"` (several
CPU nodes: one MPI rank per node, threads within it) or `"mpi-gpu"` (one rank per GPU). On one machine nothing needs
to be set: `python script.py`. On a cluster the same script runs on every rank (`srun python script.py`, `mpirun -n N
python script.py`); the pipelines (`simulations.stream.snapshot_optical_depth`) deal their tiles of skewers to the ranks
and split the read of the snapshot among them, and rank 0 receives τ. `docs/performance.md`, section 5, gives how each
step runs in each setting, the commands and SLURM lines; `scripts/cluster/` validates a cluster (below).

```python
from skewerjax import config

config.configure_parallel("mpi-gpu")  # before anything imports JAX
from skewerjax.simulations import stream

tau = stream.snapshot_optical_depth(reader, bundle, v, lines)  # rank 0: tau (N_lines, N_skewers, N_v); others: None
```

## How to verify

Three kinds of check (`docs/testing.md` explains each test, its reference and tolerance, and how to run everything):
`tests/check.py`, a 30-second smoke test of the install and the whole chain; the pytest suite (`tests/test_*.py`, 257
tests), which checks every stage against closed forms, brute-force references and fake_spectra's rules, in float32
and float64 (markers `slow`, `tng`: needs the TNG50-4 snapshots, `gpu`, `mpi`: several MPI ranks on localhost); and
`scripts/cluster/validate_parallel.py`, which checks the MPI settings across the nodes of a cluster.

```bash
python tests/check.py                       # ~30 s: the install, a toy box through tau, one TNG50-4 skewer (skipped without the data)
pytest                                      # the fast suite (~5 min on 32 cores); -m "slow or not slow": everything
SKEWERJAX_PRECISION=float64 pytest          # the same in float64
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -m gpu    # the GPU tests (MPI on the GPU included)
pytest --figures                            # the same, saving the diagnostic figures in tests/_figures/<run>/
sbatch scripts/cluster/slurm_mpi_cpu.sbatch # on a SLURM cluster: several CPU nodes against one process (no data needed)
```

**Continuous integration.** On every push and pull request, GitHub Actions (`.github/workflows/ci.yml`) runs, on a
clean runner without data or GPU, three jobs of a few minutes each: the pre-commit hooks on every file; `check.py` and
the fast suite without data, GPU or MPI, in float32 and in float64; and the MPI checks on the CPU with 2 ranks on a toy
snapshot, plus the cluster validation script with `--toy`. The diagnostic figures of the fast suite are kept as a
downloadable artifact of each run. Everything that needs the TNG50-4 snapshots, a GPU or time (the slow and `tng`
tests, the GPU and MPI-on-GPU tests, the cluster validation on TNG50-4, optionally every notebook) is in
`.github/workflows/full.yml`, started by hand (Actions > *full checks* > Run workflow) on a self-hosted runner with the
data and a GPU; pull requests never trigger it. The same checks locally, as CI runs them:

```bash
pip install -e ".[dev]" && pre-commit install        # once: the hooks then run on every commit
pre-commit run --all-files                            # the lint job
JAX_PLATFORMS=cpu SKEWERJAX_DATA=/nonexistent pytest -m "not slow and not tng and not gpu and not mpi"   # the tests job
pytest -m "mpi and not tng and not gpu"               # the MPI job (needs pip install -e ".[mpi]" openmpi)
```

**Diagnostic figures.** `pytest --figures` (or `SKEWERJAX_TEST_FIGURES=1`) makes the physics tests (closed forms, the
Voigt function and its integral, column sums, fake_spectra's rules, the routes and MPI ranks against one process) save
a figure each: the result over the reference, the residual with the test's tolerance, and a title that states the
agreement. They go to `tests/_figures/<date-time>_<precision>/<test file>/` (`tests/_figures/latest` points to the last
run; the folder is ignored by git). Off by default; no test passes or fails differently with it.

## Documentation

| document | what it holds |
|---|---|
| `docs/performance.md` | the design that makes SkewerJAX fast (the crossings, the windowed engine, the streaming route, the matched mode), where each step runs (CPU, GPU), the four parallel settings, and the measurements |
| `docs/precision.md` | float32 by default and float64 on request: what follows the precision policy, the float32 audit, float32 against float64 |
| `docs/testing.md` | the checks: `check.py`, every test file and marker, the MPI tests, how to run them on one machine and on a cluster (SLURM, HTCondor) |
| `CHANGELOG.md` | the changes; `NOTICE`: the third-party data and code the package ships (CLOUDY tables); `LICENSE`: MIT |

## Notebooks

Run from `notebooks/` with the kernel `sjx-core`, starting with `00_quickstart`. Runtimes measured headless on an
i9-13900KF (32 threads), CPU. Each notebook saves its figures as PNG files in `notebooks/figures/<notebook>/`, numbered
in the order they appear (e.g. `figures/07_pipeline_stream/05_reach_test.png`); git ignores the folder, and
`figure_saver(..., save=False)` in the first code cell of a notebook turns the saving off.

| notebook | what it demonstrates | runtime | data | parent in SkewerJAX |
|---|---|---:|---|---|
| `00_quickstart` | the package on one page: a 16 × 16 lattice of TNG50-4 skewers (stream pipeline) and one curved skewer (gather pipeline), Lyα and Si III; where the skewers run, one spectrum, the whole lattice, the curved skewer over the gas | 20 s | TNG50-4 (else a synthetic snapshot) | 00_quickstart |
| `01_lines` | the line table, `LineBundle`, line offsets | 3 s | — | 01_lines |
| `02_cosmology` | a(x) along a photon path against closed forms | 5 s | — | 02_cosmology |
| `03_skewers` | `SkewerBundle`: curved and straight paths, the periodic box, a(s) | 5 s | — | 03_skewers |
| `04_fields_and_samplers` | Gaussian random fields and their grid cells | 7 s | — | 04_fields_and_samplers |
| `05_simulation_outputs` | the snapshot reader, the selection, the per-cell gas physics, the snapshot as `Cells` | 6 s | TNG50-4 | 05_simulation_outputs |
| `06_voigt_and_line_profiles` | the Voigt modes (Harris, ExoJAX) and the line profiles | 6 s | — | 06_voigt_and_line_profiles |
| `10_visualizations` | one TNG50-4 skewer step by step: the outputs, the cells crossed, the fields, the profiles, τ and F by stretch, the frames | 15 s | TNG50-4 | 00_quickstart_step_by_step (§1–5) |
| `11_halo_sightlines` | an animation (GIF): three Lyα sightlines through the most massive halo of TNG50-2 at z = 3 (through the centre, at R200 and at 2 R200), the H I around it seen by a camera that orbits the halo, and the flux each sightline absorbs as the light crosses it: a DLA, a Lyman-limit system and a partial one; the frames (PNG) and the GIF go to `notebooks/figures/11_halo_sightlines/` | 3.5 min | TNG50-2 (snapshot 25 and its group catalogue) | — |
| `07_pipeline_stream` | the stream pipeline step by step (straight skewers along an axis): the plan, host and device, the inputs and the exact line centre, buckets and tiles, the pass and the reach test, the gas physics, the store, candidates and the lower envelope, the cells in 3D, the contributions of one skewer derived from the exact integral, the integrated profile, windows and far wings by FFT on the pixels, the sum, the periodic wrap on the pixels, the spectra in three frames | 45 s | TNG50-4 | — |
| `08_pipeline_gather` | the same sections, gather pipeline (oblique straight skewers, curved paths): the k-d tree and the grid of distance bounds, the selection step by step, all cells at once, the dual-segment pieces for every skewer (what changes from the crossings, and by how much), the Voronoi cells and the pieces in 3D, their contributions and sum, the wrap on the ring, the spectra | 30 s | TNG50-4 | — |
| `09_pipeline_matched` | the same sections, matched pipeline (fake_spectra's calculation on the stream route): the snapshot frame, the matched gas physics, spheres and chords, the sum derived from the spheres (quadrature, one contribution per chord, pixel average, walk), the per-cell engine and its walk on the pixels, the periodic wrap, the spectrum; the two versions of fake_spectra (matched: bee01c8, matched_v0: 2aebe44) at each stage where they differ, and their spectra | 80 s | TNG50-4 | — |

## Pipeline

<!-- BEGIN pipeline -->
```mermaid
flowchart LR
    subgraph core_band["core"]
        lines["<b>lines</b><br/>LineBundle<br/><code>skewerjax.core.lines</code>"]
        cosmology["<b>cosmology</b><br/>Cosmology, a(x)<br/><code>skewerjax.core.cosmology</code>"]
        skewers["<b>skewers</b><br/>SkewerBundle; lattice of paths<br/><code>skewerjax.core.skewers</code>"]
        fields["<b>gas cells</b><br/>Cells: n, T, v<br/><code>skewerjax.core.cells</code>"]
        deposition["<b>deposition</b><br/>cells → pieces<br/><code>skewerjax.core.absorbers, skewerjax.core.deposition</code>"]
        profiles["<b>line profiles</b><br/>Voigt φ_j(v) per piece<br/><code>skewerjax.core.line_profiles</code>"]
        tau["<b>optical depth</b><br/>τ(v), T = e^−τ<br/><code>skewerjax.core.optical_depth</code>"]
    end
    subgraph simulations_band["simulations"]
        samplers["<b>toy fields</b><br/>PowerLawGRF → cells<br/><code>skewerjax.simulations.grf, skewerjax.simulations.toy_cells</code>"]
        simulation["<b>simulation outputs</b><br/>TNG snapshot → cells<br/><code>skewerjax.simulations.snapshot_cells</code>"]
    end
    cosmology -.->|"SkewerBundle<br/>a(x)"| skewers
    lines -.->|"Ion, get_mass_amu"| simulation
    samplers -->|"grf_cells<br/>Cells (N³)"| fields
    simulation -->|"snapshot_cells<br/>Cells (N_cells)"| fields
    fields -->|"cell_pieces, voronoi_segments"| deposition
    skewers -->|"bundle_frame, lattice_points<br/>points (N_sk, N_pt, 3)"| deposition
    deposition -->|"optical_depth_kernel"| profiles
    deposition -->|"compute_optical_depth<br/>Pieces (N_lines, N_sk, N_p)"| tau
    lines -->|"voigt_widths_GHz"| profiles
    lines -->|"frequency_offset_GHz, wrap_to_ref_line"| tau
    profiles -->|"line_profiles"| tau
```
<!-- END pipeline -->

## Repository layout

```
SkewerJAX-core/
  skewerjax/          the package (below)
  notebooks/          the notebooks 00-11 (outputs cleared; the table above); figures/<notebook>/: the figures they
                      save (not versioned)
  tests/              check.py, the pytest suite, its helpers, the MPI tests' worker and the diagnostic figures
                      (pytest --figures: tests/_figures/, not versioned) (docs/testing.md)
  docs/               performance.md, precision.md, testing.md (the table above); skewerjax_icons/: the banner, the
                      wordmark and the logo, for light and dark backgrounds
  scripts/cluster/    validate_parallel.py: the MPI settings across nodes against one process; job templates for
                      SLURM (CPU, GPU) and HTCondor (parallel universe, or one machine per ordinary job)
  .github/workflows/  ci.yml: the hooks, check.py, the fast tests (float32, float64) and MPI on a toy snapshot, on
                      every push; full.yml: data, GPU and slow tests, on demand on a self-hosted runner
  environment.yml     the conda environment sjx-core;  pyproject.toml: the package, its extras, ruff and pytest
  .pre-commit-config.yaml   ruff, nbstripout and file checks before every commit (pre-commit install)
```

<!-- BEGIN tree -->
```
skewerjax/                    # SkewerJAX: absorption along skewers (tau, F = exp(-tau)) for many transitions …
├── config.py                 # The package's precision policy and its parallel set-up (CPU threads and host …
├── core/                     # Block A, the core backbone: lines, cosmology, skewers, gas cells, the route cells …
│   ├── absorbers.py          # Absorbers: the deposited pieces of every skewer, their frame a(s), and the pieces …
│   ├── analytic.py           # Closed-form optical depths of uniform gas (review notes): the validation targets …
│   ├── cells.py              # Gas cells: the one representation of the gas, whatever its source (toy models or …
│   ├── constants.py          # Physical constants and unit conversions (``phys``)
│   ├── cosmology.py          # Background cosmology: the scale factor along a photon path, a(x) (review notes)
│   ├── crossings.py          # Cell crossings of straight paths: which Voronoi cells a straight skewer crosses …
│   ├── deposition.py         # Deposition: the pieces of the path, i.e. which cell lies on the dual segment of …
│   ├── diagnostics.py        # Debugging tools: what to call when a result looks wrong
│   ├── line_profiles.py      # Line profiles: the widths and the normalised profile phi(nu) of every transition …
│   ├── lines.py              # Atomic transitions: the line table (``LINES``) and ``LineBundle``, the lines of …
│   ├── optical_depth.py      # Line profiles and the optical depth tau(v) along skewers (review notes, Eqs. …
│   ├── selection.py          # Cell selection: the cells within reach of a set of paths (periodic k-d tree), for …
│   ├── skewers.py            # Skewers: the sampling points of a set of sightlines, their geometry and their …
│   ├── spectral.py           # Spectral coordinates: the observer's velocity v_dagger, local wavelengths lambda' …
│   ├── tau_engine.py         # The windowed optical-depth engine: every contribution on a window of pixels around …
│   ├── validation.py         # Input validation shared by the entry points: informative errors for non-finite or …
│   ├── voigt.py              # The Voigt function V(x; sigma, gamma) = (G * L)(x) (review notes, Eq. …
│   └── voigt_integral.py     # The Voigt function integrated over a cell crossing: the cumulative profile Phi(a …
├── simulations/              # Block B, the field sources: everything that produces the gas cells of the core …
│   ├── distributed.py        # Several processes for the streaming route: the tiles of skewers dealt to MPI ranks …
│   ├── gas_cells.py          # Gas cells (layer 2): a format-independent pytree of gas elements in physical units
│   ├── gas_physics.py        # Gas physics (layer 3): per-cell n_H, T, ion fractions and ion densities (JAX), and …
│   ├── grf.py                # Toy field source: power-law Gaussian random fields (``PowerLawGRF``) in 1D, 2D and …
│   ├── host_physics.py       # The gas physics of ``gas_physics`` fused for the host: the same values, one loop …
│   ├── maps.py               # Maps of the gas for figures: the projection of a slab of a snapshot, streamed in …
│   ├── modes.py              # The modes of the streaming route on a snapshot, the lattices of skewers of the …
│   ├── readers.py            # Snapshot readers (layer 1): format-specific HDF5 I/O and units, NumPy only
│   ├── selection.py          # Cell selection (layer 4): streaming k-d tree selection of the gas cells of a …
│   ├── snapshot_cells.py     # The snapshot as gas cells, without skewers: the cells of a region of the box after …
│   ├── snapshot_skewers.py   # Skewers through a simulation snapshot: the gas cells, columns and tau for any …
│   ├── stream.py             # The streaming route: the optical depth of many straight skewers from one read of …
│   ├── toy_boxes.py          # Toy boxes (SkewerJAX-stats, notebooks 01 and 02): periodic 3D Gaussian fields of …
│   └── toy_cells.py          # Toy field source: the gas cells of a Gaussian random field (``grf_cells``)
└── utils/                    # Utilities outside the core and the gas sources: the shared plotting style and the …
    ├── dag.py                # The architecture of SkewerJAX as data: one specification of the dependency graph …
    ├── paths.py              # Where SkewerJAX looks for data that is not part of the package, overridable by an …
    ├── pipeline_plots.py     # The figures of the pipeline notebooks: 07 (the stream route), 08 (the gather …
    └── plotting.py           # Shared plotting style and the figures of the core notebooks (00-06, 10, 11, and …
```
<!-- END tree -->

## Sibling repositories

| repository | package | content | depends on |
|---|---|---|---|
| **SkewerJAX-core** (this one) | `skewerjax` | τ and F from fields: lines, cosmology, skewers, cells, deposition, profiles, the engine, the streaming route | — |
| SkewerJAX-stats | `skewerjax_stats` | the summary statistics: P1D, ξ1D, P and ξ in 3D, wedges, maps, the decomposition by order and term | core |
| SkewerJAX-fake_spectra | `skewerjax_fs` | the comparison with fake_spectra: results, timing, scaling, memory, measured live | core + fake_spectra |
| SkewerJAX-convergence | `skewerjax_convergence` | production runs on simulations (the skewer store) and the convergence studies | core + stats |

The siblings are cloned next to this one and install it editable from `../SkewerJAX-core`. The figure style
(`skewerjax.utils.plotting`: `use_style`, the palette, the colour maps, the labels) and the architecture specification
(`skewerjax.utils.dag`) are shared from here.

## Data and paths

| variable | default | what |
|---|---|---|
| `SKEWERJAX_DATA` | `/home/STORAGE` | the folder of the simulation snapshots: `TNG50-4/snapdir_025/snap_025.*.hdf5` (and `snapdir_033`, `TNG50-3`, `TNG50-2`, …); read only |
| `SKEWERJAX_PRECISION` | `float32` | the precision policy (`float64` for validation) |
| `JAX_PLATFORMS` | `cpu` in the notebooks and tests | `cuda,cpu` to use a GPU |
| `SKEWERJAX_PARALLEL` | `auto` | the parallel setting (`skewerjax.config.configure_parallel`): `auto`, `cpu`, `gpu`, `mpi-cpu`, `mpi-gpu` |

The TNG snapshots come from the IllustrisTNG public data release (https://www.tng-project.org/data/). The CLOUDY ion
tables and the UV background read at run time ship with the package (`skewerjax/simulations/cloudy_tables`, see
`NOTICE`).

## References

The notation, conventions and equations follow the author's review notes (*SkewerJAX: review and equations*, a separate
document); the docstrings cite their equation labels (e.g. `tau_straight_los`, `dadx_general`). fake_spectra
(S. Bird, https://github.com/sbird/fake_spectra) is the reference implementation the options reproduce.

## Provenance

Version 0.1.0 starts this repository from SkewerJAX at commit `92a5196` (2026-11-23): its core and simulations
subpackages, and its tutorial notebooks with their figures (CHANGELOG.md).

## License

MIT (LICENSE); the CLOUDY tables and the UV background are third-party data (NOTICE).
