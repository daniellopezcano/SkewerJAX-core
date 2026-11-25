# Testing SkewerJAX-core

This page explains how the repository is checked: what each check verifies, against which reference and to which
tolerance, and how to run it, on one machine and on a cluster.

## Three kinds of check

| | what it is | how long | when to run it |
|---|---|---|---|
| `tests/check.py` | a smoke test of the whole chain: the install, a toy box through τ, one TNG50-4 skewer; prints `[OK]` / `[FAIL]` per check and exits with status 1 on any failure | ~30 s | after installing, on a new machine, after a change of environment |
| the pytest suite (`tests/test_*.py`) | 236 tests of correctness: every stage against closed forms, brute-force references, fake_spectra's own rules and earlier results, in float32 and float64, plus the figures and the notebooks | ~5 min (fast), +1 min (slow) on 32 cores | before every commit; in both precisions before a release |
| `scripts/cluster/validate_parallel.py` | the MPI settings (`mpi-cpu`, `mpi-gpu`) on several nodes against one process in the same job; prints `PASS` / `FAIL` | ~1 min | on a new cluster, after a change of MPI library or of the parallel code |

`check.py` answers "does it run here?"; the suite answers "is it right?"; the cluster validation answers "does it run,
and give the same result, across nodes?".

## `check.py`

```bash
python tests/check.py
```

1. **install**: every dependency imports (`jax`, `numpy`, `scipy`, `matplotlib`, `diffrax`, `exojax`, `numba`, `h5py`,
   `skewerjax`) and JAX runs a jitted kernel on every platform it sees (a GPU is optional: `JAX_PLATFORMS=cuda,cpu`
   to include it).
2. **toy**: a Gaussian random field on 30³ grid cells, 4 × 4 straight skewers, Lyα and Si III, τ periodic over the
   box: τ finite, 0 < ⟨F⟩ < 1, the absorption over one period equals the column of the pieces (`window_fraction` = 1
   to 1e-3), and the column of the pieces equals the exact column of the grid cells along each skewer (to 1e-4).
3. **TNG**: one skewer along y through TNG50-4 snapshot 25 by the default route: cells selected, τ finite, the mean
   Lyα flux between 0.3 and 0.99 (z = 3), `window_fraction` = 1. **Skipped, not failed,** without the snapshot.

## The pytest suite

```bash
pytest                                   # the fast suite (pyproject.toml: -q -m "not slow")
```

`tests/conftest.py` sets up every run: JAX on the CPU (`JAX_PLATFORMS=cpu` unless set), `jax_enable_x64` on before
SkewerJAX starts (so that a test can opt into float64), the package's precision from `SKEWERJAX_PRECISION`, and the
markers below (a test whose requirement is missing is skipped with the reason). `tests/helpers.py` holds the shared
helpers (`float64_only`, `tol(f64, f32)`: a tolerance per precision, `raises`, small skewer sets);
`tests/analytic_cases.py` the closed-form cases of uniform gas; `tests/markdown_math.py` the checker of the notebooks'
math; `tests/mpi_worker.py` the program the MPI tests start with `mpirun`.

### What each file verifies

| file | what it verifies | references and tolerances | markers |
|---|---|---|---|
| `test_core.py` (38 tests) | the precision policy and the devices; the import graph (`core` imports nothing from `simulations` or `utils`, no sibling repository is imported); constants and the line table; the cosmology a(x); skewers, their lattices and frames; the `Cells` container; the spectral frames of several lines; the input checks and the diagnostics (`check_skewers`) | CODATA constants; closed forms of a(x) for pure backgrounds (matter, radiation, Λ, Einstein–de Sitter) to 1e-6; Aubourg et al. 2015 for r_d; c ln(λ₁/λ₂) line offsets; float32 within the float32 floor of float64 | `float64_only` on the geometry tests |
| `test_deposition.py` (24) | the selection of the cells within reach (complete, periodic minimum image, the streamed selection = the rule); the Voronoi deposition (exact crossings, sampled dual segments: the envelope is the limit of the sampling, the JAX backend equals NumPy), top hats and fake_spectra's chords (7 points, weight 1/8); the pieces tile the path and conserve the column; fake_spectra's per-cell schemes (`pixel_average`, `tautail`) | brute force over every generator; fake_spectra's source (`singleabs.h`, `absorption.cpp` line numbers in the docstrings); column conservation to rounding; a synthetic two-file snapshot written by the test | `float64_only` on the convergence and per-cell tests |
| `test_optical_depth.py` (105, with the parametrised cases) | τ against the closed forms of uniform gas (static, radiation-dominated thermal and natural lines); the Voigt function (Harris' expansion, its fourth order, ExoJAX, the table of fake_spectra's `fastvoigt.h`); the integrated profile against quadrature; the windowed engine (windows + far wings by FFT = the dense sum), its levels, its diagnostics, its per-cell schemes; sharding over devices; jit / vmap / grad; the GPU against the CPU | `scipy.special.wofz`; quadrature (1e-9 for the expansion integrated, 1e-6 / 2e-7 for Harris' truncation); windows vs dense sum within the wing bound (4e-8 in τ, float64); one and four CPU devices bit-identical | `float64_only`; `slow` (the full radiation-domination scan); `gpu` (`test_gpu_matches_cpu`) |
| `test_simulations.py` (38) | the toy fields (Gaussian random fields: reproducible, unbiased, Kaiser / Fingers-of-God / BAO terms, their closed-form correlation), the toy boxes, the gas physics (ions, densities, T, the H I fraction, CLOUDY tables; every option against fake_spectra's rule), the fused host physics = `gas_to_cells`; the TNG50-4 reader, selections and τ; the streaming route (tiles partition the skewers, every tile holds every cell within reach, the stream and gather routes agree) | closed forms; `gas_to_cells` to rounding; the gather route's selection (k-d tree) for the stream's tiles: the same cells and boundaries (1e-6 cMpc, float32 sizes); stream vs gather within the sampling error of the gather route | `tng` (needs the snapshot), `slow` (the full TNG checks), `float64_only` |
| `test_utils.py` (23) | every figure function of the notebooks draws from small inputs (Agg backend), the style's rules (fonts, the theme's colour maps only); the architecture specification (`utils.dag`) names what exists and the README's generated blocks (Mermaid diagram, module tree) are up to date; the notebooks' markdown math renders; **the notebooks are committed with their outputs cleared** and run on the `sjx-core` kernel | brute-force checks of the figures' geometry (e.g. the reach test of the selection figure) | `tng`, `slow` (the midpoint-accuracy scan) |
| `test_parallel.py` (8) | the parallel switch (`configure_parallel`: validation, the default "auto", a fresh process configured with a compilation cache), the tiles' owners, the engine's window levels (numba = NumPy), `SkewerBundle.take`, a subset of the tiles = those rows of the whole run, and **the MPI runs** (below) | bit-identical where the order of the sums is the same; the tolerances below otherwise | `tng`, `mpi`, `gpu` |

### Markers and options

| marker | meaning | default |
|---|---|---|
| `slow` | long checks (minutes): the full scans | deselected by `pyproject.toml` (`-m "not slow"`) |
| `tng` | needs TNG50-4 snapshots 25 and 33 in `$SKEWERJAX_DATA/TNG50-4` (default `/home/STORAGE`) | skipped without them |
| `gpu` | needs a GPU visible to JAX: run with `JAX_PLATFORMS=cuda,cpu` | skipped without one (the suite's default platform is the CPU) |
| `mpi` | needs `mpi4py` and `mpirun` next to the Python (the optional extra `mpi`) | skipped without them |

`float64_only` (a decorator of `helpers.py`, not a marker) runs a test in float64 in both precisions: closed forms to
1e-10 and bit-for-bit identities need it. `SKEWERJAX_PRECISION=float64` runs the whole suite in float64 (the package's
policy, `docs/precision.md`); `helpers.tol(f64, f32)` gives each test its tolerance per precision.

**Data.** Only the `tng` tests and the TNG step of `check.py` read the snapshots (TNG50-4 snapshots 25 and 33, read only;
`$SKEWERJAX_DATA`, default `/home/STORAGE`). Everything else builds its inputs (toy fields, synthetic snapshots
written to a temporary folder and removed at exit).

### Running everything on one machine

```bash
pytest                                                          # the fast suite, float32 (~5 min, 32 cores)
SKEWERJAX_PRECISION=float64 pytest                              # the same in float64
pytest -m slow                                                  # the slow tests alone (~1 min)
pytest -m "slow or not slow"                                    # everything that this machine can run
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -m gpu    # the GPU tests
pytest tests/test_parallel.py                                   # the parallel settings and the MPI runs on the CPU
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false pytest -m gpu tests/test_parallel.py   # MPI on the GPU
python tests/check.py                                           # the smoke test
```

`XLA_PYTHON_CLIENT_PREALLOCATE=false` stops JAX from reserving 75% of the GPU in the test process, so that the MPI
ranks the test starts can use the same GPU.

## The MPI checks

**In the suite** (`tests/test_parallel.py`, markers `mpi` and `tng`). The test starts
`mpirun -n N python tests/mpi_worker.py OUT SETTING` for each N and compares with one process computed in the test:

| test | ranks | verifies |
|---|---|---|
| `test_mpi_ranks_reproduce_one_process` | 1, 2, 4 (`mpi-cpu`) | every rank's tiles hold exactly the cells of the one-process store, in the same order (the ghost layer: the reach around the rank's tiles); the stream route's τ and F **bit-identical** to one process; the gather route (each rank its share of the skewers and its own selection) max \|ΔF\| ≤ 1e-6 in float32, 1e-12 in float64 |
| `test_mpi_gpu_ranks_match_one_gpu_process` (also `gpu`) | 1, 2 (`mpi-gpu`, sharing the one GPU) | the same ghost layers; τ and F of both routes within the GPU's run-to-run spread: max \|ΔF\| ≤ 1e-5 and rms ≤ 1e-7 in float32 (the same code twice on one GPU differs by 5.3e-6 / 1.3e-8: its atomic sums have no fixed order), 1e-12 in float64 |

The case is an 8 × 8 lattice of TNG50-4 skewers along y in 4 tiles of 16 (the stream route) and 4 oblique skewers
(the gather route), Lyα and Si III, 4 km/s pixels.

**How several ranks on one machine imitate several nodes.** Each rank is a separate process with its own memory, its
own JAX runtime and devices (with `mpi-cpu`, its share of the cores; with `mpi-gpu`, the GPU of its local rank), and
reaches the others only through MPI: it reads its own blocks of the snapshot, sends the needed cells to the ranks that
own their tiles, and sends its τ to rank 0, exactly as on a cluster. What one machine does not imitate: the network
between nodes (MPI uses shared memory on localhost), the cluster's launcher (`srun`, HTCondor), and file systems that
differ between nodes. Two `mpi-gpu` ranks share the one GPU of a workstation, which tests the code path of one GPU per
rank but not its speed.

## On a cluster

`scripts/cluster/validate_parallel.py` runs under the cluster's MPI launcher, one copy per rank:

1. `skewerjax.config.configure_parallel(--setting)` binds every rank to its share of the node (its cores, or the GPU
   of its local rank);
2. the input is a snapshot (`--data <simulation folder> --snap <n>`) or, with `--toy`, a synthetic Arepo snapshot
   (200,000 gas cells with plausible densities, temperatures, H I fractions and metals at z = 3) that one rank per node
   writes into the node's `$TMPDIR` (the same bytes on every node: no shared file system or data needed);
3. rank 0 computes the reference alone, in the same job: τ of a 16 × 16 lattice along y (the stream route, 16 tiles)
   and of 4 oblique skewers (the gather route);
4. every rank then runs the same two calls with `parallel=--setting`;
5. rank 0 compares and prints the ranks, the nodes, every rank's devices and timings, the mean F of each line (the input absorbs: the check is not
   trivially passed by τ = 0), max \|ΔF\| and rms ΔF per route, and `RESULT: PASS` or `FAIL` (exit status 0 or 1; `--json FILE` keeps the record). The criteria are those of the
   suite above: `mpi-cpu` stream bit-identical and gather ≤ 1e-6; `mpi-gpu` ≤ 1e-5 (max) and 1e-7 (rms).

```text
SkewerJAX MPI validation: setting mpi-cpu, float32, input toy (200,000 gas cells)
  4 ranks on 1 node(s): kosmivara3110
  rank   0 on kosmivara3110: 8 threads, devices ['TFRT_CPU_0', 'TFRT_CPU_1']; stream 5.9 s (30,815 cells), gather 2.3 s (1,043 cells)
  rank   1 on kosmivara3110: 8 threads, devices ['TFRT_CPU_0', 'TFRT_CPU_1']; stream 5.9 s (32,078 cells), gather 2.3 s (1,026 cells)
  rank   2 on kosmivara3110: 8 threads, devices ['TFRT_CPU_0', 'TFRT_CPU_1']; stream 5.9 s (30,228 cells), gather 2.3 s (1,108 cells)
  rank   3 on kosmivara3110: 8 threads, devices ['TFRT_CPU_0', 'TFRT_CPU_1']; stream 5.9 s (31,822 cells), gather 2.3 s (1,124 cells)
  stream [2, 256, 565] (mean F 0.2232, 0.9953): one process 5.6 s, 4 ranks 5.9 s; bit-identical True, max |dF| 0.00e+00, rms dF 0.00e+00 (bit-identical): PASS
  gather [2, 4, 565] (mean F 0.2488, 0.9978): one process 2.5 s, 4 ranks 2.3 s; bit-identical True, max |dF| 0.00e+00, rms dF 0.00e+00 (max|dF| <= 1e-06, rms <= 1e-06): PASS
RESULT: PASS  (total 16.6 s)
```

The times of such a small case are mostly compilation and start-up: the validation checks correctness across nodes,
not speed.

### SLURM

```bash
sbatch scripts/cluster/slurm_mpi_cpu.sbatch     # 2 nodes x 2 ranks, mpi-cpu, synthetic input
sbatch scripts/cluster/slurm_mpi_gpu.sbatch     # 2 nodes x 4 ranks, one GPU per rank (--gpus-per-task=1), mpi-gpu
DATA_ARGS="--data /path/to/TNG50-4 --snap 25" sbatch scripts/cluster/slurm_mpi_gpu.sbatch   # on a snapshot
```

Edit the `#SBATCH` lines (nodes, ranks per node, partition, account), `REPO` and `ENV` (the conda environment with
the `mpi` extra) at the top of each file, and `srun --mpi=...` to the PMI of the cluster (`srun --mpi=list`).
`mpi4py` must be built against an MPI that `srun` can start: the cluster's own MPI is the safest
(`module load openmpi; pip install --no-binary=mpi4py mpi4py`); conda-forge's openmpi works with `--mpi=pmix` on many
clusters. The job's output file holds the report.

### HTCondor

- **The parallel universe** (`scripts/cluster/htcondor_mpi.sub`): one job over `machine_count` machines, started by
  HTCondor's `openmpiscript` (shipped with HTCondor; copy it next to the submit file and set its `MPDIR` to the
  environment's MPI). **Requirement:** the pool must be configured for the parallel universe (a dedicated scheduler;
  `condor_status -const 'DedicatedScheduler =!= undefined'` lists the machines that accept such jobs). Ask the pool's
  administrators if unsure.

  ```bash
  cd scripts/cluster && condor_submit htcondor_mpi.sub                       # mpi-cpu, synthetic input
  condor_submit SETTING=mpi-gpu GPUS=1 htcondor_mpi.sub
  ```

- **Without the parallel universe** (`scripts/cluster/htcondor_node_check.sub` + `node_check.sh`): ordinary
  (vanilla) jobs, each running the validation with several MPI ranks on its own machine's localhost. N jobs check N
  machines one by one, each through the full code path of several ranks (the ranks' own processes, devices and
  exchange); what they cannot check is the exchange between machines.

  ```bash
  cd scripts/cluster && condor_submit htcondor_node_check.sub                # 4 jobs, mpi-cpu, 2 ranks each
  condor_submit SETTING=mpi-gpu GPUS=2 RANKS=2 htcondor_node_check.sub
  ```

`bash scripts/cluster/node_check.sh mpi-cpu 4 --toy` runs the same check by hand on any machine.

### What was tested here, and what was not

On this workstation (one node, 32 cores, one GPU): the payload with `mpirun` on localhost for `mpi-cpu` (1, 2 and 4
ranks; synthetic input and TNG50-4; float32 and float64) and `mpi-gpu` (1 and 2 ranks sharing the GPU), and
`node_check.sh`: all PASS. The shell scripts pass `bash -n`, and the two HTCondor submit files parse with HTCondor's
Python bindings. **Not tested here:** a run across several nodes, `srun` and `sbatch` (no SLURM on this machine),
`condor_submit` and the parallel universe (no HTCondor pool), and conda-forge's openmpi under a cluster's launcher.

## Continuous integration

`.github/workflows/ci.yml` runs, on every push and pull request, `ruff check`, `python tests/check.py` (its TNG step
skips) and `pytest -m "not slow and not tng and not gpu"` on Ubuntu with Python 3.11 and the CPU (no data, no GPU, no
MPI).
