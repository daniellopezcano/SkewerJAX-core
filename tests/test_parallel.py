"""The parallel settings (``skewerjax.config.configure_parallel``) and the MPI route (``simulations.distributed``): the
switch, the tiles' owners, the engine's window levels, a bundle's subset, a subset of the tiles, and the stream and
gather routes with MPI ranks on localhost against one process (marker ``mpi``: needs ``mpi4py`` and ``mpirun``), on a
toy snapshot written by the test (no data: the CI's MPI job) and on TNG50-4 (``tng``)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from skewerjax import config
from skewerjax.core import SkewerBundle
from skewerjax.core import tau_engine as te
from skewerjax.simulations import distributed

import diagnostic_figures as figures
from helpers import is_float32, mpi_inputs, mpi_reader, raises, toy_snapshot

HERE = Path(__file__).parent


def test_the_switch_validates_and_defaults_to_one_process():
    """ "auto" (the default) is one process with every core; an unknown setting is refused; a setting that changes
    the devices refuses to run after JAX has started (its flags are read once)."""
    if not os.environ.get("SKEWERJAX_PARALLEL"):
        info = config.parallel_info()
        assert info["setting"] == "auto" and info["size"] == 1 and info["rank"] == 0
    assert distributed.world("auto") is None and distributed.world("cpu") is None and distributed.world("gpu") is None
    raises(ValueError, "setting must be one of", config.configure_parallel, "cluster")
    raises(ValueError, "parallel must be one of", distributed.world, "cluster")
    raises(RuntimeError, "before the first import of jax", config.configure_parallel, "cpu")


def test_the_switch_configures_a_fresh_process():
    """In a fresh process "cpu" sets the host platform and its devices, and a compilation cache folder reaches JAX."""
    code = (
        "from skewerjax import config; i = config.configure_parallel('cpu', compilation_cache='/tmp/sjx_none');"
        "import jax, os; print(i['setting'], len(jax.devices('cpu')), jax.config.jax_compilation_cache_dir)"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("JAX_PLATFORMS", "XLA_FLAGS", "SKEWERJAX_PARALLEL")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-3:] == ["cpu", "2", "/tmp/sjx_none"]


def test_tile_owners_are_contiguous_and_balanced():
    for n_tiles, size in ((16, 4), (17, 4), (3, 4), (1, 1), (64, 3)):
        o = distributed.tile_owners(n_tiles, size)
        assert o.shape == (n_tiles,) and np.all(np.diff(o) >= 0) and o.max() < size
        counts = np.bincount(o, minlength=size)
        assert counts.max() - counts[counts > 0].min() <= 1


def test_window_levels_match_the_numpy_reference():
    """The numba loop of ``wing_levels`` gives the levels of the NumPy passes over the levels (the same bound)."""
    rng = np.random.default_rng(3)
    n = 20000
    amp = 10 ** rng.uniform(-6, 3, n)
    sigma = 10 ** rng.uniform(-1, 1.5, n)
    gamma = sigma * 10 ** rng.uniform(-6, -1, n)
    width = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 30, n))
    delta = rng.uniform(-0.5, 0.5, n)
    amp[:5] = 0.0
    args = (amp, sigma, gamma, width, delta, 1e4 / 1215.67, 1.0, te.WING_TOLERANCE)
    a, b = te.wing_levels(*args), te._wing_levels_numpy(*args)
    assert a.dtype == np.int64 and np.array_equal(a, b)
    assert len(np.unique(a)) > 5  # many levels exercised


def test_a_bundle_subset_keeps_its_skewers():
    pts = np.stack([np.linspace([0.0, y, 1.0], [5.0, y + 1.0, 1.0], 50) for y in np.arange(5.0)])
    sf = np.linspace(0.30, 0.31, 50)[None, None, :] * (1.0 + 0.01 * np.arange(5))[None, :, None]
    b = SkewerBundle(spatial_points=pts, a0=0.3, x0=0.0, ICs_defined_at_index=0, manual_scale_factors=sf)
    s = b.take([3, 1])
    assert s.N_sk == 2
    for k in ("points", "distances", "a0"):
        np.testing.assert_array_equal(s.host[k], b.host[k][[3, 1]])
    np.testing.assert_array_equal(s.host["scale_factors"], b.host["scale_factors"][:, [3, 1]])
    np.testing.assert_array_equal(np.asarray(s.los_directions), np.asarray(b.los_directions)[[3, 1]])


@pytest.mark.tng
def test_a_subset_of_the_tiles_gives_their_rows():
    """``tiles_optical_depth(tiles=)`` computes the rows of those tiles' skewers, identical to the whole run's."""
    from skewerjax.core import LineBundle
    from skewerjax.core import crossings as cx
    from skewerjax.core.absorbers import bundle_frame
    from skewerjax.simulations import ArepoHDF5Reader, stream
    from skewerjax.simulations import modes as S
    from skewerjax.utils.paths import snapshot_dir

    reader = ArepoHDF5Reader(snapshot_dir("TNG50-4"), 25)
    H = reader.header
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    X, Z = S.nested_grid(6, H.box_cMpc)
    b = SkewerBundle.axis_aligned(np.column_stack([X, 0 * X, Z]), S.AXIS, H.box_cMpc, 0.1, H.cosmology(), a_ref=H.a)
    paths = cx.paths_from_points(b.host["points"], H.box_cMpc)
    tile_of = stream.tile_skewers(paths, 9)
    store, _ = stream.stream_cells(reader, paths, tile_of, list(lines.species_keys), {"run": {}})
    n_v, dv = H.pixel_grid(4.0)
    v = (np.arange(n_v) + 0.5) * dv
    full, _ = stream.tiles_optical_depth(store, "run", paths, tile_of, bundle_frame(b), v, lines)
    part, info = stream.tiles_optical_depth(store, "run", paths, tile_of, bundle_frame(b), v, lines, tiles=[3, 1])
    sk = np.sort(np.flatnonzero(np.isin(tile_of, [1, 3])))
    assert np.array_equal(info["skewers"], sk) and part["tau"].shape == (2, sk.size, n_v)
    assert np.array_equal(part["tau"], full["tau"][:, sk])


def _mpirun() -> str | None:
    """The ``mpirun`` of this Python's environment (conda-forge's openmpi, or PyPI's ``openmpi`` in a venv), else the
    one on ``$PATH`` (a system MPI that mpi4py was built against)."""
    here = Path(sys.executable).parent / "mpirun"
    return str(here) if here.exists() else shutil.which("mpirun")


def _mpi_ready() -> bool:
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False
    return _mpirun() is not None


# The GPU sums with atomics in no fixed order: the same code twice on one GPU differs by max |dF| 5.3e-6, rms 1.3e-8
# (64^2 TNG50-4 skewers, docs/performance.md, section 5). A GPU run with MPI is compared with one GPU process within
# about twice that spread; on the CPU (a fixed order) the stream route is bit-identical and the gather route (its own
# selection per rank, its sums in another order) equal to rounding.
GPU_SPREAD = dict(max_dF=1e-5, rms_dF=1e-7)


def _mpi_case(tmp_path, setting: str, ranks, devices=None, source: str = "tng"):
    """Runs ``mpi_worker.py`` with ``setting`` on each number of ``ranks`` through ``source`` ("tng" or the folder of a
    toy snapshot) and compares its tau and F with one process (on ``devices``) here; returns {ranks: (max |dF| stream,
    gather)}."""
    from skewerjax.simulations import stream

    reader = mpi_reader(source)
    lines, v, lat, obl = mpi_inputs(reader)
    run = lambda b, strat, **kw: np.asarray(
        stream.snapshot_optical_depth(reader, b, v, lines, strategy=strat, devices=devices, **kw)
    )
    ref = {"stream": run(lat, "stream", tile_size=16), "gather": run(obl, "gather")}
    F = lambda t: np.exp(-np.asarray(t, np.float64))
    env = {k: x for k, x in os.environ.items() if k not in ("JAX_PLATFORMS", "XLA_FLAGS", "SKEWERJAX_PARALLEL")}
    f32 = is_float32()
    gpu = setting == "mpi-gpu"
    lim_max, lim_rms = (GPU_SPREAD["max_dF"], GPU_SPREAD["rms_dF"]) if f32 else (1e-12, 1e-12)
    out_d = {}
    for n in ranks:
        out = tmp_path / f"{setting}_n{n}"
        cmd = [_mpirun(), "-n", str(n), "--oversubscribe", "--bind-to", "none", sys.executable, str(HERE / "mpi_worker.py")]
        r = subprocess.run(cmd + [str(out), setting, source], capture_output=True, text=True, env=env, timeout=1200)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        for k in range(n):
            assert (out / f"rank{k}.txt").read_text().startswith("ghost_ok True"), (n, k)
        tau = {name: np.load(out / f"{name}.npy") for name in ("stream", "gather")}
        dF = {name: np.abs(F(tau[name]) - F(ref[name])) for name in tau}
        out_d[n] = (dF["stream"].max(), dF["gather"].max())
        where = "TNG50-4" if source == "tng" else "a toy snapshot"
        ext = lambda t: dict(extent=(v[0], v[-1], -0.5, t.shape[1] - 0.5))
        with figures.images(
            f"F of {where} with {n} MPI rank{'s' * (n > 1)} ({setting})",
            "one process",
            result="MPI",
            name=f"{setting}_{n}ranks",
            tol=lim_max if gpu else None,
            xlabel="v",
            ylabel="skewer",
            clabel="F",
            cmap="flux",
        ) as fig:
            fig.add(F(tau["stream"][0]), F(ref["stream"][0]), label="Lyα, stream (8 x 8 lattice)", **ext(tau["stream"]))
            fig.add(F(tau["gather"][0]), F(ref["gather"][0]), label="Lyα, gather (4 oblique)", **ext(tau["gather"]))
            if not gpu:
                assert np.array_equal(tau["stream"], ref["stream"]), n  # tau, hence F, bit for bit
                assert np.array_equal(F(tau["stream"]), F(ref["stream"])), n
                assert dF["gather"].max() <= (1e-6 if f32 else 1e-12), (n, dF["gather"].max())
            else:
                for name in tau:
                    rms = float(np.sqrt(np.mean(dF[name] ** 2)))
                    assert dF[name].max() <= lim_max and rms <= lim_rms, (n, name, dF[name].max(), rms)
    return out_d


@pytest.mark.mpi
@pytest.mark.skipif(not _mpi_ready(), reason="needs mpi4py and mpirun (the optional extra 'mpi')")
def test_mpi_ranks_reproduce_one_process_on_a_toy_snapshot(tmp_path):
    """The check below without data (the CI's MPI job): ``parallel="mpi-cpu"`` with 1 and 2 ranks on a toy snapshot
    (``helpers.toy_snapshot``: the synthetic Arepo snapshot of ``scripts/cluster/validate_parallel.py``, 60,000 cells,
    written here): the ghost layers, the stream route bit-identical and the gather route equal to rounding."""
    _mpi_case(tmp_path, "mpi-cpu", (1, 2), source=str(toy_snapshot(tmp_path / "toy")))


@pytest.mark.tng
@pytest.mark.mpi
@pytest.mark.skipif(not _mpi_ready(), reason="needs mpi4py and mpirun (the optional extra 'mpi')")
def test_mpi_ranks_reproduce_one_process(tmp_path):
    """``snapshot_optical_depth(parallel="mpi-cpu")`` with 1, 2 and 4 ranks on localhost: every rank's tiles hold the
    cells of the one-process store (the ghost layer: the reach around its tiles), the stream route's tau and F are
    bit-identical to one process, the gather route's (each rank its share of the skewers, its own selection) equal to
    rounding (max |dF| <= 1e-6 in float32, 1e-12 in float64)."""
    _mpi_case(tmp_path, "mpi-cpu", (1, 2, 4))


@pytest.mark.tng
@pytest.mark.mpi
@pytest.mark.gpu
@pytest.mark.skipif(not _mpi_ready(), reason="needs mpi4py and mpirun (the optional extra 'mpi')")
def test_mpi_gpu_ranks_match_one_gpu_process(tmp_path):
    """``parallel="mpi-gpu"`` with 1 and 2 ranks (sharing the one GPU of a test machine, which imitates one GPU per rank)
    against one process on the GPU: the ghost layers as on the CPU; tau and F within the GPU's own run-to-run spread
    (``GPU_SPREAD``: max |dF| <= 1e-5, rms <= 1e-7 in float32; 1e-12 in float64)."""
    import jax

    _mpi_case(tmp_path, "mpi-gpu", (1, 2), devices=jax.devices("gpu")[:1])
