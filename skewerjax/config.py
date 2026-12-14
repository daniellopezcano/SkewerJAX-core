"""The package's precision policy and its parallel set-up (CPU threads and host devices, GPU devices).

**Precision.** One policy for the whole package, ``"float32"`` by default, ``"float64"`` an explicit opt-in for
validation:

    import skewerjax
    skewerjax.config.set_precision("float64")      # or the environment variable SKEWERJAX_PRECISION=float64
    with skewerjax.config.precision("float64"): ...  # for a block only

The policy is the dtype of the device kernels (the tau sum, the line profiles, the statistics of the arrays they
return): ``real_dtype()``. Two things never follow it, because float32 would lose accuracy there and they are cheap:

* the **host geometry and cosmology** run in float64 NumPy / SciPy whatever the policy: path coordinates (a cumulative
  sum over ~10^4 points), the scale factors a(s) and the Hubble velocities V_H = c ln(a_dagger / a) of the line centres
  (a difference of nearly equal numbers times c: in float32 it would err by ~0.02 km/s, 1 % of a Si III width),
  selection and deposition;
* JAX's own ``jax_enable_x64`` flag: float64 needs it, so ``set_precision("float64")`` turns it on; ``"float32"`` leaves
  it as it is and casts what the package sends to the device (with x64 on, as in the tests, inputs are float64 and
  are cast at the entry points).

**Parallelism.** ``configure_devices(n_cpu_devices=..., cpu_threads=...)`` sets XLA's host platform before JAX starts
(``--xla_force_host_platform_device_count``, intra-op threads): it must run before the first ``import jax`` of the
process. ``devices("cpu" | "gpu" | None)`` lists the devices that the ``devices=`` option of
``core.compute_optical_depth`` splits the skewers over, the same API on both. ``configure_parallel(setting)`` is the one
switch over the four settings (one CPU node, one GPU node, several of either through MPI): it calls
``configure_devices`` and binds every MPI rank to its share of the node.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

import numpy as np

PRECISIONS = ("float32", "float64")
_ENV = "SKEWERJAX_PRECISION"
_state = {"precision": None}


def _check(p: str) -> str:
    p = str(p).lower()
    if p not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {p!r}.")
    return p


def get_precision() -> str:
    """The current policy: ``set_precision``'s value, else ``$SKEWERJAX_PRECISION``, else ``"float32"``."""
    if _state["precision"] is None:
        _state["precision"] = _check(os.environ.get(_ENV, "float32"))
        if _state["precision"] == "float64":
            _enable_x64()
    return _state["precision"]


def _enable_x64() -> None:
    import jax

    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)


def set_precision(precision: str) -> None:
    """Set the package's precision, ``"float32"`` (default) or ``"float64"`` (turns ``jax_enable_x64`` on). Set it
    before the computations: arrays already on the device keep their dtype, and jitted functions retrace for the new
    one."""
    p = _check(precision)
    if p == "float64":
        _enable_x64()
    _state["precision"] = p


@contextmanager
def precision(p: str):
    """``with precision("float64"): ...``: the policy for a block, restored on exit (``jax_enable_x64`` stays on once
    turned on)."""
    old = get_precision()
    set_precision(p)
    try:
        yield
    finally:
        set_precision(old)


def real_dtype() -> np.dtype:
    """The floating dtype of the device kernels under the current policy (``np.float32`` or ``np.float64``)."""
    if get_precision() == "float64":
        import jax

        if not jax.config.jax_enable_x64:  # turned off by the user after set_precision("float64")
            raise RuntimeError('precision "float64" needs jax_enable_x64: call skewerjax.config.set_precision("float64") again.')
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def eps() -> float:
    """The machine epsilon of ``real_dtype()`` (1.19e-7 in float32, 2.22e-16 in float64): the scale of the rounding
    tolerances of the tests and of the float32 audit (docs/precision.md)."""
    return float(np.finfo(real_dtype()).eps)


def device_array(x, dtype=None):
    """``jnp.asarray(x)`` with floating values in ``dtype`` (default ``real_dtype()``); integers and booleans unchanged."""
    import jax.numpy as jnp

    a = jnp.asarray(x)
    if jnp.issubdtype(a.dtype, jnp.floating):
        return a.astype(real_dtype() if dtype is None else dtype)
    return a


# --------------------------------------------------------------------------- parallel set-up
def configure_devices(n_cpu_devices: int | None = None, cpu_threads: int | None = None, *, platforms: str | None = None) -> dict:
    """Configure XLA's host platform **before JAX is imported** (an error otherwise: the flags are read once).

    n_cpu_devices : expose the CPU as this many JAX devices (``--xla_force_host_platform_device_count``); default 2.
        ``core.compute_optical_depth(devices=skewerjax.config.devices("cpu"))`` deals the windowed engine's chunks to
        them in turn (the dense sum: one shard of the skewers per device). XLA runs one computation at a time per device,
        each on part of its intra-op pool; two devices overlap two kernels and use the cores fully (matched-mode tau, fake_spectra
        2aebe44, of 1,024 TNG50-2 skewers: 8.6 s on one device, 5.9 s on two, no gain beyond; the default engine is the same on one
        or two, slower on four: ``docs/performance.md``, section 5).
    cpu_threads : the threads of XLA's CPU intra-op pool (``--xla_cpu_multi_thread_eigen``, ``intra_op_parallelism_threads``);
        default: left to XLA (all the cores).
    platforms : ``JAX_PLATFORMS`` (e.g. "cpu", or "cuda,cpu" for a GPU next to the host devices); default: unchanged.

    Returns the flags set. Sets ``XLA_FLAGS`` and, if given, ``JAX_PLATFORMS`` in ``os.environ``.
    """
    if "jax" in sys.modules:
        raise RuntimeError("configure_devices must run before the first import of jax (the XLA flags are read once).")
    n = 2 if n_cpu_devices is None else int(n_cpu_devices)
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split() if not f.startswith("--xla_force_host_platform_device_count")]
    flags.append(f"--xla_force_host_platform_device_count={n}")
    if cpu_threads is not None:
        flags = [f for f in flags if "intra_op_parallelism_threads" not in f]
        flags.append(f"--xla_cpu_multi_thread_eigen={'true' if int(cpu_threads) > 1 else 'false'}")
        flags.append(f"intra_op_parallelism_threads={int(cpu_threads)}")
    os.environ["XLA_FLAGS"] = " ".join(flags)
    if platforms is not None:
        os.environ["JAX_PLATFORMS"] = platforms
    return dict(XLA_FLAGS=os.environ["XLA_FLAGS"], JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS"))


SETTINGS = ("auto", "cpu", "gpu", "mpi-cpu", "mpi-gpu")
_PARALLEL_ENV = "SKEWERJAX_PARALLEL"


def configure_parallel(
    setting: str | None = None,
    *,
    n_cpu_devices: int | None = None,
    threads: int | None = None,
    compilation_cache: str | None = None,
) -> dict:
    """The one switch of the parallel set-up (``docs/performance.md``, section 5), **before JAX is imported**:

    * ``"auto"`` (default): nothing changed, one process; JAX's default devices (a GPU if JAX sees one);
    * ``"cpu"``: one process on the CPU (``JAX_PLATFORMS=cpu``, the CPU as ``n_cpu_devices`` devices, default 2);
    * ``"gpu"``: one process, its GPUs next to the host devices (``JAX_PLATFORMS=cuda,cpu``);
    * ``"mpi-cpu"``: one process per MPI rank (``mpirun`` / ``srun``), every rank on the CPU with its share of the
      node's cores (the pass's threads, numba's and XLA's: the cores of the node divided by the ranks on it);
    * ``"mpi-gpu"``: one rank per GPU: each rank sees only the GPU of its local rank (``CUDA_VISIBLE_DEVICES``) and its
      share of the cores for the host work.

    The MPI settings need ``mpi4py`` (the optional extra ``mpi``); the pipelines (``simulations.stream.
    snapshot_optical_depth``, ``stream_optical_depth``) then deal their tiles of skewers to the ranks (``parallel=``,
    default this setting). ``setting`` None: ``$SKEWERJAX_PARALLEL``, else "auto". ``threads``: host threads per
    process (default: the node's cores divided by the processes on it). ``compilation_cache``: a folder for JAX's
    persistent compilation cache (default None: nothing is stored on disk, every process compiles its kernels, ~6 s on
    the CPU and ~13 s on a GPU for a stream run); with a folder, a later process (or every rank of an MPI job after the
    first run) loads them instead. Returns the set-up (``parallel_info``)."""
    s = str(os.environ.get(_PARALLEL_ENV, "auto") if setting is None else setting).lower()
    if s not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, got {s!r}.")
    if (s != "auto" or compilation_cache is not None) and "jax" in sys.modules:
        raise RuntimeError("configure_parallel must run before the first import of jax (the XLA flags are read once).")
    rank, size, local_rank, local_size = 0, 1, 0, 1
    if s.startswith("mpi"):
        from mpi4py import MPI  # the optional extra "mpi"

        world = MPI.COMM_WORLD
        node = world.Split_type(MPI.COMM_TYPE_SHARED)
        rank, size, local_rank, local_size = world.Get_rank(), world.Get_size(), node.Get_rank(), node.Get_size()
        node.Free()
    n_thr = max(1, (os.cpu_count() or 1) // local_size) if threads is None else max(1, int(threads))
    if s in ("cpu", "mpi-cpu"):
        configure_devices(n_cpu_devices=n_cpu_devices, cpu_threads=n_thr if s == "mpi-cpu" else None, platforms="cpu")
    elif s in ("gpu", "mpi-gpu"):
        if s == "mpi-gpu":
            vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            gpus = [g for g in vis.split(",") if g] if vis else [str(i) for i in range(_count_gpus())]
            if not gpus:
                raise RuntimeError("setting 'mpi-gpu': no GPU found (CUDA_VISIBLE_DEVICES, nvidia-smi).")
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[local_rank % len(gpus)]
        configure_devices(n_cpu_devices=n_cpu_devices, cpu_threads=n_thr if s == "mpi-gpu" else None, platforms="cuda,cpu")
    if compilation_cache is not None:  # read by JAX when it starts (its config options from the environment)
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(compilation_cache)
        os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
        os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
    if s.startswith("mpi"):
        os.environ["NUMBA_NUM_THREADS"] = str(n_thr)  # numba's parallel loops (read when numba starts)
    _parallel.update(setting=s, rank=rank, size=size, local_rank=local_rank, local_size=local_size, threads=n_thr)
    return parallel_info()


_parallel = {}


def _count_gpus() -> int:
    import shutil
    import subprocess

    if shutil.which("nvidia-smi") is None:
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for ln in out.splitlines() if ln.startswith("GPU "))


def parallel_info() -> dict:
    """The parallel set-up of this process: setting, rank, size (the MPI ranks), local_rank, local_size (the ranks on
    this node), threads (host threads of this process). Before ``configure_parallel``: ``$SKEWERJAX_PARALLEL`` (default
    "auto"), one process with every core."""
    if not _parallel:
        s = os.environ.get(_PARALLEL_ENV, "auto").lower()
        return dict(setting=s, rank=0, size=1, local_rank=0, local_size=1, threads=os.cpu_count() or 1)
    return dict(_parallel)


def devices(kind: str | None = None) -> list:
    """The devices of one kind: ``"cpu"`` (the host devices of ``configure_devices``), ``"gpu"`` (empty without one) or
    None (JAX's default backend). The value of the ``devices=`` option of ``core.compute_optical_depth``."""
    import jax

    if kind is None:
        return list(jax.devices())
    try:
        return list(jax.devices(kind))
    except RuntimeError:  # no such backend
        return []
