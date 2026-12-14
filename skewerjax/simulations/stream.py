"""The streaming route: the optical depth of many straight skewers from one read of the snapshot, tile by tile
(``docs/performance.md``, section D1).

**One pass over the files.** The snapshot is read once, in file order, block by block on parallel threads. For each
block:

1. the geometry (``Coordinates``, ``Masses``, ``Density``: the generating points and the cell sizes h = V^(1/3)) is read
   whole, and the cells within reach R = 2.5 h of some skewer are found by index arithmetic on the skewers' plane
   (the skewers are bucketed, a cell at (x, z) looks only at the buckets of [x - R, x + R] x [z - R, z + R]; no tree),
   each with the tiles of the skewers it reaches, each tile once (``core.crossings``' ``axis_tiles``: the (cell,
   skewer) pairs are tested, never stored);
2. the other datasets are read for those rows only, as one contiguous read when they touch most pages of the block, or
   as an indexed gather otherwise (``GATHER_FRACTION``);
3. the gas physics runs on those cells only, once per physics configuration (default, matched), and the block leaves
   a compact record per needed cell (position, size, per species n and T, the peculiar velocity along the skewers'
   axis) and the list of the tiles that need it.

**Tiles.** The skewers are grouped into tiles of about ``tile_size`` neighbouring skewers. For each tile, the cells of
the tile are gathered from the compact store, their crossings with the tile's skewers built (``core.crossings``), turned
into contributions (``core.absorbers.crossing_contributions``) and summed by the windowed engine
(``core.tau_engine``) on the device. The host prepares tile k + 1 while the device computes tile k.

**Memory.** The peak is the compact store of the needed cells (32 bytes per cell: position float64, size and velocity
along the axis float32; 8 more per species and physics configuration, n and T; 4 per (cell, tile) pair, int32 below
2^31 cells; 8 more per cell with ``keep_ids``), the blocks being read (``max_rows`` per thread), the tiles in
preparation and the result. The store is assembled in place: every block writes its (cell, tile) pairs straight into
the tiles' lists, so no copy of the pairs exists beside it. Nothing outlives the run.

**Several processes** (``parallel="mpi-cpu"`` / ``"mpi-gpu"``, ``skewerjax.config.configure_parallel``): the tiles are
dealt to the MPI ranks and the blocks of the pass too; every rank sends the needed cells to the ranks whose tiles need
them (``simulations.distributed``), so each rank's store holds its own tiles' cells and the tau of every tile is the
one-process tau.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from skewerjax.core import crossings as cx
from skewerjax.core.cells import Cells
from skewerjax.core.selection import VORONOI_FACTOR
from skewerjax.simulations import host_physics

logger = logging.getLogger(__name__)

GEOMETRY = ("Coordinates", "Masses", "Density")
REST = ("Velocities", "InternalEnergy", "ElectronAbundance", "NeutralHydrogenAbundance", "GFM_Metals", "StarFormationRate")
PHYSICS_THREADS = 8  # threads in the gas physics at once (``_block``)
_PHYSICS_SLOTS = threading.BoundedSemaphore(PHYSICS_THREADS)
GATHER_FRACTION = 0.5  # read a dataset of a block whole when the needed rows touch more than this fraction of its pages
PAGE = 4096


# --------------------------------------------------------------------------- reading
class _Layout:
    """Offsets, dtypes and shapes of the gas datasets of every file (contiguous, uncompressed: TNG's layout)."""

    def __init__(self, reader, names):
        import h5py

        self.files = [str(f) for f in reader.files]
        self.info = []
        for f in reader.files:
            with h5py.File(f, "r") as h:
                g = h[reader.part_type] if reader.part_type in h else None
                d = {}
                for k in names:
                    if g is None or k not in g:
                        d[k] = None
                        continue
                    ds = g[k]
                    off = ds.id.get_offset() if ds.chunks is None and ds.compression is None and ds.shape[0] > 0 else None
                    d[k] = (off, ds.dtype, ds.shape)
                self.info.append(d)

    def n_rows(self, fi: int) -> int:
        d = self.info[fi][GEOMETRY[0]]
        return 0 if d is None else int(d[2][0])

    def read(self, reader, fi: int, name: str, r0: int, r1: int, rows=None, stats: dict | None = None):
        """Rows [r0, r1) of a dataset (or the absolute ``rows`` of it): one contiguous read (``np.fromfile``), or an
        indexed gather through a memory map of the block's range when the rows touch few pages; h5py when the dataset
        is not contiguous. ``stats`` (read-only diagnostics): a dict that receives, under ``name``, (pages touched,
        pages spanned, contiguous, bytes requested) of a read of ``rows``."""
        d = self.info[fi][name]
        if d is None or d[0] is None:
            lo, hi = (r0, r1) if rows is None else (int(rows[0]), int(rows[-1]) + 1)
            x = reader.read_rows(fi, [name], start=lo, stop=hi)[name]
            return x if rows is None else x[rows - lo]
        off, dt, shape = d
        row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dt.itemsize
        if rows is None:
            n = r1 - r0
            if stats is not None:
                stats[name] = (-(-n * row_bytes // PAGE), -(-n * row_bytes // PAGE), True, n * row_bytes)
            x = np.fromfile(self.files[fi], dtype=dt, count=n * (row_bytes // dt.itemsize), offset=off + r0 * row_bytes)
            return x.reshape((n,) + tuple(shape[1:]))
        lo, hi = int(rows[0]), int(rows[-1]) + 1
        pages = np.unique((rows - lo) * row_bytes // PAGE)
        span_pages = (hi - lo) * row_bytes // PAGE + 1
        contiguous = pages.size > GATHER_FRACTION * span_pages
        if stats is not None:
            stats[name] = (
                int(pages.size),
                int(span_pages),
                bool(contiguous),
                (hi - lo) * row_bytes if contiguous else int(pages.size) * PAGE,
            )
        if contiguous:  # most pages: one contiguous read of the span
            x = np.fromfile(self.files[fi], dtype=dt, count=(hi - lo) * (row_bytes // dt.itemsize), offset=off + lo * row_bytes)
            return x.reshape((hi - lo,) + tuple(shape[1:]))[rows - lo]
        mm = np.memmap(self.files[fi], dtype=dt, mode="r", offset=off + lo * row_bytes, shape=(hi - lo,) + tuple(shape[1:]))
        out = np.array(mm[rows - lo])
        del mm
        return out


# --------------------------------------------------------------------------- the compact store
@dataclass
class _Chunk:
    pos: np.ndarray  # (m, 3) float64 [cMpc]
    size: np.ndarray  # (m,) float32 [cMpc]
    vel: np.ndarray  # (m,) float32 [km/s]: the component along +e_axis of the skewers
    fields: dict  # {config: {species: (n float32, T float32)}}
    pair_cell: np.ndarray  # (p,) int32 (int64 from another rank) local cell index
    pair_tile: np.ndarray  # (p,) int32
    ids: np.ndarray | None  # (m,) int64 (file << 40 | row), or None when not kept
    n_read: int = 0
    timings: dict = field(default_factory=dict)
    tile_counts: np.ndarray | None = None  # (n_tiles,) int64: the pairs of every tile


@dataclass
class StreamStore:
    """The needed cells of a run (host arrays, in file order): positions [cMpc], sizes V^(1/3) [cMpc], the peculiar
    velocity along the skewers' axis [km/s] (``vel`` (n,): the component along +e_axis, ``axis`` 0, 1, 2; the only
    one the axis-aligned skewers use), per physics configuration and species the comoving density n [cm^-3] and the
    temperature T [K], the snapshot ids (None unless kept: ``stream_cells(keep_ids=True)``); ``tile_start`` /
    ``tile_cells`` the cells of every tile (CSR; ``tile_cells`` int32 below 2^31 cells, else int64)."""

    pos: np.ndarray
    size: np.ndarray
    vel: np.ndarray
    fields: dict
    ids: np.ndarray | None
    tile_start: np.ndarray
    tile_cells: np.ndarray
    box: float
    a: float
    axis: int = 1

    @property
    def n_cells(self) -> int:
        return int(self.size.size)

    @property
    def nbytes(self) -> int:
        return int(sum(self.nbytes_components().values()) - self.tile_start.nbytes)

    def nbytes_components(self) -> dict:
        """The bytes of every part of the store (read-only diagnostics): positions (float64), sizes, velocities
        (float32, along the axis), ids (0 when not kept), the (cell, tile) pairs (``tile_cells``) and per physics
        configuration its n and T."""
        out = dict(
            positions=self.pos.nbytes,
            sizes=self.size.nbytes,
            velocities=self.vel.nbytes,
            ids=0 if self.ids is None else self.ids.nbytes,
            tile_pairs=self.tile_cells.nbytes + self.tile_start.nbytes,
        )
        for name, f in self.fields.items():
            out[f"fields:{name}"] = int(sum(a.nbytes + b.nbytes for a, b in f.values()))
        return {k: int(v) for k, v in out.items()}

    def velocities(self, idx) -> np.ndarray:
        """(len(idx), 3) float64 peculiar velocities of the cells ``idx`` [km/s] as the skewers see them: the stored
        component along the axis, 0 across it (the line-of-sight velocity of an axis-aligned skewer, v . (+-e_axis), is
        that of the full vector bit for bit)."""
        v = self.vel[idx].astype(np.float64)
        out = np.zeros(v.shape + (3,))
        out[..., self.axis] = v
        return out

    def cells(self, idx, config: str) -> Cells:
        """The cells ``idx`` as ``core.Cells`` with the species of one physics configuration (velocities:
        ``velocities``)."""
        sp = {
            s: dict(
                number_density=n[idx].astype(np.float64),
                temperature=T[idx].astype(np.float64),
                velocity=self.velocities(idx),
            )
            for s, (n, T) in self.fields[config].items()
        }
        ids = None if self.ids is None else self.ids[idx]
        return Cells(self.pos[idx], self.size[idx].astype(np.float64) ** 3, sp, box=self.box, ids=ids, validate=False)


# --------------------------------------------------------------------------- tiles
def tile_skewers(paths: cx.StraightPaths, tile_size: int) -> np.ndarray:
    """(N_sk,) the tile of every axis-aligned skewer: squares of the skewers' plane holding about ``tile_size`` skewers
    each (a G x G grid over the box, G = ceil(sqrt(N_sk / tile_size))), and never more than ``tile_size``.

    The grid is sized for skewers spread over the whole plane. Skewers clustered in part of it (a strip, a corner, the
    skewers of a lattice that a coarser one does not hold, split into passes) fall in a few squares, each of which
    would hold many times ``tile_size`` skewers: one tile of 21,845 skewers, whose FFT scratch (4 GB) overflowed the
    GPU. A square above ``tile_size`` is cut into ceil(count / tile_size) compact pieces, halved at the median of its
    wider side again and again (``_bisect``); its pieces take consecutive ids. A square at or below ``tile_size`` is
    unchanged: the tiles of a lattice of the box are the squares as before whenever none holds more (an n x n lattice and a
    tile_size of 4^k, e.g. the default 1024); with other sizes, a square a little above it is halved."""
    tile_size = max(int(tile_size), 1)
    n = len(paths)
    G = max(1, int(np.ceil(np.sqrt(n / tile_size))))
    ax = paths.axis
    a0, a1 = [k for k in range(3) if k != ax]
    box = paths.box
    c0, c1 = paths.origin[:, a0], paths.origin[:, a1]
    if box:
        c0, c1 = np.mod(c0, box), np.mod(c1, box)
        lo0 = lo1 = 0.0
        w0 = w1 = box / G
    else:
        lo0, lo1 = c0.min(), c1.min()
        w0, w1 = max(np.ptp(c0), 1e-12) / G * (1 + 1e-9), max(np.ptp(c1), 1e-12) / G * (1 + 1e-9)
    t = np.clip(((c0 - lo0) // w0).astype(np.int64), 0, G - 1) * G + np.clip(((c1 - lo1) // w1).astype(np.int64), 0, G - 1)
    _, inv = np.unique(t, return_inverse=True)  # consecutive tile ids
    inv = np.ravel(inv)
    counts = np.bincount(inv)
    if n == 0 or counts.max() <= tile_size:
        return inv.astype(np.int32)
    out, nxt = np.empty(n, np.int64), 0
    order = np.argsort(inv, kind="stable")
    for idx in np.split(order, np.cumsum(counts)[:-1]):
        for piece in _bisect(idx, c0, c1, tile_size):
            out[piece], nxt = nxt, nxt + 1
    return out.astype(np.int32)


def _bisect(idx: np.ndarray, c0: np.ndarray, c1: np.ndarray, cap: int) -> list:
    """The skewers ``idx`` (positions ``c0``, ``c1`` on the plane, within one square of the grid) in k = ceil(len / cap)
    compact pieces of at most ``cap``: halved across the wider side, the first half holding floor(k / 2) / k of them."""
    n = len(idx)
    if n <= cap:
        return [idx]
    k = -(-n // cap)
    a, b = c0[idx], c1[idx]
    order = np.lexsort((b, a)) if np.ptp(a) >= np.ptp(b) else np.lexsort((a, b))
    m = n * (k // 2) // k  # ceil(m / cap) <= k // 2 and ceil((n - m) / cap) <= k - k // 2: k pieces in all
    return _bisect(idx[order[:m]], c0, c1, cap) + _bisect(idx[order[m:]], c0, c1, cap)


# --------------------------------------------------------------------------- memory
MMAP_THRESHOLD_PASS = 1 << 20  # bytes: during the pass, arrays above this are mapped and unmapped when freed
MMAP_THRESHOLD_TILES = 32 << 20  # after it: glibc's own steady state (its dynamic threshold's maximum)


def release_memory(threshold: int | None = None) -> None:
    """Give freed memory back to the system (glibc; nothing elsewhere), and set the size above which arrays are mapped.

    The pass allocates and frees many arrays of a few MB on 32 threads. glibc's default raises its mmap threshold to the
    largest freed block (up to 32 MB), after which such arrays come from per-thread heaps that keep their freed pages:
    19 GB of a 128^2 TNG50-2 pass stayed resident after its 24 GB store was built (peak 48 GB). With the threshold fixed
    at ``MMAP_THRESHOLD_PASS`` during the pass, every array above 1 MB is unmapped when freed: peak 28 GB, the store
    alone afterwards, the pass no slower. The tiles then allocate many short-lived arrays of 1-30 MB per chunk, where
    mapping each one costs page faults (the matched engine 1.9x slower): ``stream_cells`` sets ``MMAP_THRESHOLD_TILES``
    when the pass ends. ``threshold`` None only trims (``malloc_trim``). The setting holds for the rest of the process."""
    import ctypes
    import sys

    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        if threshold is not None:
            libc.mallopt(-3, int(threshold))  # M_MMAP_THRESHOLD
        libc.malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


# --------------------------------------------------------------------------- the pass over the snapshot
def _block(reader, layout, fi, r0, r1, paths, buckets, tile_of, species, physics, keep_ids):
    """One block of one file: (``_Chunk`` of its needed cells, or None)."""
    from skewerjax.simulations.snapshot_cells import gas_to_cells

    H = reader.header
    ax = int(paths.axis)
    n_tiles = int(tile_of.max()) + 1
    tm = {}
    rd = {}  # what is read (``_Layout.read``'s stats)
    t0 = time.perf_counter()
    geo = {k: layout.read(reader, fi, k, r0, r1, stats=rd) for k in GEOMETRY}
    t1 = time.perf_counter()
    pos = reader.positions_cMpc(geo["Coordinates"])
    size = np.cbrt(reader.volumes_cMpc3(geo["Masses"], geo["Density"]))
    reach = VORONOI_FACTOR * size
    # the reach test and the tiles of every needed cell at once: per cell its (skewer, image) pairs within reach are
    # counted and their tiles kept, each once, in increasing order (no per-pair arrays)
    counts, pair_cell, pair_tile = buckets.tiles(pos, reach, tile_of, n_tiles)
    need = np.flatnonzero(counts > 0)
    t2 = time.perf_counter()
    tm.update(read=t1 - t0, reach=t2 - t1)
    stats = dict(
        file=fi,
        rows=r1 - r0,
        needed=int(need.size),
        pairs=int(counts.sum()),
        tests=buckets.tests(pos, reach),
        tests_h=buckets.tests(pos, size),
        read=rd,
    )
    if not need.size:
        tm["read_rest"] = 0.0
        tm.update({f"physics:{name}": 0.0 for name in physics})
        return None, tm, 0, stats
    t3 = time.perf_counter()
    rows = r0 + need
    raw = {k: geo[k][need] for k in GEOMETRY}
    c_pos, c_size = pos[need], size[need].astype(np.float32)
    del geo, pos, size, reach, counts  # the block's whole rows, freed before the other datasets are read
    for k in REST:
        raw[k] = layout.read(reader, fi, k, r0, r1, rows=rows, stats=rd)
    t4 = time.perf_counter()
    fields = {}
    fast = all(host_physics.supported(species, **opts) for opts in physics.values())
    if fast:  # the fused loops (``host_physics``): no GIL, the threads run them at once
        vel = (np.asarray(raw["Velocities"][:, ax], np.float64) * np.sqrt(H.a)).astype(np.float32)  # as to_gas_cells
        ids = (np.int64(fi) << 40) | rows.astype(np.int64) if keep_ids else None
        for name, opts in physics.items():
            tp = time.perf_counter()
            fields[name] = host_physics.species_fields(raw, H, species, **opts)
            tm[f"physics:{name}"] = time.perf_counter() - tp
    else:
        with _PHYSICS_SLOTS:  # a few threads at a time in the NumPy gas physics (memory-bound, the GIL): the others keep reading
            t4 = time.perf_counter()
            gas = reader.to_gas_cells(raw, ids=(np.int64(fi) << 40) | rows.astype(np.int64))
            ids = np.asarray(gas.ids) if keep_ids else None
            vel = None
            conv = time.perf_counter() - t4
            for name, opts in physics.items():
                tp = time.perf_counter()
                c = gas_to_cells(gas, list(species), **opts)
                tm[f"physics:{name}"] = time.perf_counter() - tp + conv / len(physics)
                fields[name] = {
                    sp: (c.species[sp]["number_density"].astype(np.float32), c.species[sp]["temperature"].astype(np.float32))
                    for sp in species
                }
                if vel is None:
                    vel = np.ascontiguousarray(c.species[species[0]]["velocity"][:, ax]).astype(np.float32)
    tm.update(tiles=t3 - t2, read_rest=t4 - t3)
    raw = None
    ch = _Chunk(
        c_pos,
        c_size,
        vel,
        fields,
        pair_cell,
        pair_tile,
        ids,
        timings=tm,
        tile_counts=np.bincount(pair_tile, minlength=n_tiles),
    )
    return ch, tm, int(need.size), stats


_TESTS = {}
_SCATTER = {}


def _scatter():
    """numba: the pairs (cell, tile) of one chunk written into the tiles' cell lists: ``out[cursor[t]] = cell + base``,
    ``cursor[t]`` then advanced, pair by pair in order (``stream_cells``: every chunk has its own cursors, its slices
    of every tile)."""
    if _SCATTER:
        return _SCATTER["f"]
    import numba

    @numba.njit(nogil=True)
    def f(cell, tile, base, cursor, out):
        for q in range(cell.size):
            t = tile[q]
            out[cursor[t]] = cell[q] + base
            cursor[t] += 1

    _SCATTER["f"] = f
    return f


def _bucket_tests():
    """numba: the number of buckets the reach of every cell overlaps, summed (``_Buckets.tests``)."""
    if _TESTS:
        return _TESTS["f"]
    import numba

    @numba.njit(nogil=True)
    def f(x, z, r, g0, g1, nb0, nb1, box):
        tot = 0.0
        for i in range(x.shape[0]):
            a0, b0 = np.floor((x[i] - r[i]) / g0), np.floor((x[i] + r[i]) / g0)
            a1, b1 = np.floor((z[i] - r[i]) / g1), np.floor((z[i] + r[i]) / g1)
            if box:
                n0, n1 = min(b0 - a0 + 1.0, nb0), min(b1 - a1 + 1.0, nb1)
            else:
                n0 = max(min(b0, nb0 - 1.0) - max(a0, 0.0) + 1.0, 0.0)
                n1 = max(min(b1, nb1 - 1.0) - max(a1, 0.0) + 1.0, 0.0)
            tot += n0 * n1
        return tot

    _TESTS["f"] = f
    return f


class _Buckets:
    """The skewers bucketed on their plane, for the reach test of the cells (``core.crossings``' axis kernel)."""

    def __init__(self, paths: cx.StraightPaths):
        K = cx._kernels()
        self.K = K
        self.paths = paths
        ax = paths.axis
        self.ax = ax
        self.ax0, self.ax1 = [k for k in range(3) if k != ax]
        self.box = float(paths.box) if paths.box else 0.0
        c0, c1 = paths.origin[:, self.ax0].copy(), paths.origin[:, self.ax1].copy()
        if self.box:
            c0, c1 = np.mod(c0, self.box), np.mod(c1, self.box)
        (self.bstart, self.bcount, self.bitems, self.nb0, self.nb1, self.g0, self.g1, self.lo0, self.lo1) = cx._bucket_paths(
            c0, c1, self.box, len(paths), np.ptp(c0), np.ptp(c1)
        )
        self.c0, self.c1 = c0 - self.lo0, c1 - self.lo1
        self.sk_o = paths.origin[:, ax].astype(np.float64)
        self.sk_sign = paths.direction[:, ax].astype(np.float64)
        self.lens = paths.length.astype(np.float64)

    def _args(self):
        return (
            self.ax0,
            self.ax1,
            self.ax,
            self.box,
            self.bstart,
            self.bcount,
            self.bitems,
            self.c0,
            self.c1,
            self.sk_o,
            self.sk_sign,
            self.lens,
            self.nb0,
            self.nb1,
            self.g0,
            self.g1,
        )

    def _shift(self, pos):
        if self.lo0 == 0.0 and self.lo1 == 0.0:
            return pos
        p = pos.copy()
        p[:, self.ax0] -= self.lo0
        p[:, self.ax1] -= self.lo1
        return p

    def tests(self, pos, reach) -> float:
        """The distance tests of the reach test of the cells ``pos`` with reach ``reach`` (read-only diagnostics): the
        buckets each cell looks at times the mean number of skewers per bucket (exact for a lattice of n^2 skewers, one
        per bucket). A numba loop without temporaries: it costs the pass nothing measurable."""
        p = self._shift(pos)
        n = _bucket_tests()(
            p[:, self.ax0],
            p[:, self.ax1],
            np.asarray(reach, np.float64),
            self.g0,
            self.g1,
            self.nb0,
            self.nb1,
            bool(self.box),
        )
        return float(n) * len(self.paths) / (self.nb0 * self.nb1)

    def count(self, pos, reach):
        counts = np.zeros(pos.shape[0], np.int64)
        di, df = np.zeros(1, np.int64), np.zeros(1)
        self.K["axis_pairs"](
            self._shift(pos), np.ascontiguousarray(reach, np.float64), *self._args(), di, di, di, df, df, True, counts
        )
        return counts

    def tiles(self, pos, reach, tile_of, n_tiles=None):
        """The reach test with the tiles of the cells (``core.crossings``' ``axis_tiles``): (counts (m,): the (skewer,
        image) pairs within reach of every cell, cell (p,) int32: the index of a cell among those with counts > 0,
        tile (p,) int32: its tiles, each once, in increasing order). ``tile_of``: (N_sk,) the tile of every skewer;
        ``n_tiles`` default its maximum + 1."""
        tile_of = np.ascontiguousarray(tile_of, np.int32)
        n_tiles = int(tile_of.max()) + 1 if n_tiles is None else int(n_tiles)
        return self.K["axis_tiles"](self._shift(pos), np.ascontiguousarray(reach, np.float64), *self._args(), tile_of, n_tiles)

    def pairs(self, pos, reach, counts=None):
        """(cell, skewer) of every pair within reach, grouped by cell (``counts``: the cells' counts of ``count``, if
        known)."""
        p = self._shift(pos)
        R = np.ascontiguousarray(reach, np.float64)
        counts = self.count(pos, reach) if counts is None else counts
        offs = np.concatenate([[0], np.cumsum(counts)])
        n = int(offs[-1])
        cell, sk = np.empty(n, np.int64), np.empty(n, np.int64)
        u, r2 = np.empty(n), np.empty(n)
        self.K["axis_pairs"](p, R, *self._args(), offs[:-1].copy(), cell, sk, u, r2, False, np.empty(p.shape[0], np.int64))
        return cell, sk


def stream_cells(
    reader,
    paths: cx.StraightPaths,
    tile_of,
    species,
    physics: dict,
    *,
    max_rows: int = 2_000_000,
    threads: int | None = None,
    marker=None,
    comm=None,
    owner=None,
    keep_ids: bool = False,
):
    """The pass over the snapshot (module docstring): (``StreamStore``, info). ``physics``: {name: ``gas_to_cells``
    options}; ``species`` the species keys of the lines; ``marker``: optional callable(name) called when the blocks
    start ("pass") and when the store is assembled ("assemble") (a memory or CPU sampler's stage markers).
    ``threads``: default ``skewerjax.config.parallel_info()["threads"]`` (every core of the node for one process).

    comm, owner : several processes (``simulations.distributed``): an MPI communicator and the rank owning every tile
    (``distributed.tile_owners``). The blocks are dealt to the ranks in turn, every rank tests its blocks against
    every skewer, and the needed cells go to the ranks whose tiles need them: the store of each rank holds the cells of
    its own tiles, in the order of the snapshot ids (the order of the one-process store).

    keep_ids : keep the snapshot ids of the cells in the store (``StreamStore.ids``, 8 bytes per cell, which the tiles do
    not use; default False: ``ids`` is None).

    info: n_blocks, n_cells, n_needed, fraction, threads, thread_seconds and timings (per stage), setup_s, pass_s,
    assemble_s, store_GB, store_bytes (``StreamStore.nbytes_components``), and blocks (read-only diagnostics, one list
    entry per block): rows, needed, pairs (cell, skewer) within reach, tests (the distance tests of the reach test;
    tests_h: with reach h = V^(1/3) instead), and per dataset read (pages touched, pages spanned, contiguous, bytes)."""
    if paths.axis is None:
        raise NotImplementedError("the streaming route takes axis-aligned skewers (any other straight paths: strategy='gather').")
    t0 = time.perf_counter()
    release_memory(MMAP_THRESHOLD_PASS)
    layout = _Layout(reader, GEOMETRY + REST)
    buckets = _Buckets(paths)
    tasks = [
        (fi, r0, min(layout.n_rows(fi), r0 + max_rows))
        for fi in range(len(layout.files))
        for r0 in range(0, layout.n_rows(fi), max_rows)
    ]
    if threads is None:
        from skewerjax.config import parallel_info

        threads = parallel_info()["threads"]
    n_thr = max(1, int(threads))
    species = list(species)
    tile_of = np.asarray(tile_of, np.int32)
    n_tasks = len(tasks)
    if comm is not None:  # the blocks dealt to the ranks in turn
        tasks = tasks[comm.Get_rank() :: comm.Get_size()]

    ids_needed = bool(keep_ids) or comm is not None  # the MPI route orders the received cells by their ids

    def job(task):
        return _block(reader, layout, *task, paths, buckets, tile_of, species, physics, ids_needed)

    t1 = time.perf_counter()
    if marker is not None:
        marker("pass")
    with ThreadPoolExecutor(max_workers=n_thr) as pool:
        results = list(pool.map(job, tasks))
    t2 = time.perf_counter()
    if marker is not None:
        marker("assemble")
    blocks = [r[3] for r in results]
    chunks = [r[0] for r in results if r[0] is not None]
    tm = {}
    for r in results:
        for k, v in r[1].items():
            tm[k] = tm.get(k, 0.0) + v
    del results  # the chunks are freed one by one as they are copied into the store
    t_x = time.perf_counter()
    if comm is not None:  # every needed cell to the ranks whose tiles need it
        from skewerjax.simulations import distributed

        chunks = distributed.exchange_chunks(comm, chunks, np.asarray(owner, np.int32), list(physics), species)
    t_x = time.perf_counter() - t_x
    sizes = np.array([c.size.size for c in chunks], np.int64)
    base = np.concatenate([[0], np.cumsum(sizes)])
    n_c = int(base[-1])
    n_tiles = int(tile_of.max()) + 1
    idx_dtype = np.int32 if n_c < 2**31 else np.int64  # the cells of the tiles
    # the store, preallocated and filled by parallel copies (one chunk per task: numpy's copies release the GIL)
    pos = np.empty((n_c, 3), np.float64)
    size = np.empty(n_c, np.float32)
    vel = np.empty(n_c, np.float32)
    ids = np.empty(n_c, np.int64) if ids_needed else None
    fields = {name: {sp: (np.empty(n_c, np.float32), np.empty(n_c, np.float32)) for sp in species} for name in physics}
    if comm is None:
        # the cells of every tile (CSR, in store order within each tile) written straight from the chunks: chunk i
        # writes its pairs of tile t from start[i, t] on, the start of tile t plus the pairs of t of the chunks before
        # it; the chunks are in store order, so this is the stable sort of the pairs by tile, with no global copy
        cnt = np.array([c.tile_counts for c in chunks], np.int64).reshape(len(chunks), n_tiles)
        tile_start = np.concatenate([[0], np.cumsum(cnt.sum(axis=0))])
        start = tile_start[:-1][None, :] + np.cumsum(cnt, axis=0) - cnt
        cnt = None
        tile_cells = np.empty(int(tile_start[-1]), idx_dtype)
    else:
        psz = np.array([c.pair_cell.size for c in chunks], np.int64)
        pbase = np.concatenate([[0], np.cumsum(psz)])
        pc = np.empty(int(pbase[-1]), np.int64)
        pt = np.empty(int(pbase[-1]), np.int32)
    scatter = _scatter()

    def put(i):
        c, a, b = chunks[i], base[i], base[i + 1]
        pos[a:b], size[a:b], vel[a:b] = c.pos, c.size, c.vel
        if ids is not None:
            ids[a:b] = c.ids
        for name in physics:
            for sp in species:
                fields[name][sp][0][a:b], fields[name][sp][1][a:b] = c.fields[name][sp]
        if comm is None:
            scatter(c.pair_cell, c.pair_tile, np.int64(a), start[i].copy(), tile_cells)
        else:
            pc[pbase[i] : pbase[i + 1]] = c.pair_cell + a
            pt[pbase[i] : pbase[i + 1]] = c.pair_tile
        chunks[i] = None

    with ThreadPoolExecutor(max_workers=n_thr) as pool:
        list(pool.map(put, range(len(chunks))))
    chunks.clear()
    if comm is not None:
        if n_c:  # the chunks of several ranks: the store in the order of the ids, every tile's cells in it
            o = np.argsort(ids, kind="stable")
            new = np.empty(n_c, np.int64)
            new[o] = np.arange(n_c)
            pos, size, vel, ids = pos[o], size[o], vel[o], ids[o]
            fields = {name: {sp: (n[o], T[o]) for sp, (n, T) in f.items()} for name, f in fields.items()}
            pc = new[pc]
            op = np.argsort(pc, kind="stable")
            pc, pt = pc[op], pt[op]
        order, tile_start = cx.counting_order(pt, n_tiles)
        tile_cells = pc[order].astype(idx_dtype)
        pc = pt = order = None  # freed (``put`` holds them in its closure: rebound, not deleted)
        if not keep_ids:
            ids = None
    t3 = time.perf_counter()
    store = StreamStore(
        pos,
        size,
        vel,
        fields,
        ids,
        tile_start,
        tile_cells,
        float(reader.header.box_cMpc),
        float(reader.header.a),
        int(paths.axis),
    )
    start = None
    # the blocks' and chunks' memory back to the system; the tiles' allocations from the heap
    release_memory(MMAP_THRESHOLD_TILES)
    wall = t2 - t1
    tot = sum(tm.values()) or 1.0
    info = dict(
        n_blocks=n_tasks,
        n_blocks_read=len(tasks),
        exchange_s=t_x,
        n_cells=int(reader.header.n_gas),
        n_needed=store.n_cells,
        fraction=store.n_cells / max(int(reader.header.n_gas), 1),
        threads=n_thr,
        thread_seconds=tm,
        timings={k: wall * v / tot for k, v in tm.items()},  # each stage's share of the pass's wall time
        setup_s=t1 - t0,
        pass_s=wall,
        assemble_s=t3 - t2,
        store_GB=store.nbytes / 1e9,
        store_bytes=store.nbytes_components(),
        blocks=blocks,
    )
    return store, info


# --------------------------------------------------------------------------- the optical depth
def stream_optical_depth(
    reader,
    paths: cx.StraightPaths,
    frame,
    v,
    line_bundle,
    *,
    physics: dict | None = None,
    tile_size: int = 1024,
    max_rows: int = 2_000_000,
    threads: int | None = None,
    profile: str = "integrated",
    detuning: str = "exact",
    voigt: str = "harris",
    wing_tolerance: float | None = None,
    a_eff=None,
    b_constants: str = "codata",
    hubble_flow: str = "exact",
    aH_ref=None,
    velocity_period=None,
    dtype=None,
    device=None,
    out=None,
    parallel: str | None = None,
    return_info: bool = False,
):
    """tau (N_lines, N_sk, N_v) of the axis-aligned skewers ``paths`` through the snapshot of ``reader`` (module
    docstring): one pass over the files, then the tiles.

    paths : ``core.crossings.StraightPaths`` (axis-aligned; e.g. ``paths_from_points`` of a ``SkewerBundle``'s points);
    frame : the frame of the skewers (``core.absorbers.bundle_frame`` of the bundle: a(s), a_dagger, photon directions);
    v : (N_v,) uniform velocity grid [km/s]; physics : the ``gas_to_cells`` options (default: SkewerJAX's);
    tile_size : skewers per tile; max_rows : cells per block of the pass; threads : of the pass (default all cores);
    the tau options (``profile``, ``detuning``, ``voigt``, ``wing_tolerance``, ``a_eff``, ``b_constants``,
    ``hubble_flow``, ``aH_ref``, ``velocity_period``) as ``core.compute_optical_depth``; device : of the engine;
    out : optional (N_lines, N_sk, N_v) host array to fill (of the working dtype: float32 by default);
    parallel : as ``snapshot_optical_depth`` (the MPI settings: the tiles dealt to the ranks; rank 0 returns tau, the
    others None).
    """
    from skewerjax.simulations import distributed

    t0 = time.perf_counter()
    physics = {"default": {}} if physics is None else physics
    if len(physics) != 1:
        raise ValueError("stream_optical_depth takes one physics configuration (stream_cells accepts several).")
    cfg = next(iter(physics))
    species = list(line_bundle.species_keys)
    tile_of = tile_skewers(paths, tile_size)
    comm = distributed.world(parallel)
    owner = mine = None
    if comm is not None:
        owner = distributed.tile_owners(int(tile_of.max()) + 1, comm.Get_size())
        mine = np.flatnonzero(owner == comm.Get_rank())
    store, pinfo = stream_cells(
        reader, paths, tile_of, species, physics, max_rows=max_rows, threads=threads, comm=comm, owner=owner
    )
    t1 = time.perf_counter()
    taus, tinfo = tiles_optical_depth(
        store,
        cfg,
        paths,
        tile_of,
        frame,
        v,
        line_bundle,
        profile=profile,
        detuning=detuning,
        voigt=voigt,
        wing_tolerance=wing_tolerance,
        a_eff=a_eff,
        b_constants=b_constants,
        hubble_flow=hubble_flow,
        aH_ref=aH_ref,
        velocity_period=velocity_period,
        dtype=dtype,
        device=device,
        tiles=mine,
    )
    taus = taus["tau"]
    if comm is not None:
        taus = distributed.gather_rows(comm, tinfo["skewers"], taus, len(paths))
        if taus is None:
            return (None, dict(pass_info=pinfo, tiles=tinfo)) if return_info else None
    if out is not None:
        out[...] = taus
        taus = out
    info = dict(pass_info=pinfo, tiles=tinfo, timings=dict(pass_s=t1 - t0, tiles_s=time.perf_counter() - t1))
    return (taus, info) if return_info else taus


def tiles_optical_depth(
    store: StreamStore,
    config: str,
    paths,
    tile_of,
    frame,
    v,
    line_bundle,
    *,
    pieces: str = "crossings",
    chord_weight: float | None = None,
    chord_quadrature: str = "interior",
    profile="integrated",
    detuning="exact",
    voigt="harris",
    wing_tolerance=None,
    a_eff=None,
    b_constants="codata",
    hubble_flow="exact",
    aH_ref=None,
    velocity_period=None,
    tautail=None,
    tautail_metals=None,
    pixel_average=False,
    line_frame: str = "own",
    resolution_tolerance: float | None = None,
    dtype=None,
    device=None,
    engines: dict | None = None,
    pipeline: bool = True,
    prep_workers: int | None = None,
    on_tile=None,
    tiles=None,
):
    """tau of every tile from the compact store (module docstring), the host preparing tile k + 1 while the devices
    compute tile k.

    config : the physics configuration of the store to use; pieces : "crossings" (the Voronoi cell crossings, the
    default) or "chords" (fake_spectra's top-hat chords, ``core.crossings.straight_chords``, with ``chord_quadrature``:
    "interior", fake_spectra 2aebe44's 7 points of weight ``chord_weight``, or "trapezoid", bee01c8's,
    ``core.absorbers.chord_contributions``); the tau options as ``core.compute_optical_depth`` (``tautail`` /
    ``tautail_metals`` / ``pixel_average``: the per-cell schemes;
    ``line_frame`` "own" (default: every line on its own line-centred axis ``v``) or "reference" (every line on the
    reference line's axis, at v + delta_v_j); ``resolution_tolerance``: None (default, nothing computed) or the
    tolerance of ``compute_optical_depth``'s resolution report, computed per tile on the host threads that prepare it
    (``row["resolution"]``: max_ratio, column_fraction, ok, b_min per line));
    engines : {name: list of devices} to compute every tile on several device sets from the same host work (e.g. the
    CPU and the GPU entries of a benchmark); default {"tau": [device]}; prep_workers : host threads preparing the next
    tiles while the devices compute (``pipeline``; default ``PREP_WORKERS``: 3 when an engine runs on the CPU, which
    then shares the cores with them, 4 when every engine runs on a GPU, whose tiles would otherwise wait for the
    host); on_tile : optional callable(k, skewers, {name: tau of the tile
    (N_lines, n, N_v)}, row) called after each tile, in tile order (e.g. to write it to disk: ``skewerjax_convergence.extraction``, SkewerJAX-convergence);
    tiles : the tiles to compute (default every tile; a rank of a parallel run: its own, ``distributed.tile_owners``):
    the result then holds the rows of their skewers only, in increasing skewer order (``info["skewers"]``).

    Returns ({name: tau (N_lines, N_sk, N_v) host array of the working dtype (``dtype``, or the package's precision:
    float32 by default)}, info with the per-tile stage times): n_tiles, t0 (the perf_counter origin) and rows, one per
    tile: n_skewers, n_cells, n_pieces, n_contributions, contributions_bytes (the host arrays of the tile's
    contributions), geometry_s, contributions_s, wait_s, tau_s {engine: s}, engine {engine: per-line info of
    ``core.optical_depth._engine``}, resolution (None without ``resolution_tolerance``), and the timeline (read-only diagnostics, seconds from t0): prep_start, prep_end,
    prep_thread (the host thread that prepared the tile), tau_start, tau_end {engine: s})."""
    from skewerjax.config import real_dtype
    from skewerjax.core.absorbers import chord_contributions, crossing_contributions
    from skewerjax.core.optical_depth import _contribution_resolution, _engine, line_tautails

    if line_frame not in ("own", "reference"):
        raise ValueError(f"line_frame must be 'own' or 'reference', got {line_frame!r}.")
    v = np.asarray(v, dtype=np.float64)
    n_l, n_sk, n_v = line_bundle.n_lines, len(paths), v.shape[-1]
    dt = real_dtype() if dtype is None else np.dtype(dtype)
    engines = {"tau": [device]} if engines is None else engines
    n_tiles = int(store.tile_start.size - 1)
    order = np.argsort(tile_of, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(tile_of, minlength=n_tiles))])
    members = [order[bounds[k] : bounds[k + 1]] for k in range(n_tiles)]
    todo = np.arange(n_tiles) if tiles is None else np.asarray(tiles, dtype=np.int64)
    skewers = np.arange(n_sk) if tiles is None else np.sort(np.concatenate([members[k] for k in todo] + [np.zeros(0, np.int64)]))
    local = None if tiles is None else np.full(n_sk, -1, np.int64)
    if local is not None:
        local[skewers] = np.arange(skewers.size)
    rows_of = (lambda sk: sk) if local is None else (lambda sk: local[sk])
    taus = {name: np.zeros((n_l, skewers.size, n_v), dt) for name in engines}
    vv = np.broadcast_to(v, (n_l, n_v))
    if line_frame == "reference":  # as compute_optical_depth: line j evaluated at v + delta_v_j
        vv = v[None, :] + np.asarray(line_bundle.delta_v, dtype=np.float64)[:, None]
    if velocity_period is True:
        raise ValueError("velocity_period=True: give the period [km/s] (the skewers' span) to the streaming route.")
    tautails = line_tautails(line_bundle, tautail, tautail_metals)
    P = None if velocity_period in (None, False) else float(velocity_period)

    t_origin = time.perf_counter()

    def prepare(k):
        t = time.perf_counter()
        sk = members[k]
        idx = store.tile_cells[store.tile_start[k] : store.tile_start[k + 1]]
        sub = paths.take(sk)
        pos, size = store.pos[idx], store.size[idx].astype(np.float64)
        if pieces == "chords":
            geo = cx.straight_chords(sub, pos, size)
        else:
            geo = cx.straight_crossings(sub, pos, size)
        del pos, size  # the candidates' geometry, not needed beyond the pieces
        t1 = time.perf_counter()
        # the cells of the pieces only (most of the tile's cells are candidates that no skewer crosses), renumbered in
        # the same order: the contributions read their values by piece, the per-cell schemes group pieces by cell
        used, inv = np.unique(geo.cell, return_inverse=True)
        geo = replace(geo, cell=inv.reshape(geo.cell.shape))
        cells = store.cells(idx[used], config)
        fr = sub_frame(frame, sk)
        kw = dict(a_eff=a_eff, b_constants=b_constants, hubble_flow=hubble_flow, aH_ref=aH_ref)
        if pieces == "chords":
            contr = chord_contributions(
                geo,
                cells,
                line_bundle,
                fr,
                sub.direction,
                sub.length,
                sub.box,
                chord_weight=chord_weight,
                chord_quadrature=chord_quadrature,
                **kw,
            )
        else:
            contr = crossing_contributions(geo, cells, line_bundle, fr, sub.direction, **kw)
        t2 = time.perf_counter()
        nbytes = sum(int(x.nbytes) for c in contr for x in vars(c).values() if isinstance(x, np.ndarray))
        res = None if resolution_tolerance is None else _contribution_resolution(contr, line_bundle, resolution_tolerance)
        return dict(
            resolution=res,
            k=k,
            sk=sk,
            contr=contr,
            n_pieces=int(geo.cell.size),
            n_cells=int(idx.size),
            geometry_s=t1 - t,
            contributions_s=t2 - t1,
            prep_start=t - t_origin,
            prep_end=t2 - t_origin,
            prep_thread=threading.get_ident(),
            n_contributions=[len(c) for c in contr],
            contributions_bytes=nbytes,
        )

    rows = []
    if prep_workers is None:
        prep_workers = PREP_WORKERS["gpu" if _all_gpu(engines) else "cpu"]
    ahead = max(1, int(prep_workers)) if pipeline else 0
    pool = ThreadPoolExecutor(max_workers=ahead) if pipeline else None
    futs = {q: pool.submit(prepare, int(todo[q])) for q in range(min(ahead, todo.size))} if pipeline else {}
    for q in range(todo.size):
        k = int(todo[q])
        t_wait = time.perf_counter()
        prep = futs.pop(q).result() if pipeline else prepare(k)
        t_wait = time.perf_counter() - t_wait
        if pipeline and q + ahead < todo.size:
            futs[q + ahead] = pool.submit(prepare, int(todo[q + ahead]))
        sk = prep["sk"]
        row = dict(
            tile=k,
            n_skewers=int(sk.size),
            n_cells=prep["n_cells"],
            n_pieces=prep["n_pieces"],
            geometry_s=prep["geometry_s"],
            contributions_s=prep["contributions_s"],
            wait_s=t_wait,
            tau_s={},
            n_contributions=prep["n_contributions"],
            contributions_bytes=prep["contributions_bytes"],
            prep_start=prep["prep_start"],
            prep_end=prep["prep_end"],
            prep_thread=prep["prep_thread"],
            tau_start={},
            tau_end={},
            resolution=prep["resolution"],
        )
        for name, devs in engines.items():
            t = time.perf_counter()
            tau, eng = _engine(
                prep["contr"],
                vv,
                int(sk.size),
                line_bundle,
                None if P is None else np.full(sk.size, P),
                profile,
                detuning,
                voigt,
                wing_tolerance,
                dt,
                [d for d in devs if d is not None] or None,
                tautails,
                pixel_average,
            )
            taus[name][:, rows_of(sk)] = np.asarray(tau, dtype=dt)
            row["tau_s"][name] = time.perf_counter() - t
            row["tau_start"][name], row["tau_end"][name] = t - t_origin, time.perf_counter() - t_origin
            row.setdefault("engine", {})[name] = eng
        rows.append(row)
        if on_tile is not None:
            on_tile(k, sk, {name: taus[name][:, rows_of(sk)] for name in engines}, row)
    if pool is not None:
        pool.shutdown()
    return taus, dict(n_tiles=n_tiles, rows=rows, t0=t_origin, skewers=skewers)


PREP_WORKERS = {"cpu": 3, "gpu": 4}
"""The default host threads that prepare tiles (``tiles_optical_depth``): with the engine on the CPU, 3 (the engine's
XLA threads need the cores; more only compete with them); with every engine on a GPU, 4: the host's crossings and
contributions are then the slower side. TNG50-2, 256^2 skewers, the tiles on the GPU: 70.5 s with 3 threads, 60.1 s
with 4, 59.2 s with 6, each tile in preparation holding ~0.4-1.4 GB (+5.7, +6.5, +8.3 GB over the store); at 128^2:
16.8, 15.2, 19.8 s. Beyond 4 the GPU's own dispatch on the host is the limit and only the memory grows."""


def _all_gpu(engines: dict) -> bool:
    """Whether every device of every engine is a GPU (None: JAX's default device)."""
    import jax

    devs = [d for ds in engines.values() for d in ds]
    kind = lambda d: jax.default_backend() if d is None else d.platform  # noqa: E731
    return bool(devs) and all(kind(d) == "gpu" for d in devs)


def sub_frame(frame, sk):
    """The frame of the skewers ``sk`` of ``frame`` (row i: skewer sk[i]); a box-mode ``ExactFrame`` (one shared row of
    s and a) keeps its single row."""
    from skewerjax.core.absorbers import ExactFrame, SnapshotFrame

    sk = np.asarray(sk)
    if isinstance(frame, SnapshotFrame):
        pl = np.asarray(frame.path_length, dtype=np.float64)
        return SnapshotFrame(frame.a_snap, frame.velfac, pl[sk] if pl.ndim else np.full(sk.size, float(pl)))
    pick = lambda x: None if x is None else np.asarray(x)[sk]
    rows = (lambda x: x) if np.shape(frame.s_grid)[0] == 1 else (lambda x: np.asarray(x)[sk])
    return ExactFrame(
        rows(frame.s_grid),
        rows(frame.a_grid),
        a_dagger_value=frame.a_dagger_value,
        photon_sign=pick(frame.photon_sign),
        a_dagger_per_skewer=pick(frame.a_dagger_per_skewer),
    )


def box_skewers(cofm, axis: int, box: float, cosmology, a_ref: float, *, frame_spacing: float = 0.05):
    """The axis-aligned skewers through the points ``cofm`` (N_sk, 3) [cMpc] across the box once along ``axis`` (1, 2, 3),
    as ``SkewerBundle.axis_aligned`` defines them, without their sampling points: (``StraightPaths``, a box-mode
    ``ExactFrame`` with one shared row of s and a(s) every ``frame_spacing`` cMpc: a(s) is smooth, so the integrated
    profile needs no finer grid)."""
    from skewerjax.core import SkewerBundle
    from skewerjax.core.absorbers import ExactFrame

    cofm = np.atleast_2d(np.asarray(cofm, dtype=np.float64))
    one = SkewerBundle.axis_aligned(cofm[:1], axis, box, frame_spacing, cosmology, a_ref=a_ref)
    h = one.host
    pts = h["points"][0]
    ax = int(axis) - 1
    origin = cofm.copy()
    origin[:, ax] = pts[0, ax]
    direction = np.zeros_like(origin)
    direction[:, ax] = np.sign(pts[-1, ax] - pts[0, ax])
    L = float(abs(pts[-1, ax] - pts[0, ax]))
    paths = cx.StraightPaths(origin, direction, np.full(len(cofm), L), box, ax)
    s = np.abs(pts[:, ax] - pts[0, ax])
    sign = float(np.asarray(one.array_direction).ravel()[0])
    frame = ExactFrame(
        s[None, :], h["scale_factors"][0][:1], a_dagger_value=float(np.ravel(h["a0"])[0]), photon_sign=np.full(len(cofm), sign)
    )
    return paths, frame


# --------------------------------------------------------------------------- the routes
STRATEGIES = ("auto", "gather", "stream")
GATHER_DEPOSITION = "voronoi_segments"  # the gather route: the pieces of the dual segments of the sampling points, every path


def choose_strategy(points) -> str:
    """The route ``snapshot_optical_depth`` takes with ``strategy="auto"``: "stream" for axis-aligned straight skewers
    (one pass over the snapshot with the reach test by index arithmetic; never slower than the gather route in the
    measurements of ``docs/performance.md``, from 16 skewers up), "gather" for every other path (curved, or straight
    in any direction: the selection by a k-d tree on the sampling points)."""
    pts = np.asarray(points, dtype=np.float64)
    if not np.all(cx.straight_paths_mask(pts)):
        return "gather"
    chord = pts[:, -1] - pts[:, 0]
    t = chord / np.linalg.norm(chord, axis=-1)[:, None]
    for k in range(3):
        if np.all(np.abs(np.abs(t[:, k]) - 1.0) < 1e-12):
            return "stream"
    return "gather"


def snapshot_optical_depth(
    reader,
    skewer_bundle,
    v,
    line_bundle,
    *,
    strategy: str = "auto",
    physics: dict | None = None,
    tile_size: int = 1024,
    threads: int | None = None,
    devices=None,
    parallel: str | None = None,
    return_info: bool = False,
    **tau_options,
):
    """tau (N_lines, N_sk, N_v) of the skewers of ``skewer_bundle`` through the snapshot of ``reader`` (the gas physics
    ``physics``: ``gas_to_cells`` options, default SkewerJAX's), by one of two routes:

    * "stream" (``stream_cells`` + ``tiles_optical_depth``): one pass over the files, the cells within reach of any
      skewer found by index arithmetic, the gas physics on those cells only, the skewers in tiles; axis-aligned straight
      skewers;
    * "gather" (``select_cells_near_paths`` + ``gas_to_cells`` + ``core.compute_optical_depth`` with
      ``deposition=GATHER_DEPOSITION``): the selection by a k-d tree on the sampling points of the skewers, any paths;
      the pieces of every skewer, straight or curved, are those of the dual segments of its sampling points (the exact
      cell boundaries within each dual segment, ``core.deposition.voronoi_segments``);
    * "auto" (default): ``choose_strategy``.

    tau_options : those of ``core.compute_optical_depth`` (``velocity_period`` a number for the stream route; ``devices``
    the devices of the engine; ``deposition`` for the gather route, default ``GATHER_DEPOSITION``).

    parallel : the parallel setting (``skewerjax.config.SETTINGS``; default ``config.configure_parallel``'s, "auto": one
    process). With "mpi-cpu" / "mpi-gpu" every MPI rank runs this call: the stream route deals the tiles of skewers to
    the ranks and splits the read of the snapshot among them (``simulations.distributed``), the gather route gives
    every rank a contiguous share of the skewers; rank 0 receives the whole tau, the other ranks None.

    Returns tau (and dict(strategy, timings, the route's info))."""
    from skewerjax.core import compute_optical_depth
    from skewerjax.core.absorbers import _bundle_host, bundle_frame
    from skewerjax.simulations import distributed
    from skewerjax.simulations.selection import select_cells_near_paths
    from skewerjax.simulations.snapshot_cells import gas_to_cells

    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}.")
    t0 = time.perf_counter()
    pts = _bundle_host(skewer_bundle, 0)[0]
    route = choose_strategy(pts) if strategy == "auto" else strategy
    physics = {} if physics is None else dict(physics)
    comm = distributed.world(parallel)
    n_sk_all = int(pts.shape[0])
    if route == "stream":
        paths = cx.paths_from_points(pts, reader.header.box_cMpc)
        if paths.axis is None:
            raise ValueError("strategy='stream' takes axis-aligned skewers; use 'gather' (or 'auto').")
        frame = bundle_frame(skewer_bundle)
        tile_of = tile_skewers(paths, tile_size)
        owner = mine = None
        if comm is not None:
            owner = distributed.tile_owners(int(tile_of.max()) + 1, comm.Get_size())
            mine = np.flatnonzero(owner == comm.Get_rank())
        store, pinfo = stream_cells(
            reader, paths, tile_of, list(line_bundle.species_keys), {"run": physics}, threads=threads, comm=comm, owner=owner
        )
        t1 = time.perf_counter()
        opts = dict(tau_options)
        vp = opts.pop("velocity_period", None)
        taus, tinfo = tiles_optical_depth(
            store,
            "run",
            paths,
            tile_of,
            frame,
            v,
            line_bundle,
            velocity_period=vp,
            engines={"tau": list(devices) if devices else [None]},
            tiles=mine,
            **opts,
        )
        tau = taus["tau"]
        t2 = time.perf_counter()
        if comm is not None:
            tau = distributed.gather_rows(comm, tinfo["skewers"], tau, n_sk_all)
        info = dict(
            strategy="stream",
            pass_info=pinfo,
            tiles=tinfo,
            timings=dict(pass_s=t1 - t0, tiles_s=t2 - t1, gather_s=time.perf_counter() - t2),
        )
    else:
        mine = None
        if comm is not None:  # a contiguous share of the skewers per rank
            mine = np.array_split(np.arange(n_sk_all), comm.Get_size())[comm.Get_rank()]
            skewer_bundle, pts = skewer_bundle.take(mine), pts[mine]
        gas = select_cells_near_paths(reader, pts, mode="voronoi")
        cells = gas_to_cells(gas, list(line_bundle.species_keys), **physics)
        t1 = time.perf_counter()
        opts = dict(tau_options)
        deposition = opts.pop("deposition", GATHER_DEPOSITION)
        tau = np.asarray(
            compute_optical_depth(skewer_bundle, v, line_bundle, cells, deposition=deposition, devices=devices, **opts)
        )
        t2 = time.perf_counter()
        if comm is not None:
            tau = distributed.gather_rows(comm, mine, tau, n_sk_all)
        info = dict(
            strategy="gather",
            n_cells=len(gas.positions),
            timings=dict(select_s=t1 - t0, tau_s=t2 - t1, gather_s=time.perf_counter() - t2),
        )
    return (tau, info) if return_info else tau
