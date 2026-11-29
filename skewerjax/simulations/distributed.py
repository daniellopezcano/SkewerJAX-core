"""Several processes for the streaming route: the tiles of skewers dealt to MPI ranks (``docs/performance.md``, section 5).

**The split.** A tile of skewers (``stream.tile_skewers``) needs the cells within reach R = 2.5 h of its skewers, and
nothing else: its crossings (the lower envelope of the candidates of every skewer), its chords and its contributions
are computed from those cells alone. So the tiles are dealt to the ranks (``tile_owners``: contiguous ranges of tile
ids, i.e. strips of the skewers' plane), and the cells a rank needs are the cells within reach of its tiles: the
ghost layer of a rank is the reach around its strip, exact by construction. tau is not split over cells, so no sum
over ranks is needed.

**The pass.** The blocks of the snapshot (file, rows) are dealt to the ranks in turn, so that every byte is read once
by the whole job. Each rank runs the reach test of its blocks against every skewer, reads the other datasets of the
rows within reach and computes their gas physics (``stream._block``), then sends every needed cell to the ranks whose
tiles need it (``exchange_chunks``: one all-to-all of the compact records). Each rank assembles its store in the order of
the snapshot ids, the order of the one-process store, so every tile sees its cells in the same order and its tau is the
one-process tau.

Framework: ``mpi4py`` (the optional extra ``mpi``); the exchange is host data, and the tiles are independent, so no
device collective is involved (one rank per GPU: ``skewerjax.config.configure_parallel("mpi-gpu")``).
"""

from __future__ import annotations

import numpy as np

MAX_MESSAGE = 1 << 30  # bytes per MPI message (the exchange splits larger buffers: MPI counts are 32-bit)


def world(parallel: str | None = None):
    """The communicator of a parallel setting: ``MPI.COMM_WORLD`` for "mpi-cpu" / "mpi-gpu", None otherwise (one
    process). ``parallel`` None: the setting of ``skewerjax.config.configure_parallel``."""
    from skewerjax.config import SETTINGS, parallel_info

    s = parallel_info()["setting"] if parallel is None else str(parallel).lower()
    if s not in SETTINGS:
        raise ValueError(f"parallel must be one of {SETTINGS}, got {s!r}.")
    if not s.startswith("mpi"):
        return None
    from mpi4py import MPI

    return MPI.COMM_WORLD


def tile_owners(n_tiles: int, size: int) -> np.ndarray:
    """(n_tiles,) the rank of every tile: contiguous ranges of tile ids of nearly equal length (strips of the plane)."""
    return (np.arange(n_tiles, dtype=np.int64) * int(size) // max(int(n_tiles), 1)).astype(np.int32)


def _alltoallv(comm, send: list) -> list:
    """Every rank sends ``send[d]`` (a 1-D uint8 array) to rank d; returns the arrays received from every rank, by
    source. Point-to-point messages of at most ``MAX_MESSAGE`` bytes (any total size)."""
    from mpi4py import MPI

    size, rank = comm.Get_size(), comm.Get_rank()
    counts = np.array([s.size for s in send], np.int64)
    recv_counts = np.empty(size, np.int64)
    comm.Alltoall(counts, recv_counts)
    recv = [np.empty(int(n), np.uint8) for n in recv_counts]
    recv[rank][:] = send[rank]
    reqs = []
    for k in range(1, size):  # a ring of partners: every pair exchanges once per step
        dst, src = (rank + k) % size, (rank - k) % size
        for j, o in enumerate(range(0, int(recv_counts[src]), MAX_MESSAGE)):
            reqs.append(comm.Irecv(recv[src][o : o + MAX_MESSAGE], source=src, tag=j))
        for j, o in enumerate(range(0, int(counts[dst]), MAX_MESSAGE)):
            reqs.append(comm.Isend(send[dst][o : o + MAX_MESSAGE], dest=dst, tag=j))
    MPI.Request.Waitall(reqs)
    return recv


def _pack(arrays: list) -> np.ndarray:
    return np.concatenate([np.ascontiguousarray(a).view(np.uint8).ravel() for a in arrays]) if arrays else np.zeros(0, np.uint8)


def _unpack(buf: np.ndarray, layout: list) -> list:
    """The arrays of ``layout`` [(dtype, trailing shape, rows)] from one buffer."""
    out, o = [], 0
    for dt, tail, n in layout:
        nb = int(n * int(np.prod(tail, dtype=np.int64)) * np.dtype(dt).itemsize)
        out.append(buf[o : o + nb].view(dt).reshape((n,) + tuple(tail)))
        o += nb
    return out


def exchange_chunks(comm, chunks: list, owner: np.ndarray, configs: list, species: list) -> list:
    """The cells of this rank's blocks (``stream._Chunk``) sent to the ranks owning the tiles that need them; returns
    the chunks this rank receives (one per source rank, with the pairs of its own tiles only). Every cell goes once to
    every rank that needs it; its pairs (cell, tile) follow it."""
    from skewerjax.simulations.stream import _Chunk

    size = comm.Get_size()
    fields = [(c, s) for c in configs for s in species]
    parts = [[] for _ in range(size)]  # per destination: the (sub-)chunks
    for ch in chunks:
        dest = owner[ch.pair_tile]
        for d in np.unique(dest):
            m = dest == d
            pc, pt = ch.pair_cell[m], ch.pair_tile[m]
            cells, inv = np.unique(pc, return_inverse=True)
            arrs = [ch.pos[cells], ch.size[cells], ch.vel[cells], ch.ids[cells]]
            for c, s in fields:
                n, T = ch.fields[c][s]
                arrs += [n[cells], T[cells]]
            parts[int(d)].append((cells.size, pc.size, arrs + [inv.astype(np.int64).ravel(), pt]))
    send = []
    for d in range(size):
        head = np.array([len(parts[d])] + [x for p in parts[d] for x in p[:2]], np.int64)
        send.append(_pack([head] + [a for p in parts[d] for a in p[2]]))
    parts = None
    recv = _alltoallv(comm, send)
    send = None
    out = []
    for buf in recv:
        if buf.size == 0:
            continue
        n_parts = int(buf[:8].view(np.int64)[0])
        head = buf[: 8 * (1 + 2 * n_parts)].view(np.int64)
        o = 8 * (1 + 2 * n_parts)
        for p in range(n_parts):
            m, q = int(head[1 + 2 * p]), int(head[2 + 2 * p])
            layout = [
                (np.float64, (3,), m),
                (np.float32, (), m),
                (np.float32, (), m),
                (np.int64, (), m),
            ]  # pos, size, vel (axis), ids
            layout += [(np.float32, (), m)] * (2 * len(fields)) + [(np.int64, (), q), (np.int32, (), q)]
            nb = sum(int(n * int(np.prod(t, dtype=np.int64)) * np.dtype(dt).itemsize) for dt, t, n in layout)
            a = _unpack(buf[o : o + nb], layout)
            o += nb
            f = {}
            for i, (c, s) in enumerate(fields):
                f.setdefault(c, {})[s] = (a[4 + 2 * i], a[5 + 2 * i])
            out.append(_Chunk(a[0], a[1], a[2], f, a[-2], a[-1], a[3]))
    return out


def gather_rows(comm, rows: np.ndarray, values: np.ndarray, n_rows: int, root: int = 0):
    """The rows ``rows`` (n,) of ``values`` (L, n, N) of every rank assembled into one (L, n_rows, N) array on
    ``root`` (None elsewhere)."""
    rank = comm.Get_rank()
    values = np.ascontiguousarray(values)
    send = [np.zeros(0, np.uint8)] * comm.Get_size()
    send[root] = _pack([np.array([rows.size], np.int64), np.asarray(rows, np.int64), values.transpose(1, 0, 2).copy()])
    recv = _alltoallv(comm, send)
    if rank != root:
        return None
    L, N = values.shape[0], values.shape[2]
    out = np.zeros((L, n_rows, N), values.dtype)
    for buf in recv:
        if buf.size < 8:
            continue
        n = int(buf[:8].view(np.int64)[0])
        r, v = _unpack(buf[8:], [(np.int64, (), n), (values.dtype, (L, N), n)])
        out[:, r] = v.transpose(1, 0, 2)
    return out
