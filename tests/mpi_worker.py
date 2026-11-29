"""The worker of ``tests/test_parallel.py``, run by ``mpirun -n N python tests/mpi_worker.py OUT [SETTING [SOURCE]]``: the
stream and gather routes of ``snapshot_optical_depth(parallel=SETTING)`` (``"mpi-cpu"``, the default, or ``"mpi-gpu"``)
on the inputs of ``helpers.mpi_inputs`` (an 8 x 8 lattice and 4 oblique skewers) through SOURCE: ``tng`` (the default:
TNG50-4 snapshot 25) or the folder of a toy snapshot (``helpers.toy_snapshot``); rank 0 saves the two tau arrays in OUT
(``stream.npy``, ``gather.npy``). Every rank also checks its ghost layer: the cells of each of its tiles are those of the
one-process store (the same snapshot ids, in the same order); the result is ``ghost_ok`` in OUT's ``rank<r>.txt``. The
precision is ``$SKEWERJAX_PRECISION``, with ``jax_enable_x64`` on as in the test process."""

import os
import sys

out = sys.argv[1]
setting = sys.argv[2] if len(sys.argv) > 2 else "mpi-cpu"
source = sys.argv[3] if len(sys.argv) > 3 else "tng"
if setting == "mpi-gpu":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # several ranks may share one GPU (a test machine)
from skewerjax import config  # noqa: E402

info = config.configure_parallel(setting, threads=2)
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # as the test process (conftest): its float32 casts at the entry points
config.set_precision(os.environ.get("SKEWERJAX_PRECISION", "float32"))
import numpy as np  # noqa: E402

from skewerjax.core import crossings as cx  # noqa: E402
from skewerjax.simulations import distributed, stream  # noqa: E402

from helpers import mpi_inputs, mpi_reader  # noqa: E402 (tests/ is this script's folder: on sys.path)

reader = mpi_reader(source)
L = reader.header.box_cMpc
lines, v, lat, obl = mpi_inputs(reader)
comm = distributed.world(setting)
rank = comm.Get_rank()
os.makedirs(out, exist_ok=True)
for name, b, strat in (("stream", lat, "stream"), ("gather", obl, "gather")):
    tau = stream.snapshot_optical_depth(reader, b, v, lines, strategy=strat, tile_size=16, parallel=setting)
    if rank == 0:
        np.save(f"{out}/{name}.npy", tau)
    else:
        assert tau is None
# the ghost layer: this rank's store against the one-process store, tile by tile
paths = cx.paths_from_points(lat.host["points"], L)
tile_of = stream.tile_skewers(paths, 16)
owner = distributed.tile_owners(int(tile_of.max()) + 1, comm.Get_size())
sp = list(lines.species_keys)
mine, _ = stream.stream_cells(reader, paths, tile_of, sp, {"run": {}}, threads=2, comm=comm, owner=owner, keep_ids=True)
one, _ = stream.stream_cells(reader, paths, tile_of, sp, {"run": {}}, threads=2, keep_ids=True)
ok = True
for k in np.flatnonzero(owner == rank):
    a = mine.ids[mine.tile_cells[mine.tile_start[k] : mine.tile_start[k + 1]]]
    r = one.ids[one.tile_cells[one.tile_start[k] : one.tile_start[k + 1]]]
    ok &= bool(np.array_equal(a, r))
    ia = mine.tile_cells[mine.tile_start[k] : mine.tile_start[k + 1]]
    ir = one.tile_cells[one.tile_start[k] : one.tile_start[k + 1]]
    ok &= bool(
        np.array_equal(mine.pos[ia], one.pos[ir])
        and np.array_equal(mine.fields["run"]["HI"][0][ia], one.fields["run"]["HI"][0][ir])
    )
with open(f"{out}/rank{rank}.txt", "w") as f:
    f.write(f"ghost_ok {ok} tiles {int((owner == rank).sum())} cells {mine.n_cells}\n")
