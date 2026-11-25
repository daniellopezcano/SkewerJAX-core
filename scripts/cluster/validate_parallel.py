#!/usr/bin/env python
"""Validate SkewerJAX's MPI settings on a cluster: one job, several nodes, compared with one process in the same job.

Run by every MPI rank (``srun``, ``mpirun``; ``docs/testing.md``, "On a cluster"):

    srun python scripts/cluster/validate_parallel.py --setting mpi-cpu --toy
    srun python scripts/cluster/validate_parallel.py --setting mpi-gpu --data /path/to/TNG50-4 --snap 25

What it does:

1. ``skewerjax.config.configure_parallel(--setting)`` before JAX starts: every rank takes its share of the node's cores
   ("mpi-cpu") or the GPU of its local rank ("mpi-gpu");
2. the input: the snapshot ``--snap`` of the simulation folder ``--data`` (it holds ``snapdir_XXX/``), or with ``--toy`` a
   synthetic Arepo snapshot (random gas cells with plausible densities, temperatures, H I fractions and metals; the same
   on every node, written by one rank per node into the node's ``$TMPDIR`` and removed at the end), so that the check
   runs on any cluster without data;
3. the reference: rank 0 alone computes tau (Lya and Si III 1206) of an n x n lattice of skewers along y (the stream
   route) and of 4 oblique skewers (the gather route) in one process (``parallel="auto"``);
4. the parallel run: every rank runs the same two calls with ``parallel=--setting`` (the tiles of the lattice dealt to
   the ranks, the read of the snapshot split among them; the oblique skewers split among the ranks);
5. the comparison on rank 0, ``F = exp(-tau)``:
   * "mpi-cpu": the stream route bit-identical (tau and F); the gather route max |dF| <= 1e-6 (float32; 1e-12 in
     float64): each rank selects its own cells, so its sums run in another order;
   * "mpi-gpu": both routes within the GPU's run-to-run spread (its atomic sums have no fixed order: the same code twice
     on one GPU differs by max |dF| 5.3e-6, rms 1.3e-8 on TNG50-4), max |dF| <= 1e-5 and rms <= 1e-7 (1e-12 in
     float64).

It prints the ranks, the nodes, every rank's devices, the timings and PASS / FAIL with max |dF| and rms dF per route,
and exits with status 0 on PASS, 1 on FAIL (on every rank). ``--json FILE``: the same record as JSON (rank 0).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

TOL = {  # (max |dF|, rms dF) per setting and precision; None: bit-identical
    ("mpi-cpu", "float32"): dict(stream=None, gather=(1e-6, 1e-6)),
    ("mpi-cpu", "float64"): dict(stream=None, gather=(1e-12, 1e-12)),
    ("mpi-gpu", "float32"): dict(stream=(1e-5, 1e-7), gather=(1e-5, 1e-7)),
    ("mpi-gpu", "float64"): dict(stream=(1e-12, 1e-12), gather=(1e-12, 1e-12)),
}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=("mpi-cpu", "mpi-gpu"), required=True, help="the parallel setting to validate")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="the simulation folder (it holds snapdir_XXX/), e.g. $SKEWERJAX_DATA/TNG50-4")
    src.add_argument("--toy", action="store_true", help="a synthetic snapshot written on every node (no data needed)")
    ap.add_argument("--snap", type=int, default=25, help="the snapshot number with --data (default 25)")
    ap.add_argument("--n-side", type=int, default=16, help="the n x n lattice of skewers (default 16: 256 skewers)")
    ap.add_argument("--tile", type=int, default=16, help="skewers per tile (default 16: n^2 / 16 tiles to deal)")
    ap.add_argument("--pixel-kms", type=float, default=2.0, help="the pixel width [km/s] (default 2)")
    ap.add_argument("--toy-cells", type=int, default=200_000, help="the gas cells of the --toy snapshot (default 2e5)")
    ap.add_argument("--precision", choices=("float32", "float64"), default="float32")
    ap.add_argument("--threads", type=int, help="host threads per rank (default: the node's cores / its ranks)")
    ap.add_argument("--json", help="write the record of rank 0 to this file")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- the toy snapshot
TOY_BOX = 10_000.0  # [ckpc/h]: 14.8 cMpc at h = 0.6774


def write_toy_snapshot(root: Path, n: int, seed: int = 20261125) -> None:
    """A synthetic Arepo / IllustrisTNG snapshot ``root/snapdir_000/snap_000.{0,1}.hdf5`` at z = 3: ``n`` gas cells,
    half uniform and half in Gaussian clumps, volumes from the local spacing, the comoving baryon density times a
    lognormal factor, T ~ 1e4 K, a H I fraction ~ 1e-5 (more in denser cells), metals at 1e-4 by mass, peculiar
    velocities of ~30 km/s. Deterministic: every node writes the same bytes."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(seed)
    h = 0.6774
    u = rng.uniform(0.0, TOY_BOX, (n // 2, 3))
    centres = rng.uniform(0.0, TOY_BOX, (64, 3))
    c = centres[rng.integers(0, 64, n - n // 2)] + rng.normal(0.0, 0.02 * TOY_BOX, (n - n // 2, 3))
    pos = np.mod(np.concatenate([u, c]), TOY_BOX)
    rho_mean = 0.0486 * 2.775e-8  # the comoving mean baryon density [1e10 Msun/h / (ckpc/h)^3]
    clump = np.r_[np.zeros(n // 2), np.ones(n - n // 2)]
    rho = rho_mean * rng.lognormal(0.0, 0.7, n) * (1.0 + 9.0 * clump)
    # the volume per cell: n/2 uniform cells fill the box (2 L^3 / n each); n/2 in 64 clumps of sigma 0.02 L, whose
    # volume is ~64 (2 pi)^(3/2) (0.02 L)^3 = 0.008 L^3 (0.016 L^3 / n each)
    vol = np.where(clump > 0, 0.016, 2.0) * (TOY_BOX**3 / n) * rng.lognormal(0.0, 0.2, n)
    mass = rho * vol
    T = 1e4 * rng.lognormal(0.0, 0.3, n) * (1.0 + clump)
    ie = 1.5 * 1.380649e-23 * T / (0.59 * 1.6726e-27) / 1e6  # [(km/s)^2]
    xhi = np.minimum(1e-5 * (rho / rho_mean) ** 0.7 * rng.lognormal(0.0, 0.3, n), 0.9)
    metals = np.zeros((n, 10))
    metals[:, 0], metals[:, 1] = 0.76, 0.2399
    metals[:, 2:9] = 1e-4 / 7.0  # C N O Ne Mg Si Fe
    vel = rng.normal(0.0, 30.0, (n, 3)) / np.sqrt(0.25)  # code velocities: sqrt(a) x peculiar [km/s]
    d = root / "snapdir_000"
    d.mkdir(parents=True, exist_ok=True)
    for k, rows in enumerate(np.array_split(np.arange(n), 2)):
        m = rows.size
        with h5py.File(d / f"snap_000.{k}.hdf5", "w") as f:
            f.create_group("Header").attrs.update(
                dict(
                    Time=0.25,
                    HubbleParam=h,
                    BoxSize=TOY_BOX,
                    Omega0=0.3089,
                    OmegaLambda=0.6911,
                    OmegaBaryon=0.0486,
                    NumPart_Total=np.array([n, 0, 0, 0, 0, 0], np.uint32),
                    NumPart_ThisFile=np.array([m, 0, 0, 0, 0, 0], np.int32),
                    NumFilesPerSnapshot=2,
                )
            )
            g = f.create_group("PartType0")
            for key, val in dict(
                Coordinates=pos[rows],
                Masses=mass[rows].astype(np.float32),
                Density=rho[rows].astype(np.float32),
                InternalEnergy=ie[rows].astype(np.float32),
                ElectronAbundance=np.full(m, 1.16, np.float32),
                NeutralHydrogenAbundance=xhi[rows].astype(np.float32),
                GFM_Metals=metals[rows].astype(np.float32),
                StarFormationRate=np.zeros(m, np.float32),
                Velocities=vel[rows].astype(np.float32),
            ).items():
                g.create_dataset(key, data=val)


# --------------------------------------------------------------------------- the check
def main(argv=None) -> int:
    a = parse(argv)
    if a.setting == "mpi-gpu":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from skewerjax import config

    pinfo = config.configure_parallel(a.setting, threads=a.threads)
    config.set_precision(a.precision)
    import jax
    import numpy as np
    from mpi4py import MPI

    from skewerjax.core import LineBundle, SkewerBundle
    from skewerjax.simulations import ArepoHDF5Reader, distributed, stream
    from skewerjax.simulations import modes as S

    comm = distributed.world(a.setting)
    rank, size = comm.Get_rank(), comm.Get_size()
    node = comm.Split_type(MPI.COMM_TYPE_SHARED)
    host = socket.gethostname()
    devs = [str(d) for d in jax.devices()]
    t_start = time.perf_counter()

    # the input
    tmp = None
    if a.toy:
        name = comm.bcast(f"sjx_validate_{os.getpid()}_{int(time.time())}" if rank == 0 else None, root=0)
        tmp = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / name
        if node.Get_rank() == 0:
            write_toy_snapshot(tmp, a.toy_cells)
        node.Barrier()
        reader = ArepoHDF5Reader(tmp, 0)
    else:
        reader = ArepoHDF5Reader(a.data, a.snap)
    H = reader.header
    L = H.box_cMpc
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    n_v, dv = H.pixel_grid(a.pixel_kms)
    v = (np.arange(n_v) + 0.5) * dv
    X, Z = S.nested_grid(a.n_side, L)
    lat = SkewerBundle.axis_aligned(np.column_stack([X, 0 * X, Z]), S.AXIS, L, 0.1, H.cosmology(), a_ref=H.a)
    d = np.array([1.0, 2.0, 2.0]) / 3.0
    g = (np.arange(2) + 0.5) * L / 2
    pts = np.array([[x, 0.0, z] for x in g for z in g])[:, None, :] + np.linspace(0, L, 300)[None, :, None] * d
    obl = SkewerBundle(
        spatial_points=pts,
        a0=H.a,
        x0=0.0,
        ICs_defined_at_index=0,
        ICs_at_emission_or_absorption="absorption",
        cosmologies=H.cosmology(),
    )
    cases = (("stream", lat, dict(strategy="stream", tile_size=a.tile)), ("gather", obl, dict(strategy="gather")))

    # the reference: one process (rank 0), the same job
    ref, t_ref = {}, {}
    if rank == 0:
        for name, b, kw in cases:
            t = time.perf_counter()
            ref[name] = np.asarray(stream.snapshot_optical_depth(reader, b, v, lines, parallel="auto", **kw))
            t_ref[name] = time.perf_counter() - t
    comm.Barrier()

    # the parallel run: every rank
    got, t_par, per_rank = {}, {}, {}
    for name, b, kw in cases:
        comm.Barrier()
        t = time.perf_counter()
        tau, info = stream.snapshot_optical_depth(reader, b, v, lines, parallel=a.setting, return_info=True, **kw)
        t_par[name] = time.perf_counter() - t
        got[name] = tau
        pi = info.get("pass_info") or {}
        per_rank[name] = dict(wall_s=t_par[name], timings=info["timings"], n_cells=pi.get("n_needed", info.get("n_cells")))
    rows = comm.gather(dict(rank=rank, host=host, devices=devs, threads=pinfo["threads"], runs=per_rank), root=0)

    # the comparison
    status = 0
    rec = None
    if rank == 0:
        F = lambda t: np.exp(-np.asarray(t, np.float64))
        tol = TOL[(a.setting, a.precision)]
        res = {}
        for name in ref:
            dF = np.abs(F(got[name]) - F(ref[name]))
            same = bool(np.array_equal(got[name], ref[name]))
            mx, rms = float(dF.max()), float(np.sqrt(np.mean(dF**2)))
            ok = same if tol[name] is None else (mx <= tol[name][0] and rms <= tol[name][1])
            res[name] = dict(
                ok=bool(ok),
                bit_identical=same,
                max_dF=mx,
                rms_dF=rms,
                criterion="bit-identical" if tol[name] is None else f"max|dF| <= {tol[name][0]:g}, rms <= {tol[name][1]:g}",
                shape=list(np.shape(ref[name])),
                mean_F=[float(x) for x in F(ref[name]).mean(axis=(1, 2))],
                reference_s=t_ref[name],
                parallel_s=t_par[name],
            )
        passed = all(r["ok"] for r in res.values())
        status = 0 if passed else 1
        nodes = sorted({r["host"] for r in rows})
        rec = dict(
            result="PASS" if passed else "FAIL",
            setting=a.setting,
            precision=a.precision,
            input="toy" if a.toy else f"{a.data} snap {a.snap}",
            n_gas=int(H.n_gas),
            ranks=size,
            nodes=nodes,
            routes=res,
            ranks_detail=rows,
            total_s=time.perf_counter() - t_start,
        )
        print(f"SkewerJAX MPI validation: setting {a.setting}, {a.precision}, input {rec['input']} ({H.n_gas:,} gas cells)")
        print(f"  {size} ranks on {len(nodes)} node(s): {', '.join(nodes)}")
        for r in rows:
            t = ", ".join(f"{k} {x['wall_s']:.1f} s ({x['n_cells']:,} cells)" for k, x in r["runs"].items())
            print(f"  rank {r['rank']:>3} on {r['host']}: {r['threads']} threads, devices {r['devices']}; {t}")
        for name, r in res.items():
            print(
                f"  {name:<6} {r['shape']} (mean F {', '.join(f'{x:.4f}' for x in r['mean_F'])}): one process "
                f"{r['reference_s']:.1f} s, {size} ranks {r['parallel_s']:.1f} s; "
                f"bit-identical {r['bit_identical']}, max |dF| {r['max_dF']:.2e}, rms dF {r['rms_dF']:.2e} "
                f"({r['criterion']}): {'PASS' if r['ok'] else 'FAIL'}"
            )
        print(f"RESULT: {rec['result']}  (total {rec['total_s']:.1f} s)")
        if a.json:
            Path(a.json).write_text(json.dumps(rec, indent=1, default=str) + "\n")
    status = comm.bcast(status, root=0)
    node.Barrier()
    if tmp is not None and node.Get_rank() == 0:
        shutil.rmtree(tmp, ignore_errors=True)
    node.Free()
    return status


if __name__ == "__main__":
    sys.exit(main())
