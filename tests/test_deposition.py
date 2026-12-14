"""From cells to pieces: the selection of the cells within reach, the Voronoi deposition (exact crossings, sampled
dual segments, top hats, chords), the pieces of the optical-depth sum, and fake_spectra's choices as options."""

import atexit
import shutil
import tempfile
from functools import cache
from pathlib import Path

import h5py
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

from skewerjax.core import (
    Cells,
    LineBundle,
    SkewerBundle,
    SnapshotFrame,
    cell_pieces,
    cells_from_values,
    cells_on_grid,
    column_per_pixel,
    compute_optical_depth,
    density_per_pixel,
    phys,
    select_cells,
    tophat_chord_segments,
    voronoi_volumes,
)
from skewerjax.core import absorbers as ab_
from skewerjax.core import deposition as dep
from skewerjax.core import selection as sel
from skewerjax.core.line_profiles import B2_RATIOS
from skewerjax.simulations import ArepoHDF5Reader, select_cells_in_region, select_cells_near_paths
from skewerjax.simulations.selection import _PathDistanceGrid, _prefilter

import diagnostic_figures as figures
from helpers import float64_only, raises, tol
from helpers import uniform_skewer as uniform

# ----------------------------------------------------------------------------------------------------
# Cell selection, the rule of every source of cells (``core.selection``), in memory and streamed from a snapshot
# --------------------------------------------------------------------------- cells in memory
BOX = 10.0


def _curved_path(n=300):
    """(1, n, 3) an arc that crosses the x and y faces (unwrapped)."""
    t = np.linspace(0.0, 1.0, n)
    return np.stack([1.0 + 1.7 * BOX * t, 9.0 + 0.6 * BOX * t + 1.5 * np.sin(3 * t), 5.0 + 2.0 * np.cos(4 * t)], -1)[None]


def _owners(gen, path):
    """Indices of the generators nearest to dense samples of the polyline (periodic): the cells it crosses."""
    p = path[0]
    fine = (p[:-1, None, :] + np.linspace(0, 1, 9)[None, :, None] * np.diff(p, axis=0)[:, None, :]).reshape(-1, 3)
    return np.unique(cKDTree(gen, boxsize=BOX).query(sel.wrap_positions(fine, BOX))[1])


def test_radii():
    size = np.array([0.1, 1.0])
    np.testing.assert_allclose(sel.selection_radius(size, "tophat", 0.2), size + 0.1)
    np.testing.assert_allclose(sel.selection_radius(size, "voronoi", 0.2), sel.VORONOI_FACTOR * size + 0.1)
    with pytest.raises(ValueError):
        sel.selection_radius(size, "sph", 0.2)
    assert np.isclose(sel.max_path_spacing(np.array([[[0, 0, 0], [0, 0, 1.0], [0, 3.0, 1.0]]])), 3.0)
    with pytest.raises(ValueError):
        sel.max_path_spacing(np.zeros((5, 3)))


def test_select_cells_is_complete():
    rng = np.random.default_rng(1)
    gen = rng.uniform(0.0, BOX, (4000, 3))
    gen[:1500, 2] = 4.0 + rng.uniform(0.0, 2.0, 1500)  # uneven: a dense slab around the path
    c = cells_from_values(
        gen, BOX, {"HI": np.arange(4000.0)}, volumes=voronoi_volumes(gen, BOX, samples_per_cell=64), ids=np.arange(4000)
    )
    path = _curved_path()
    near = select_cells(c, path)
    own = _owners(c.positions, path)
    assert np.isin(own, near.ids).all() and len(near) < len(c) / 4  # complete, and still a small subset
    np.testing.assert_array_equal(near.species["HI"]["number_density"], near.ids)  # the fields follow the cells
    top = select_cells(c, path, mode="tophat")
    assert np.isin(top.ids, near.ids).all() and len(top) < len(near)
    shifted = select_cells(c, path + BOX * np.array([3, -1, 2]))  # any periodic image of the path
    assert np.array_equal(np.sort(shifted.ids), np.sort(near.ids))
    grid = cells_on_grid(BOX, {"HI": np.ones((10, 10, 10))}, ids=np.arange(1000))
    g_near = select_cells(grid, path)
    assert np.isin(_owners(grid.positions, path), g_near.ids).all() and g_near.grid is None
    far = cells_from_values(gen + 100.0, None, {"HI": 1.0}, volumes=np.full(len(gen), 1e-3))
    with pytest.raises(RuntimeError, match="no gas cell"):
        select_cells(far, path)  # no box: nothing within reach


def test_cpu_distance_is_the_periodic_minimum_image():
    rng = np.random.default_rng(3)
    pts = sel.wrap_positions(_curved_path()[0], BOX)
    cells = rng.uniform(0.0, BOX, (2000, 3))
    rad = np.full(cells.shape[0], 0.8)
    d = sel._nearest_distance_cpu(cKDTree(pts, boxsize=BOX), cells, rad, workers=1)
    diff = cells[:, None, :] - pts[None, :, :]
    diff -= BOX * np.round(diff / BOX)
    brute = np.sqrt((diff**2).sum(-1)).min(1)
    inside = brute <= rad
    np.testing.assert_allclose(d[inside], brute[inside], rtol=0, atol=1e-12)
    assert np.all(np.isinf(d[~inside]) | (d[~inside] > rad[~inside]))
    assert np.all(sel.wrap_positions(np.array([-1e-17, BOX, 2.5 * BOX]), BOX) < BOX)


# --------------------------------------------------------------------------- streamed from a synthetic snapshot
BOX_CODE, HUBBLE = 10_000.0, 0.7  # [ckpc/h]: a box of 14.29 cMpc


@cache
def _reader(n: int = 30_000) -> ArepoHDF5Reader:
    """Two files of uneven cells: half in a dense slab, volumes from lognormal sizes."""
    rng = np.random.default_rng(5)
    pos = rng.uniform(0.0, BOX_CODE, (n, 3))
    pos[: n // 2, 2] = 0.45 * BOX_CODE + rng.uniform(0.0, 0.1 * BOX_CODE, n // 2)
    vol = (BOX_CODE**3 / n) * rng.lognormal(0.0, 1.0, n)
    mass = rng.uniform(0.5, 2.0, n)
    tmp = tempfile.mkdtemp(prefix="sjx_snap_")
    atexit.register(shutil.rmtree, tmp, True)  # an input written for the tests, removed at exit
    root = Path(tmp) / "snapdir_000"
    root.mkdir()
    for k, rows in enumerate(np.array_split(np.arange(n), 2)):
        with h5py.File(root / f"snap_000.{k}.hdf5", "w") as f:
            h = f.create_group("Header")
            h.attrs.update(
                dict(
                    Time=0.25,
                    HubbleParam=HUBBLE,
                    BoxSize=BOX_CODE,
                    Omega0=0.3,
                    OmegaLambda=0.7,
                    NumPart_Total=np.array([n, 0, 0, 0, 0, 0]),
                    NumPart_ThisFile=np.array([rows.size, 0, 0, 0, 0, 0]),
                )
            )
            g = f.create_group("PartType0")
            m = rows.size
            for key, val in dict(
                Coordinates=pos[rows],
                Masses=mass[rows],
                Density=mass[rows] / vol[rows],
                InternalEnergy=np.ones(m),
                ElectronAbundance=np.ones(m),
                NeutralHydrogenAbundance=np.full(m, 1e-5),
                GFM_Metals=np.full((m, 10), 1e-3),
                StarFormationRate=np.zeros(m),
                Velocities=rng.normal(0.0, 50.0, (m, 3)),
            ).items():
                g.create_dataset(key, data=val)
    return ArepoHDF5Reader(root.parent, 0)


def _all_cells(rd):
    """Every cell's position, size and id (file << 40 | row), unfiltered."""
    pos, size, ids = [], [], []
    for fi in range(len(rd.files)):
        raw = rd.read_rows(fi, ("Coordinates", "Masses", "Density"))
        pos.append(rd.positions_cMpc(raw["Coordinates"]))
        size.append(np.cbrt(rd.volumes_cMpc3(raw["Masses"], raw["Density"])))
        ids.append((np.int64(fi) << 40) | np.arange(len(raw["Masses"]), dtype=np.int64))
    return np.concatenate(pos), np.concatenate(size), np.concatenate(ids)


def _paths(box, n_sk):
    """Curved paths through the periodic faces (unwrapped coordinates)."""
    t = np.linspace(0.0, 1.0, 400)[None, :, None]
    o = np.random.default_rng(n_sk).uniform(0.0, box, (n_sk, 1, 3))
    return o + box * np.concatenate([1.3 * t, 0.4 * t + 0.05 * np.sin(9 * t), 0.1 * np.cos(5 * t)], -1)


def test_streamed_selection_is_the_rule():
    rd = _reader()
    box = rd.header.box_cMpc
    pos, size, ids = _all_cells(rd)
    for n_sk in (1, 3, 40):  # one path, a few, enough to cover the whole box
        paths = _paths(box, n_sk)
        tree = cKDTree(sel.wrap_positions(paths.reshape(-1, 3), box), boxsize=box)
        d = tree.query(pos, k=1)[0]
        for mode in ("voronoi", "tophat"):
            brute = ids[d <= sel.selection_radius(size, mode, sel.max_path_spacing(paths))]
            got = select_cells_near_paths(rd, paths, mode=mode, max_rows=7_000)
            np.testing.assert_array_equal(got.ids, brute)  # the same cells, in snapshot order


def test_region_selection_is_the_periodic_box():
    rd = _reader()
    box = rd.header.box_cMpc
    pos, _, ids = _all_cells(rd)
    for lo, hi, margin in (
        ([0.0, 6.0, 6.0], [box, 7.0, 8.0], 0.0),
        ([box - 1.0, -2.0, 3.0], [box + 2.0, 1.0, 5.0], 0.3),
        ([2.0, 2.0, 2.0], [4.0, 4.0, 4.0], 1.0),
    ):
        lo, hi = np.asarray(lo), np.asarray(hi)
        inside = np.all(np.mod(pos - (lo - margin), box) < hi - lo + 2 * margin, axis=1)
        got = select_cells_in_region(rd, lo, hi, margin=margin, max_rows=7_000)
        np.testing.assert_array_equal(got.ids, ids[inside])
        np.testing.assert_array_equal(got.positions, pos[inside])


def test_path_prefilter_is_conservative():
    """The distance bounds of the streamed selection (``_PathDistanceGrid``) and its volume thresholds keep every cell
    within its radius of a path (and reject most of the others); the prefiltered query selects the same cells."""
    box = 14.0
    rng = np.random.default_rng(2)
    pts = sel.wrap_positions(_paths(box, 2).reshape(-1, 3), box)
    cells = np.concatenate([rng.uniform(0.0, box, (20_000, 3)), pts[::7] + rng.normal(0.0, 0.3, (pts[::7].shape[0], 3))])
    cells = sel.wrap_positions(cells, box)
    tree = cKDTree(pts, boxsize=box)
    d = tree.query(cells)[0]
    grid = _PathDistanceGrid(tree, pts, box, r_cap=1.5, n=32)
    for r in (0.05, 0.3, 1.0, 1.4):
        cand = grid.candidates(cells, np.full(cells.shape[0], r))
        assert np.all(cand[d <= r]) and cand.mean() < 0.9, r  # every cell within r is kept
    assert np.all(grid.candidates(cells, np.full(cells.shape[0], 2.0)))  # beyond r_cap: every cell
    rad = rng.uniform(0.05, 1.0, cells.shape[0])
    full = sel._nearest_distance_cpu(tree, cells, rad, workers=1)
    pre = sel._nearest_distance_cpu(tree, cells, rad, workers=-1, candidates=grid.candidates(cells, rad))
    np.testing.assert_array_equal(np.nonzero(pre <= rad)[0], np.nonzero(full <= rad)[0])
    # the volume thresholds: V >= V_thr  <=>  the radius 2.5 V^(1/3) + ds/2 reaches the bound
    ds, vol = 0.01, rng.uniform(1e-5, 0.05, cells.shape[0])
    vthr = grid.volume_thresholds("voronoi", ds, code_length=1.0)
    q = (cells / grid.h).astype(int) % grid.n
    by_volume = vol >= vthr[(q[:, 0] * grid.n + q[:, 1]) * grid.n + q[:, 2]]
    np.testing.assert_array_equal(by_volume, grid.candidates(cells, sel.selection_radius(np.cbrt(vol), "voronoi", ds)))
    np.testing.assert_array_equal(_prefilter(cells, vol, np.ones_like(vol), 1.0 / grid.h, grid.n, vthr), by_volume)


def test_header_cosmology_wrap_and_paths():
    """``SnapshotHeader.cosmology()`` is the snapshot's flat LCDM (H0 = 100 h km/s/Mpc in 1/Gyr); ``wrap_positions``
    without a box only casts; ``utils.paths`` follows its environment variables."""
    import os
    import subprocess
    import sys

    from skewerjax.core import phys

    H = _reader().header
    c = H.cosmology()
    assert np.isclose(float(np.ravel(c.H0)[0]), 100 * HUBBLE * 1e6 * phys.Gyr_to_s / phys.Gpc_to_m, rtol=1e-15)
    assert np.isclose(float(np.ravel(c.Omega_m_0)[0]), 0.3) and np.isclose(float(np.ravel(c.Omega_lambda_0)[0]), 0.7)
    x = np.array([[-1.0, 15.0, 3]], dtype=np.int64)
    w = sel.wrap_positions(x, None)
    assert w.dtype == np.float64 and np.array_equal(w, x)
    code = "from skewerjax.utils import paths as p; print(p.DATA_DIR, p.snapshot_dir('X'))"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ, SKEWERJAX_DATA="/data/sims"),
    ).stdout.split()
    assert out == ["/data/sims", "/data/sims/X"]


# ----------------------------------------------------------------------------------------------------
# Voronoi deposition (toy mesh): the exact lower envelope of straight paths against a fine sampling, the detection of
BOX_2 = 10.0


def _toy(seed=0, n_gen=3000):
    """Random generators in a periodic box (uneven: a dense slab) and two paths, one crossing the faces."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.0, BOX_2, (n_gen, 3))
    g[: n_gen // 3, 2] = 4.5 + rng.uniform(0.0, 1.0, n_gen // 3)
    t = np.linspace(0.0, 1.0, 400)
    straight = np.stack([t * BOX_2, np.full_like(t, 3.3), np.full_like(t, 5.1)], -1)
    oblique = np.stack([1.0 + 1.7 * BOX_2 * t, 9.0 + 0.6 * BOX_2 * t, 4.0 + 0.4 * BOX_2 * t], -1)  # crosses x, y faces
    size = np.full(n_gen, (BOX_2**3 / n_gen) ** (1 / 3))
    return np.stack([straight, oblique]), g, size


def test_jax_backend_is_identical_to_numpy():
    pts, g, size = _toy()
    a = dep.voronoi_segments(pts, g, BOX_2, gas_size=size, method="sampled")
    b = dep.voronoi_segments(pts, g, BOX_2, gas_size=size, method="sampled", backend="jax", chunk=32, k_chunk=64)
    assert a.cell.shape == b.cell.shape
    assert np.array_equal(a.cell, b.cell)
    np.testing.assert_allclose(b.length, a.length, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b.offset, a.offset, rtol=0, atol=1e-12)
    assert b.diagnostics["k_chunk"] >= 64  # doubled until the candidate sets were complete


def _same_pieces(a, b, atol=1e-12):
    """The same cells in every dual segment, with the same lengths and offsets (to ``atol`` cMpc)."""
    for i in np.ndindex(a.cell.shape[:2]):
        da = {c: (ln, o) for c, ln, o in zip(a.cell[i], a.length[i], a.offset[i]) if c >= 0}
        db = {c: (ln, o) for c, ln, o in zip(b.cell[i], b.length[i], b.offset[i]) if c >= 0}
        assert da.keys() == db.keys(), i
        for c in da:
            assert abs(da[c][0] - db[c][0]) <= atol and abs(da[c][1] - db[c][1]) <= atol, (i, c)


def test_envelope_is_the_limit_of_the_sampling():
    """Along straight paths (one along x, one oblique through the periodic faces, one unevenly spaced) the envelope gives
    the pieces of the sampled construction at a sub-interval far below the smallest cell, and conserves the length."""
    pts, g, size = _toy(5)
    rng = np.random.default_rng(6)
    s = np.sort(np.concatenate([np.linspace(0.0, 0.8 * BOX_2, 300), rng.uniform(0.0, 0.8 * BOX_2, 100)]))
    uneven = np.array([7.0, 1.0, 3.0]) + s[:, None] * np.array([0.0, 0.6, 0.8])
    pts = np.concatenate([pts, uneven[None, :400]])
    env = dep.voronoi_segments(pts, g, BOX_2, gas_size=size, method="envelope")
    fine = dep.voronoi_segments(pts, g, BOX_2, gas_size=size, method="sampled", n_sub=1024)
    assert env.diagnostics["n_envelope"] == 3 and env.diagnostics["candidates_per_path"] > 0
    _same_pieces(env, fine)
    L = np.linalg.norm(pts[:, -1] - pts[:, 0], axis=-1)
    np.testing.assert_allclose(env.length.sum((-1, -2)), L, rtol=1e-13)


def test_straight_paths_are_detected_and_mixed_with_curved_ones():
    pts, g, size = _toy(7)
    t = np.linspace(0.0, 1.0, 400)
    curved = np.stack([5.0 + 3.0 * np.cos(2.0 * t), 5.0 + 3.0 * np.sin(2.0 * t), 2.0 + 6.0 * t], -1)
    f32 = pts[1].astype(np.float32).astype(np.float64)  # an oblique path rounded to float32: still straight
    assert list(dep.straight_paths(np.stack([pts[0], pts[1], curved, pts[0][::-1], f32]))) == [True, True, False, True, True]
    zigzag = pts[0].copy()
    zigzag[[10, 11]] = zigzag[[11, 10]]  # not in order along the chord
    assert not dep.straight_paths(zigzag[None])[0]
    both = np.stack([pts[0], curved, pts[1]])
    auto = dep.voronoi_segments(both, g, BOX_2, gas_size=size)
    assert auto.diagnostics["n_envelope"] == 2 and auto.diagnostics["n_sampled"] == 1
    env = dep.voronoi_segments(both[[0, 2]], g, BOX_2, gas_size=size, method="envelope")
    smp = dep.voronoi_segments(both[[1]], g, BOX_2, gas_size=size, method="sampled")
    k = auto.cell.shape[-1]
    pad = lambda x: (
        x
        if x.cell.shape[-1] == k
        else dep.SegmentComponents(
            *(
                np.concatenate([a, np.full(a.shape[:-1] + (k - a.shape[-1],), f, a.dtype)], -1)
                for a, f in ((x.cell, -1), (x.length, 0.0), (x.offset, 0.0))
            ),
            1.0,
            "voronoi",
            {},
        )
    )
    _same_pieces(
        dep.SegmentComponents(auto.cell[[0, 2]], auto.length[[0, 2]], auto.offset[[0, 2]], 1.0, "voronoi", {}), pad(env), atol=0
    )
    _same_pieces(dep.SegmentComponents(auto.cell[[1]], auto.length[[1]], auto.offset[[1]], 1.0, "voronoi", {}), pad(smp), atol=0)
    try:
        dep.voronoi_segments(both, g, BOX_2, gas_size=size, method="envelope")
    except ValueError as e:
        assert "straight" in str(e)
    else:
        raise AssertionError("method='envelope' accepted a curved path")


def test_cell_crossings_conserve_the_column():
    pts, g, size = _toy(1)
    seg = dep.voronoi_segments(pts, g, BOX_2, gas_size=size)
    cr = dep.cell_crossings(seg, pts)
    assert cr.diagnostics["max_gap"] < 1e-9  # straight segments: the pieces tile the path
    n = np.random.default_rng(2).lognormal(size=len(g))
    col_seg = seg.column_lengths(n).sum(-1)
    col_cr = (np.where(cr.cell >= 0, n[np.maximum(cr.cell, 0)], 0.0) * cr.length).sum(-1)
    with figures.curves(
        "The column of every skewer summed over its cell crossings",
        "the sum over its dual segments",
        residual="ratio",
        tol=1e-12,
        xlabel="skewer",
        ylabel="column Σ n l (lognormal n per cell)",
    ) as fig:
        fig.add(np.arange(col_cr.size), col_cr, col_seg, label="columns", points=True)
        np.testing.assert_allclose(col_cr, col_seg, rtol=1e-12)
    assert np.all(cr.n_crossings <= (seg.cell >= 0).sum((-1, -2)))
    # consecutive crossings hold different cells
    for k in range(cr.cell.shape[0]):
        c = cr.cell[k][cr.cell[k] >= 0]
        assert np.all(c[1:] != c[:-1])


def test_split_crossings_keep_the_column():
    pts, g, size = _toy(3)
    seg = dep.voronoi_segments(pts, g, BOX_2, gas_size=size)
    cr = dep.cell_crossings(seg, pts)
    rng = np.random.default_rng(4)
    n, T, vel = rng.lognormal(size=len(g)), rng.uniform(1e3, 1e5, len(g)), rng.normal(0, 30, (len(g), 3))
    s = np.linalg.norm(np.diff(pts, axis=1), axis=-1).cumsum(-1)
    s = np.concatenate([np.zeros((2, 1)), s], -1)
    frame = ab_.SnapshotFrame(a_snap=0.25, velfac=300.0, path_length=s[:, -1])
    cols = []
    for tol_ in (None, 0.25, 0.05):
        cells = Cells(g, size**3, {"SiIII": {"number_density": n, "temperature": T, "velocity": vel}}, box=BOX_2)
        A = ab_.absorbers_from_crossings(cr, pts, cells, "SiIII", 28.0855, a_data=0.25, frame=frame, tolerance=tol_)
        cols.append((A.n * A.length).sum(-1))
        if tol_ is not None:
            assert A.meta["max_split"] > 1
    np.testing.assert_allclose(cols[1], cols[0], rtol=1e-12)
    np.testing.assert_allclose(cols[2], cols[0], rtol=1e-12)


# ----------------------------------------------------------------------------------------------------
# The pieces of the optical-depth sum from cells (``core.cell_pieces``): they tile the path, at their centroids (ln a
LYA = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")


@float64_only
def test_pieces_tile_the_path_and_centroids():
    sb, f, pos, a = uniform()
    p = cell_pieces(f, LYA, skewer_bundle=sb, a_dagger=0.302)
    order = np.argsort(np.asarray(p.scale_factor[0]))
    L = np.asarray(p.length_m[0])[order] / phys.Mpc_to_m
    assert np.isclose(L.sum(), pos[0, -1, 0] - pos[0, 0, 0], rtol=1e-12), "the pieces tile the path"
    x = pos[0, :, 0]
    # the scale factor at the centroid: ln a linear in s between the points
    s_c = np.concatenate([[0.0], np.cumsum(L)])[:-1] + 0.5 * L
    assert np.allclose(np.asarray(p.scale_factor[0])[order], np.exp(np.interp(s_c, x - x[0], np.log(a[0, 0]))), rtol=1e-12)
    p1 = p
    d = np.diff(pos[0, :, 0])
    assert np.isclose(
        float(np.asarray(p1.scale_factor[0]).min()),
        np.exp(np.log(a[0, 0, 0]) + 0.25 * np.log(a[0, 0, 1] / a[0, 0, 0])),
        rtol=1e-12,
    ), "the first piece sits at d_0 / 4"
    assert np.isclose(float(p1.velocity_span_kms[0]), phys.c_kms * np.log(0.302 / 0.30), rtol=1e-12)
    assert d.min() < d.max()


@float64_only
def test_finer_sampling_converges_and_keeps_the_column():
    """Cells of a coarse grid sampled with more and more points. The default pieces are the cell crossings with the
    integrated profile: the same tau at any spacing. The dual-segment pieces with the midpoint profile (the earlier
    default) converge at second order in the spacing, to the same tau; the column is exact at every spacing."""
    L, n0 = 2.0, 1e-12
    grid = np.full((8, 8, 8), n0) * (1.0 + 0.5 * np.sin(2 * np.pi * np.arange(8) / 8))[:, None, None]
    cells = cells_on_grid(L, {"HI": grid}, temperature=2e3)
    v = jnp.linspace(-100.0, 2100.0, 4401)
    taus, cols, crossings = {}, {}, {}
    for n_pt in (161, 321, 641, 5121):
        pos = np.zeros((1, n_pt, 3))
        pos[0, :, 0] = np.linspace(0.0, L * (1 - 1e-9), n_pt)
        pos[0, :, 1:] = 0.25
        a = np.exp(np.linspace(np.log(0.30), np.log(0.302), n_pt))[None, None]
        sb = SkewerBundle(spatial_points=jnp.asarray(pos), manual_scale_factors=jnp.asarray(a), a0=0.302, ICs_defined_at_index=-1)
        p = cell_pieces(cells, LYA, skewer_bundle=sb, deposition="voronoi_segments")
        cols[n_pt] = float(np.sum(np.asarray(p.number_density[0]) * np.asarray(p.length_m)))
        taus[n_pt] = np.asarray(compute_optical_depth(p, v, LYA, resolution_tolerance=None, profile_integration="midpoint"))[0, 0]
        crossings[n_pt] = np.asarray(compute_optical_depth(sb, v, LYA, cells, resolution_tolerance=None))[0, 0]
    e = [np.abs(taus[n] - taus[5121]).max() for n in (161, 321, 641)]
    assert e[0] > e[1] > e[2] and e[1] / e[2] > 3.0, f"second-order convergence, got {e}"
    scale = np.abs(crossings[5121]).max()
    for n in (161, 321, 641):
        assert np.abs(crossings[n] - crossings[5121]).max() <= 1e-6 * scale, "crossings: independent of the sampling"
    assert np.abs(taus[5121] - crossings[5121]).max() < e[2], "the midpoint sum converges to the integrated crossings"
    assert np.allclose(list(cols.values()), cols[5121], rtol=1e-12), "the column is exact at any spacing"


# ----------------------------------------------------------------------------------------------------
# fake_spectra's choices as options of the core, one at a time: the default is unchanged (bit for bit) and the
LYA_2 = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")
SI3 = LineBundle(["SiIII-1206"], ref_line_id="SiIII-1206")
BOX_FS, A, VELFAC = 20.0, 0.25, 77.0  # [cMpc], scale factor, aH [km/s per cMpc]
V_MAX = BOX_FS * VELFAC


def toy_gas(n_cells=120, seed=3, species=("HI",), log_n=(-15.0, -11.5), T=(3e3, 3e4)):
    """Random cells around the x axis of a periodic box: comoving densities spanning decades, as a skewer does."""
    r = np.random.default_rng(seed)
    pos = np.column_stack(
        [r.uniform(0, BOX_FS, n_cells), BOX_FS / 2 + r.normal(0, 0.25, n_cells), BOX_FS / 2 + r.normal(0, 0.25, n_cells)]
    )
    vol = r.uniform(0.3, 1.0, n_cells) ** 3
    per = {
        sp: dict(
            number_density=10 ** r.uniform(*log_n, n_cells),
            temperature=r.uniform(*T, n_cells),
            velocity=r.normal(0, 60.0, (n_cells, 3)),
        )
        for sp in species
    }
    return Cells(pos, vol, per, box=BOX_FS)


def toy_points(dv=0.25):
    x = np.linspace(0.0, BOX_FS, int(round(V_MAX / dv)) + 1)
    return np.stack([x, np.full_like(x, BOX_FS / 2), np.full_like(x, BOX_FS / 2)], -1)[None]


def frame():
    return SnapshotFrame(A, VELFAC, path_length=np.array([BOX_FS]))


def grid(nbins=400):
    dv = V_MAX / nbins
    return (np.arange(nbins) + 0.5) * dv, dv


def test_the_defaults_change_nothing():
    gas, pts, (v, _) = toy_gas(), toy_points(4.0), grid(200)
    p = cell_pieces(gas, LYA_2, points=pts, frame=frame(), a_data=A)
    assert p.cell is not None and p.cell.shape == p.scale_factor.shape
    t0 = np.asarray(compute_optical_depth(p, v, LYA_2, resolution_tolerance=None))
    t1 = np.asarray(
        compute_optical_depth(p, v, LYA_2, resolution_tolerance=None, b_constants="codata", pixel_average=False, tautail=None)
    )
    import dataclasses

    t2 = np.asarray(compute_optical_depth(dataclasses.replace(p, cell=None), v, LYA_2, resolution_tolerance=None))
    assert np.array_equal(t0, t1) and np.array_equal(t0, t2)
    for bad, msg in (
        (dict(b_constants="x"), "b_constants must be"),
        (dict(tautail=-1.0), "tautail must be"),
        (dict(tautail=1e-7, per_piece=True), "per_piece"),
    ):
        raises(ValueError, msg, compute_optical_depth, p, v, LYA_2, resolution_tolerance=None, **bad)
    raises(ValueError, "chord_weight applies", cell_pieces, gas, LYA_2, points=pts, frame=frame(), chord_weight=0.125)


def test_chord_points_of_a_sphere():
    """fake_spectra 2aebe44 (singleabs.h L100-L118; matched_v0): 7 interior points s_c + z_r (k/4 - 1), each of length
    2 z_r w; the column is 7/7 or 7/8."""
    gas = Cells(
        np.array([[3.0, 5.0 + 0.3, 5.0]]),
        np.array([0.5**3]),
        dict(HI=dict(number_density=np.array([2e-6]), temperature=np.array([1e4]), velocity=np.zeros((1, 3)))),
        box=10.0,
    )
    x = np.linspace(0.0, 10.0, 41)
    pts = np.stack([x, np.full_like(x, 5.0), np.full_like(x, 5.0)], -1)[None]
    z_r = np.sqrt(0.5**2 - 0.3**2)
    for w, frac in ((None, 1.0), (1 / 8, 7 / 8)):
        seg = tophat_chord_segments(pts, gas.positions, gas.size_cMpc, gas.box, chord_weight=w)
        live = seg.cell >= 0
        s = (x[None, :, None] + seg.offset)[live]
        assert seg.kind == "tophat_chords" and seg.weight == 3.0 / (4.0 * np.pi)
        np.testing.assert_allclose(np.sort(s), 3.0 + z_r * (np.arange(1, 8) / 4.0 - 1.0), rtol=1e-12)
        np.testing.assert_allclose(seg.length[live].sum(), frac * 2.0 * z_r, rtol=1e-12)
    raises(
        ValueError,
        "straight",
        tophat_chord_segments,
        pts + np.array([0, 0, 1.0]) * np.sin(x)[None, :, None],
        gas.positions,
        gas.size_cMpc,
        10.0,
    )


def test_chords_wrap_at_the_seam_and_a_short_path_drops_them():
    gas = Cells(
        np.array([[0.1, 5.0, 5.0]]),
        np.array([0.5**3]),
        dict(HI=dict(number_density=np.array([2e-6]), temperature=np.array([1e4]), velocity=np.zeros((1, 3)))),
        box=10.0,
    )
    x = np.linspace(0.0, 10.0, 41)
    pts = np.stack([x, np.full_like(x, 5.0), np.full_like(x, 5.0)], -1)[None]
    s = x[None, :, None] + tophat_chord_segments(pts, gas.positions, gas.size_cMpc, 10.0).offset
    live = tophat_chord_segments(pts, gas.positions, gas.size_cMpc, 10.0).cell >= 0
    np.testing.assert_allclose(np.sort(s[live]), 0.1 + 0.5 * (np.arange(1, 8) / 4.0 - 1.0), rtol=1e-12)  # beyond the first point
    short = np.stack([x[:21], np.full(21, 5.0), np.full(21, 5.0)], -1)[None]
    seg = tophat_chord_segments(short, gas.positions, gas.size_cMpc, 10.0)
    assert (seg.cell >= 0).sum() == 4  # only the points with s >= 0 of the sphere at s = 0.1


@float64_only
def test_chord_weight_is_seven_eighths_of_the_column():
    """fake_spectra 2aebe44 (matched_v0): its chord weight 1/8 keeps 7/8 of the column (fixed in bee01c8)."""
    gas, pts = toy_gas(), toy_points(4.0)
    v, _ = grid(200)
    full = cell_pieces(gas, LYA_2, points=pts, frame=frame(), a_data=A, deposition="tophat_chords")
    low = cell_pieces(gas, LYA_2, points=pts, frame=frame(), a_data=A, deposition="tophat_chords", chord_weight=1 / 8)
    np.testing.assert_allclose(np.asarray(low.length_m), 7 / 8 * np.asarray(full.length_m), rtol=1e-14)
    t_full = compute_optical_depth(full, v, LYA_2, resolution_tolerance=None, velocity_period=V_MAX)
    t_low = compute_optical_depth(low, v, LYA_2, resolution_tolerance=None, velocity_period=V_MAX)
    # linear in the amplitudes, up to the windows they select (the wing tolerance, 1e-9 of tau)
    with figures.curves(
        "τ with fake_spectra's chord weight 1/8", "7/8 of τ with the full chords", residual="relative", xlabel="v", ylabel="tau"
    ) as fig:
        fig.add(v, np.asarray(t_low)[0, 0], 7 / 8 * np.asarray(t_full)[0, 0], label="HI-LyA skewer 0")
        np.testing.assert_allclose(np.asarray(t_low), 7 / 8 * np.asarray(t_full), rtol=tol(1e-7, 2e-6), atol=1e-8)
    exact = cell_pieces(gas, LYA_2, points=pts, frame=frame(), a_data=A, deposition="tophat")
    col = lambda p: float((np.asarray(p.number_density[0]) * np.asarray(p.length_m)).sum())
    np.testing.assert_allclose(col(full), col(exact), rtol=1e-2)  # the same chords; the seam and the touch rule at most differ


# --------------------------------------------------------------------------- fake_spectra bee01c8's chords (PR 77)
def test_absorber_ngrid_follows_fake_spectra():
    """singleabs.h:absorber_ngrid (bee01c8; the cases of its test.cpp check_absorber_ngrid): max(NGRID, ceil(2 v_high /
    b)), doubled for the kernels with a sharp edge, capped at NGRID_MAX after doubling."""
    from skewerjax.core import crossings as cx

    ng = cx.absorber_ngrid
    assert (cx.NGRID, cx.NGRID_MAX) == (8, 256)
    # narrow particles take the minimum, doubled for the top hat and the Voronoi kernel
    assert ng(0.0, 2.0, "cubic") == ng(8.0, 2.0, "cubic") == ng(8.0, 2.0, "quintic") == 8
    assert ng(4.0, 2.0, "tophat") == ng(4.0, 2.0, "voronoi") == ng(0.0, 2.0, "tophat") == 16
    # wide ones resolve the thermal width: ceil(2 v_high / b), doubled for the sharp kernels
    assert ng(80.0, 2.0, "cubic") == ng(80.0, 2.0, "quintic") == 80 and ng(80.0, 2.0, "tophat") == ng(80.0, 2.0, "voronoi") == 160
    assert ng(80.1, 2.0, "cubic") == 81 and ng(80.1, 2.0, "tophat") == 162
    # very wide (or cold) ones are capped, to the same maximum for every kernel, after the doubling
    assert ng(1e4, 1e-10, "cubic") == ng(1e4, 1e-10, "tophat") == ng(200.0, 2.0, "tophat") == 256
    assert ng(1.0, 0.0, "tophat") == 256 and ng(0.0, 0.0, "tophat") == 16  # b = 0; 0 / 0 is the minimum (C's std::max)
    np.testing.assert_array_equal(ng(np.array([1.0, 20.0, 300.0]), 2.0, "tophat"), [16, 40, 256])
    raises(ValueError, "kernel must be", ng, 1.0, 1.0, "sph")
    # b of the rule: fake_spectra's btherm with the constants of the mode (H I at 1e4 K: 12.85 km/s)
    b = ab_.chord_b_kms(1e4, 1.00794, "fake_spectra_amu")
    np.testing.assert_allclose(b, np.sqrt(2 * 1.3806504e-16 * 1e4 / (1.00794 / 1.007276 * 1.67262178e-24)) / 1e5, rtol=1e-12)


@pytest.mark.parametrize("kernel", ["tophat", "voronoi"])
def test_a_trapezoid_chord_deposits_its_full_column(kernel):
    """bee01c8 (singleabs.h L130-L157): ngrid + 1 points i = 0..ngrid, spacing 2 v_high / ngrid, the two ends at half
    weight: the weights of a sharp-edged chord (top hat or Voronoi segment, weight 1 inside) sum to its whole length, for
    any ngrid of the rule; 2aebe44's 7 interior points held 7/8 of it."""
    from skewerjax.core import crossings as cx

    for v_high in (0.5, 3.0, 40.0, 900.0):  # [km/s], b = 4 km/s: ngrid 16 .. 256
        n = int(cx.absorber_ngrid(v_high, 4.0, kernel))
        idx, t, w = cx.trapezoid_points(np.array([n]))
        assert idx.size == n + 1 and np.isclose(w.sum(), 1.0, rtol=0, atol=1e-15)
        np.testing.assert_allclose(t, 2.0 * np.arange(n + 1) / n - 1.0, rtol=0, atol=1e-15)
        np.testing.assert_allclose(w[[0, -1]], 0.5 / n, rtol=1e-15) and np.testing.assert_allclose(w[1:-1], 1.0 / n, rtol=1e-15)
    # the chords of a sphere on a path: every point at s_c + z_r (2 i / ngrid - 1), the lengths summing to 2 z_r
    ch = cx.Chords(np.array([0, 1]), np.array([0, 0]), np.array([3.0, 7.0]), np.array([0.4, 0.25]))
    ngrid = np.array([16, 40])
    idx, s, ln = ch.points(ngrid=ngrid)
    np.testing.assert_allclose(np.bincount(idx, ln), 2.0 * ch.z, rtol=1e-14)
    np.testing.assert_allclose(s[idx == 1], 7.0 + 0.25 * (np.arange(41) / 20.0 - 1.0), rtol=1e-14)
    i7, _, l7 = ch.points(chord_weight=1 / 8)  # 2aebe44: 7/8 of the column (reproduced by matched_v0)
    np.testing.assert_allclose(np.bincount(i7, l7), 7 / 8 * 2.0 * ch.z, rtol=1e-14)
    raises(ValueError, "chord_weight applies", ch.points, 1 / 8, ngrid)


def test_trapezoid_deposition_keeps_the_column_of_every_species():
    """The gather route (``tophat_chord_segments`` with ``ngrid``): one sphere, two species of different thermal widths:
    each species' points (``SegmentComponents.tag``) at its own ngrid, each holding the whole column 2 z_r."""
    gas = Cells(
        np.array([[3.0, 5.0 + 0.3, 5.0]]),
        np.array([0.5**3]),
        dict(HI=dict(number_density=np.array([2e-6]), temperature=np.array([1e4]), velocity=np.zeros((1, 3)))),
        box=10.0,
    )
    x = np.linspace(0.0, 10.0, 41)
    pts = np.stack([x, np.full_like(x, 5.0), np.full_like(x, 5.0)], -1)[None]
    z_r = np.sqrt(0.5**2 - 0.3**2)
    seg = tophat_chord_segments(pts, gas.positions, gas.size_cMpc, gas.box, ngrid=lambda ch: [np.array([16]), np.array([40])])
    assert seg.tag is not None and seg.diagnostics["chord_quadrature"] == "trapezoid"
    for tag, n in ((0, 16), (1, 40)):
        mine = seg.mine(tag)
        assert mine.sum() == n + 1
        np.testing.assert_allclose(seg.length[mine].sum(), 2.0 * z_r, rtol=1e-12)
        s = (x[None, :, None] + seg.offset)[mine]
        np.testing.assert_allclose(np.sort(s), 3.0 + z_r * (2.0 * np.arange(n + 1) / n - 1.0), rtol=1e-12)
        np.testing.assert_allclose(seg.column_lengths(np.array([2e-6]), tag).sum(), seg.weight * 2e-6 * 2.0 * z_r, rtol=1e-12)
    raises(
        ValueError,
        "chord_weight applies",
        tophat_chord_segments,
        pts,
        gas.positions,
        gas.size_cMpc,
        10.0,
        chord_weight=0.125,
        ngrid=lambda ch: [np.array([16])],
    )


def test_a_trapezoid_chord_resolves_a_wide_particle():
    """test.cpp check_wide_absorber (bee01c8): a uniform particle convolved with a Gaussian is a difference of error
    functions; the trapezoid on absorber_ngrid points reproduces it within 1.25 % of the peak for particles up to 200
    km/s wide, where 2aebe44's 7 points split a wide particle into a comb of narrow lines."""
    from scipy.special import erf

    from skewerjax.core import crossings as cx

    bb = 2.4
    for v_high in 2.0 ** np.arange(0, 8):
        peak = bb * np.sqrt(np.pi) * erf(v_high / bb)
        v = np.arange(0.0, v_high + 3 * bb, 0.1 * bb)
        exact = bb * np.sqrt(np.pi) / 2 * (erf((v_high - v) / bb) + erf((v_high + v) / bb))
        n = int(cx.absorber_ngrid(v_high, bb, "tophat"))
        _, t, w = cx.trapezoid_points(np.array([n]))
        tau = (2 * v_high * w[None, :] * np.exp(-((((v_high * t)[None, :] - v[:, None]) / bb) ** 2))).sum(1)
        assert np.abs(tau - exact).max() < 0.0125 * peak, v_high
        k = np.arange(1, 8) / 4.0 - 1.0  # 2aebe44, with the whole column (1/7)
        old = (2 * v_high / 7 * np.exp(-((((v_high * k)[None, :] - v[:, None]) / bb) ** 2))).sum(1)
        if v_high >= 32:
            assert np.abs(old - exact).max() > 0.1 * peak


def _chord_setup(species=("HI", "SiIII")):
    from skewerjax.core import crossings as cx

    gas = toy_gas(n_cells=80, species=species)
    for sp in species[1:]:  # one gas: the velocity of the cells, shared by every species (as in a snapshot)
        gas.species[sp]["velocity"] = gas.species[species[0]]["velocity"]
    paths = cx.paths_from_points(toy_points(4.0), BOX_FS)
    return gas, paths, cx.straight_chords(paths, np.asarray(gas.positions), np.asarray(gas.size_cMpc))


LYA_SI3 = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
CHORD_TAU = dict(a_eff=A, b_constants="fake_spectra_amu", hubble_flow="linear", aH_ref=VELFAC)


@float64_only
@pytest.mark.parametrize("quadrature", ["trapezoid", "interior"])
def test_chord_routes_agree(quadrature):
    """The chords of each quadrature give one tau on every route: the per-cell kernel generating the points on the
    device (compact) = the points on the host (``expand_chords``, ``compact=False``) = the windowed engine (which expands
    them), and the gather route (``cell_pieces``, tagged pieces for the trapezoid) to the float32 rounding of its pieces."""
    from skewerjax.core.optical_depth import _engine

    gas, paths, ch = _chord_setup()
    v, _ = grid(400)
    vv = np.broadcast_to(v, (2, v.size))
    cw = None if quadrature == "trapezoid" else 1 / 8
    args = (ch, gas, LYA_SI3, frame(), paths.direction, paths.length, BOX_FS)
    kw = dict(chord_weight=cw, chord_quadrature=quadrature, **CHORD_TAU)
    comp, host = ab_.chord_contributions(*args, **kw), ab_.chord_contributions(*args, compact=False, **kw)
    if quadrature == "trapezoid":
        assert comp[0].ngrid.min() >= 16 and comp[1].ngrid.max() > comp[0].ngrid.max()  # Si: narrower, more points
        np.testing.assert_array_equal(comp[0].chord_points(), comp[0].ngrid + 1)
    else:
        assert comp[0].ngrid is None and np.all(comp[0].chord_points() == 7)
    for j in range(2):
        np.testing.assert_allclose(comp[j].amp.sum(), host[j].amp.sum(), rtol=1e-13)  # the same column
    P = np.full(1, V_MAX)

    def run(c, tautails, pixel_average):
        return np.asarray(
            _engine(c, vv, 1, LYA_SI3, P, "midpoint", "linear", "harris", None, np.float64, None, tautails, pixel_average)[0]
        )

    for tautails, pa in (([1e-7, 1e-10], True), ([None, None], False)):
        t_c, t_h = run(comp, tautails, pa), run(host, tautails, pa)
        np.testing.assert_allclose(t_c, t_h, rtol=1e-10, atol=1e-12 * t_h.max())
    dep = dict(chord_quadrature="trapezoid") if quadrature == "trapezoid" else dict(chord_weight=cw)
    pcs = cell_pieces(
        gas,
        LYA_SI3,
        points=toy_points(4.0),
        frame=frame(),
        a_data=A,
        deposition="tophat_chords",
        b_constants="fake_spectra_amu",
        **dep,
    )
    t_g = np.asarray(
        compute_optical_depth(
            pcs,
            v,
            LYA_SI3,
            velocity_period=V_MAX,
            profile_integration="midpoint",
            detuning="linear",
            pixel_average=True,
            tautail=1e-7,
            tautail_metals=1e-10,
            resolution_tolerance=None,
            dtype="float64",
            **CHORD_TAU,
        )
    )[:, 0]
    t_c = run(comp, [1e-7, 1e-10], True)[:, 0]
    np.testing.assert_allclose(t_g, t_c, rtol=0, atol=3e-5 * t_c.max())  # float32 pieces (docs/precision.md)
    raises(ValueError, "chord_weight applies", ab_.chord_contributions, *args, chord_weight=1 / 8, chord_quadrature="trapezoid")
    raises(ValueError, "chord_quadrature must be", ab_.chord_contributions, *args, chord_quadrature="gauss")


@float64_only
def test_metal_lines_stop_at_tautail_metals():
    """bee01c8 (spectra.py L733-L737): the early stop of a metal line (mass > 4.5) is tautail / 1000 = 1e-10, H I keeps
    1e-7; 2aebe44 used 1e-7 for every line (tautail_metals None)."""
    from skewerjax.core.optical_depth import line_tautails

    assert line_tautails(LYA_SI3, 1e-7, 1e-10) == [1e-7, 1e-10]
    assert line_tautails(LYA_SI3, 1e-7) == [1e-7, 1e-7] and line_tautails(LYA_SI3, None) == [None, None]
    assert line_tautails(LineBundle(["HeII-304"], ref_line_id="HeII-304"), 1e-7, 1e-10) == [1e-7]  # He: 4.0 < 4.5
    raises(ValueError, "tautail_metals must be", line_tautails, LYA_SI3, None, 1e-10)
    gas = toy_gas(n_cells=60, species=("HI", "SiIII"), log_n=(-17.0, -13.0))
    p = cell_pieces(gas, LYA_SI3, points=toy_points(4.0), frame=frame(), a_data=A, deposition="tophat_chords", chord_weight=1 / 8)
    v, _ = grid(300)
    kw = dict(velocity_period=V_MAX, resolution_tolerance=None, dtype="float64")
    new = np.asarray(compute_optical_depth(p, v, LYA_SI3, tautail=1e-7, tautail_metals=1e-10, **kw))
    old = np.asarray(compute_optical_depth(p, v, LYA_SI3, tautail=1e-7, **kw))
    all10 = np.asarray(compute_optical_depth(p, v, LYA_SI3, tautail=1e-10, **kw))
    np.testing.assert_array_equal(new[0], old[0])  # H I: 1e-7
    np.testing.assert_array_equal(new[1], all10[1])  # Si III: 1e-10
    assert np.abs(new[1] - old[1]).max() > 0.0  # the smaller threshold keeps more of the weak wings


def test_density_per_pixel_is_the_column_over_the_physical_pixel():
    gas = toy_gas()
    _, parts = cell_pieces(gas, LYA_2, points=toy_points(4.0), frame=frame(), a_data=A, deposition="tophat", return_parts=True)
    ab = parts["absorbers"]["HI"]
    n = density_per_pixel(ab, BOX_FS, 200)
    np.testing.assert_allclose(n, column_per_pixel(ab, BOX_FS, 200) / (BOX_FS / 200 * A * phys.Mpc_to_cm), rtol=1e-14)
    # the volume-weighted mean physical density along the path: sum n_com l / a^3 over the path length
    expected = (ab.n * ab.length).sum() / A**3 / BOX_FS
    np.testing.assert_allclose(n.mean(), expected, rtol=1e-12)


def test_b_constants():
    """absorption.cpp L158: b^2 = 2 k T / (A m_p) with its constants, a factor of T inside the profile only."""
    ratio = (1.3806504e-16 / 1.67262178e-24) / (phys.kB_erg_per_K * phys.g_to_amu)
    np.testing.assert_allclose(B2_RATIOS["fake_spectra"], ratio, rtol=1e-15)
    assert 0.9927 < ratio < 0.9929
    # bee01c8 (line_data.py): the masses A / 1.007276 in units of m_p, i.e. A m_u to 5e-7 (2aebe44's m_p: matched_v0)
    np.testing.assert_allclose(B2_RATIOS["fake_spectra_amu"], ratio * 1.007276, rtol=1e-15)
    assert abs(B2_RATIOS["fake_spectra_amu"] - 1.0) < 1e-6
    gas, (v, _) = toy_gas(), grid(200)
    p = cell_pieces(gas, LYA_2, points=toy_points(4.0), frame=frame(), a_data=A)
    import dataclasses

    scaled = dataclasses.replace(p, temperature=p.temperature * ratio)
    # the same sums up to the rounding of T x ratio (in float64 on the host, or in the policy's dtype in the pieces) and the
    # windows it selects (the wing tolerance, 1e-9 of tau)
    np.testing.assert_allclose(
        np.asarray(compute_optical_depth(p, v, LYA_2, b_constants="fake_spectra", resolution_tolerance=None)),
        np.asarray(compute_optical_depth(scaled, v, LYA_2, resolution_tolerance=None)),
        rtol=tol(1e-7, 2e-6),
        atol=1e-8,
    )


def _pixel_rule_of_fake_spectra(b, dv):
    """singleabs.h L139-L154: the sub-pixel points of one absorber, as written there."""
    if dv < b / 2.0:
        return np.array([0.0]), np.array([1.0])
    npoints = int(2 * np.ceil(dv / (b / 2.0) / 2) + 1.0)
    w = np.ones(npoints)
    w[[0, -1]] = 0.5
    return np.linspace(-dv / 2, dv / 2, npoints), w / (npoints - 1)


@float64_only
def test_pixel_average_reproduces_the_trapezoid():
    """Si III (b ~ 2.4 km/s at 1e4 K) on 1.5 and 8 km/s pixels: each cell on its own number of points, against one
    compute_optical_depth per cell at those points."""
    gas = toy_gas(n_cells=40, species=("SiIII",), T=(5e2, 2e4), log_n=(-13.5, -11.5))
    p = cell_pieces(gas, SI3, points=toy_points(2.0), frame=frame(), a_data=A)
    for nbins in (1026, 192):
        v, dv = grid(nbins)
        got = np.asarray(compute_optical_depth(p, v, SI3, pixel_average=True, velocity_period=V_MAX, resolution_tolerance=None))[
            0, 0
        ]
        T = np.asarray(p.temperature[0, 0])
        m = float(np.asarray(SI3.mass_amu)[0])
        expected = np.zeros(nbins)
        for i in np.nonzero(np.asarray(p.length_m[0]) > 0)[0]:
            off, w = _pixel_rule_of_fake_spectra(np.sqrt(2.0 * phys.kB * T[i] / m) / 1e3, dv)
            one = p.skewers(np.array([0]))
            import dataclasses

            mask = np.zeros(p.scale_factor.shape[1])
            mask[i] = 1.0
            one = dataclasses.replace(one, number_density=one.number_density * mask, cell=None)
            t = np.asarray(
                compute_optical_depth(one, (v[:, None] + off).ravel(), SI3, velocity_period=V_MAX, resolution_tolerance=None)
            )
            expected += (t[0, 0].reshape(nbins, off.size) * w).sum(-1)
        with figures.curves(
            f"Si III τ averaged over {dv:.1f} km/s pixels",
            "fake_spectra's trapezoid, cell by cell",
            name=f"{nbins}_pixels",
            xlabel="v",
            ylabel="tau",
        ) as fig:
            fig.add(v, got, expected, label="SiIII-1206")
            np.testing.assert_allclose(got, expected, rtol=tol(1e-9, 2e-6), atol=tol(1e-8, 1e-7))  # the windows' wing tolerance
        if nbins == 1026:  # dv = 1.5 km/s: narrow cells only; the wider ones stay at the centre
            centre = np.asarray(compute_optical_depth(p, v, SI3, velocity_period=V_MAX, resolution_tolerance=None))[0, 0]
            assert np.abs(got - centre).max() > 0.0


def _walk_of_fake_spectra(tau_cell, zmax, tautail):
    """absorption.cpp L253-L281 for one cell, as written there (periodic indices, half a box each way)."""
    nbins = tau_cell.size
    out = np.zeros(nbins)
    for z in range(zmax, zmax + nbins // 2):
        out[z % nbins] += tau_cell[z % nbins]
        if tau_cell[z % nbins] < tautail:
            break
    for z in range(zmax - 1, zmax - nbins // 2 - 1, -1):
        out[z % nbins] += tau_cell[z % nbins]
        if tau_cell[z % nbins] < tautail:
            break
    return out


@pytest.mark.parametrize("tautail", [1e-7, 1e-3])
@float64_only
def test_tautail_reproduces_the_walk(tautail):
    gas = toy_gas(n_cells=60)
    p, parts = cell_pieces(
        gas,
        LYA_2,
        points=toy_points(4.0),
        frame=frame(),
        a_data=A,
        deposition="tophat_chords",
        chord_weight=1 / 8,
        return_parts=True,
    )
    v, dv = grid(300)
    got = np.asarray(compute_optical_depth(p, v, LYA_2, tautail=tautail, velocity_period=V_MAX, resolution_tolerance=None))[0, 0]
    pp = np.asarray(compute_optical_depth(p, v, LYA_2, per_piece=True, velocity_period=V_MAX, resolution_tolerance=None))[0, 0]
    cell = np.asarray(p.cell[0])
    live = cell >= 0
    expected = np.zeros(v.size)
    for c in np.unique(cell[live]):
        m = cell == c
        s_c = np.asarray(parts["cells"].positions)[c, 0]
        vel = VELFAC * s_c + np.asarray(parts["cells"].species["HI"]["velocity"])[c, 0]
        expected += _walk_of_fake_spectra(pp[m].sum(0), int(np.floor(vel / dv)), tautail)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-13)
    full = pp.sum(0)
    assert np.abs(got - full).max() > 0.0 and np.all(got <= full * (1 + 1e-12))  # only wings are cut


@float64_only
def test_tautail_needs_the_cells_and_a_grid_over_the_period():
    import dataclasses

    gas, (v, _) = toy_gas(n_cells=30), grid(100)
    p = cell_pieces(gas, LYA_2, points=toy_points(8.0), frame=frame(), a_data=A)
    raises(
        ValueError,
        "Pieces.cell",
        compute_optical_depth,
        dataclasses.replace(p, cell=None),
        v,
        LYA_2,
        tautail=1e-7,
        resolution_tolerance=None,
    )
    raises(
        ValueError,
        "its span",
        compute_optical_depth,
        p,
        v,
        LYA_2,
        tautail=1e-7,
        velocity_period=2 * V_MAX,
        resolution_tolerance=None,
    )
    raises(ValueError, "uniform", compute_optical_depth, p, v**1.01, LYA_2, tautail=1e-7, resolution_tolerance=None)
    # without a period the walk stops at the ends of the grid, and with a threshold of 0+ it keeps every pixel
    # (the per-cell route against the windowed engine: equal up to the wing tolerance, 1e-9 of tau, and float32 rounding)
    t = np.asarray(compute_optical_depth(p, v, LYA_2, tautail=1e-300, resolution_tolerance=None))
    np.testing.assert_allclose(
        t, np.asarray(compute_optical_depth(p, v, LYA_2, resolution_tolerance=None)), rtol=tol(1e-9, 2e-6), atol=1e-8
    )
    # no pixel average and no threshold reachable: the per-cell route equals the sum over pieces, whatever the deposition
    tp = np.asarray(compute_optical_depth(p, v, LYA_2, tautail=1e-300, velocity_period=V_MAX, resolution_tolerance=None))
    np.testing.assert_allclose(
        tp,
        np.asarray(compute_optical_depth(p, v, LYA_2, velocity_period=V_MAX, resolution_tolerance=None)),
        rtol=tol(1e-9, 2e-6),
        atol=1e-8,
    )
    _, info = compute_optical_depth(p, v, LYA_2, tautail=1e-7, velocity_period=V_MAX, resolution_tolerance=None, return_info=True)
    assert info["n_v"] == v.size and info["timings"]["tau"] > 0.0
