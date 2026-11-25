"""The foundations: the precision policy and the devices, the import graph, constants and lines, cosmology, skewers and
their lattices, the gas-cell container, the spectral frames, the input checks and the diagnostics."""

import ast
import io
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import constants as sc

import skewerjax
import skewerjax.config as cfg
from skewerjax.core import (
    LINES,
    Cells,
    Cosmology,
    LineBundle,
    Pieces,
    SkewerBundle,
    axis_aligned_skewer_points,
    cell_pieces,
    cells_from_values,
    cells_on_grid,
    check_skewers,
    compute_optical_depth,
    enable_logging,
    get_line,
    get_mass_amu,
    grid_points,
    grid_segments,
    grid_skewer_points,
    hubble_velocity,
    lattice_columns,
    lattice_points,
    line_elements,
    path_geometry,
    phys,
    plane_points,
    select_cells,
    velocities_in_line_frames,
    velocity_span,
    voronoi_segments,
    voronoi_volumes,
    wrap_to_ref_line,
)
from skewerjax.core import selection as sel
from skewerjax.simulations import ToyBoxes

import diagnostic_figures as figures
from helpers import float64_only, raises, tol, uniform_skewer
from helpers import raises as _raises


# ----------------------------------------------------------------------------------------------------
# The precision policy and the device helpers (``skewerjax.config``; docs/precision.md)
def test_policy_and_context():
    old = cfg.get_precision()
    try:
        cfg.set_precision("float32")
        assert cfg.real_dtype() == np.float32 and cfg.eps() == np.finfo(np.float32).eps
        assert cfg.device_array(np.ones(3)).dtype == jnp.float32 and cfg.device_array(np.arange(3)).dtype.kind == "i"
        with cfg.precision("float64"):
            assert cfg.real_dtype() == np.float64 and jax.config.jax_enable_x64
            assert cfg.device_array(np.ones(3)).dtype == jnp.float64
        assert cfg.get_precision() == "float32"
        raises(ValueError, "precision must be one of", cfg.set_precision, "float16")
    finally:
        cfg.set_precision(old)


def test_tau_follows_the_policy_and_the_host_geometry_does_not():
    """tau is returned in the policy's dtype, the pieces' Hubble velocities and the bundle's host copies are float64, and
    float32 agrees with float64 within the float32 floor of the velocity coordinate (docs/precision.md)."""
    lya = LineBundle(["HI-LyA"])
    v = np.linspace(0.0, 120.0, 241)
    out = {}
    for p in ("float32", "float64"):
        with cfg.precision(p):
            sb, cells, _, _ = uniform_skewer()
            assert sb.host["scale_factors"].dtype == np.float64 and sb.scale_factors.dtype == cfg.real_dtype()
            pieces = cell_pieces(cells, lya, skewer_bundle=sb)
            assert pieces.hubble_kms is not None and pieces.temperature.dtype == cfg.real_dtype()
            tau = compute_optical_depth(pieces, v, lya, resolution_tolerance=None)
            assert tau.dtype == cfg.real_dtype()
            out[p] = np.asarray(tau, dtype=np.float64)
    scale = out["float64"].max()
    assert np.max(np.abs(out["float32"] - out["float64"])) <= 1e-4 * scale


def test_configure_devices_before_jax():
    """``configure_devices`` must run before JAX is imported (here it already is) and sets the host device count."""
    raises(RuntimeError, "before the first import of jax", cfg.configure_devices, 4)
    code = (
        "import skewerjax.config as c; c.configure_devices(n_cpu_devices=3, platforms='cpu'); "
        "import jax; print(len(c.devices('cpu')), len(c.devices('gpu')))"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("XLA_FLAGS", "JAX_PLATFORMS")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout.split()
    assert out == ["3", "0"]


# ----------------------------------------------------------------------------------------------------
# Constants and atomic data (notebook 01): ``phys`` against CODATA (``scipy.constants``; to 1e-8, CODATA 2018 vs
def test_constants_against_codata():
    close = lambda a, b, rtol: np.isclose(a, b, rtol=rtol, atol=0)
    assert phys.c == sc.c and phys.c_kms == sc.c / 1e3
    assert close(phys.qe, sc.e, 1e-8) and close(phys.me, sc.m_e, 1e-7) and close(phys.epsilon_0, sc.epsilon_0, 1e-8)
    assert close(phys.mp, 1e3 * sc.m_p, 1e-8) and close(phys.kB_erg_per_K, 1e7 * sc.k, 1e-12)
    assert close(phys.kB, sc.k / sc.atomic_mass, 1e-8)  # k_B / m_u [m^2 s^-2 K^-1]
    assert close(1.0 / phys.g_to_amu, 1e3 * sc.atomic_mass, 1e-8)
    assert close(phys.Mpc_to_m, 1e6 * sc.parsec, 1e-6) and close(phys.Gpc_to_m, 1e3 * phys.Mpc_to_m, 1e-15)
    assert phys.Gyr_to_s == 365 * 86400 * 1e9
    assert close(phys.H0, phys.H0_km_s_mpc * 1e3 / phys.Mpc_to_m * phys.Gyr_to_s, 1e-12)  # [1/Gyr]
    assert close(phys.H0_over_c, phys.H0_km_s_mpc / phys.c_kms, 1e-12)  # [1/Mpc]
    assert close(phys.cross_section_prefactor, 0.026540e-9, 1e-4)  # pi e^2 / (m_e c) = 0.02654 cm^2 Hz, per ns


def test_line_table_and_bundle():
    lya = get_line("HI-LyA")
    assert (lya.species, lya.lambda0_A, lya.f_osc) == ("HI", 1215.6701, 0.4164) and lya.A21_GHz == lya.A21_Hz * 1e-9
    assert all(l.id == k for k, l in LINES.items())
    with pytest.raises(KeyError, match="Unknown line"):
        get_line("HI-LyQ")
    with pytest.raises(ValueError):
        LineBundle(["HI-LyA", "nope"])
    ids = ["HI-LyA", "SiIII-1206", "CIV-1548", "CIV-1551"]
    lb = LineBundle(ids, ref_line_id="SiIII-1206")
    assert lb.n_lines == 4 and lb.species_keys == ["HI", "SiIII", "CIV"] and lb.n_species == 3
    assert lb.indices_for_species("CIV") == [2, 3] and [l.id for l in lb.lines_for_species("CIV")] == ids[2:]
    assert lb.ref_index() == 1 and LineBundle(["HI-LyA"], ref_line_id="SiIII-1206").ref_index() is None
    lam = np.array([LINES[i].lambda0_A for i in ids])
    np.testing.assert_array_equal(np.asarray(lb.lambda0_A), lam)
    np.testing.assert_array_equal(np.asarray(lb.f_osc), [LINES[i].f_osc for i in ids])
    np.testing.assert_array_equal(np.asarray(lb.mass_amu), [LINES[i].mass_amu for i in ids])
    dv = phys.c_kms * np.log(LINES["SiIII-1206"].lambda0_A / lam)
    np.testing.assert_allclose(np.asarray(lb.delta_v), dv, rtol=1e-14)
    assert lb.delta_v[1] == 0.0 and np.isclose(lb.delta_v_for_line("HI-LyA"), dv[0], rtol=1e-14)
    with pytest.raises(KeyError):
        lb.delta_v_for_line("HI-LyB")
    out = jax.jit(lambda b: b.delta_v)(lb)  # a pytree through jit
    np.testing.assert_allclose(np.asarray(out), dv, rtol=1e-14)


def test_atomic_masses():
    m = get_mass_amu(["h", "Si", "C"])  # case-insensitive
    assert m == {"H": 1.00794, "Si": 28.0855, "C": 12.011}
    with pytest.raises(KeyError):
        get_mass_amu(["Xx"])


# ----------------------------------------------------------------------------------------------------
# a(x) along a photon path (``core.Cosmology.solve_a_of_x``): the diffrax solution against the closed forms of
H = phys.H0_over_c  # [1/Mpc]
PURE = Cosmology(
    H0=jnp.full(3, phys.H0),
    Omega_r_0=jnp.array([1.0, 0.0, 0.0]),
    Omega_m_0=jnp.array([0.0, 1.0, 0.0]),
    Omega_k_0=jnp.zeros(3),
    Omega_lambda_0=jnp.array([0.0, 0.0, 1.0]),
)
EXACT = {
    "radiation": lambda x: 1.0 + H * x,
    "matter": lambda x: (1.0 + 0.5 * H * x) ** 2,
    "Lambda": lambda x: 1.0 / (1.0 - H * x),
}
X_FORWARD = np.linspace(0.0, 0.8 / H, 1000)  # towards the future (a grows)
X_BACKWARD = np.linspace(0.0, -0.8 / H, 1000)  # towards the past


@pytest.mark.parametrize("tolerances", ["default", "tight"])
def test_pure_backgrounds_match_the_closed_forms(tolerances):
    kw, tol = ({}, 2e-3) if tolerances == "default" else (dict(rtol=1e-10, atol=1e-12), 1e-8)
    fig = figures.curves(
        f"a(x) of pure backgrounds, {tolerances} ODE tolerances",
        "the closed form",
        residual="ratio",
        tol=tol,
        xlabel="comoving distance x along the path [cMpc]",
        ylabel="scale factor a",
    )
    with fig:
        for x in (X_FORWARD, X_BACKWARD):
            a = np.asarray(PURE.solve_a_of_x(jnp.ones(3), jnp.asarray(x), **kw))
            for i, name in enumerate(EXACT):
                fig.add(x, a[i], EXACT[name](x), label=f"{name}, {'future' if x[-1] > 0 else 'past'}")
                assert np.max(np.abs(a[i] / EXACT[name](x) - 1)) <= tol, (name, x[-1], tolerances)


def test_planck_background_is_monotonic_and_bracketed():
    planck = Cosmology(H0=phys.H0, Omega_r_0=9.1436e-5, Omega_m_0=0.3089, Omega_k_0=0.0, Omega_lambda_0=0.6911)
    a = np.asarray(planck.solve_a_of_x(jnp.ones(1), jnp.asarray(X_BACKWARD)))[0]
    assert np.sum(np.diff(a) > 0) == 0 and np.sum(a < EXACT["matter"](X_BACKWARD) - 1e-6) == 0


def test_densities_must_sum_to_one():
    with pytest.raises(ValueError):
        Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=0.5, Omega_k_0=0.0, Omega_lambda_0=0.4)


def test_sound_horizon_at_the_drag_epoch():
    """``sound_horizon_drag``: the fit of Aubourg et al. 2015 (eq. 16), r_d = 55.154 exp[-72.3 (omega_nu + 0.0006)^2] /
    (omega_cb^0.25351 omega_b^0.12807) Mpc; for the cosmology of IllustrisTNG (Planck 2015) r_d = 147.30 Mpc; vectorised,
    and smaller for more matter, more baryons or massive neutrinos."""
    from skewerjax.core import sound_horizon_drag
    from skewerjax.simulations import TNG_COSMOLOGY as C

    h2 = C["h"] ** 2
    wb, wcb = C["Omega_b"] * h2, C["Omega_m"] * h2
    rd = float(sound_horizon_drag(wb, wcb))
    assert rd == pytest.approx(55.154 * np.exp(-72.3 * 0.0006**2) / (wcb**0.25351 * wb**0.12807), rel=1e-14)
    assert rd == pytest.approx(147.30, abs=0.01)
    r = np.asarray(sound_horizon_drag(np.array([wb, wb, 1.1 * wb]), np.array([wcb, 1.1 * wcb, wcb])))
    assert r[1] < r[0] and r[2] < r[0] and r[0] == pytest.approx(rd)
    assert float(sound_horizon_drag(wb, wcb, 0.0006)) < rd, "massive neutrinos lower r_d"


# ----------------------------------------------------------------------------------------------------
# Skewers (notebook 03): the geometry of curved paths that cross the periodic faces (unwrapped points), the scale
BOX = 20.0
EDS = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=1.0, Omega_k_0=0.0, Omega_lambda_0=0.0)


def helix(n=400, turns=1.5, r=3.0, length=45.0):
    """(1, n, 3) a helix along (1, 0.6, 0.4) that leaves the box [0, 20)^3 through two faces, unwrapped; exact length."""
    t = np.linspace(0.0, 1.0, n)
    axis = np.array([1.0, 0.6, 0.4]) / np.linalg.norm([1.0, 0.6, 0.4])
    e1 = np.cross(axis, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    ph = 2 * np.pi * turns * t
    pts = np.array([12.0, 15.0, 9.0]) + length * t[:, None] * axis + r * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
    return pts[None], np.hypot(length, 2 * np.pi * turns * r)


@float64_only
def test_curved_path_geometry_across_the_faces():
    pts, L_exact = helix()
    assert pts.max() > BOX  # leaves the box: the points stay unwrapped
    g = path_geometry(jnp.asarray(pts))
    s, w, t = np.asarray(g["s"])[0], np.asarray(g["line_elements"])[0], np.asarray(g["tangents"])[0]
    np.testing.assert_allclose(w.sum(), s[-1], rtol=1e-13)  # the dual segments tile the path
    assert abs(s[-1] / L_exact - 1) < 1e-4  # polyline -> arc length at second order
    np.testing.assert_allclose(np.linalg.norm(t, axis=-1), 1.0, rtol=1e-13)
    lo, hi = np.asarray(g["mid_lo"])[0], np.asarray(g["mid_hi"])[0]
    half = np.linalg.norm(pts[0] - lo, axis=-1) + np.linalg.norm(hi - pts[0], axis=-1)
    np.testing.assert_allclose(half, w, rtol=1e-12)  # w_i = |x_i - m_i-| + |m_i+ - x_i|
    np.testing.assert_allclose(lo[0], pts[0, 0])
    np.testing.assert_allclose(hi[-1], pts[0, -1])  # = x at the ends
    g2 = path_geometry(jnp.asarray(pts + BOX * np.array([1, -2, 0])))  # a periodic image: the same geometry
    np.testing.assert_allclose(np.asarray(g2["s"])[0], s, rtol=1e-12, atol=1e-12)
    sb = SkewerBundle(spatial_points=jnp.asarray(pts), a0=0.25, cosmologies=EDS)
    np.testing.assert_allclose(np.asarray(sb.line_elements), np.asarray(line_elements(jnp.asarray(pts))), rtol=1e-15)
    np.testing.assert_allclose(np.asarray(sb.path_lengths)[0], s, rtol=1e-15)
    np.testing.assert_allclose(np.asarray(sb.segment_midpoints[1])[0], hi, rtol=1e-15)


@float64_only
def test_scale_factors_match_einstein_de_sitter():
    """EdS: da/dx = (H0 / c) a^(1/2), so sqrt(a) = sqrt(a0) -/+ (H0 / 2c) d at path distance d from the IC point
    (towards the past for absorption, the future for emission), for each IC convention."""
    for ic, kind in ((-1, "absorption"), (0, "absorption"), (0, "emission")):
        _check_eds(ic, kind)


def _check_eds(ic, kind):
    pts, _ = helix(n=200)
    a0 = 0.25
    sb = SkewerBundle(
        spatial_points=jnp.asarray(pts), a0=a0, ICs_defined_at_index=ic, ICs_at_emission_or_absorption=kind, cosmologies=EDS
    )
    s = np.asarray(sb.path_lengths)[0]
    d = s[-1] - s if ic == -1 else s
    sign = -1.0 if kind == "absorption" else 1.0
    exact = (np.sqrt(a0) + sign * 0.5 * phys.H0_over_c * d) ** 2
    a = np.asarray(sb.scale_factors)[0, 0]
    with figures.curves(
        f"a(s) along a helix in Einstein-de Sitter (IC at index {ic}, {kind})",
        "the closed form",
        name=f"ic{ic}_{kind}",
        residual="ratio",
        tol=1e-6,
        xlabel="s",
        ylabel="scale factor a",
    ) as fig:
        fig.add(s, a, exact, label="a(s)")
        np.testing.assert_allclose(a, exact, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(sb.quadri_vectors)[0, 0, :, 0], a, rtol=0)
    np.testing.assert_allclose(np.asarray(sb.quadri_vectors)[0, 0, :, 1:], pts[0], rtol=0)
    # the photon travels towards the observer (absorption: away from the IC point's past), along the path or against it
    t = np.asarray(path_geometry(jnp.asarray(pts))["tangents"])[0]
    cos = np.sum(np.asarray(sb.los_directions)[0] * t, -1)
    toward_end = (ic == -1) == (kind == "absorption")
    assert np.all(cos > 0.99) if toward_end else np.all(cos < -0.99)


@float64_only
def test_bundle_inputs():
    pts, _ = helix(n=50)
    a = jnp.full((1, 1, 50), 0.3)
    sb = SkewerBundle(spatial_points=jnp.asarray(pts), manual_scale_factors=a)
    assert np.array_equal(np.asarray(sb.scale_factors), np.asarray(a)) and sb.N_sk == 1 and sb.N_ppsk == 50
    with pytest.raises(ValueError):
        SkewerBundle(spatial_points=jnp.asarray(pts))  # no cosmology, no a(x)
    with pytest.raises(ValueError):
        SkewerBundle(spatial_points=jnp.asarray(pts[0]), cosmologies=EDS)  # (N, 3): no skewer axis
    with pytest.raises(ValueError):
        SkewerBundle(spatial_points=jnp.asarray(pts), ICs_defined_at_index=1, cosmologies=EDS)
    with pytest.raises(ValueError):
        SkewerBundle(spatial_points=jnp.asarray(pts), los_directions=2 * jnp.ones((1, 50, 3)), cosmologies=EDS)


def test_point_layouts():
    cofm = np.array([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [1.0, 2.0, 9.0]])
    p = axis_aligned_skewer_points(cofm, [1, 2, 3], BOX, 0.3)
    n = int(round(BOX / 0.3))
    assert p.shape == (3, n + 1, 3)
    for k, ax in enumerate((0, 1, 2)):
        np.testing.assert_allclose(np.diff(p[k, :, ax]), BOX / n, rtol=1e-12)  # spacing that divides the box
        np.testing.assert_allclose(np.mod(p[k, -1] - p[k, 0], BOX) % BOX, 0.0, atol=1e-12)  # first = last, periodically
        other = [i for i in range(3) if i != ax]
        assert np.all(p[k, :, other] == cofm[k, other][:, None])
    q = np.asarray(plane_points(BOX, "y", 5.0, 4, 6))
    assert q.shape == (4, 6, 3) and np.all(q[..., 1] == 5.0) and q[..., 2].max() == BOX
    gpts = np.asarray(grid_skewer_points(BOX, 4, 9, direction="x"))
    assert gpts.shape == (4, 4, 9, 3)
    np.testing.assert_allclose(np.unique(gpts[..., 1]), (np.arange(4) + 0.5) * BOX / 4, rtol=1e-6)  # cell centres
    np.testing.assert_allclose(gpts[0, 0, :, 0], np.linspace(0, BOX, 9), rtol=1e-6)


# ----------------------------------------------------------------------------------------------------
# The lattice of skewers through a periodic box (``skewerjax.core.skewers``): the columns (every stride-th, through the cell
BOXES = ToyBoxes(box_cMpc=8.0, n_cells=16, n_real=3, bao_ratio=1e-3)
STRIDE, P, N_PIX = (4, 4), 80, 64


def _bundle(cols, p=P, boxes=BOXES):
    pts = lattice_points(cols, boxes.dx, boxes.box_cMpc, boxes.n_cells, p)
    return SkewerBundle(
        spatial_points=jnp.asarray(pts), cosmologies=boxes.cosmology(), a0=1 / (1 + boxes.z), x0=0.0, ICs_defined_at_index=0
    )


@float64_only
def test_columns_points_and_frame():
    cols = lattice_columns(BOXES.n_cells, STRIDE)
    assert cols.shape == (16, 2) and np.array_equal(cols[:4], [[0, 0], [0, 4], [0, 8], [0, 12]]), "x-major"
    assert lattice_columns(BOXES.n_cells, (3, 4)).shape == (6 * 4, 2), "ceil(N / s) per axis"
    pts = lattice_points(cols, BOXES.dx, BOXES.box_cMpc, BOXES.n_cells, P)
    assert pts.shape == (16, BOXES.n_cells * P + 1, 3)
    np.testing.assert_array_equal(pts[:, 0, 0], cols[:, 0] * BOXES.dx)  # the nodes of grf_cells: the cell centres
    np.testing.assert_array_equal(pts[:, 0, 2], cols[:, 1] * BOXES.dx)
    assert pts[0, 0, 1] == 0.0 and pts[0, -1, 1] == BOXES.box_cMpc, "from y = 0 to y = L: the same place of the box"
    sb = _bundle(cols)
    a = np.asarray(sb.scale_factors[0, 0], dtype=np.float64)
    assert a[0] == pytest.approx(1 / (1 + BOXES.z), rel=1e-12) and np.all(np.diff(a) < 0), "z at y = 0, a decreasing"
    vH = hubble_velocity(sb)
    np.testing.assert_allclose(vH, phys.c_kms * np.log(a[0] / a), rtol=1e-14)
    assert vH[-1] == pytest.approx(float(velocity_span(sb, "exact")[0]), rel=1e-12), "one box = the period"
    y = np.asarray(sb.spatial_points)[0, :, 1]
    aH_start = (vH[1] - vH[0]) / (y[1] - y[0])
    assert aH_start == pytest.approx(BOXES.aH, rel=1e-6) and (vH[-1] - vH[-2]) / (y[-1] - y[-2]) > aH_start


# ----------------------------------------------------------------------------------------------------
# The gas-cell container and the one route cells -> pieces -> tau (toy inputs, CPU)
BOX_2 = 4.0
SHAPE = (8, 6, 5)


def _paths(rng, n_sk=6, n=40):
    """Straight and bent polylines through the box, crossing its faces (unwrapped), at generic positions."""
    out = []
    for k in range(n_sk):
        a = rng.uniform(0, BOX_2, 3)
        d1, d2 = rng.normal(size=3), rng.normal(size=3)
        d1 /= np.linalg.norm(d1)
        d2 /= np.linalg.norm(d2)
        t = np.sort(rng.uniform(0, 1.6 * BOX_2, n))
        bend = 0.5 * t.max()
        pts = a + np.where(t[:, None] < bend, t[:, None] * d1, bend * d1 + (t[:, None] - bend) * (d2 if k % 2 else d1))
        out.append(pts)
    return np.stack(out)


def _pieces_by_point(seg, k, i):
    m = seg.cell[k, i] >= 0
    order = np.lexsort((seg.offset[k, i][m], seg.cell[k, i][m]))
    return seg.cell[k, i][m][order], seg.length[k, i][m][order], seg.offset[k, i][m][order]


def test_grid_fast_path_gives_the_voronoi_pieces():
    rng = np.random.default_rng(7)
    pts = _paths(rng)
    gen = grid_points(BOX_2, SHAPE)
    size = np.full(gen.shape[0], np.cbrt(np.prod([BOX_2 / n for n in SHAPE])))
    a = voronoi_segments(pts, gen, BOX_2, gas_size=size, n_sub=64)
    b = grid_segments(pts, SHAPE, BOX_2)
    for k in range(pts.shape[0]):
        for i in range(pts.shape[1]):
            ca, la, oa = _pieces_by_point(a, k, i)
            cb, lb, ob = _pieces_by_point(b, k, i)
            assert np.array_equal(ca, cb), (k, i, ca, cb)
            np.testing.assert_allclose(la, lb, rtol=0, atol=1e-12)
            np.testing.assert_allclose(oa, ob, rtol=0, atol=1e-12)
    # the pieces tile every dual segment
    w = np.asarray(jnp.asarray(b.length).sum(-1))
    from skewerjax.core import line_elements

    np.testing.assert_allclose(w, np.asarray(line_elements(jnp.asarray(pts))), rtol=1e-12)


def test_cells_container():
    n = 5
    pos = np.random.default_rng(0).uniform(0, BOX_2, (n, 3))
    sp = {"HI": {"number_density": np.ones(n), "temperature": np.full(n, 1e4), "velocity": np.zeros((n, 3))}}
    c = Cells(pos, np.ones(n), sp, box=BOX_2, ids=np.arange(n) + 10)
    assert len(c) == n and c.species_keys == ("HI",) and c.nbytes() == pos.nbytes + 8 * n * (1 + 1 + 1 + 3) + 8 * n
    np.testing.assert_array_equal(c.get("HI", "turbulence"), np.zeros(n))
    with pytest.raises(KeyError):
        c.get("HI", "pressure")
    np.testing.assert_allclose(c.size_cMpc, 1.0)
    leaves, tree = jax.tree_util.tree_flatten(c)
    c2 = jax.tree_util.tree_unflatten(tree, leaves)
    assert c2.box == BOX_2 and np.array_equal(c2.species["HI"]["temperature"], c.species["HI"]["temperature"])
    sub = c.take([0, 2])
    assert len(sub) == 2 and sub.grid is None and list(sub.ids) == [10, 12]
    si = Cells(pos, np.ones(n), {"SiIII": {**sp["HI"], "turbulence": np.full(n, 5.0)}}, box=BOX_2)
    both = Cells.merge_species([c, si])
    assert both.species_keys == ("HI", "SiIII") and both.select_species("SiIII").species_keys == ("SiIII",)
    with pytest.raises(ValueError):
        Cells.merge_species([c, si.take([0, 1])])  # other cells
    with pytest.raises(ValueError):
        Cells(pos, np.ones(n), {"HI": {"number_density": np.ones(n), "temperature": np.ones(n)}})  # no velocity
    with pytest.raises(ValueError):
        Cells(pos, np.ones(n), {"HI": {**sp["HI"], "velocity": np.zeros(n)}})  # velocity (M,)
    with pytest.raises(ValueError):
        Cells(pos, np.ones(n), {"HI": {**sp["HI"], "pressure": np.ones(n)}})  # unknown field
    with pytest.raises(ValueError):
        Cells(pos, np.ones(n), sp, grid=(2, 2, 2))  # not 5 cells


def test_builders_and_volumes():
    rng = np.random.default_rng(2)
    gen = rng.uniform(-BOX_2, 2 * BOX_2, (40, 3))  # wrapped into [0, box)
    v = rng.normal(size=(40, 3))
    c = cells_from_values(
        gen,
        BOX_2,
        {"HI": 1.0, "SiIII": np.arange(40.0)},
        temperature={"HI": 1e4, "SiIII": lambda x: x[:, 2]},
        velocity=v,
        turbulence=(lambda x: 2.0 * x[:, 0]),
        collisional=0.3,
    )
    assert np.all((c.positions >= 0) & (c.positions < BOX_2))
    np.testing.assert_allclose(c.positions, np.mod(gen, BOX_2))
    np.testing.assert_allclose(c.volumes, BOX_2**3 / 40)  # no volumes: the box shared equally
    np.testing.assert_array_equal(c.species["HI"]["number_density"], np.ones(40))
    np.testing.assert_array_equal(c.species["SiIII"]["temperature"], c.positions[:, 2])  # callables see the wrapped points
    np.testing.assert_array_equal(c.species["HI"]["velocity"], v)
    np.testing.assert_allclose(c.get("SiIII", "turbulence"), 2.0 * c.positions[:, 0])
    np.testing.assert_allclose(c.get("HI", "collisional"), 0.3)
    with pytest.raises(ValueError):
        cells_from_values(gen, None, {"HI": 1.0})  # no box and no volumes
    with pytest.raises(ValueError):
        cells_from_values(gen, BOX_2, {"HI": np.ones(7)})  # not one value per cell
    g = cells_on_grid(BOX_2, {"HI": np.ones(SHAPE)}, velocity=np.ones(SHAPE + (3,)))
    assert g.grid == SHAPE and len(g) == np.prod(SHAPE)
    np.testing.assert_allclose(g.positions, grid_points(BOX_2, SHAPE))
    np.testing.assert_allclose(g.volumes, np.prod([BOX_2 / k for k in SHAPE]), rtol=1e-15)
    with pytest.raises(ValueError):
        cells_on_grid(BOX_2, {"HI": np.ones(SHAPE), "SiIII": np.ones((4, 4, 4))})  # one grid shape for every species
    vv = voronoi_volumes(grid_points(BOX_2, (4, 4, 4)), BOX_2, samples_per_cell=256)
    np.testing.assert_allclose(vv, (BOX_2 / 4) ** 3, rtol=0.2)  # Monte Carlo: 1/sqrt(256) per cell
    np.testing.assert_allclose(vv.sum(), BOX_2**3, rtol=1e-12)


def _bundle_2(n_sk=3, n=200):
    x = np.linspace(0.0, BOX_2, n)
    pts = np.stack([np.stack([x, np.full_like(x, 0.3 + 1.1 * k), np.full_like(x, 1.7)], -1) for k in range(n_sk)])
    eds = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=1.0, Omega_k_0=0.0, Omega_lambda_0=0.0)
    return SkewerBundle(spatial_points=jnp.asarray(pts), cosmologies=eds, a0=0.25, x0=BOX_2)


@float64_only
def test_uniform_cells_column_and_species():
    sb = _bundle_2()
    n0 = 1e-12
    c = cells_on_grid(BOX_2, {"HI": np.full(SHAPE, n0), "SiIII": np.full(SHAPE, n0 / 10)}, temperature=2e4)
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    p = cell_pieces(c, lines, skewer_bundle=sb)
    col = np.asarray(p.number_density * p.length_m[None]).sum(-1) / phys.Mpc_to_m  # [cm^-3 cMpc]
    np.testing.assert_allclose(col[0], n0 * BOX_2, rtol=1e-12)
    np.testing.assert_allclose(col[1], n0 / 10 * BOX_2, rtol=1e-12)
    # the same pieces with the generic Voronoi deposition (no fast path), and tau through the bundle entry point
    q = cell_pieces(c, lines, skewer_bundle=sb, grid_fast_path=False)
    np.testing.assert_allclose(np.sort(np.asarray(q.length_m), -1), np.sort(np.asarray(p.length_m), -1), rtol=1e-12)
    v = np.linspace(-100.0, 700.0, 400)
    t_b = compute_optical_depth(sb, v, lines, c, resolution_tolerance=None)
    t_p = compute_optical_depth(p, v, lines, resolution_tolerance=None)
    # the bundle route (crossings, float64 contributions) and the Pieces route: equal up to the policy's rounding
    with figures.curves(
        "τ of uniform gas on a grid, from the bundle (crossings)",
        "τ from the pieces",
        residual="relative",
        tol=tol(1e-7, 2e-6),
        xlabel="v",
        ylabel="tau",
    ) as fig:
        for j, ln in enumerate(lines.lines):
            fig.add(v, np.asarray(t_b)[j, 0], np.asarray(t_p)[j, 0], label=f"{ln.id} skewer 0")
        np.testing.assert_allclose(
            np.asarray(t_b), np.asarray(t_p), rtol=0, atol=tol(1e-7, 2e-6) * float(np.max(t_p))
        )  # the Simpson column int a^-2 ds vs a(s_p)^-2 l


@float64_only
def test_tophat_on_toy_cells_conserves_the_column():
    sb = _bundle_2(n_sk=1, n=400)
    rng = np.random.default_rng(1)
    gen = rng.uniform(0, BOX_2, (3000, 3))
    c = cells_from_values(gen, BOX_2, {"HI": np.full(gen.shape[0], 1e-12)}, temperature=1e4, volumes=voronoi_volumes(gen, BOX_2))
    lya = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")
    pv = cell_pieces(c, lya, skewer_bundle=sb)
    pt = cell_pieces(c, lya, skewer_bundle=sb, deposition="tophat")
    col = lambda p: float(np.asarray(p.number_density[0] * p.length_m[None, 0]).sum())
    assert abs(col(pv) / (1e-12 * BOX_2 * phys.Mpc_to_m) - 1) < 1e-10  # Voronoi: exact for uniform gas
    assert abs(col(pt) / col(pv) - 1) < 0.3  # top hat: the same on average, not exactly


# ----------------------------------------------------------------------------------------------------
# Line-centred velocity frames (review notes, relative line-centred velocity units): the sign of the reference-line
def test_delta_function():
    """A feature at v0 in Si III's own frame must land at v0 - delta_v in the Lya frame."""
    LB = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    v = (np.arange(4000) + 0.5) * 1.0
    tau = np.zeros((2, 1, v.size))
    tau[:, 0, 3000] = 1.0
    w = np.asarray(wrap_to_ref_line(tau, v, LB))
    expected = v[3000] - float(LB.delta_v[1])
    got = v[np.nanargmax(w[1, 0])]
    assert abs(got - expected) <= 1.0, f"Si III at {got} km/s, expected {expected:.1f} (v0 - delta_v)"
    assert np.all(np.isnan(w[1, 0][v + float(LB.delta_v[1]) > v[-1]])), "no wrap: unknown off the grid"
    wp = np.asarray(wrap_to_ref_line(np.roll(tau, -2900, axis=-1), v, LB, velocity_period=4000.0))
    assert abs(v[np.argmax(wp[1, 0])] - np.mod(v[100] - float(LB.delta_v[1]), 4000.0)) <= 1.0, "periodic: modulo P"


def test_physical_absorber():
    """One static absorber seen in Lya and in an H I line at 1206.5 A, each in its own frame, then on the Lya frame:
    the 1206.5 line appears c ln(1215.67 / 1206.5) bluer, as the equality of observed wavelengths requires."""
    LB = LineBundle(["HI-LyA", "HI-LyA-1206"], ref_line_id="HI-LyA")
    a, n_pt = 0.25, 401
    pos = np.zeros((1, n_pt, 3))
    pos[0, :, 0] = np.linspace(9.9, 10.1, n_pt)
    los = np.zeros((1, n_pt, 3))
    los[..., 0] = -1.0
    sb = SkewerBundle(
        spatial_points=jnp.asarray(pos),
        a0=a,
        ICs_defined_at_index=0,
        los_directions=jnp.asarray(los),
        manual_scale_factors=jnp.full((1, 1, n_pt), a),
    )
    dens = np.where(np.abs(pos[..., 0] - 10.0) < 0.01, 1e-12, 0.0)
    fields = cells_from_values(pos[0], None, {"HI": dens[0]}, temperature=1e4, volumes=np.full(n_pt, (0.2 / (n_pt - 1)) ** 3))
    v = jnp.asarray((np.arange(-3000, 1000) + 0.5) * 1.0)  # wide enough for the shift: no wrap needed
    t = np.asarray(compute_optical_depth(sb, v, LB, fields, a_dagger=a))
    v_ly, v_own = float(v[np.argmax(t[0, 0])]), float(v[np.argmax(t[1, 0])])
    v_ref = float(v[np.nanargmax(np.asarray(wrap_to_ref_line(t, v, LB))[1, 0])])
    expected = v_ly + phys.c_kms * np.log(1206.5 / 1215.6701)
    assert abs(v_own - v_ly) <= 1.0, "both lines of the same gas peak at the same line-centred velocity"
    assert abs(v_ref - expected) <= 1.0, f"1206 line at {v_ref} km/s, expected {expected:.1f}"
    t_ref = np.asarray(compute_optical_depth(sb, v, LB, fields, a_dagger=a, line_frame="reference"))
    assert abs(float(v[np.argmax(t_ref[1, 0])]) - expected) <= 1.0, "direct evaluation on the reference axis"
    w2 = np.asarray(wrap_to_ref_line(t, v, LB, fill_value=0.0))
    assert np.abs(t_ref[1] - w2[1]).max() / t_ref[1].max() <= 2e-2, "reference axis = the shifted own-frame tau (1 km/s grid)"
    assert np.abs(t_ref[0] - t[0]).max() <= 1e-12, "the reference line is unchanged"


def test_reference_velocities_round_trip():
    """lambda_j exp(v_j / c) must equal lambda_ref exp(v_ref / c) for the returned v_j."""
    LB = LineBundle(["HI-LyA", "SiIII-1206", "CIV-1548"], ref_line_id="HI-LyA")
    v_ref = jnp.linspace(-500.0, 3500.0, 9)
    vj = np.asarray(velocities_in_line_frames(v_ref, LB, reference_line_idx=0))
    lam = np.asarray(LB.lambda0_A)
    lam_obs = lam[:, None] * np.exp(vj / phys.c_kms)
    assert np.allclose(lam_obs, lam[0] * np.exp(np.asarray(v_ref) / phys.c_kms), rtol=1e-12, atol=0)
    assert np.max(np.abs(np.asarray(LB.delta_v) - phys.c_kms * np.log(lam[0] / lam))) <= 1e-9  # delta_v = c ln(lam_ref / lam_j)


# ----------------------------------------------------------------------------------------------------
# The input checks of the entry points (``core.validation``; cross-cutting: cells, skewers, cosmology, lines, selection,
BOX_3 = 8.0
COSMO = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=0.3, Omega_k_0=0.0, Omega_lambda_0=0.7)
LYA = LineBundle(["HI-LyA"])


def _toy(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    gen = rng.uniform(0.0, BOX_3, (n, 3))
    return cells_from_values(
        gen,
        BOX_3,
        {"HI": 1e-10 * rng.lognormal(0, 1, n)},
        temperature=10 ** rng.uniform(3.8, 5, n),
        velocity=rng.normal(0, 40, (n, 3)),
        volumes=voronoi_volumes(gen, BOX_3, samples_per_cell=16),
        ids=np.arange(n),
    )


def _bundle_3(points, a0=0.25):
    return SkewerBundle(spatial_points=jnp.asarray(points), a0=a0, ICs_defined_at_index=0, cosmologies=COSMO)


def _line(n=600, origin=(0.3, 4.1, 2.7), direction=(1.0, 0.0, 0.0), length=BOX_3):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (np.asarray(origin) + length * t * np.asarray(direction) / np.linalg.norm(direction))[None]


def test_cells_values():
    n = 10
    pos, vol = np.random.default_rng(0).uniform(0, BOX_3, (n, 3)), np.full(n, 1.0)
    f = lambda **kw: {"HI": {"number_density": np.ones(n), "temperature": np.full(n, 1e4), "velocity": np.zeros((n, 3)), **kw}}
    Cells(pos, vol, f(), BOX_3)  # valid
    bad = pos.copy()
    bad[3, 1] = np.nan
    e = _raises(ValueError, "positions", Cells, bad, vol, f(), BOX_3)
    assert "index (3, 1)" in str(e)  # the first bad entry is named
    _raises(ValueError, "volumes", Cells, pos, np.zeros(n), f(), BOX_3)
    _raises(ValueError, "temperature", Cells, pos, vol, f(temperature=-np.ones(n)), BOX_3)
    _raises(ValueError, "number_density", Cells, pos, vol, f(number_density=np.full(n, np.inf)), BOX_3)
    _raises(ValueError, "velocity", Cells, pos, vol, f(velocity=np.full((n, 3), np.nan)), BOX_3)
    _raises(ValueError, "turbulence", Cells, pos, vol, f(turbulence=-np.ones(n)), BOX_3)
    _raises(ValueError, "box", Cells, pos, vol, f(), -1.0)
    _raises(ValueError, "shape", Cells, pos, vol, f(temperature=np.ones(n + 1)), BOX_3)
    Cells(pos, vol, f(number_density=-np.ones(n)), BOX_3)  # negative densities: allowed (grf_cells warns)
    c = Cells(pos, vol, f(), BOX_3)
    _raises(KeyError, "SiIII", c.select_species, "SiIII")


def test_bundle_cosmology_and_lines():
    pts = _line()
    _raises(ValueError, "at least 2 points", SkewerBundle, spatial_points=pts[:, :1], cosmologies=COSMO)
    bad = pts.copy()
    bad[0, 5, 2] = np.inf
    _raises(ValueError, "spatial_points", _bundle_3, bad)
    _raises(ValueError, "a0", _bundle_3, pts, a0=0.0)
    _raises(ValueError, "manual_scale_factors", SkewerBundle, spatial_points=pts, manual_scale_factors=np.ones((1, 1, 7)))
    a = np.full((1,) + pts.shape[:2], 0.3)
    a[0, 0, -1] = 0.0
    _raises(ValueError, "scale factor must stay finite", SkewerBundle, spatial_points=pts, manual_scale_factors=a)
    _raises(ValueError, "H0", Cosmology, H0=0.0, Omega_r_0=0.0, Omega_m_0=0.3, Omega_k_0=0.0, Omega_lambda_0=0.7)
    _raises(ValueError, "Omega_m_0", Cosmology, H0=phys.H0, Omega_r_0=0.0, Omega_m_0=np.nan, Omega_k_0=0.0, Omega_lambda_0=0.7)
    _raises(ValueError, "at least one line", LineBundle, [])
    _raises(TypeError, "not a string", LineBundle, "HI-LyA")
    _raises(ValueError, "Unknown line", LineBundle, ["HI-NotALine"])


def test_selection_errors():
    c = _toy()
    _raises(ValueError, "paths", select_cells, c, np.full((1, 5, 3), np.nan))
    _raises(ValueError, "no cells", select_cells, c.take(np.zeros(0, dtype=int)), _line())
    far = cells_from_values(c.positions + 100.0, None, {"HI": 1.0}, volumes=np.full(len(c), 1e-3))
    e = _raises(RuntimeError, "no gas cell", select_cells, far, _line())
    assert "selection radius" in str(e) and "same units" in str(e)  # says why: the closest cell and its radius


def test_route_errors():
    c, b = _toy(), _bundle_3(_line())
    v = np.arange(0.0, 900.0, 2.0)
    _raises(ValueError, "the cells hold no ['SiIII']", cell_pieces, c, LineBundle(["SiIII-1206"]), skewer_bundle=b)
    _raises(ValueError, "deposition", cell_pieces, c, LYA, skewer_bundle=b, deposition="sph")
    p, parts = cell_pieces(c, LYA, skewer_bundle=b, return_parts=True, deposition="voronoi_segments")
    _raises(ValueError, "segments", cell_pieces, c, LYA, points=_line(n=50), frame=parts["frame"], segments=parts["segments"])
    _raises(ValueError, "velocities_kms", compute_optical_depth, p, np.array([0.0, np.nan]), LYA)
    _raises(ValueError, "velocities_kms", compute_optical_depth, p, np.zeros((3, 10)), LYA)
    _raises(ValueError, "line_frame", compute_optical_depth, p, v, LYA, line_frame="global")
    _raises(ValueError, "voigt", compute_optical_depth, p, v, LYA, voigt="scipy_wofz")
    _raises(ValueError, "detuning", compute_optical_depth, p, v, LYA, detuning="quadratic")
    _raises(ValueError, "piece_chunk", compute_optical_depth, p, v, LYA, piece_chunk=0)
    _raises(ValueError, "velocity_period", compute_optical_depth, p, v, LYA, velocity_period=-5.0)
    _raises(ValueError, "velocity_period", compute_optical_depth, p, v, LYA, velocity_period=np.nan)
    _raises(ValueError, "the pieces hold 1 lines", compute_optical_depth, p, v, LineBundle(["HI-LyA", "HI-LyB"]))
    bad = Pieces(
        **{**{f: getattr(p, f) for f in p.__dataclass_fields__}, "number_density": p.number_density.at[0, 0, 7].set(jnp.nan)}
    )
    e = _raises(ValueError, "Pieces.number_density", compute_optical_depth, bad, v, LYA)
    assert "(0, 0, 7)" in str(e)
    neg = Pieces(**{**{f: getattr(p, f) for f in p.__dataclass_fields__}, "scale_factor": -p.scale_factor})
    _raises(ValueError, "Pieces.scale_factor", compute_optical_depth, neg, v, LYA)


def test_checks_are_skipped_under_tracing():
    """The eager checks never break jit / grad: traced values are not inspected."""
    p = cell_pieces(_toy(), LYA, skewer_bundle=_bundle_3(_line()))
    v = jnp.arange(0.0, 900.0, 3.0)
    tau = jax.jit(lambda q: compute_optical_depth(q, v, LYA, resolution_tolerance=None, velocity_period=500.0))(p)
    ref = compute_optical_depth(p, v, LYA, resolution_tolerance=None, velocity_period=500.0, method="dense")  # jit: the dense sum
    np.testing.assert_allclose(np.asarray(tau), np.asarray(ref), rtol=1e-12, atol=0)
    g = jax.grad(
        lambda s: compute_optical_depth(
            Pieces(**{**{f: getattr(p, f) for f in p.__dataclass_fields__}, "number_density": s * p.number_density}),
            v,
            LYA,
            resolution_tolerance=None,
        ).sum()
    )(1.0)
    assert np.isfinite(float(g)) and float(g) > 0


@float64_only
def test_periodic_paths():
    """The same gas along any periodic image of a path, through the faces several times, along a face and from the box
    edge: the pieces tile the path, and images give the same pieces (to round-off) and tau."""
    c = _toy()
    v = np.arange(0.0, 2500.0, 2.0)
    base = _line(n=900, origin=(0.3, 4.1, 2.7), direction=(1.0, 0.31, 0.17), length=2.6 * BOX_3)  # 2.6 boxes, oblique
    p0 = cell_pieces(c, LYA, skewer_bundle=_bundle_3(base))
    for shift in (np.array([BOX_3, 0, 0]), np.array([-3 * BOX_3, 2 * BOX_3, BOX_3])):
        p1 = cell_pieces(c, LYA, skewer_bundle=_bundle_3(base + shift))
        np.testing.assert_allclose(
            np.asarray(p1.length_m), np.asarray(p0.length_m), rtol=0, atol=1e-9 * float(np.max(p0.length_m))
        )
        np.testing.assert_array_equal(np.asarray(p1.number_density), np.asarray(p0.number_density))
        t0, t1 = (np.asarray(compute_optical_depth(q, v, LYA, resolution_tolerance=None)) for q in (p0, p1))
        assert np.max(np.abs(t1 - t0)) <= 1e-9 * np.max(t0)
    L = float(np.linalg.norm(np.diff(base[0], axis=0), axis=-1).sum())
    assert abs(float(np.sum(p0.length_m)) / phys.Mpc_to_m / L - 1.0) < 1e-12
    grid = cells_on_grid(BOX_3, {"HI": np.random.default_rng(1).lognormal(0, 1, (8, 8, 8)) * 1e-10})
    for origin, direction in (((0.0, 0.0, 0.0), (1, 0, 0)), ((0.0, 2.0, 0.0), (0, 0, 1)), ((BOX_3, BOX_3, BOX_3), (-1, -1, 0.5))):
        path = _line(n=257, origin=origin, direction=direction, length=1.5 * BOX_3)  # along a face / an edge of the box
        pg = cell_pieces(grid, LYA, skewer_bundle=_bundle_3(path))
        ps = cell_pieces(grid, LYA, skewer_bundle=_bundle_3(path), grid_fast_path=False)
        for q in (pg, ps):  # the fast path and the general one
            assert abs(float(np.sum(q.length_m)) / phys.Mpc_to_m / (1.5 * BOX_3) - 1.0) < 1e-12
        col = lambda q: float(np.sum(np.asarray(q.number_density) * np.asarray(q.length_m)))
        assert abs(col(pg) / col(ps) - 1.0) < 1e-12


def test_resolution_warning():
    """Pieces too wide in velocity for the line widths: a warning, not a silent error."""
    c = _toy()
    coarse = _bundle_3(_line(n=12))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        compute_optical_depth(
            coarse, np.arange(0.0, 900.0, 2.0), LYA, c, deposition="voronoi_segments", profile_integration="midpoint"
        )
    assert any("too wide in velocity" in str(x.message) for x in w)
    with warnings.catch_warnings(record=True) as w:  # the integrated profile has no such error: no check
        warnings.simplefilter("always")
        compute_optical_depth(coarse, np.arange(0.0, 900.0, 2.0), LYA, c)
    assert not any("too wide in velocity" in str(x.message) for x in w)


def test_paths_leaving_non_periodic_gas():
    """Without a periodic box, a path that runs beyond the gas would take the nearest cell's gas silently: the Voronoi
    deposition warns (``max_distance_over_size``); inside the gas it stays quiet."""
    from skewerjax.core import deposition as dep

    rng = np.random.default_rng(4)
    gen = rng.uniform(0.0, BOX_3, (3000, 3))
    size = np.full(3000, (BOX_3**3 / 3000) ** (1 / 3))
    inside = _line(n=200, origin=(1.0, 4.0, 4.0), length=6.0)
    beyond = _line(n=200, origin=(1.0, 4.0, 4.0), length=3 * BOX_3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        seg = dep.voronoi_segments(inside, gen, None, gas_size=size)
        assert not w and seg.diagnostics["max_distance_over_size"] < 2.5
        dep.voronoi_segments(beyond, gen, None, gas_size=size)
    assert any("leave the (non-periodic) gas" in str(x.message) for x in w)


# ----------------------------------------------------------------------------------------------------
# The debugging tools: ``check_skewers`` (passes on a sound route, and finds a selection that misses cells),
BOX_4 = 10.0
COSMO_2 = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=0.3, Omega_k_0=0.0, Omega_lambda_0=0.7)
LINES_DIAG = LineBundle(["HI-LyA", "SiIII-1206"])


def _toy_2():
    rng = np.random.default_rng(7)
    gen = rng.uniform(0.0, BOX_4, (2000, 3))
    n = 1e-10 * rng.lognormal(0.0, 1.0, 2000)
    return cells_from_values(
        gen,
        BOX_4,
        {"HI": n, "SiIII": 1e-4 * n},
        temperature=10 ** rng.uniform(4.0, 5.0, 2000),
        velocity=rng.normal(0.0, 50.0, (2000, 3)),
        volumes=voronoi_volumes(gen, BOX_4, samples_per_cell=32),
    )


def _bundle_4(n=2000):
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = np.stack(
        [
            np.concatenate([1.3 * BOX_4 * t, 4.0 + 0 * t, 6.0 + 0.2 * BOX_4 * t], -1),
            np.concatenate([2.0 + 0.4 * BOX_4 * t, BOX_4 * t, 1.0 + 0.3 * np.sin(4 * t)], -1),
        ]
    )
    return SkewerBundle(spatial_points=jnp.asarray(pts), a0=0.25, ICs_defined_at_index=0, cosmologies=COSMO_2)


def test_check_skewers_passes_on_a_sound_route():
    cells, b = _toy_2(), _bundle_4()
    for dep in ("voronoi", "voronoi_crossings"):
        rep = check_skewers(cells, b, LINES_DIAG, deposition=dep)
        for name in ("coverage", "column", "window"):
            assert rep.checks[name]["ok"], (dep, name, rep.checks[name]["summary"])
        assert rep.checks["column"]["missing_cells"].size == 0
        assert np.all(np.abs(rep.checks["window"]["window_fraction"] - 1.0) < 1e-3)
        assert "check_skewers" in str(rep) and "coverage" in str(rep)
    top = check_skewers(cells, b, LINES_DIAG, deposition="tophat", window=False)
    assert top.checks["column"]["ok"] is None and top.checks["coverage"]["ok"] is None and top.checks["window"]["ok"] is None
    grid = cells_on_grid(
        BOX_4,
        {"HI": np.random.default_rng(2).lognormal(0, 1, (12, 12, 12)) * 1e-10, "SiIII": np.full((12, 12, 12), 1e-14)},
        temperature=2e4,
    )
    g = check_skewers(grid, b, LINES_DIAG, window=False)
    assert g.checks["coverage"]["ok"] and g.checks["column"]["ok"]


def test_check_skewers_finds_missing_cells():
    """A selection radius too small for the Voronoi cells (a bug the route cannot see) leaves cells out of the pieces:
    the column check fails and names them."""
    cells, b = _toy_2(), _bundle_4()
    k = sel.VORONOI_FACTOR
    try:
        sel.VORONOI_FACTOR = 0.15
        rep = check_skewers(cells, b, LINES_DIAG, window=False)
    finally:
        sel.VORONOI_FACTOR = k
    col = rep.checks["column"]
    assert not col["ok"] and not rep.ok and col["missing_cells"].size > 0 and col["missing_length_cMpc"] > 0
    assert "PROBLEMS FOUND" in str(rep)


def test_return_info_is_consistent_and_changes_nothing():
    cells, b = _toy_2(), _bundle_4()
    pts = np.asarray(b.spatial_points)
    near, info = select_cells(cells, pts, return_info=True)
    assert info["n_selected"] == len(near) and info["n_cells"] == len(cells)
    np.testing.assert_array_equal(near.positions, cells.take(info["indices"]).positions)
    p, pinfo = cell_pieces(cells, LINES_DIAG, skewer_bundle=b, return_info=True)
    p0, parts, pinfo2 = cell_pieces(cells, LINES_DIAG, skewer_bundle=b, return_parts=True, return_info=True)
    for f in p.__dataclass_fields__:
        np.testing.assert_array_equal(
            np.asarray(getattr(p, f)), np.asarray(getattr(cell_pieces(cells, LINES_DIAG, skewer_bundle=b), f))
        )
    np.testing.assert_allclose(pinfo["piece_length_cMpc"], pinfo["path_length_cMpc"], rtol=1e-12)
    A = parts["absorbers"]["HI"]
    np.testing.assert_allclose(pinfo["column_cm2"]["HI"], (A.n * A.length).sum(-1) * phys.Mpc_to_cm, rtol=1e-14)
    assert set(pinfo["timings"]) == {"deposit", "absorbers", "pieces"} and pinfo["selection"]["n_selected"] == len(parts["cells"])
    P = float(np.min(p.velocity_span_kms))
    v = (np.arange(4000) + 0.5) * P / 4000  # one period of the shorter skewer
    tau, tinfo = compute_optical_depth(p, v, LINES_DIAG, velocity_period=P, return_info=True)
    np.testing.assert_array_equal(np.asarray(tau), np.asarray(compute_optical_depth(p, v, LINES_DIAG, velocity_period=P)))
    assert np.all(np.abs(tinfo["window_fraction"] - 1.0) < 1e-3)  # one period holds every profile
    np.testing.assert_allclose(tinfo["tau_max"], np.asarray(tau).max(-1))
    tau_b, binfo = compute_optical_depth(b, v, LINES_DIAG, cells, return_info=True)
    assert "pieces_info" in binfo and binfo["shape"] == tuple(p.shape)
    np.testing.assert_array_equal(np.asarray(tau_b), np.asarray(compute_optical_depth(b, v, LINES_DIAG, cells)))


def test_logging():
    cells, b = _toy_2(), _bundle_4(400)
    stream = io.StringIO()
    log = enable_logging(logging.DEBUG, stream=stream)
    try:
        compute_optical_depth(b, np.arange(0.0, 1200.0, 2.0), LINES_DIAG, cells, resolution_tolerance=None)
    finally:
        log.setLevel(logging.WARNING)
        for h in [h for h in log.handlers if getattr(h, "_skewerjax", False)]:
            log.removeHandler(h)
    out = stream.getvalue()
    for name in ("select_cells:", "deposit:", "cell_pieces:", "compute_optical_depth:"):
        assert name in out, (name, out)
    quiet = io.StringIO()  # off by default: nothing is emitted
    handler = logging.StreamHandler(quiet)
    logging.getLogger("skewerjax").addHandler(handler)
    try:
        select_cells(cells, np.asarray(b.spatial_points))
    finally:
        logging.getLogger("skewerjax").removeHandler(handler)
    assert quiet.getvalue() == ""


# ----------------------------------------------------------------------------------------------------
# The import graph: ``core`` at the bottom, ``simulations`` on it, nothing from the sibling repositories
PKG = Path(skewerjax.__file__).resolve().parent
SIBLINGS = ("skewerjax_stats", "skewerjax_fs", "skewerjax_convergence")


def _imports(source: str, parts: tuple) -> set:
    """Every module imported anywhere (also inside functions) in a module at ``skewerjax/<parts>``, absolute names."""
    package = ["skewerjax", *parts[:-1]]
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - (node.level - 1)] if node.level else []
            mod = ".".join(base + ([node.module] if node.module else []))
            found |= {mod} | ({f"{mod}.{a.name}" for a in node.names} if mod == "skewerjax" else set())
    return found


def test_the_import_graph():
    """``core`` imports nothing from ``simulations`` or ``utils``; ``simulations`` imports ``core`` (and ``config``)
    only; no module imports a sibling repository (static, on the source, also the imports inside functions)."""
    bad = []
    for f in sorted(PKG.rglob("*.py")):
        rel_ = f.relative_to(PKG).parts
        mods = _imports(f.read_text(), rel_)
        if any(m.split(".")[0] in SIBLINGS for m in mods):
            bad.append(f"{f.relative_to(PKG)} imports a sibling repository")
        if rel_[0] in ("core", "simulations"):
            sub = {m.split(".")[1] for m in mods if m.startswith("skewerjax.") and len(m.split(".")) > 1}
            allowed = {"core", "config"} | ({"simulations"} if rel_[0] == "simulations" else set())
            if sub - allowed:
                bad.append(f"{f.relative_to(PKG)} imports skewerjax.{sorted(sub - allowed)}")
    assert not bad, "\n".join(bad)
    assert _imports("def f():\n    from skewerjax.simulations import ToyBoxes\nfrom .. import utils\n", ("core", "x.py")) >= {
        "skewerjax.simulations",
        "skewerjax",
    }


def test_core_loads_without_the_gas_sources():
    code = "import sys, skewerjax.core; print(sorted({m.split('.')[1] for m in sys.modules if m.startswith('skewerjax.')}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert "core" in out and "simulations" not in out and "utils" not in out, out
