"""The gas sources: toy fields and their cells, the toy boxes, the gas physics (and its fused host version), maps, the
TNG50-4 snapshot (reader, selections, tau; marker tng) and the streaming route against the gather route."""

import warnings
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree

from skewerjax.core import (
    LineBundle,
    SkewerBundle,
    absorber_pieces,
    axis_aligned_skewer_points,
    hubble_velocity,
    path_geometry,
    phys,
    sampling_check,
    select_cells,
    tau_absorbers,
)
from skewerjax.core import crossings as cx
from skewerjax.core import deposition as dep
from skewerjax.core.cells import cells_from_values
from skewerjax.simulations import (
    HI,
    ArepoHDF5Reader,
    CloudyIonTable,
    GasCells,
    Ion,
    PowerLawGRF,
    SimulationSkewers,
    ToyBoxes,
    camera_basis,
    gas_to_cells,
    grf_cells,
    interpolate_periodic,
    ion_from_species,
    ion_properties,
    projected_column,
    select_cells_in_region,
    select_cells_near_paths,
    snapshot_cells,
    snapshot_optical_depth,
    stream,
    voronoi_slice,
)
from skewerjax.simulations import gas_physics as gp
from skewerjax.simulations import host_physics as hp
from skewerjax.simulations import modes as S
from skewerjax.simulations.snapshot_cells import GAS_SPECIES
from skewerjax.utils.paths import snapshot_dir

import diagnostic_figures as figures
from helpers import SKEWER_SETS, float64_only, tol, toy_tau


# ----------------------------------------------------------------------------------------------------
# Toy fields (notebook 04): ``PowerLawGRF`` (the two grid modes and their checks, reproducible zero-mean draws whose
def test_grid_modes_and_checks():
    a = PowerLawGRF(1.0, 1.0, -1.0, L=(20.0, 10.0), N=(16, 8))
    b = PowerLawGRF(1.0, 1.0, -1.0, k_min=(2 * np.pi / 20.0, 2 * np.pi / 10.0), N_k=(8, 4))  # mode (b)
    c = PowerLawGRF(1.0, 1.0, -1.0, k_min=2 * np.pi / 20.0, k_max=8 * 2 * np.pi / 20.0)  # scalars broadcast
    assert a.shape == b.shape == (16, 8) and np.allclose(a.L, b.L, rtol=1e-12) and c.shape == (16,)
    assert a.dx == (1.25, 1.25) and a.cell_volume == 1.25**2 and a.volume == 200.0 and a.ndim == 2
    np.testing.assert_allclose(a.k_max, (np.pi / 1.25, np.pi / 1.25), rtol=1e-12)  # Nyquist
    for kw in (
        dict(L=10.0),
        dict(L=10.0, N=8, N_k=4),
        dict(k_min=1.0, k_max=4.5),
        dict(k_min=1.0, k_max=4.0, N_k=3),
        dict(L=(1.0, 2.0, 3.0, 4.0), N=4),
        dict(L=10.0, N=1),
    ):
        with pytest.raises(ValueError):
            PowerLawGRF(1.0, 1.0, -1.0, **kw)
    with pytest.raises(ValueError):
        PowerLawGRF(-1.0, 1.0, -1.0, L=10.0, N=8)  # A_s < 0


@float64_only
def test_draws_reproducible_zero_mean_and_unbiased():
    g = PowerLawGRF(A_s=2.0, k_0=1.0, n_s=-1.0, L=50.0, N=64)
    k1, k2 = jax.random.PRNGKey(1), jax.random.PRNGKey(2)
    d1 = np.asarray(g.sample(k1))
    assert np.array_equal(d1, np.asarray(g.sample(k1))) and not np.allclose(d1, np.asarray(g.sample(k2)))
    assert abs(d1.mean()) < 1e-14  # the k = 0 mode is zero
    d, dk = jax.vmap(lambda k: g.sample(k, return_modes=True))(jax.random.split(k1, 800))
    np.testing.assert_allclose(np.asarray(dk)[0], g.cell_volume * np.fft.rfft(np.asarray(d)[0]), rtol=1e-10, atol=1e-12)
    P_hat = (np.abs(np.asarray(dk)) ** 2 / g.volume).mean(0)[1:]  # <|delta_k|^2> / V = P(k)
    P = np.asarray(g.power_grid())[1:]
    assert np.max(np.abs(P_hat / P - 1)) < 0.3 and abs(np.mean(P_hat / P) - 1) < 0.03  # 800 draws: 5 % per mode
    assert abs(np.asarray(d).var(axis=1).mean() / float(g.variance()) - 1) < 0.1  # dominated by the k_min modes: ~4 %


@float64_only
def test_grid_cells_reproduce_n_bar_one_plus_delta():
    grf = PowerLawGRF(A_s=0.02, k_0=2.0, n_s=-1.25, L=(20.0,) * 3, N=(16,) * 3)
    delta = np.asarray(grf.sample(jax.random.PRNGKey(4)))
    c = grf_cells(delta, grf, {"HI": 3e-12, "SiIII": 0.5}, temperature=lambda x: 1e4 + x[:, 0], velocity=(1.0, 2.0, 3.0))
    assert c.grid == grf.shape and len(c) == 16**3 and c.box == 20.0
    n = np.asarray(c.species["HI"]["number_density"]).reshape(grf.shape)
    with figures.images(
        "H I density of the grid cells of a Gaussian random field",
        "n̄ (1 + δ)",
        residual="ratio",
        tol=1e-12,
        xlabel="z cell",
        ylabel="y cell",
        clabel="n_HI [cm^-3]",
    ) as fig:
        fig.add(n[8], 3e-12 * (1.0 + delta[8]), label="the slice x = 8 cells")
        np.testing.assert_allclose(n, 3e-12 * (1.0 + delta), rtol=1e-12)
    np.testing.assert_allclose(n.mean(), 3e-12, rtol=1e-12)  # the k = 0 mode of delta is zero
    pos = np.asarray(c.positions).reshape(grf.shape + (3,))
    np.testing.assert_allclose(pos[:, 0, 0, 0], grf.x_grid()[0])  # generators = nodes, in C order
    np.testing.assert_allclose(pos[3, 5, 7], [3 * 1.25, 5 * 1.25, 7 * 1.25])
    np.testing.assert_allclose(c.volumes, 1.25**3, rtol=1e-15)  # the cubes of the grid
    np.testing.assert_allclose(c.species["SiIII"]["temperature"], 1e4 + np.asarray(c.positions)[:, 0])
    np.testing.assert_allclose(c.species["SiIII"]["velocity"][7], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        grf_cells(delta[:8], grf, {"HI": 1.0})  # not the grid shape
    with pytest.raises(ValueError):
        grf_cells(np.zeros((16, 8, 8)), PowerLawGRF(0.02, 2.0, -1.25, L=(20.0, 10.0, 10.0), N=(16, 8, 8)), {"HI": 1.0})


def test_shared_realisation_and_negative_warning():
    grf = PowerLawGRF(A_s=4.0, k_0=2.0, n_s=-1.25, L=(20.0,) * 3, N=(16,) * 3)  # sigma ~ 1: negative somewhere
    delta = np.asarray(grf.sample(jax.random.PRNGKey(0)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        c = grf_cells(delta, grf, {"HI": 1.0, "SiIII": 2.0})
    assert any("min(1 + delta)" in str(x.message) for x in w)
    np.testing.assert_allclose(
        c.species["SiIII"]["number_density"] - 2.0, 2.0 * (c.species["HI"]["number_density"] - 1.0), rtol=1e-12, atol=1e-12
    )


def test_interpolate_periodic():
    """Exact at the nodes, linear between them, periodic across the faces, anisotropic boxes."""
    rng = np.random.default_rng(0)
    L, N = np.array([8.0, 4.0, 6.0]), (8, 4, 6)
    f = rng.normal(size=N)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in N], indexing="ij"), -1).reshape(-1, 3)
    nodes = idx * L / N
    np.testing.assert_allclose(np.asarray(interpolate_periodic(f, nodes, L)), f.reshape(-1), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(interpolate_periodic(f, nodes + L * [2, -1, 3], L)), f.reshape(-1), rtol=1e-12)
    half = np.array([[7.5, 0.0, 0.0]])  # between the last and the first x node
    np.testing.assert_allclose(np.asarray(interpolate_periodic(f, half, L)), 0.5 * (f[7, 0, 0] + f[0, 0, 0]), rtol=1e-12)
    lin = np.add.outer(np.add.outer(np.arange(8.0), 2 * np.arange(4.0)), 3 * np.arange(6.0))  # linear inside the box
    p = rng.uniform(0, 1, (50, 3)) * (L - L / N)  # away from the periodic seam
    np.testing.assert_allclose(np.asarray(interpolate_periodic(lin, p, L)), (p * np.array(N) / L) @ [1.0, 2.0, 3.0], rtol=1e-12)


def test_grf_optional_terms():
    """Kaiser, Fingers of God and BAO terms: the exact transform of the bump (W, in 1D, 2D and 3D), P = P_pl + A_bao W
    (``bao=False``: the power law alone), mu along los_axis, theory helpers."""
    from scipy import integrate, special

    A, r0, sg = 0.02, 10.0, 1.5
    xi = lambda r: A * (np.exp(-0.5 * ((r - r0) / sg) ** 2) + np.exp(-0.5 * ((r + r0) / sg) ** 2))
    kern = {
        1: lambda r, k: 2 * xi(r) * np.cos(k * r),
        2: lambda r, k: 2 * np.pi * r * xi(r) * special.j0(k * r),
        3: lambda r, k: 4 * np.pi * r**2 * xi(r) * np.sinc(k * r / np.pi),
    }
    for d, N in ((1, 64), (2, (32,) * 2), (3, (8,) * 3)):
        g = PowerLawGRF(1e3, 1.0, -0.5, L=(200.0,) * d if d > 1 else 200.0, N=N, A_bao=A, r_bao=r0, sigma_bao=sg)
        for k in (0.05, 0.7, 2.0):
            ref = integrate.quad(kern[d], 0, r0 + 30 * sg, args=(k,), limit=2000, points=[r0])[0]
            assert abs(float(g.bao_power(k)) - ref) < 1e-6 * abs(4 * np.pi * A * r0**2 * sg), (d, k)
            assert float(g.bao_power(k)) == pytest.approx(A * float(g.bao_window(k)), rel=1e-14)
    # the spectrum without the bump (bao=False) is the power law: the two differ by A_bao W alone
    g = PowerLawGRF(1.0, 1.0, -0.5, L=200.0, N=512, A_bao=1e-3, r_bao=20.0, sigma_bao=2.0)
    km = np.asarray(g.k_grid()[1])
    wig = np.where(km > 0, np.asarray(g.bao_power(np.where(km > 0, km, 1.0))), 0.0)
    np.testing.assert_allclose(
        np.asarray(g.power_grid()) - np.asarray(g.power_grid(bao=False)), wig, atol=1e-12 * np.abs(wig).max()
    )
    with pytest.raises(ValueError, match="A_bao must be >= 0"):
        PowerLawGRF(1e-3, 1.0, -0.5, L=200.0, N=512, A_bao=-1e-3, r_bao=20.0, sigma_bao=2.0)


def test_bao_validity_bound():
    """R_max = min over the grid modes with W < 0 of (k / k_0)^(n_s - 1) / |W|: at R_bao = R_max, P_pl + A_bao W >= 0 at
    every mode of the grid (and touches 0 at one), in 1D, 2D and 3D, for any A_s; just above it, an error quoting R_max
    (``PowerLawGRF`` and ``ToyBoxes``); the distinct |k| of the grid are those of the full grid of modes."""
    from skewerjax.simulations.grf import _grid_k_moduli

    for d, L, N in ((1, 100.0, 256), (2, (50.0, 80.0), (64, 96)), (3, (30.0,) * 3, (16,) * 3)):
        base = dict(k_0=1.0, n_s=-0.5, L=L, N=N, r_bao=8.0, sigma_bao=0.8)
        r_max = PowerLawGRF(1.0, **base, A_bao=1e-12).bao_ratio_max()  # independent of A_s and A_bao
        for A_s in (1.0, 7.5):
            g = PowerLawGRF(A_s, **base, A_bao=r_max * A_s)
            km = np.asarray(g.k_grid(real=False)[1]).ravel()
            km = km[km > 0]
            p = A_s * (km / g.k_0) ** (g.n_s - 1) + np.asarray(g.bao_power(km))
            scale = A_s * (km.min() / g.k_0) ** (g.n_s - 1)
            assert p.min() >= -1e-12 * scale and p.min() < 1e-9 * scale, (d, A_s, p.min())
            with pytest.raises(ValueError, match="R_max"):
                PowerLawGRF(A_s, **base, A_bao=r_max * A_s * (1 + 1e-6))
        np.testing.assert_allclose(np.unique(np.round(_grid_k_moduli(g.shape, g.L), 9)), np.unique(np.round(km, 9)), rtol=1e-11)
    from skewerjax.simulations import ToyBoxes

    b = ToyBoxes(box_cMpc=60.0, n_cells=16, r_bao=20.0, sigma_bao=2.0, bao_ratio=1e-4)
    with pytest.raises(ValueError, match="R_max"):
        ToyBoxes(box_cMpc=60.0, n_cells=16, r_bao=20.0, sigma_bao=2.0, bao_ratio=1.01 * b.bao_ratio_max)
    assert b.grf().bao_ratio_max() == pytest.approx(b.bao_ratio_max)


def test_grf_kaiser_fog():
    """The Kaiser and Fingers-of-God factors, mu along ``los_axis``."""
    g = PowerLawGRF(2.0, 1.0, -1.0, L=(30.0,) * 3, N=(12,) * 3, beta=0.5, sigma_fog=2.0, los_axis=1)
    np.testing.assert_allclose(
        float(g.power(0.7, 0.6)), 2.0 * 0.7**-2 * (1 + 0.5 * 0.36) ** 2 / (1 + (0.7 * 0.6 * 2.0) ** 2), rtol=1e-14
    )
    kv, km = g.k_grid(real=True)
    np.testing.assert_allclose(np.asarray(g.power_at(*kv)), np.asarray(g.power_grid()), rtol=1e-14)  # mu along axis 1
    mu = np.linspace(0, 1, 20001)
    np.testing.assert_allclose(float(g.power_monopole(0.7)), np.trapz(np.asarray(g.power(0.7, mu)), mu), rtol=1e-8)
    iso = PowerLawGRF(2.0, 1.0, -1.0, L=(30.0,) * 3, N=(12,) * 3)
    np.testing.assert_array_equal(np.asarray(iso.power_grid()), np.asarray(iso.power(iso.k_grid()[1])))  # terms off: unchanged
    leaves, aux = jax.tree_util.tree_flatten(g)
    assert repr(jax.tree_util.tree_unflatten(aux, leaves)) == repr(g)


# ----------------------------------------------------------------------------------------------------
# The toy boxes of SkewerJAX-stats, notebooks 01 and 02 (``simulations.ToyBoxes``), on a small grid: realisations regenerated from their
BOXES = ToyBoxes(box_cMpc=8.0, n_cells=16, n_real=3, bao_ratio=1e-3)  # below R_max of this grid
STRIDE, P, N_PIX = (4, 4), 80, 64  # 16 skewers; cells of 40 km/s: pieces of W = 0.5 km/s


def _uniform(boxes):
    """The gas of realisation 0 made uniform: n = n_bar, T = T0, v = 0."""
    f = boxes.fields(0)
    n_bar = boxes.n_bar
    return dict(
        delta=np.zeros_like(f["delta"]),
        n={sp: np.full_like(f["delta"], n) for sp, n in n_bar.items()},
        T=np.full_like(f["T"], boxes.T0),
        v=np.zeros_like(f["v"]),
    )


@float64_only
def test_realisations_and_gas():
    b = BOXES
    assert np.array_equal(b.seeds, b.base_seed + np.arange(b.n_real))
    np.testing.assert_array_equal(b.delta(1), b.delta(1))  # regenerated, identical
    assert not np.allclose(b.delta(0), b.delta(1))
    assert np.isclose(float(b.grf().variance()), b.sigma_delta**2, rtol=1e-12)
    assert not b.grf().anisotropic and b.grf().A_bao == pytest.approx(b.bao_ratio * b.A_s)
    f = b.fields(0)
    np.testing.assert_allclose(f["n"]["HI"], b.n_bar_HI * (1 + f["delta"]), rtol=1e-14)
    assert b.species == ("HI", "SiIII", "SiII") and b.metal_to_hi == {"SiIII": 0.2, "SiII": 0.1}, "the toy ratios"
    for x, r in b.metal_to_hi.items():
        np.testing.assert_allclose(f["n"][x], r * f["n"]["HI"], rtol=1e-14)
    with pytest.raises(ValueError, match="metal_to_hi"):
        ToyBoxes(box_cMpc=8.0, bao_ratio=1e-3, metal_to_hi={"SiIII": 0.0})
    np.testing.assert_allclose(f["T"], b.T0 * (1 + f["delta"]) ** b.gamma_minus_1, rtol=1e-14)
    assert b.velocity == "zero" and f["v"].shape == f["delta"].shape + (3,) and not np.any(f["v"]), "zero velocities by default"
    with pytest.raises(ValueError, match="velocity"):
        ToyBoxes(box_cMpc=8.0, velocity="kaiser", bao_ratio=1e-3)
    # linear theory: div v = -a H f delta, mode by mode (except on the Nyquist planes, where k_i v_i is a sine of the grid)
    lin = replace(b, velocity="linear")
    f = lin.fields(0)
    np.testing.assert_array_equal(f["delta"], b.fields(0)["delta"])  # the same density
    g = b.grf()
    k_vec, _ = g.k_grid(real=True)
    div = sum(1j * np.asarray(kv) * np.fft.rfftn(f["v"][..., a]) for a, kv in enumerate(k_vec))
    k_nyq = np.pi / b.dx
    inner = ~np.any([np.isclose(np.abs(np.broadcast_to(kv, div.shape)), k_nyq) for kv in k_vec], axis=0)
    inner.ravel()[0] = False
    np.testing.assert_allclose(div[inner], -b.aHf * np.fft.rfftn(f["delta"])[inner], rtol=1e-8, atol=1e-8)
    assert b.aH == pytest.approx(70.0 * np.sqrt(0.31 * 64 + 0.69) / 4) and b.aHf == b.aH * b.f_growth  # notebook 04, z = 3
    cells = b.cells(0, f)
    assert len(cells) == b.n_cells**3 and set(cells.species_keys) == {"HI", "SiIII", "SiII"}
    with pytest.raises(ValueError, match="1 \\+ delta"):  # no clipping: a negative density is an error
        ToyBoxes(box_cMpc=8.0, n_cells=16, sigma_delta=0.8, bao_ratio=1e-3).fields(0)


@float64_only
def test_a_eff_and_the_jacobian_of_the_exact_frame():
    """A uniform gas in the exact frame of the toy skewers (z at y = 0, a(y) decreasing): tau per pixel follows
    n a(y)^-2 / (a H(y)) (the comoving-to-physical factor and the Jacobian dy / dv of the line centres), about +6.4 % from
    y = 0 to y = L at z = 3, L = 150 cMpc; with ``a_eff`` only the Jacobian 1 / (a H(y)) remains, predicted from a(y)
    of the bundle (about -1.8 %: a H grows with z), each to 1e-4; a_eff = None is the per-piece a_p."""
    from skewerjax.core import phys

    boxes = ToyBoxes(box_cMpc=150.0, n_cells=16, n_real=1, bao_ratio=0.0)
    p, n_pix = 128, 64  # W = 5.9 km/s << b = 15.7 km/s (Lya)
    uniform = _uniform(boxes)
    col = np.array([[0, 0]])
    sb = toy_tau(boxes, 0, col, p, n_pix, fields=uniform)["bundle"]
    vH = hubble_velocity(sb)
    y = np.linspace(0.0, boxes.box_cMpc, vH.size)
    a = np.asarray(sb.scale_factors[0, 0], dtype=np.float64)
    assert a[0] == pytest.approx(1 / (1 + boxes.z), rel=1e-12) and a[-1] < a[0], "z at y = 0, a decreasing along y"
    aH = np.gradient(vH, y)  # dv / dy [km/s per cMpc]
    res, taus = {}, {}
    for name, a_eff in (("None", None), ("a_eff", 1 / (1 + boxes.z))):
        r = toy_tau(boxes, 0, col, p, n_pix, fields=uniform, a_eff=a_eff)
        tau = r["tau"][0, 0]  # Lya
        y_pix = np.interp(r["v"], vH, y)
        conv = np.interp(y_pix, y, a) ** -2 if a_eff is None else np.full_like(y_pix, a_eff**-2)
        pred = conv / np.interp(y_pix, y, aH)
        np.testing.assert_allclose(tau / tau.mean(), pred / pred.mean(), rtol=1e-4)
        res[name] = tau[-1] / tau[0] - 1
        taus[name] = tau
    # a_eff = a(0): every pixel scaled by (a_p / a_eff)^2 against the per-piece conversion
    np.testing.assert_allclose(taus["a_eff"] / taus["None"], (np.interp(y_pix, y, a) * (1 + boxes.z)) ** 2, rtol=1e-4)
    full = (a[0] / a[-1]) ** 2 * aH[0] / aH[-1] - 1  # from y = 0 to L
    jac = aH[0] / aH[-1] - 1
    assert 0.06 < full < 0.07 and -0.02 < jac < -0.015, (full, jac)
    span = r["v"][-1] - r["v"][0]  # the first to the last pixel centre: (n_pix - 1) / n_pix of the box
    assert res["None"] == pytest.approx(full * span / r["period"], rel=0.05)
    assert res["a_eff"] == pytest.approx(jac * span / r["period"], rel=0.05)
    assert phys.c_kms * np.log(a[0] / a[-1]) == pytest.approx(r["period"], rel=1e-12)


def test_linear_hubble_flow_flattens_a_uniform_gas():
    """``hubble_flow="linear"`` with ``a_eff = 1/(1+z)`` and ``detuning="linear"`` (fake_spectra's model of one snapshot):
    a uniform gas in the toy boxes gives a flat tau(v), apart from the wrap pixel; the period is the frame's aH at y = 0
    times L, = ``ToyBoxes.aH`` L (``core.velocity_span``). With "exact" the Jacobian 1/(aH) remains (-1.8 %,
    ``test_a_eff_and_the_jacobian_of_the_exact_frame``)."""
    from skewerjax.core import velocity_span

    boxes = ToyBoxes(box_cMpc=150.0, n_cells=16, n_real=1, bao_ratio=0.0)
    uniform = _uniform(boxes)
    flat = {}
    for hf in ("exact", "linear"):
        r = toy_tau(boxes, 0, [[0, 0]], 128, 64, fields=uniform, a_eff=1 / (1 + boxes.z), detuning="linear", hubble_flow=hf)
        tau = r["tau"][0, 0]  # Lya
        inner = tau[1:-1]  # without the pixels next to the wrap (y = 0 = L, the split cell)
        flat[hf] = float(np.max(np.abs(inner / inner.mean() - 1)))
        if hf == "linear":
            assert r["period"] == pytest.approx(boxes.aH * boxes.box_cMpc, rel=1e-6)
            assert float(velocity_span(r["bundle"], "linear")[0]) == pytest.approx(r["period"], rel=1e-12)
    assert flat["linear"] < tol(1e-8, 1e-4) and flat["exact"] > 5e-3, (
        flat
    )  # float32: 2.4e-5  # 5.7e-10 and 8.6e-3 (the Jacobian 1/(aH))


def test_continuous_correlation():
    """``PowerLawGRF.correlation``, the closed form of the continuous xi(r) (xi_pl = A_s k_0^(1 - n_s) Gamma(1 + n_s)
    sin(pi (1 + n_s) / 2) / (2 pi^2 r^(n_s + 2)) and the bump with its mirror), against the numerical Hankel transform
    of the full spectrum P_pl + A_bao W (``correlation_hankel``) across -2 < n_s < 0 (n_s = -1 the limit pi / 2);
    outside that range, one line and the transform over the grid's k range."""
    from dataclasses import replace

    from scipy.special import gamma

    b = ToyBoxes(box_cMpc=260.0, n_cells=64, bao_ratio=1e-4, sigma_bao=5.0, r_bao=100.0)  # below R_max for every n_s here
    g = b.grf()
    r = np.linspace(0.5, 260.0, 300)
    A, k0, ns = g.A_s, g.k_0, g.n_s
    c = np.pi / 2 if ns == -1 else gamma(1 + ns) * np.sin(np.pi * (1 + ns) / 2)  # the limit pi / 2 at n_s = -1
    xi_pl = A * k0 ** (1 - ns) * c / (2 * np.pi**2 * r ** (ns + 2))
    Ab, r0, sg = g.A_bao, g.r_bao, g.sigma_bao
    bump = lambda x: np.exp(-(x**2) / (2 * sg**2))
    np.testing.assert_allclose(g.correlation(r), xi_pl + Ab * (bump(r - r0) + bump(r + r0)), rtol=1e-12)
    for n_s in (-1.9, -1.25, -1.0, -0.5, -0.05):
        gn = replace(b, n_s=n_s).grf()
        np.testing.assert_allclose(gn.correlation(r), gn.correlation_hankel(r, k_tail=400), rtol=1e-7)
    with pytest.raises(ValueError, match="r > 0"):
        g.correlation([0.0, 1.0])
    logs = []
    g_out = replace(b, n_s=0.5, bao_ratio=1e-5).grf()
    xi = g_out.correlation(r, log=logs.append)
    assert len(logs) == 1 and "-2 < n_s < 0" in logs[0] and np.all(np.isfinite(xi))
    np.testing.assert_allclose(xi, g_out.correlation_hankel(r, k_range=(2 * np.pi / 260.0, np.sqrt(3) * np.pi / b.dx)))
    with pytest.raises(ValueError, match="converges"):
        g_out.correlation_hankel(r)


# ----------------------------------------------------------------------------------------------------
# Per-cell gas physics (notebook 05, layers 2-3 and 5) on synthetic cells, without a snapshot: ``Ion`` and
A, N = 0.25, 64


def synthetic(seed=0):
    """N cells spanning the n_H-T plane of a z = 3 snapshot, a quarter of them star-forming."""
    rng = np.random.default_rng(seed)
    rho = 10 ** rng.uniform(-30, -23, N)  # [g cm^-3]
    metals = np.zeros((N, 9))
    metals[:, 0], metals[:, 1], metals[:, 7] = 0.76, 0.24, 1e-4
    f = dict(
        rho=rho,
        u=10 ** rng.uniform(11.5, 15, N),
        n_e=rng.uniform(1.0, 1.16, N),
        x_HI_stored=10 ** rng.uniform(-6, -1, N),
        metals=metals,
        sfr=np.where(np.arange(N) % 4 == 0, 1.0, 0.0),
        velocity=rng.normal(0, 100, (N, 3)),
    )
    return GasCells(rng.uniform(0, 10, (N, 3)), 10 ** rng.uniform(-6, -3, N), f, box=10.0, a=A, ids=np.arange(N))


def test_ions():
    si = ion_from_species("SiIII")
    assert (si.element, si.stage, si.species, si.metals_column, si.is_HI) == ("Si", 3, "SiIII", 7, False)
    assert ion_from_species("HI").is_HI and HI.mass_amu == 1.00794 and Ion("C", 4).species == "CIV"
    for bad in ("Si3", "XxII", "HIIIII"):
        with pytest.raises(ValueError):
            ion_from_species(bad)
    with pytest.raises(ValueError):
        Ion("Si", 0)


def test_densities_temperature_and_b():
    rho, X = np.array([1e-27, 1e-25]), np.array([0.76, 0.76])
    n = np.asarray(gp.element_number_density(rho, X, 1.00794))
    np.testing.assert_allclose(n, rho * X / (1.00794 * gp.M_U_G), rtol=1e-14)
    n_p = np.asarray(gp.element_number_density(rho, X, 1.00794, mass_unit="proton"))
    np.testing.assert_allclose(n / n_p, phys.mp / gp.M_U_G, rtol=1e-14)  # m_p / m_u = 1.00728
    with pytest.raises(ValueError):
        gp.element_number_density(rho, X, 1.0, mass_unit="kg")
    u, ne = np.array([1e13, 1e14, -1.0]), np.array([1.1, 0.0, 1.0])
    T = np.asarray(gp.temperature(u, ne))
    mu = 4.0 / (1.0 + 3 * 0.76 + 4 * 0.76 * ne[:2])
    np.testing.assert_allclose(T[:2], (2.0 / 3.0) * mu * phys.mp / phys.kB_erg_per_K * u[:2], rtol=1e-14)
    assert T[2] == 1.0  # T <= 0 -> 1 K
    assert abs(float(gp.temperature(1e13, 1.1, constants="fake_spectra")) / T[0] - 1 + 8.1e-6) < 1e-6
    b = float(gp.doppler_b_kms(1e4, 1.00794))
    assert abs(b - np.sqrt(2 * 1.380649e-23 * 1e4 / (1.00794 * 1.66053906660e-27)) / 1e3) < 1e-6 * b  # 12.85 km/s


def test_hydrogen_neutral_fraction():
    z = 1 / A - 1
    n_H = np.geomspace(1e-6, 1e2, 50)
    x = np.asarray(gp.rahmati_neutral_fraction(n_H, np.full(50, 1e4), z))
    assert np.all(np.diff(x) > 0) and x[0] < 1e-4 and x[-1] > 0.9  # optically thin -> self-shielded
    lam = 315614.0 / 1e4  # thin limit: x = alpha_A n_H / Gamma
    alpha = 1.269e-13 * lam**1.503 / (1.0 + (lam / 0.522) ** 0.47) ** 1.923
    gamma = float(np.interp(z, gp._RAHMATI_Z, gp._RAHMATI_GAMMA_FG09))
    assert abs(x[0] / (alpha * n_H[0] / gamma) - 1) < 0.02
    rates = gp.treecool_rates(z, gp.default_treecool_path())
    assert 1e-13 < rates["Gamma_HI"] < 1e-11
    with pytest.raises(ValueError):
        gp.treecool_rates(20.0, gp.default_treecool_path())
    c = synthetic()
    sf = c.fields["sfr"] > 0
    P = ion_properties(c, HI)
    x_def = np.asarray(P["ion_fraction"])
    np.testing.assert_array_equal(x_def[~sf], c.fields["x_HI_stored"][~sf])  # stored outside star-forming cells
    x_cold = np.asarray(gp.rahmati_neutral_fraction(P["n_H"], 1e4 * np.ones(N), z, gamma_uvb=rates["Gamma_HI"]))
    np.testing.assert_allclose(x_def[sf], x_cold[sf], rtol=1e-12)  # star-forming: the cold phase, at 1e4 K
    np.testing.assert_array_equal(np.asarray(ion_properties(c, HI, x_HI_model="stored")["ion_fraction"]), c.fields["x_HI_stored"])
    assert abs(gp.fake_spectra_sf_threshold() - 0.1199) < 5e-4  # fake_spectra's threshold for TNG50 [cm^-3]
    for model in ("fake_sf_nH", "fake_sf", "rahmati_all"):
        assert np.all(np.isfinite(np.asarray(ion_properties(c, HI, x_HI_model=model)["ion_fraction"])))
    with pytest.raises(ValueError):
        ion_properties(c, HI, x_HI_model="equilibrium")
    np.testing.assert_allclose(np.asarray(P["n_ion"]), np.asarray(P["n_elem"]) * x_def, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(P["n_H"]), c.fields["rho"] * 0.76 / (1.00794 * gp.M_U_G), rtol=1e-14)


def test_cloudy_table_and_metal_ions():
    tab = CloudyIonTable(3.0)
    si = Ion("Si", 3)
    grid = tab.log_fraction_grid(si)
    i, j = np.array([5, 20, 40]), np.array([10, 30, 60])
    f = np.asarray(tab.fraction(si, 10 ** tab.log_dens[i], 10 ** tab.log_temp[j]))
    np.testing.assert_allclose(np.log10(f), grid[i, j], rtol=0, atol=1e-10)  # exact at the nodes
    edge = np.asarray(tab.fraction(si, np.array([1e-12, 1e8]), np.array([1e4, 1e4])))
    np.testing.assert_allclose(edge, np.asarray(tab.fraction(si, 10 ** tab.log_dens[[0, -1]], np.array([1e4, 1e4]))), rtol=1e-10)
    np.testing.assert_allclose(
        np.log10(np.asarray(tab.fraction(si, 10 ** tab.log_dens[i], 10 ** tab.log_temp[j], interpolation="cubic"))),
        grid[i, j],
        atol=1e-6,
    )
    with pytest.raises(ValueError):
        tab.fraction(si, 1e-3, 1e4, interpolation="nearest")
    with pytest.raises(ValueError):
        CloudyIonTable(12.0)
    c = synthetic(1)
    P = ion_properties(c, si, cloudy=tab)
    n_H = np.asarray(P["n_H"])
    np.testing.assert_allclose(np.asarray(P["ion_fraction"]), np.asarray(tab.fraction(si, n_H, P["T"])), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(P["n_elem"]), c.fields["rho"] * 1e-4 / (28.0855 * gp.M_U_G), rtol=1e-14)
    Pf = ion_properties(c, si, cloudy=tab, cloudy_density="fake_spectra")  # the matched option: 0.774132 rho / m_p
    hden = gp.CLOUDY_HDEN_FACTOR * np.clip(
        c.fields["rho"] / gp.CONSTANTS["fake_spectra"][0], 10 ** tab.log_dens[0], 10 ** tab.log_dens[-1]
    )
    np.testing.assert_allclose(np.asarray(Pf["ion_fraction"]), np.asarray(tab.fraction(si, hden, P["T"])), rtol=1e-12)


def test_gas_to_cells_options_are_fake_spectras_rules():
    """Every gas-physics keyword of ``gas_to_cells``: the default is SkewerJAX's, the alternative the fake_spectra rule."""
    c, si = synthetic(2), Ion("Si", 3)
    base = gas_to_cells(c, ["HI", si])
    default = gas_to_cells(
        c,
        ["HI", si],
        mass_unit="amu",
        T_constants="codata",
        x_HI_model="stored_sf",
        cloudy_density="hydrogen",
        cloudy_interpolation="linear",
    )
    for sp in ("HI", "SiIII"):
        for f in ("number_density", "temperature"):
            np.testing.assert_array_equal(base.species[sp][f], default.species[sp][f])
    n = lambda cells, sp="HI": np.asarray(cells.species[sp]["number_density"])
    # the mass constant (absorption.h L4): every density 1 / 1.00728 of the default
    st = dict(x_HI_model="stored")  # (the star-forming cells of the default depend on n_H, so on the mass constant)
    np.testing.assert_allclose(
        n(gas_to_cells(c, "HI", mass_unit="proton", **st)) / n(gas_to_cells(c, "HI", **st)), gp.M_U_G / phys.mp, rtol=1e-12
    )
    # the T constants (unitsystem.py L21, L23)
    T = np.asarray(gas_to_cells(c, "HI", T_constants="fake_spectra").species["HI"]["temperature"])
    ratio = (1.67262178e-24 / 1.38066e-16) / (phys.mp / phys.kB_erg_per_K)
    hot = np.asarray(base.species["HI"]["temperature"]) > 1.0
    np.testing.assert_allclose(T[hot] / np.asarray(base.species["HI"]["temperature"])[hot], ratio, rtol=1e-12)
    # sf_neutral (gas_properties.py L118-L149): only the cells above its threshold in rho / m_p change, to x_cold at
    # 1e4 K, evaluated at the hydrogen density 0.76 rho / m_p (bee01c8, "fake_sf_nH") or at rho / m_p (2aebe44, "fake_sf":
    # fixed in bee01c8, reproduced by matched_v0); the threshold is the same
    x = gas_to_cells(c, "HI", x_HI_model="fake_sf")
    x_nH = gas_to_cells(c, "HI", x_HI_model="fake_sf_nH")
    rho_mp = np.asarray(c.fields["rho"]) / 1.67262178e-24
    high = rho_mp > gp.fake_spectra_sf_threshold() / 0.76
    stored = gas_to_cells(c, "HI", x_HI_model="stored")
    np.testing.assert_array_equal(n(x)[~high], n(stored)[~high])
    np.testing.assert_array_equal(n(x_nH)[~high], n(stored)[~high])
    assert high.sum() > 0
    z = 1 / A - 1
    n_H = np.asarray(ion_properties(c, HI)["n_H"])[high]
    for xx, dens in ((x_nH, 0.76 * rho_mp[high]), (x, rho_mp[high])):
        np.testing.assert_allclose(
            n(xx)[high] / (n_H * A**3), np.asarray(gp.rahmati_neutral_fraction(dens, np.full(dens.size, 1e4), z)), rtol=1e-12
        )
    assert np.all(n(x_nH)[high] < n(x)[high])  # the lower density: less shielded
    # hden = 0.774132 rho / m_p (convert_cloudy.py L183), the spline of CloudyTable.ion
    table = CloudyIonTable(1.0 / A - 1.0)
    P = ion_properties(c, si)
    hden = gp.CLOUDY_HDEN_FACTOR * np.clip(rho_mp, 10 ** table.LOG_DENS[0], 10 ** table.LOG_DENS[-1])
    f_den = np.asarray(table.fraction(si, hden, P["T"]))
    np.testing.assert_allclose(
        n(gas_to_cells(c, si, cloudy_density="fake_spectra"), "SiIII") / (np.asarray(P["n_elem"]) * A**3), f_den, rtol=1e-12
    )
    f_cub = np.asarray(table.fraction(si, P["n_H"], P["T"], interpolation="cubic"))
    np.testing.assert_allclose(
        n(gas_to_cells(c, si, cloudy_interpolation="cubic"), "SiIII") / (np.asarray(P["n_elem"]) * A**3), f_cub, rtol=1e-12
    )


def _uniform_gas(n=8, L=10.0, rho=4e-29, a=0.25):
    """A uniform toy field: n^3 cubes filling a periodic box of side L [cMpc], one density rho [g cm^-3], T ~ 1.5e4 K,
    no star formation, at rest (below fake_spectra's self-shielding threshold: the stored x_HI everywhere)."""
    g = (np.arange(n) + 0.5) * L / n
    pos = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    m = pos.shape[0]
    metals = np.zeros((m, 9))
    metals[:, 0], metals[:, 1] = 0.76, 0.24
    f = dict(
        rho=np.full(m, rho),
        u=np.full(m, 3e12),
        n_e=np.full(m, 1.16),
        x_HI_stored=np.full(m, 1e-5),
        metals=metals,
        sfr=np.zeros(m),
        velocity=np.zeros((m, 3)),
    )
    return GasCells(pos, np.full(m, (L / n) ** 3), f, box=L, a=a, ids=np.arange(m))


@pytest.mark.parametrize("x0", [(0.3, 0.7), (2.5, 2.5), (6.1, 3.4)])
def test_matched_and_matched_v0_on_a_uniform_field(x0):
    """fake_spectra's PR 77 on a uniform toy field: the Lya column of the matched mode (bee01c8: the whole chord, masses
    A m_u) is 8/7 x m_p / m_u that of matched_v0 (2aebe44: 7/8 of every chord, masses A m_p), on any skewer; the tau
    integral (the per-cell schemes of each mode) follows."""
    from types import SimpleNamespace

    from skewerjax.core.absorbers import SnapshotFrame, chord_contributions
    from skewerjax.core.optical_depth import _engine, line_tautails

    gas, L, aH = _uniform_gas(), 10.0, 80.0
    lya = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")
    H = SimpleNamespace(a=A, velfac_kms_per_cMpc=aH)
    x = np.linspace(0.0, L, 3)
    pts = np.stack([np.full_like(x, x0[0]), x, np.full_like(x, x0[1])], -1)[None]
    paths = cx.paths_from_points(pts, L)
    ch = cx.straight_chords(paths, np.asarray(gas.positions), np.asarray(gas.size_cMpc))
    frame = SnapshotFrame(A, aH, path_length=np.array([L]))
    nb, dv = 400, L * aH / 400
    v = (np.arange(nb) + 0.5) * dv
    col, tint, n_com = {}, {}, {}
    for mode in ("matched", "matched_v0"):
        cells = gas_to_cells(gas, "HI", **S.mode_cells(mode))
        n_com[mode] = float(np.asarray(cells.species["HI"]["number_density"])[0])
        t = S.mode_options(mode, nb, dv, H)["tau"]
        contr = chord_contributions(
            ch,
            cells,
            lya,
            frame,
            paths.direction,
            paths.length,
            L,
            chord_weight=t["chord_weight"],
            chord_quadrature=t["chord_quadrature"],
            a_eff=t["a_eff"],
            b_constants=t["b_constants"],
            hubble_flow=t["hubble_flow"],
            aH_ref=t["aH_ref"],
        )
        col[mode] = contr[0].amp.sum() / (phys.cross_section_prefactor * float(np.asarray(lya.f_osc)[0]))  # [cm^-2]
        tau, _ = _engine(
            contr,
            v[None],
            1,
            lya,
            np.full(1, t["velocity_period"]),
            t["profile"],
            t["detuning"],
            t["voigt"],
            None,
            np.float64,
            None,
            line_tautails(lya, t["tautail"], t["tautail_metals"]),
            t["pixel_average"],
        )
        tint[mode] = float(np.asarray(tau, dtype=np.float64).sum() * dv)
    expected = 8.0 / 7.0 * phys.mp / gp.M_U_G  # 1.1511731
    np.testing.assert_allclose(n_com["matched"] / n_com["matched_v0"], phys.mp / gp.M_U_G, rtol=1e-12)
    np.testing.assert_allclose(col["matched"] / col["matched_v0"], expected, rtol=1e-12)
    np.testing.assert_allclose(tint["matched"] / tint["matched_v0"], expected, rtol=tol(1e-6, 1e-4))


def test_gas_cells_and_gas_to_cells():
    c = synthetic(2)
    leaves, tree = jax.tree_util.tree_flatten(c)
    assert jax.tree_util.tree_unflatten(tree, leaves).a == A
    parts = GasCells.concatenate([c.take(np.arange(10)), c.take(np.arange(10, N))])
    assert np.array_equal(parts.ids, c.ids) and np.array_equal(parts.fields["metals"], c.fields["metals"])
    np.testing.assert_allclose(c.size_cMpc, np.cbrt(c.volumes))
    with pytest.raises(ValueError):
        GasCells.concatenate([c, GasCells(c.positions, c.volumes, {"rho": c.fields["rho"]}, 10.0, A)])  # other fields
    with pytest.raises(ValueError):
        GasCells(c.positions, c.volumes[:3], {}, 10.0, A)
    cells = gas_to_cells(c, ["HI", Ion("Si", 3)])
    assert cells.species_keys == ("HI", "SiIII") and cells.box == 10.0 and np.array_equal(cells.ids, c.ids)
    np.testing.assert_array_equal(cells.positions, c.positions)
    np.testing.assert_array_equal(cells.volumes, c.volumes)
    for sp, ion in (("HI", HI), ("SiIII", Ion("Si", 3))):
        P = ion_properties(c, ion)
        np.testing.assert_allclose(cells.species[sp]["number_density"], np.asarray(P["n_ion"]) * A**3, rtol=1e-14)  # comoving
        np.testing.assert_allclose(cells.species[sp]["temperature"], np.asarray(P["T"]), rtol=1e-14)
        np.testing.assert_array_equal(cells.species[sp]["velocity"], c.fields["velocity"])


# ----------------------------------------------------------------------------------------------------
# The fused host physics of the streaming route (``simulations.host_physics``) gives the values of
SPECIES = ["HI", "SiIII", "CIV"]
OPTIONS = [
    dict(),
    dict(x_HI_model="stored"),
    dict(
        mass_unit="proton",
        T_constants="fake_spectra",
        x_HI_model="fake_sf",
        cloudy_density="fake_spectra",
        cloudy_interpolation="cubic",
    ),
    dict(
        mass_unit="amu",
        T_constants="fake_spectra",
        x_HI_model="fake_sf_nH",
        cloudy_density="fake_spectra",
        cloudy_interpolation="cubic",
    ),
    dict(cloudy_interpolation="cubic"),
    dict(cloudy_density="fake_spectra"),
]


def _raw(n=20000, seed=4):
    rng = np.random.default_rng(seed)
    met = rng.uniform(0, 0.02, (n, 10)).astype(np.float32)
    met[:, 0] = rng.uniform(0.70, 0.76, n)
    met[::97, 7] = -1e-9  # negative round-off: clipped to 0
    raw = {
        "Density": (10 ** rng.uniform(-6, 4, n)).astype(np.float32),  # code units: dense and diffuse, beyond the table
        "InternalEnergy": (10 ** rng.uniform(0, 7, n)).astype(np.float32),
        "ElectronAbundance": rng.uniform(0, 1.2, n).astype(np.float32),
        "NeutralHydrogenAbundance": (10 ** rng.uniform(-7, 0, n)).astype(np.float32),
        "GFM_Metals": met,
        "StarFormationRate": np.where(rng.uniform(size=n) < 0.1, rng.uniform(0, 1, n), 0.0).astype(np.float32),
        "Velocities": rng.normal(0, 200, (n, 3)).astype(np.float32),
    }
    a = 0.25
    header = SimpleNamespace(a=a, density_cgs=6.77e-31 * 0.6774**2 / a**3, unit_velocity_cms=1e5)
    return raw, header


def _gas(raw, header):
    n = raw["Density"].size
    f = dict(
        rho=raw["Density"].astype(np.float64) * header.density_cgs,
        u=raw["InternalEnergy"].astype(np.float64) * header.unit_velocity_cms**2,
        n_e=raw["ElectronAbundance"].astype(np.float64),
        x_HI_stored=raw["NeutralHydrogenAbundance"].astype(np.float64),
        metals=np.clip(raw["GFM_Metals"].astype(np.float64)[:, :9], 0.0, None),
        sfr=raw["StarFormationRate"].astype(np.float64),
        velocity=raw["Velocities"].astype(np.float64) * np.sqrt(header.a),
    )
    return GasCells(np.zeros((n, 3)), np.ones(n), f, box=10.0, a=header.a)


@pytest.mark.parametrize("opts", OPTIONS)
def test_fused_physics_equals_gas_to_cells(opts):
    raw, header = _raw()
    ref = gas_to_cells(_gas(raw, header), SPECIES, **opts)
    got = hp.species_fields(raw, header, SPECIES, **opts)
    for sp in SPECIES:
        n_ref = ref.species[sp]["number_density"].astype(np.float32)
        T_ref = ref.species[sp]["temperature"].astype(np.float32)
        n, T = got[sp]
        assert n.dtype == np.float32 and T.dtype == np.float32
        np.testing.assert_allclose(n, n_ref, rtol=2e-7, atol=0)  # float32: at most one unit in the last place
        np.testing.assert_allclose(T, T_ref, rtol=2e-7, atol=0)


def test_unsupported_options_fall_back():
    assert hp.supported(["HI"]) and not hp.supported(["HI"], x_HI_model="rahmati_all") and not hp.supported([GAS_SPECIES])
    raw, header = _raw(100)
    with pytest.raises(ValueError):
        hp.species_fields(raw, header, ["HI"], x_HI_model="rahmati_all")
    raw["Density"][3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        hp.species_fields(raw, header, ["HI"])


# ----------------------------------------------------------------------------------------------------
# Maps of the gas for figures (``simulations.maps``): ``voronoi_slice``, the section of the Voronoi cells by a plane,
def test_voronoi_slice_is_the_nearest_cell():
    rng = np.random.default_rng(3)
    L, M, n_pix = 10.0, 3000, 24
    pos = rng.uniform(0.0, L, (M, 3))
    cells = cells_from_values(pos, L, {"HI": rng.lognormal(size=M), "SiIII": rng.lognormal(size=M)})
    for axis, centre in ((3, 0.0), (1, 7.3), (2, 9.95)):
        out = voronoi_slice(cells, "SiIII", axis, centre, n_pix=n_pix)
        a, b = out["axes"]
        assert out["n"].shape == (n_pix, n_pix) and out["extent"] == (0.0, L, 0.0, L) and 0 < out["n_cells"] <= M
        c = (np.arange(n_pix) + 0.5) * L / n_pix
        q = np.zeros((n_pix * n_pix, 3))
        q[:, a - 1], q[:, b - 1], q[:, axis - 1] = np.repeat(c, n_pix), np.tile(c, n_pix), centre
        d = q[:, None, :] - np.asarray(cells.positions)[None]
        d -= L * np.round(d / L)  # the nearest periodic image
        owner = np.argmin((d**2).sum(-1), axis=1)
        want = np.asarray(cells.species["SiIII"]["number_density"])[owner].reshape(n_pix, n_pix)
        assert np.array_equal(out["n"], want), axis
    with pytest.raises(ValueError, match="normal_axis"):
        voronoi_slice(cells, "HI", 0, 1.0)


# ``camera_basis`` and ``projected_column``: the column of a set of cells seen by a camera in any direction (notebook 11)
def test_camera_basis_and_projected_column():
    assert np.allclose(camera_basis(0.0, 0.0), [[1, 0, 0], [0, 0, 1], [0, -1, 0]])  # e1 right, e3 up, from the -e2 side
    for az, el in ((-60.0, 15.0), (37.0, -20.0), (120.0, 80.0)):
        R = camera_basis(az, el)
        assert np.allclose(R @ R.T, np.eye(3)) and np.allclose(np.cross(R[0], R[1]), R[2])  # orthonormal, right-handed
        assert np.isclose(R[0, 2], 0.0)  # the camera orbits e3: its right vector stays horizontal
    rng = np.random.default_rng(5)
    pos, atoms, size = rng.uniform(-1.0, 1.0, (500, 3)), rng.lognormal(size=500), rng.uniform(1e-3, 0.2, 500)
    a, n_pix, half = 0.25, 120, 3.0
    m = projected_column(pos, atoms, size, camera_basis(30.0, 20.0), half, half, n_pix, a=a)
    pix_cm = 2 * half / n_pix * a * phys.Mpc_to_cm
    assert m.shape == (n_pix, n_pix) and np.all(m >= 0)
    assert np.isclose(m.sum() * pix_cm**2, atoms.sum(), rtol=1e-9)  # every atom in the view, spread over the cells' sizes
    one = projected_column(np.array([[0.31, 0.7, -0.44]]), [1.0], [1e-3], camera_basis(0.0, 0.0), 1.0, 0.5, 40, a=1.0)
    assert one.shape == (20, 40) and np.unravel_index(np.argmax(one), one.shape) == (1, 26)  # row: up (e3), column: right (e1)


# ----------------------------------------------------------------------------------------------------
# The snapshot side of notebook 05 on TNG50-4 snapshot 25 (read-only; ``tng`` marker: skipped without
TNG = snapshot_dir("TNG50-4")


@cache
def reader():
    return ArepoHDF5Reader(TNG, 25)


@cache
def near():
    """The cells within reach of ``path()``, streamed from the snapshot (one pass, shared by the tests)."""
    return select_cells_near_paths(reader(), path())


def path():
    """(1, 120, 3) a curved 3 cMpc skewer through the halo region of notebook 05 [cMpc]."""
    t = np.linspace(0.0, 1.0, 120)
    d = np.array([1.0, 0.6, 0.4]) / np.linalg.norm([1.0, 0.6, 0.4])
    return (np.array([8.5, 36.0, 34.0]) + 3.0 * t[:, None] * d + 0.4 * np.sin(2 * np.pi * t)[:, None] * np.array([0, 0, 1.0]))[
        None
    ]


@pytest.mark.tng
def test_reader_header_and_units():
    rd = reader()
    H = rd.header
    assert abs(H.redshift - 3.0) < 0.01 and np.isclose(H.a, 1 / (1 + H.redshift)) and H.n_gas > 19_000_000
    assert np.isclose(H.box_cMpc, H.box_code * H.code_length_cMpc) and np.isclose(H.box_cMpc, 35.0 / H.h, rtol=1e-3)
    assert np.isclose(H.vmax_kms, H.a * H.hubble_kms_mpc * H.box_cMpc, rtol=1e-12)
    raw = rd.read_rows(
        0,
        ["Coordinates", "Masses", "Density", "Velocities", "GFM_Metals", "InternalEnergy", "ElectronAbundance"],
        start=0,
        stop=1000,
    )
    g = rd.to_gas_cells(raw, ids=np.arange(1000))
    assert len(g) == 1000 and np.all((g.positions >= 0) & (g.positions < H.box_cMpc)) and g.a == H.a
    np.testing.assert_allclose(g.volumes, raw["Masses"] / raw["Density"] * H.code_length_cMpc**3, rtol=1e-6)
    np.testing.assert_allclose(g.fields["velocity"], raw["Velocities"] * np.sqrt(H.a), rtol=1e-6)  # peculiar [km/s]
    np.testing.assert_allclose(g.fields["rho"], raw["Density"] * H.density_cgs, rtol=1e-6)
    assert np.all(g.fields["metals"].sum(1) <= 1 + 1e-6) and 0.7 < np.median(g.fields["metals"][:, 0]) < 0.77
    with pytest.raises(KeyError):
        rd.read_rows(0, ["NoSuchDataset"], stop=10)
    rows = [(fi, r0, len(b["Masses"])) for fi, r0, b in rd.iter_blocks(["Masses"], max_rows=3_000_000)]
    assert sum(n for *_, n in rows) == H.n_gas and max(n for *_, n in rows) <= 3_000_000


@pytest.mark.tng
def test_streamed_selection_is_the_generic_rule():
    """Step 4 of notebook 05: the streamed selection keeps exactly the cells that ``core.select_cells`` keeps from the
    cells of a region around the path (in memory), and every cell the path crosses."""
    rd, p, sel = reader(), path(), near()
    lo, hi = p[0].min(0), p[0].max(0)
    region = select_cells_in_region(rd, lo, hi, margin=3.0)  # 3 cMpc > 2.5 x the largest cells here
    assert np.isin(sel.ids, region.ids).all()
    generic = select_cells(region, p)
    assert np.array_equal(np.sort(generic.ids), np.sort(sel.ids))
    fine = (p[0, :-1, None] + np.linspace(0, 1, 5)[None, :, None] * np.diff(p[0], axis=0)[:, None]).reshape(-1, 3)
    owner = region.ids[cKDTree(region.positions, boxsize=rd.header.box_cMpc).query(np.mod(fine, rd.header.box_cMpc))[1]]
    assert np.isin(owner, sel.ids).all()  # every crossed cell is selected
    assert np.isin(select_cells(region, p, mode="tophat").ids, sel.ids).all()


@pytest.mark.tng
def test_skewers_to_cells_is_gas_to_cells():
    """Step 5: ``SimulationSkewers.to_cells`` (the cells near the skewers) and ``gas_to_cells`` (any raw cells) give the
    same ``core.Cells``, the container of the toy models."""
    sk = SimulationSkewers(reader(), path(), cells=near())
    a = sk.to_cells(["HI", "SiIII"])
    b = gas_to_cells(sk.cells, ["HI", "SiIII"])
    assert a.species_keys == b.species_keys == ("HI", "SiIII") and np.array_equal(a.ids, b.ids) and a.box == b.box
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.volumes, b.volumes)
    for sp in a.species_keys:
        for f in ("number_density", "temperature", "velocity"):
            np.testing.assert_array_equal(a.species[sp][f], b.species[sp][f])
    assert np.all(a.species["HI"]["number_density"] > 0) and np.all(a.species["HI"]["temperature"] > 1e3)


# --------------------------------------------------------------------------- field extraction over the whole snapshot
def tng_field_checks(quick: bool):
    """Every check of ``test_tng_fields`` (quick: one skewer, coarser spacing scan, first 10^6 cells for the physics) [(name, value, tolerance, expect)]."""
    checks = []

    def check(name, value, tol, expect=False, detail=""):
        checks.append((name, float(value), tol, expect))

    rd = ArepoHDF5Reader(TNG, 25)
    H, L = rd.header, rd.header.box_cMpc
    # 1. per-cell physics: TNG's stored x_HI is its own ionisation equilibrium in diffuse gas
    raw = rd.read_rows(
        0,
        [
            "Coordinates",
            "Masses",
            "Density",
            "InternalEnergy",
            "ElectronAbundance",
            "NeutralHydrogenAbundance",
            "GFM_Metals",
            "StarFormationRate",
            "Velocities",
        ],
        start=0,
        stop=1_000_000 if quick else None,
    )
    C0 = rd.to_gas_cells(raw)
    P0 = gp.ion_properties(C0, HI)
    sf = np.asarray(C0.fields["sfr"]) > 0
    nH = np.asarray(C0.fields["rho"]) * np.asarray(C0.fields["metals"])[:, 0] / phys.mp
    x_eq = np.asarray(
        gp.arepo_equilibrium_neutral_fraction(
            nH, P0["T"], C0.fields["n_e"], gp.treecool_rates(H.redshift, gp.default_treecool_path())["Gamma_HI"]
        )
    )
    diffuse = ~sf & (nH < 1e-4)
    check(
        "stored x_HI == Arepo ionisation equilibrium, diffuse gas (n_H < 1e-4): median |ratio - 1|",
        np.median(np.abs(np.asarray(C0.fields["x_HI_stored"])[diffuse] / x_eq[diffuse] - 1)),
        2e-3,
        detail=f"({diffuse.sum():,} cells)",
    )
    check(
        "default x_HI = stored outside star-forming cells (max |diff|)",
        np.abs(np.asarray(P0["ion_fraction"])[~sf] - np.asarray(C0.fields["x_HI_stored"])[~sf]).max(),
        0,
    )
    # 2. skewers, selection and deposition
    names = ("single",) if quick else ("single", "nset")
    DS = 0.25
    SK = {n: SimulationSkewers.axis_aligned(rd, SKEWER_SETS[n]["cofm"], SKEWER_SETS[n]["axis"], DS) for n in names}
    S = SK["single"]
    check("line elements of a skewer sum to the box length (rel)", np.abs(S.line_elements.sum(-1) - L).max() / L, 1e-12)
    allpos = np.concatenate([rd.positions_cMpc(b["Coordinates"]) for _, _, b in rd.iter_blocks(["Coordinates"])])
    tree_all = cKDTree(allpos, boxsize=L)
    for n, Sk in SK.items():
        g = path_geometry(jnp.asarray(Sk.points))
        probe = np.mod(np.concatenate([Sk.points.reshape(-1, 3), np.asarray(g["mid_hi"]).reshape(-1, 3)]), L)
        _, i_all = tree_all.query(probe, workers=-1)
        _, i_sel = cKDTree(np.asarray(Sk.cells.positions), boxsize=L).query(probe, workers=-1)
        check(
            f"selection complete ({n}): fraction of probes whose nearest generator (over all {len(allpos):,}) is missed",
            np.mean(np.any(np.asarray(Sk.cells.positions)[i_sel] != allpos[i_all], axis=1)),
            0,
        )
    top = select_cells_near_paths(rd, S.points, mode="tophat")
    check(
        "tophat selection is a subset of the Voronoi selection (cells missing)", float(np.setdiff1d(top.ids, S.cells.ids).size), 0
    )
    for n, Sk in SK.items():
        seg = Sk.segments("voronoi")
        check(
            f"Voronoi pieces fill every dual segment exactly ({n}, max rel)",
            np.abs(seg.length.sum(-1) - Sk.line_elements).max() / Sk.line_elements.max(),
            1e-9,
        )
    Sn = SK[names[-1]]
    P = Sn.properties(HI)
    N_ref = Sn.segments("voronoi").column_lengths(P["n_ion"]).sum(-1)
    worst = 0.0
    for ds in (1.0, 16.0) if quick else (1.0, 4.0, 16.0, 64.0):
        pts = axis_aligned_skewer_points(
            SKEWER_SETS[names[-1]]["cofm"] * H.code_length_cMpc, SKEWER_SETS[names[-1]]["axis"], L, ds / H.velfac_kms_per_cMpc
        )
        seg_ds = dep.voronoi_segments(pts, Sn.cells.positions, L, gas_size=Sn.cells.size_cMpc)
        worst = max(worst, float(np.abs(seg_ds.column_lengths(P["n_ion"]).sum(-1) / N_ref - 1).max()))
    check(f"H I column independent of the spacing (0.25 to {ds:g} km/s, {Sn.n_skewers} skewers): max |dN/N|", worst, 2e-5)
    Ncol = Sn.column_per_pixel(HI)
    check(
        "column per position pixel sums to the total column (max rel)",
        np.abs(Ncol.sum(-1) / (N_ref * 3.085678e24 * H.a) - 1).max(),
        1e-10,
    )
    SI = Ion("Si", 3)
    N_si = S.segments("voronoi").column_lengths(S.properties(SI)["n_ion"]).sum(-1)
    pts4 = axis_aligned_skewer_points(
        SKEWER_SETS["single"]["cofm"] * H.code_length_cMpc, SKEWER_SETS["single"]["axis"], L, 4.0 / H.velfac_kms_per_cMpc
    )
    N_si4 = (
        dep.voronoi_segments(pts4, S.cells.positions, L, gas_size=S.cells.size_cMpc)
        .column_lengths(S.properties(SI)["n_ion"])
        .sum(-1)
    )
    check("Si III column independent of the spacing (0.25 vs 4 km/s): |dN/N|", np.abs(N_si4 / N_si - 1).max(), 2e-5)
    # 3. what the core receives: the cells (core.Cells), and the Pieces of their absorbers
    A1 = S.absorbers(HI)
    smp = absorber_pieces(A1, S.frame("exact"), 1, skewers=[0])
    M = A1.s.shape[1]
    check(
        "Pieces carry the cells' own temperatures (max |diff| [K])",
        np.abs(np.asarray(smp.temperature[0]).ravel()[:M] - A1.T[0]).max(),
        tol(0, 1e-6 * A1.T[0].max()),  # float32: the rounding of T
    )
    live = A1.n[0] > 0
    check(
        "Pieces density = the absorbers' comoving density (max rel)",
        np.abs(np.asarray(smp.number_density[0]).ravel()[:M][live] / A1.n[0][live] - 1).max(),
        tol(1e-12, 1e-6),
    )
    pv = S.point_values(HI)
    check(
        "segment averages x line elements = the deposited column (max rel)",
        np.abs(
            (pv["n"] * pv["line_elements"]).sum(-1) / S.segments("voronoi").column_lengths(S.properties(HI)["n_ion"]).sum(-1) - 1
        ).max(),
        1e-12,
    )
    cl = S.to_cells(["HI", "SiIII"])
    check(
        "core.Cells of the snapshot: the toy models' keys and shapes (mismatches)",
        float(
            sum(
                set(cl.species[sp]) != {"temperature", "velocity", "number_density"}
                or np.shape(cl.species[sp]["velocity"]) != (len(S.cells), 3)
                for sp in ("HI", "SiIII")
            )
        ),
        0,
    )
    check(
        "core.Cells density = n_ion a_snap^3, comoving (max rel)",
        np.abs(cl.species["HI"]["number_density"] / (np.asarray(S.properties(HI)["n_ion"]) * H.a**3) - 1).max(),
        1e-15,
    )
    # 4. the snapshot as gas cells without skewers: a sub-box (snapshot_cells), complete, and the same values as to_cells
    centre = S.points[0, S.points.shape[1] // 2]
    lo, hi, margin = centre - 3.0, centre + 3.0, 1.0
    sub = snapshot_cells(rd, ["HI", "SiIII"], lo, hi, margin=margin)
    inside = lambda x, a, b: np.all(np.mod(x - a, L) < b - a, axis=1)
    check(
        "sub-box cells: every cell of the snapshot in the region and its margin, and no other (count mismatch)",
        abs(int(inside(allpos, lo - margin, hi + margin).sum()) - len(sub))
        + int((~inside(sub.positions, lo - margin, hi + margin)).sum()),
        0,
    )
    common, ia, ib = np.intersect1d(sub.ids, cl.ids, return_indices=True)
    check(
        f"sub-box cells = to_cells of the skewer on the {common.size} common cells (max |diff|, every field and species)",
        max(
            np.abs(sub.species[sp][f][ia] - cl.species[sp][f][ib]).max()
            for sp in ("HI", "SiIII")
            for f in ("number_density", "temperature", "velocity")
        ),
        0,
    )
    probe = lo + np.random.default_rng(3).uniform(0.0, 1.0, (20000, 3)) * (hi - lo)
    k_sub = cKDTree(sub.positions, boxsize=L).query(np.mod(probe, L))[1]
    j_all = tree_all.query(np.mod(probe, L))[1]
    check(
        "sub-box: the nearest generator of every point of the region is a kept cell (probes whose cell differs)",
        float(np.any(allpos[j_all] != sub.positions[k_sub], axis=1).sum()),
        0,
    )
    del allpos, tree_all
    return checks


def _assert_all(checks):
    bad = [(n, v, t) for n, v, t, expect in checks if not (v > t if expect else v <= t)]
    assert not bad, bad


@pytest.mark.tng
def test_tng_fields():
    _assert_all(tng_field_checks(quick=True))


@pytest.mark.tng
@pytest.mark.slow
def test_tng_fields_full():
    _assert_all(tng_field_checks(quick=False))


# ----------------------------------------------------------------------------------------------------
# tau through TNG50-4 snapshot 25 (read-only; ``tng`` marker): the exact frame a(x), the opt-in periodic spectrum
TNG_2 = snapshot_dir("TNG50-4")


def tng_tau_checks(quick: bool):
    """Every check of this module (quick: fewer spacings, no 16-skewer set, no curved skewer) [(name, value, tolerance, expect)]."""
    checks = []

    def check(name, value, tol, expect=False, detail=""):
        checks.append((name, float(value), tol, expect))

    rd = ArepoHDF5Reader(TNG_2, 25)
    H, L = rd.header, rd.header.box_cMpc
    LYA = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")
    DS = 0.25
    S = SimulationSkewers.axis_aligned(rd, SKEWER_SETS["single"]["cofm"], SKEWER_SETS["single"]["axis"], DS)
    fr = S.frame("exact")
    s, a = S.s[0], fr.a_grid[0]
    v_stat = phys.c_kms * np.log(fr.a_dagger / a)
    check("exact frame: a(L/2) = a_snap (rel)", abs(np.interp(L / 2, s, a) / H.a - 1), 1e-10)
    P_box = fr.velocity_span(0)
    check(
        "exact frame: the velocity span is the line-centre span of the box (rel)",
        abs(v_stat[-1] - v_stat[0] - P_box) / P_box,
        1e-10,
    )
    v, dv = S.spectral_grid(1.0, fr)
    tau1 = S.tau(HI, LYA, v, velocity_period=True)[0]  # periodic over the box: the integral below
    A1 = S.absorbers(HI)
    win = (A1.n[0] > 0) & (A1.s[0] > 30.0) & (A1.s[0] < 31.0)
    sub = A1.with_values(**{f: getattr(A1, f)[:, win] for f in ("s", "n", "length", "T", "v_los", "cell", "point")})
    vw = v[(v > 2150) & (v < 2500)]
    t_pp = tau_absorbers(sub, LYA, vw, fr, per_absorber=True, check=None, velocity_period=True)[0, 0, : win.sum()]
    t_sum = tau_absorbers(sub, LYA, vw, fr, check=None, velocity_period=True)[0, 0]
    check(
        "sum of the per-piece profiles = tau of the pieces (rel)",
        np.abs(t_pp.sum(0) - t_sum).max() / t_sum.max(),
        # per_absorber is the dense sum, the total the windowed engine: in float32 the dense sum forms v - v_c from two
        # velocities near 2300 km/s (ulp 2.4e-4 km/s, ~2e-5 of b), the engine from small pixel offsets
        tol(1e-8, 3e-5),
    )
    live = A1.n[0] > 0
    N_p = A1.n[0][live] * fr.scale_factors(0, A1.s[0][live]) ** -2 * A1.length[0][live] * 3.085678e24
    pred = np.pi * 2.8179403262e-13 * 2.99792458e10 * float(LYA.f_osc[0]) * float(LYA.lambda0_A[0]) * 1e-8 * N_p.sum() / 1e5
    check("integral of tau over one period = (pi e^2 / m_e c) f lambda N (rel)", abs(tau1.sum() * dv / pred - 1), 1e-3)
    # sampling criterion and convergence
    hw = float(LYA.lambda0_A[0] * LYA.A21_GHz[0] / (4 * np.pi)) * 1e-4
    rows, Fs = {}, {}
    for ds in (0.125, 0.25, 16.0) if quick else (0.125, 0.25, 1.0, 4.0, 16.0):
        Sd = SimulationSkewers.axis_aligned(rd, SKEWER_SETS["single"]["cofm"], SKEWER_SETS["single"]["axis"], ds, cells=S.cells)
        rows[ds] = sampling_check(Sd.absorbers(HI), Sd.frame("exact"), warn=False, lorentz_hwhm_kms=hw)["column_fraction"]
        Fs[ds] = np.exp(-Sd.tau(HI, LYA, v, check=None, velocity_period=True)[0])
    check("0.25 km/s spacing passes the sampling criterion (column fraction above W > b/4)", rows[0.25], 1e-3)
    check("0.25 km/s spacing: max |dF| from 0.125 km/s", np.abs(Fs[0.25] - Fs[0.125]).max(), 2e-3)
    check("16 km/s spacing is flagged by the criterion (column fraction)", rows[16.0], 1e-3, expect=True)
    F1 = np.exp(-tau1)
    check("0 <= F <= 1 and tau finite (violations)", float(np.sum(~np.isfinite(tau1)) + np.sum((F1 < 0) | (F1 > 1))), 0)
    # P1D of 16 skewers
    if not quick:
        Sn = SimulationSkewers.axis_aligned(rd, SKEWER_SETS["nset"]["cofm"], SKEWER_SETS["nset"]["axis"], DS)
        vn, dvn = Sn.spectral_grid(1.0, Sn.frame("exact"))
        k, P = p1d_from_tau(Sn.tau(HI, LYA, vn, velocity_period=True), dvn)
        check("P1D of 16 skewers: finite and non-negative (violations)", float(np.sum(~np.isfinite(P)) + np.sum(P < 0)), 0)
    # the default (no wrap): the direct integral misses the gas across the face near the ends
    v_d = np.arange(-100.0, P_box + 100.0, 1.0)
    t_d = S.tau(HI, LYA, v_d)[0]
    mid = (v_d > 300) & (v_d < P_box - 300)
    check(
        "away from the ends, direct (default) = periodic integral (max |dF|)",
        np.abs(np.exp(-t_d[mid]) - np.exp(-np.interp(v_d[mid], v, tau1, period=P_box))).max(),
        1e-3,
    )
    check(
        "velocity_period = the span given as a number == velocity_period=True (max |dtau|)",
        np.abs(S.tau(HI, LYA, v, velocity_period=P_box)[0] - tau1).max(),
        1e-9,
    )
    if not quick:
        x0 = SKEWER_SETS["single"]["cofm"][0] * H.code_length_cMpc

        def curved(A, ds):
            t_ = np.linspace(0, L, 200001)
            xyz = np.stack([x0[0] + A * np.sin(4 * np.pi * t_ / L), np.full_like(t_, x0[1]), t_], 1)
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
            sq = np.linspace(0, arc[-1], int(round(arc[-1] * H.velfac_kms_per_cMpc / ds)) + 1)
            return np.stack([np.interp(sq, arc, xyz[:, i]) for i in range(3)], 1)[None]

        def tau_curved(pts):
            Sc = SimulationSkewers(rd, pts)
            f_ = Sc.frame("exact")
            vc = np.arange(-100.0, f_.velocity_span(0) + 100.0, 1.0)
            return Sc.tau(HI, LYA, vc)[0]

        t0 = tau_curved(curved(0.0, DS))
        check("zero-amplitude curve == straight skewer (max |dtau|)", np.abs(t0 - t_d[: t0.size]).max(), 1e-12)
        tc, th = tau_curved(curved(1.5, DS)), tau_curved(curved(1.5, DS / 2))
        n_ = min(tc.size, th.size)
        check(
            "curved skewer converged when the sampling is halved (max |dF|)",
            np.abs(np.exp(-tc[:n_]) - np.exp(-th[:n_])).max(),
            2e-3,
        )
    # Si III on skewer 8
    SI, LSI = Ion("Si", 3), LineBundle(["SiIII-1206"], ref_line_id="SiIII-1206")
    sk8 = SimulationSkewers.axis_aligned(rd, SKEWER_SETS["sk8"]["cofm"], SKEWER_SETS["sk8"]["axis"], DS)
    r = sampling_check(
        sk8.absorbers(SI),
        sk8.frame("exact"),
        warn=False,
        lorentz_hwhm_kms=float(LSI.lambda0_A[0] * LSI.A21_GHz[0] / (4 * np.pi)) * 1e-4,
    )
    check("Si III (skewer 8): 0.25 km/s spacing passes the criterion (column fraction)", r["column_fraction"], 1e-3)
    return checks


def _assert_all_2(checks):
    bad = [(n, v, t) for n, v, t, expect in checks if not (v > t if expect else v <= t)]
    assert not bad, bad


@pytest.mark.tng
def test_tng_optical_depth():
    _assert_all_2(tng_tau_checks(quick=True))


@pytest.mark.tng
@pytest.mark.slow
def test_tng_optical_depth_full():
    _assert_all_2(tng_tau_checks(quick=False))


def p1d_from_tau(tau, dv):
    """k [s/km] and the mean P1D of delta_F = F / F_bar - 1 over the skewers of tau (N_sk, N_v), F_bar the mean over
    the skewers at each pixel, without k = 0: dv |FFT|^2 / N_v (SkewerJAX-stats, ``p1d_from_tau``, computes it in full)."""
    F = np.exp(-np.asarray(tau, np.float64))
    d = F / F.mean(0) - 1.0
    n = d.shape[-1]
    return 2 * np.pi * np.fft.rfftfreq(n, dv)[1:], (dv / n) * np.mean(np.abs(np.fft.rfft(d, axis=-1)) ** 2, axis=0)[1:]


# ----------------------------------------------------------------------------------------------------
# The streaming route (``simulations.stream``): the tiles partition the skewers; every tile holds every cell within reach
LINES = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")


def test_tiles_partition_the_skewers():
    """Every skewer in one tile; the tiles are squares of the skewers' plane of about ``tile_size`` skewers."""
    box = 10.0
    X, Z = S.nested_grid(16, box)
    paths = cx.StraightPaths(np.column_stack([X, 0 * X, Z]), np.tile([0.0, 1.0, 0.0], (X.size, 1)), np.full(X.size, box), box, 1)
    tile = stream.tile_skewers(paths, 16)
    assert tile.shape == (256,) and set(np.unique(tile)) == set(range(16))
    assert np.all(np.bincount(tile) == 16)
    for k in range(16):  # a square: the skewers of a tile span a quarter of the box in x and in z
        sel = tile == k
        assert np.ptp(X[sel]) < box / 4 and np.ptp(Z[sel]) < box / 4
    one = stream.tile_skewers(paths, 10**6)
    assert np.all(one == 0)


@pytest.mark.parametrize("where", ["strip", "corner", "extension"])
def test_tiles_of_clustered_skewers_hold_at_most_tile_size(where):
    """Skewers clustered in part of the plane (the grid of ``tile_skewers`` is sized for the whole box, so they fall in
    a few of its squares): no tile above ``tile_size``, the fewest tiles that allows per square (ceil(count / size)),
    consecutive ids, and compact tiles (halves of halves of the square, not strips across it)."""
    box, size, n = 10.0, 16, 32
    X, Z = S.nested_grid(n, box)
    i, j = np.round(X * n / box - 0.5).astype(int), np.round(Z * n / box - 0.5).astype(int)
    if where == "strip":  # one pass of a lattice: a band of the box
        sel = i < n // 8
    elif where == "corner":
        sel = (i < n // 4) & (j < n // 4)
    else:  # the skewers of 32^2 that 16^2 does not hold, the first quarter of them (one pass of an extension)
        sel = (i % 2 == 1) | (j % 2 == 1)
        sel &= np.cumsum(sel) <= sel.sum() // 4
    X, Z = X[sel], Z[sel]
    paths = cx.StraightPaths(np.column_stack([X, 0 * X, Z]), np.tile([0.0, 1.0, 0.0], (X.size, 1)), np.full(X.size, box), box, 1)
    G = int(np.ceil(np.sqrt(X.size / size)))
    square = np.floor(X / (box / G)).astype(int) * G + np.floor(Z / (box / G)).astype(int)
    assert np.bincount(square).max() > 2 * size  # the squares of the grid alone: tiles of several times tile_size
    tile = stream.tile_skewers(paths, size)
    counts = np.bincount(tile)
    assert set(np.unique(tile)) == set(range(tile.max() + 1)) and counts.max() <= size
    assert tile.max() + 1 == sum(-(-c // size) for c in np.bincount(square) if c)
    for k in range(tile.max() + 1):
        m = tile == k
        assert np.unique(square[m]).size == 1  # a piece of one square
        side = max(np.ptp(X[m]), np.ptp(Z[m])) / (box / n)  # in lattice spacings
        assert side <= 2 * np.sqrt(counts[k]), (k, side, counts[k])  # compact: not a strip of the square


def _setup(n=6):
    reader = ArepoHDF5Reader(snapshot_dir("TNG50-4"), 25)
    H = reader.header
    X, Z = S.nested_grid(n, H.box_cMpc)
    cofm = np.column_stack([X, np.zeros_like(X), Z])
    return reader, H, cofm


@pytest.mark.tng
def test_every_tile_holds_every_cell_within_reach():
    """The crossings of every skewer from its tile's cells are those from the gather route's selection (the k-d tree on
    the sampling points): the same cells, the same boundaries."""
    reader, H, cofm = _setup()
    paths, _ = stream.box_skewers(cofm, S.AXIS, H.box_cMpc, H.cosmology(), H.a)
    tile_of = stream.tile_skewers(paths, 9)  # four tiles of nine skewers
    store, info = stream.stream_cells(
        reader, paths, tile_of, list(LINES.species_keys), {"default": S.DEFAULT_CELLS}, keep_ids=True
    )
    assert info["n_needed"] == store.n_cells and int(tile_of.max()) == 3
    b = SkewerBundle.axis_aligned(cofm, S.AXIS, H.box_cMpc, 0.25 / H.velfac_kms_per_cMpc, H.cosmology(), a_ref=H.a)
    gas = select_cells_near_paths(reader, np.asarray(b.host["points"]), mode="voronoi")
    ref = cx.straight_crossings(paths, np.asarray(gas.positions, np.float64), np.cbrt(np.asarray(gas.volumes, np.float64)))
    for k in range(4):
        sk = np.flatnonzero(tile_of == k)
        idx = store.tile_cells[store.tile_start[k] : store.tile_start[k + 1]]
        got = cx.straight_crossings(paths.take(sk), store.pos[idx], store.size[idx].astype(np.float64))
        for i, s in enumerate(sk):
            a = slice(got.start[i], got.start[i + 1])
            r = slice(ref.start[s], ref.start[s + 1])
            assert np.array_equal(store.ids[idx][got.cell[a]], np.asarray(gas.ids)[ref.cell[r]]), (k, s)
            np.testing.assert_allclose(got.s_lo[a], ref.s_lo[r], rtol=0, atol=1e-6)  # float32 sizes in the store


@pytest.mark.tng
def test_tau_of_clustered_skewers_does_not_depend_on_their_tiles():
    """Skewers in a corner of the box (36 of a 24^2 lattice), in one tile (``tile_size=36``) or in the nine pieces of at
    most four that ``tile_skewers`` cuts the one square of its 3 x 3 grid into (``tile_size=4``): the same tau."""
    reader, H, _ = _setup()
    X, Z = S.nested_grid(24, H.box_cMpc)
    sel = (X < H.box_cMpc / 4) & (Z < H.box_cMpc / 4)
    cofm = np.column_stack([X[sel], np.zeros(sel.sum()), Z[sel]])
    paths, frame = stream.box_skewers(cofm, S.AXIS, H.box_cMpc, H.cosmology(), H.a)
    tile = stream.tile_skewers(paths, 4)
    assert len(paths) == 36 and tile.max() + 1 == 9 and np.bincount(tile).max() <= 4
    nb, dv = H.pixel_grid(4.0)
    v = (np.arange(nb) + 0.5) * dv
    one = np.asarray(stream.stream_optical_depth(reader, paths, frame, v, LINES, tile_size=36), np.float64)
    nine = np.asarray(stream.stream_optical_depth(reader, paths, frame, v, LINES, tile_size=4), np.float64)
    np.testing.assert_allclose(nine, one, rtol=tol(1e-12, 1e-6), atol=0)


@pytest.mark.tng
def test_the_two_routes_agree():
    """``strategy="stream"`` (the exact cell crossings) and ``"gather"`` (the pieces of the dual segments of the sampling
    points, ``stream.GATHER_DEPOSITION``) of ``snapshot_optical_depth`` on the same axis-aligned skewers: the same tau to
    the precision of the pieces, which improves with finer sampling down to the float32 rounding of the stream's store
    (n, T and the velocities in float32); ``"auto"`` takes the stream for axis-aligned skewers."""
    reader, H, cofm = _setup(4)
    nb, dv = H.pixel_grid(1.0)
    v = (np.arange(nb) + 0.5) * dv
    rms = {}
    for kms in (20.0, 1.0):
        b = SkewerBundle.axis_aligned(cofm, S.AXIS, H.box_cMpc, kms / H.velfac_kms_per_cMpc, H.cosmology(), a_ref=H.a)
        t_s, i_s = snapshot_optical_depth(reader, b, v, LINES, strategy="auto", physics=S.DEFAULT_CELLS, return_info=True)
        t_g, i_g = snapshot_optical_depth(reader, b, v, LINES, strategy="gather", physics=S.DEFAULT_CELLS, return_info=True)
        assert i_s["strategy"] == "stream" and i_g["strategy"] == "gather"
        dF = np.exp(-np.asarray(t_s, np.float64)) - np.exp(-np.asarray(t_g, np.float64))
        with figures.images(
            f"TNG50-4 flux of the stream route, a point every {kms:g} km/s",
            "the gather route",
            name=f"{kms:g}kms",
            tol=tol(1e-5, 2e-5),
            xlabel="v",
            ylabel="skewer",
            clabel="F",
            cmap="flux",
            extent=(v[0], v[-1], -0.5, dF.shape[1] - 0.5),
        ) as fig:
            for j, ln in enumerate(LINES.lines):
                fig.add(np.exp(-np.asarray(t_s[j], np.float64)), np.exp(-np.asarray(t_g[j], np.float64)), label=ln.id)
            assert np.max(np.abs(dF)) < tol(1e-5, 2e-5)
        rms[kms] = float(np.sqrt(np.mean(dF[0] ** 2)))
    assert rms[1.0] < rms[20.0] < 2e-6  # converging with finer sampling (measured: 6e-7 at 20 km/s, 2e-7 at 1 km/s)


@pytest.mark.tng
def test_store_layout_and_memory():
    """The store's bytes are its layout (32 bytes per cell, 16 per configuration for two species, 4 per (cell, tile)
    pair; 8 more per cell with the ids), and the memory of the pass's blocks goes back to the system (the anonymous memory after the pass is the
    store's, within the interpreter's and JAX's own)."""
    reader, H, cofm = _setup(8)
    paths, _ = stream.box_skewers(cofm, S.AXIS, H.box_cMpc, H.cosmology(), H.a)
    tile_of = stream.tile_skewers(paths, 16)
    before = rss_anon_GB()
    store, info = stream.stream_cells(
        reader, paths, tile_of, list(LINES.species_keys), {"a": S.DEFAULT_CELLS, "b": S.DEFAULT_CELLS}
    )
    n, pairs = store.n_cells, store.tile_cells.size
    assert store.ids is None and store.tile_cells.dtype == np.int32 and store.vel.shape == (n,)
    assert store.nbytes == n * (24 + 4 + 4) + 2 * n * 16 + 4 * pairs
    assert rss_anon_GB() - before < store.nbytes / 1e9 + 1.5
    kept, _ = stream.stream_cells(reader, paths, tile_of, list(LINES.species_keys), {"a": S.DEFAULT_CELLS}, keep_ids=True)
    assert kept.nbytes == n * (24 + 4 + 4 + 8) + n * 16 + 4 * pairs and np.all(np.diff(kept.ids) > 0)  # in snapshot order


@pytest.mark.tng
def test_pass_statistics_and_tile_timeline():
    """The diagnostics of the pass and the tiles (read-only): the blocks' rows add up to the snapshot, the needed rows to
    the store, every needed cell has a pair; the tiles' timeline is ordered and the store's components add up."""
    reader, H, cofm = _setup(n=8)
    paths, frame = stream.box_skewers(cofm, S.AXIS, H.box_cMpc, H.cosmology(), H.a)
    tile_of = stream.tile_skewers(paths, 16)
    marks = []
    store, info = stream.stream_cells(
        reader, paths, tile_of, list(LINES.species_keys), {"default": S.DEFAULT_CELLS}, marker=marks.append
    )
    assert marks == ["pass", "assemble"]
    B = info["blocks"]
    assert sum(b["rows"] for b in B) == H.n_gas and sum(b["needed"] for b in B) == store.n_cells
    assert sum(b["pairs"] for b in B) >= store.n_cells and all(b["tests"] >= b["pairs"] - 1e-9 for b in B)
    assert all(set(b["read"]) >= set(stream.GEOMETRY) for b in B)
    assert (
        sum(info["store_bytes"].values()) == store.nbytes + store.tile_start.nbytes
    )  # the components also count the CSR offsets
    nb, dv = H.pixel_grid(4.0)
    v = (np.arange(nb) + 0.5) * dv
    _, ti = stream.tiles_optical_depth(store, "default", paths, tile_of, frame, v, LINES)
    for r in ti["rows"]:
        assert r["prep_start"] <= r["prep_end"] <= r["tau_start"]["tau"] <= r["tau_end"]["tau"]
        assert r["contributions_bytes"] > 0 and len(r["n_contributions"]) == 2
        assert all("evaluations" in e for e in r["engine"]["tau"])


def rss_anon_GB() -> float:
    """Anonymous resident memory of this process [GB] (RssAnon)."""
    with open("/proc/self/status") as f:
        return next(int(ln.split()[1]) / 1e6 for ln in f if ln.startswith("RssAnon:"))


# ----------------------------------------------------------------------------------------------------
# The snapshot's remaining entry points on TNG50-4 (marker tng): redshift space, the slab map, SimulationSkewers from a
# bundle (crossings, pieces, optical depth), the options' replace, the streaming route as one call, the column of the
# absorbers, fake_spectra's chords, the engine's warm-up, and the midpoint accuracy in its own process
@pytest.mark.tng
@pytest.mark.slow
def test_the_snapshot_entry_points():
    from skewerjax.core import LineBundle, SkewerBundle, compute_optical_depth, redshift_space_cells
    from skewerjax.core import crossings as cx
    from skewerjax.core.absorbers import SnapshotFrame, chord_contributions
    from skewerjax.simulations import (
        HI,
        ArepoHDF5Reader,
        ExtractionOptions,
        IntegrationOptions,
        SimulationSkewers,
        modes,
        slab_projection,
    )
    from skewerjax.simulations import stream as st

    reader = ArepoHDF5Reader(snapshot_dir("TNG50-4"), 25)
    H = reader.header
    L, AH = H.box_cMpc, H.velfac_kms_per_cMpc
    lya = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")
    slab = slab_projection(reader, 3, L / 2, 1.0, n_pix=32)
    assert slab["sigma"].shape == (32, 32) and slab["n_cells"] > 0
    assert ExtractionOptions().replace(mass_unit="proton").mass_unit == "proton"
    assert IntegrationOptions().replace(frame="snapshot").frame == "snapshot"
    cofm = np.array([[L / 4, 0.0, L / 4], [L / 2, 0.0, L / 3]])
    b = SkewerBundle.axis_aligned(cofm, 2, L, 0.5 / AH, H.cosmology(), a_ref=H.a)
    sk = SimulationSkewers.from_bundle(reader, b)
    cr = sk.crossings()
    assert np.all((cr.cell >= 0).sum(-1) > 0) and np.allclose(((cr.s_hi - cr.s_lo) * (cr.cell >= 0)).sum(-1), L, rtol=1e-6)
    p = sk.pieces(HI, lya)
    v, tau = sk.optical_depth(lya)
    tau_p = np.asarray(compute_optical_depth(p, v, lya))
    assert np.all(np.isfinite(tau)) and np.allclose(tau_p, tau[0:1] if tau.ndim == 3 else tau, rtol=1e-3, atol=1e-6)
    A = sk.absorbers(HI)
    col = A.column_cm2()
    assert col.shape == A.n.shape and np.all(col >= 0) and np.isclose(col.sum(-1).sum(), sk.column_per_pixel(HI).sum(), rtol=1e-3)
    cells = sk.to_cells(HI)
    rs = redshift_space_cells(cells, 1, AH, species="HI")
    assert len(rs) == len(cells) and not np.allclose(np.asarray(rs.positions)[:, 1], np.asarray(cells.positions)[:, 1])
    paths, frame = st.box_skewers(cofm, 2, L, H.cosmology(), H.a)
    nb, dv = H.pixel_grid(4.0)
    vv = (np.arange(nb) + 0.5) * dv
    t_stream = st.stream_optical_depth(reader, paths, frame, vv, lya, tile_size=2)
    t_stream = t_stream[0] if isinstance(t_stream, tuple) else t_stream
    assert np.all(np.isfinite(np.asarray(t_stream)))
    one = paths.take([0])
    sel = np.asarray(cells.positions)
    ch = cx.straight_chords(one, sel, np.asarray(cells.size_cMpc, dtype=np.float64))
    cm = chord_contributions(
        ch,
        cells,
        lya,
        SnapshotFrame(H.a, AH, path_length=np.full(1, L)),
        one.direction,
        one.length,
        L,
        chord_weight=1 / 8,
        a_eff=H.a,
        b_constants="fake_spectra",
        hubble_flow="linear",
        aH_ref=AH,
    )
    assert len(cm[0]) == ch.cell.size and np.all(cm[0].amp >= 0)
    cm_new = chord_contributions(  # fake_spectra bee01c8's chords (the matched mode): the whole column, 8/7 of 2aebe44's
        ch,
        cells,
        lya,
        SnapshotFrame(H.a, AH, path_length=np.full(1, L)),
        one.direction,
        one.length,
        L,
        chord_quadrature="trapezoid",
        a_eff=H.a,
        b_constants="fake_spectra_amu",
        hubble_flow="linear",
        aH_ref=AH,
    )
    np.testing.assert_allclose(cm_new[0].amp.sum(), 8 / 7 * cm[0].amp.sum(), rtol=1e-12)
    assert cm_new[0].ngrid.min() >= 16 and cm_new[0].ngrid.max() <= 256
    crs = cx.straight_crossings(one, sel, np.asarray(cells.size_cMpc, dtype=np.float64))
    assert np.isclose(crs.length[crs.cell >= 0].sum(), L, rtol=1e-6)
    rec = modes.midpoint_accuracy_process(snapshot_dir("TNG50-4"), 25, n=2, spacings=(1.0, 4.0), precision="float32")
    assert rec["midpoint"]["1"]["HI-LyA:rms_dF"] < rec["midpoint"]["4"]["HI-LyA:rms_dF"]
