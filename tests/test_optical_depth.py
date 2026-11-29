"""The optical depth: the sum over pieces against closed forms, the Voigt function, the integrated profile and the windowed
engine (and its diagnostics, its per-cell schemes), and every numerical function under jit and vmap."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import wofz

import skewerjax.core.tau_engine as pc
from skewerjax.core import (
    Cosmology,
    LineBundle,
    Pieces,
    SkewerBundle,
    cell_pieces,
    cells_from_values,
    compute_optical_depth,
    line_elements,
    optical_depth_from_pieces,
    optical_depth_sharded,
    path_geometry,
    phys,
    plane_points,
)
from skewerjax.core import analytic as an
from skewerjax.core import crossings as cx
from skewerjax.core import optical_depth as od
from skewerjax.core import skewers as skw
from skewerjax.core import spectral as sp_
from skewerjax.core import tau_engine as te
from skewerjax.core import voigt as V
from skewerjax.core import voigt_integral as vi
from skewerjax.core.line_profiles import PROFILE_MODES, line_profiles, voigt_line_profiles, voigt_width_kms, voigt_widths_GHz
from skewerjax.core.voigt import harris_H, harris_H4
from skewerjax.simulations import PowerLawGRF, interpolate_periodic

import diagnostic_figures as figures
from analytic_cases import LINES3, NULL3, radiation_natural, radiation_thermal, static_natural, static_thermal
from helpers import float64_only, raises, ramp_pieces, tol
from helpers import uniform_skewer as uniform

# ----------------------------------------------------------------------------------------------------
# The optical depth tau = sum over pieces (``core.optical_depth``; review notes, Eq. tau_straight_los)
LYA = LineBundle(["HI-LyA"], ref_line_id="HI-LyA")


# --------------------------------------------------------------------------- periodicity and frames
def test_velocity_period_options():
    sb, f, _, _ = uniform()
    p = cell_pieces(f, LYA, skewer_bundle=sb, a_dagger=0.302)
    P = float(p.velocity_span_kms[0])
    v = (np.arange(800) + 0.5) * P / 800
    t_no = np.asarray(compute_optical_depth(p, v, LYA))
    t_T = np.asarray(compute_optical_depth(p, v, LYA, velocity_period=True))
    t_P = np.asarray(compute_optical_depth(p, v, LYA, velocity_period=P))
    assert np.array_equal(t_T, t_P), "True = the skewer's own span"
    assert np.array_equal(t_no, np.asarray(compute_optical_depth(p, v, LYA, velocity_period=False)))
    assert t_T[0, 0, 0] > t_no[0, 0, 0] and t_T[0, 0, -1] > t_no[0, 0, -1], "the wings re-enter at both ends"
    with pytest.raises(ValueError):
        compute_optical_depth(p, v, LYA, velocity_period=-1.0)


def one_piece(v_c, P, log_N=17.0):
    """One static piece whose line centre is v_c (a = a_dagger, the velocity sets v_c)."""
    a, L_m = 0.3, 1e-3 * phys.Mpc_to_m
    n_com = 10**log_N / (1e-3 * 3.085678e24 * a) * a**3
    u = -phys.c_kms * np.tanh(v_c / phys.c_kms)
    one = lambda x: jnp.full((1, 1, 1), x)
    return Pieces(
        a_dagger=jnp.full((1, 1), a),
        scale_factor=jnp.full((1, 1), a),
        length_m=jnp.full((1, 1), L_m),
        temperature=one(1e4),
        turbulence=one(0.0),
        collisional=one(0.0),
        los_velocity=one(u),
        number_density=one(n_com),
        width_kms=one(0.0),
        velocity_span_kms=jnp.full(1, P),
    )


def test_the_two_periodic_effects():
    P = 1000.0
    v = (np.arange(2000) + 0.5) * P / 2000
    # (i) a line centre outside the period absorbs at v_c - P
    t = np.asarray(compute_optical_depth(one_piece(P + 40.0, P), v, LYA, velocity_period=True))[0, 0]
    assert abs(v[np.argmax(t)] - 40.0) < 1.0
    assert np.asarray(compute_optical_depth(one_piece(P + 40.0, P), v, LYA))[0, 0].max() < 1e-3 * t.max(), "no wrap: off the grid"
    # (ii) a line centre inside, at the edge: its wing re-enters at small v
    t2 = np.asarray(compute_optical_depth(one_piece(P - 30.0, P), v, LYA, velocity_period=True))[0, 0]
    t2n = np.asarray(compute_optical_depth(one_piece(P - 30.0, P), v, LYA))[0, 0]
    assert t2[v < 20].max() > 1e3 * t2n[v < 20].max()


def test_reference_frame_is_the_shifted_evaluation():
    two = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    sb, f1, _, _ = uniform()
    f = f1.merge_species(
        [
            f1,
            cells_from_values(
                f1.positions, None, {"SiIII": f1.species["HI"]["number_density"]}, temperature=1e4, volumes=f1.volumes
            ),
        ]
    )
    v = jnp.linspace(-3000.0, 1000.0, 801)
    t_ref = np.asarray(compute_optical_depth(sb, v, two, f, a_dagger=0.302, line_frame="reference", resolution_tolerance=None))
    t_si = np.asarray(compute_optical_depth(sb, v + float(two.delta_v[1]), two, f, a_dagger=0.302, resolution_tolerance=None))[1]
    t_ly = np.asarray(compute_optical_depth(sb, v, two, f, a_dagger=0.302, resolution_tolerance=None))[0]
    assert np.allclose(t_ref[1], t_si, rtol=1e-12, atol=0), "line j on the reference axis = line j at v + delta_v_j"
    assert np.array_equal(t_ref[0], t_ly), "the reference line is unchanged"


@float64_only
def test_reference_frame_wraps_a_shift_beyond_the_period():
    """``line_frame="reference"`` with ``velocity_period``: every line is evaluated at v + delta_v_j and the detuning
    takes its nearest periodic image, so a line whose offset exceeds the period (Lya-Si II 1193 and 1190, 5571 and 6294
    km/s, against a period of 1000 km/s here, 3962 km/s in TNG50-4) lands at delta_v_j mod P: delta_v_j and delta_v_j + n
    P give the same tau (to rounding), for every line of the default bundle (``simulations.LINE_IDS``)."""
    from skewerjax.simulations import LINE_IDS

    lb = LineBundle(list(LINE_IDS), ref_line_id=LINE_IDS[0])
    P = 1000.0
    one = one_piece(40.0, P)
    tile = lambda x: jnp.repeat(x, lb.n_lines, axis=0)  # the same piece for every line
    pieces = Pieces(
        **{
            k: (
                tile(getattr(one, k))
                if k in ("temperature", "turbulence", "collisional", "los_velocity", "number_density", "width_kms")
                else getattr(one, k)
            )
            for k in (
                "a_dagger",
                "scale_factor",
                "length_m",
                "temperature",
                "turbulence",
                "collisional",
                "los_velocity",
                "number_density",
                "width_kms",
                "velocity_span_kms",
            )
        }
    )
    v = (np.arange(2000) + 0.5) * P / 2000
    dv = np.asarray(lb.delta_v)
    assert np.all(np.abs(dv[2:]) > P), "the Si II offsets exceed the period"
    ref = np.asarray(
        compute_optical_depth(pieces, v, lb, line_frame="reference", velocity_period=True, resolution_tolerance=None)
    )
    for n in (-3, 0, 2, 7):  # each line on its own axis, shifted by delta_v_j + n P
        grids = jnp.asarray(v[None, :] + dv[:, None] + n * P)
        own = np.asarray(compute_optical_depth(pieces, grids, lb, velocity_period=True, resolution_tolerance=None))
        np.testing.assert_allclose(own, ref, rtol=1e-9, atol=1e-12 * ref.max())
    for j in range(lb.n_lines):  # the centre at v_c - delta_v_j folded into the period
        want = np.mod(40.0 - dv[j], P)
        assert abs(v[np.argmax(ref[j, 0])] - want) < 1.0, (j, want)


# --------------------------------------------------------------------------- closed forms of uniform gas
def _max_dF(tau, ref):
    return float(np.max(np.abs(np.exp(-np.asarray(tau)) - np.exp(-np.asarray(ref)))))


def test_static_gas_matches_the_closed_forms():
    for case, what, lb in ((static_natural, "T = 0: Lorentzians", LINES3), (static_thermal, "A21 = 0: Gaussians", NULL3)):
        v, tau, ref = case()
        with figures.curves(
            f"F of static uniform gas ({what})", "the closed form", name=case.__name__, tol=1e-6, xlabel="v", ylabel="F"
        ) as fig:
            k = np.asarray(tau).shape[1] // 2  # the middle skewer of the plane
            for j, ln in enumerate(lb.lines):
                fig.add(v, np.exp(-np.asarray(tau)[j, k]), np.exp(-np.asarray(ref)[j, k]), label=ln.id)
            assert _max_dF(tau, ref) <= 1e-6, case.__name__  # over 3 lines


def test_radiation_domination_natural_lines_are_flagged():
    *_, rep = radiation_natural()
    assert float(np.min(rep["max_ratio"])) > 0.25  # the resolution check flags them


def _thermal_errors(points, **kw):
    return np.array(
        [
            np.max(np.abs(np.exp(-np.asarray(t)) - np.exp(-np.asarray(r))), axis=(1, 2))
            for _, t, r in (radiation_thermal(n, **kw) for n in points)
        ]
    )  # (n_resolutions, n_lines)


MIDPOINT = dict(deposition="voronoi_segments", profile_integration="midpoint")  # the earlier default: pieces of dual segments


def test_radiation_domination_thermal_converges():
    """The default (cell crossings, the integrated profile) is exact at any sampling (the analytic radiation-dominated
    thermal lines to float32 rounding); the midpoint sum over dual-segment pieces converges at second order: the error
    falls ~N^-2 when the points double (from 84 points on)."""
    errs = _thermal_errors((84, 168))
    if figures.enabled():
        v, t, r = radiation_thermal(84)
        with figures.curves(
            "F of hot gas in a radiation-dominated universe (84 points)",
            "the closed form",
            tol=tol(1e-6, 3e-5),
            xlabel="v",
            ylabel="F",
        ) as fig:
            for j, ln in enumerate(NULL3.lines):
                for k in range(np.asarray(t).shape[1]):
                    fig.add(v, np.exp(-np.asarray(t)[j, k]), np.exp(-np.asarray(r)[j, k]), label=f"{ln.id} skewer {k}")
    assert float(errs.max()) <= tol(1e-6, 3e-5), errs  # the linear weight of each crossing: O((W g)^2) in float64
    errs = _thermal_errors((84, 168), **MIDPOINT)
    assert float(np.min(errs[:-1] / errs[1:])) > 2.5, errs
    assert float(errs[-1].max()) <= 1e-1, errs


@pytest.mark.slow
def test_radiation_domination_thermal_converges_full():
    """The full scan (42 to 336 points): from 84 points every step is in the N^-2 regime (42 points is pre-asymptotic
    for the hot line), and 336 points reach max |dF| <= 1e-2."""
    errs = _thermal_errors((42, 84, 168, 336), **MIDPOINT)[1:]
    assert float(np.min(errs[:-1] / errs[1:])) > 2.5, errs
    assert float(errs[-1].max()) <= 1e-2, errs


# --------------------------------------------------------------------------- the density conversion a_eff
@float64_only
def test_a_eff_density_conversion():
    """``a_eff``: None is the per-piece a_p^-2 (the same tau as without the option, bit for bit); a scalar is a_eff^-2
    for every piece, i.e. the densities rescaled by (a_p / a_eff)^2 with the line centres, widths and detuning untouched;
    traced in the kernel (no recompilation per value) and differentiable, d tau / d a_eff = -2 tau / a_eff; a value that
    is not a finite positive scalar raises, a value > 1 warns."""
    import warnings
    from dataclasses import replace

    smp, v, lb = ramp_pieces()
    t0 = np.asarray(compute_optical_depth(smp, v, lb, resolution_tolerance=None))
    assert np.array_equal(np.asarray(compute_optical_depth(smp, v, lb, a_eff=None, resolution_tolerance=None)), t0)
    a_eff = 0.27
    scaled = replace(smp, number_density=smp.number_density * (smp.scale_factor[None] / a_eff) ** 2)
    t_ref = np.asarray(compute_optical_depth(scaled, v, lb, resolution_tolerance=None))
    t_a = np.asarray(compute_optical_depth(smp, v, lb, a_eff=a_eff, resolution_tolerance=None))
    np.testing.assert_allclose(t_a, t_ref, rtol=1e-12, atol=1e-14 * t_ref.max())
    assert np.max(np.abs(t_a - t0)) > 1e-3 * t0.max(), "the a_p of the pieces differ from a_eff"
    n0 = optical_depth_from_pieces._cache_size()
    for a in (0.25, 0.3, 0.35):
        optical_depth_from_pieces(smp, v, lb, a_eff=a)
    assert optical_depth_from_pieces._cache_size() - n0 <= 1, "a_eff is traced: one compilation for every value"
    g = jax.grad(lambda a: jnp.sum(optical_depth_from_pieces(smp, v, lb, a_eff=a)))(a_eff)
    np.testing.assert_allclose(float(g), -2.0 * t_a.sum() / a_eff, rtol=1e-7)  # the gradient under jit: the dense sum
    for bad in (-1.0, np.inf, np.ones(2)):
        with pytest.raises(ValueError, match="a_eff"):
            compute_optical_depth(smp, v, lb, a_eff=bad, resolution_tolerance=None)
    with warnings.catch_warnings(record=True) as caught:  # 1 + z typed for 1 / (1 + z): a warning, not an error
        warnings.simplefilter("always")
        t4 = np.asarray(compute_optical_depth(smp, v, lb, a_eff=4.0, resolution_tolerance=None))
    assert any("a_eff = 4 > 1" in str(w.message) for w in caught)
    np.testing.assert_allclose(t4, t_a * (a_eff / 4.0) ** 2, rtol=1e-12)


# --------------------------------------------------------------------------- precision, sharding, devices
@float64_only
def test_float32_is_opt_in_and_close():
    smp, v, lb = ramp_pieces()
    t64 = np.asarray(optical_depth_from_pieces(smp, v, lb))
    t32 = np.asarray(optical_depth_from_pieces(smp, v, lb, dtype="float32"))
    assert t32.dtype == t64.dtype == np.float64  # cast back to the input precision
    assert np.max(np.abs(np.exp(-t32) - np.exp(-t64))) < 1e-4


def test_sharded_one_device_is_identical():
    smp, v, lb = ramp_pieces()
    assert np.array_equal(np.asarray(optical_depth_sharded(smp, v, lb)), np.asarray(optical_depth_from_pieces(smp, v, lb)))


SCRIPT = """
import os; os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"; os.environ["JAX_PLATFORMS"] = "cpu"
import sys; sys.path.insert(0, {tests!r})
import numpy as np, jax; jax.config.update("jax_enable_x64", True)
from helpers import ramp_pieces
from skewerjax.core import optical_depth_sharded, optical_depth_from_pieces
assert len(jax.devices()) == 4
smp, v, lb = ramp_pieces(7)                                          # 7 skewers on 4 devices: padded
assert np.array_equal(np.asarray(optical_depth_sharded(smp, v, lb)), np.asarray(optical_depth_from_pieces(smp, v, lb)))
P = np.linspace(300.0, 360.0, 7)                                     # one period per skewer, sharded with the skewers
assert np.array_equal(np.asarray(optical_depth_sharded(smp, v, lb, velocity_period=P)),
                      np.asarray(optical_depth_from_pieces(smp, v, lb, velocity_period=P)))
assert np.array_equal(np.asarray(optical_depth_sharded(smp, v, lb, a_eff=0.3)),        # a_eff replicated on every device
                      np.asarray(optical_depth_from_pieces(smp, v, lb, a_eff=0.3)))
"""


def test_sharded_four_cpu_devices_is_identical():
    """In a separate process: the device count is fixed when JAX starts."""
    tests = str(Path(__file__).resolve().parent)
    p = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(tests=tests)],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "XLA_FLAGS"},
    )
    assert p.returncode == 0, p.stderr[-2000:]


def test_jit_of_the_pieces_path():
    smp, v, lb = ramp_pieces(3)
    f = jax.jit(lambda s, vv: optical_depth_from_pieces(s, vv, lb))
    assert np.allclose(np.asarray(f(smp, v)), np.asarray(optical_depth_from_pieces(smp, v, lb)), rtol=1e-12, atol=0)


@pytest.mark.gpu
def test_gpu_matches_cpu():
    smp, v, lb = ramp_pieces(3)
    gpu, cpu = jax.devices("gpu")[0], jax.devices("cpu")[0]
    on = lambda dev: np.asarray(optical_depth_from_pieces(jax.device_put(smp, dev), jax.device_put(v, dev), lb))
    t_cpu, t_gpu = on(cpu), on(gpu)
    assert np.max(np.abs(t_gpu - t_cpu)) <= 1e-10 * np.max(t_cpu)


# --------------------------------------------------------------------------- the Hubble flow of the line centres
@float64_only
def test_hubble_flow_option():
    """``hubble_flow``: "exact" (default) is the current tau, bit for bit; "linear" puts the line centres at V_H(0) +
    (aH)_ref y (the frame's aH at the first point by default; ``Pieces.path_cMpc``, ``aH_first``, ``vH_first``), which
    departs from the exact c ln(a_dagger / a(y)) at second order only; aH_ref is traced (one compilation for every value)
    and differentiable; the period of ``velocity_period=True`` is |(aH)_ref| L and the widths of the resolution check
    |(aH)_ref| l_p, so the window fraction over one period stays 1; in a ``SnapshotFrame`` (its Hubble flow is in the
    injected velocity) the two options give the same tau."""
    import warnings
    from dataclasses import replace

    from skewerjax.core import SnapshotFrame, velocity_span

    sb, f, pos, a = uniform()
    p = cell_pieces(f, LYA, skewer_bundle=sb, a_dagger=0.302)
    P = float(p.velocity_span_kms[0])
    v = (np.arange(400) + 0.5) * P / 400
    t0 = np.asarray(compute_optical_depth(p, v, LYA, velocity_period=True))
    assert np.array_equal(t0, np.asarray(compute_optical_depth(p, v, LYA, velocity_period=True, hubble_flow="exact")))
    # the path fields: y from the first point, aH and V_H there (a_dagger = a at the last point here: V_H(0) != 0)
    s = np.asarray(p.path_cMpc)[0]
    assert s.min() >= 0 and float(p.path_length_cMpc[0]) == pytest.approx(pos[0, -1, 0] - pos[0, 0, 0], rel=1e-12)
    lna = np.log(a[0, 0])
    aH0 = -phys.c_kms * np.gradient(lna[:3], pos[0, :3, 0], edge_order=2)[0]  # second order, one-sided
    assert float(p.aH_first[0]) == pytest.approx(aH0, rel=1e-6) and float(p.vH_first[0]) == pytest.approx(
        phys.c_kms * np.log(0.302 / 0.30), rel=1e-9
    )
    # a regular skewer, a log-linear in y and a_dagger at the first point: the period is |aH| L, the window holds the
    # whole column, and the line centres differ from the exact ones at second order only
    from skewerjax.core import SkewerBundle, cells_from_values

    n_pt, L = 801, 2.0
    xq = np.zeros((1, n_pt, 3))
    xq[0, :, 0] = np.linspace(0.0, L, n_pt)
    aq = np.exp(np.linspace(np.log(0.302), np.log(0.300), n_pt))[None, None]
    sbq = SkewerBundle(spatial_points=jnp.asarray(xq), manual_scale_factors=jnp.asarray(aq), a0=0.302, ICs_defined_at_index=0)
    cq = cells_from_values(xq[0], None, {"HI": np.full(n_pt, 1e-12)}, temperature=1e4, volumes=np.full(n_pt, (L / n_pt) ** 3))
    q = cell_pieces(cq, LYA, skewer_bundle=sbq)
    aHq = phys.c_kms * np.log(0.302 / 0.300) / L
    assert float(q.aH_first[0]) == pytest.approx(aHq, rel=1e-9) and abs(float(q.vH_first[0])) < 1e-9
    P_lin = float(velocity_span(q, "linear")[0])
    assert P_lin == pytest.approx(aHq * L, rel=1e-9) and P_lin == pytest.approx(float(q.velocity_span_kms[0]), rel=1e-9)
    vq = (np.arange(400) + 0.5) * P_lin / 400
    te, info_e = compute_optical_depth(q, vq, LYA, velocity_period=True, return_info=True)
    tl, info_l = compute_optical_depth(q, vq, LYA, hubble_flow="linear", velocity_period=True, return_info=True)
    np.testing.assert_allclose(info_l["velocity_period"], P_lin, rtol=1e-12)
    np.testing.assert_allclose(info_l["window_fraction"], 1.0, rtol=1e-4)  # one period holds the whole column
    np.testing.assert_allclose(np.asarray(tl), np.asarray(te), rtol=1e-6), "a linear in y: the same line centres"
    # the resolution check uses |aH_ref| l_p: a large (aH)_ref widens the pieces
    for h, warned in ((aHq, False), (1e5 * aHq, True)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compute_optical_depth(
                q, vq, LYA, hubble_flow="linear", aH_ref=h, resolution_tolerance=0.25, profile_integration="midpoint"
            )
        assert any("too wide" in str(w.message) for w in caught) == warned
    aH0 = float(q.aH_first[0])
    p = q
    v = vq
    with pytest.raises(ValueError, match="aH_ref"):
        compute_optical_depth(p, v, LYA, aH_ref=aH0)  # exact has no aH_ref
    with pytest.raises(ValueError, match="hubble_flow"):
        compute_optical_depth(p, v, LYA, hubble_flow="quadratic")
    with pytest.raises(ValueError, match="path"):
        compute_optical_depth(replace(p, path_cMpc=None), v, LYA, hubble_flow="linear")
    # SnapshotFrame: one a, the Hubble flow in the velocity: linear == exact (to the rounding of the pieces' extents)
    L = float(pos[0, -1, 0])
    fr = SnapshotFrame(a_snap=0.3, velfac=80.0, path_length=np.array([L]))
    ps = cell_pieces(f, LYA, skewer_bundle=sb, frame=fr)
    vs = (np.arange(300) + 0.5) * 80.0 * L / 300
    te = np.asarray(compute_optical_depth(ps, vs, LYA, velocity_period=True))
    tl = np.asarray(compute_optical_depth(ps, vs, LYA, velocity_period=True, hubble_flow="linear"))
    np.testing.assert_allclose(te, tl, rtol=tol(1e-9, 1e-6))
    assert float(velocity_span(ps, "linear")[0]) == pytest.approx(80.0 * L, rel=1e-12)


# ----------------------------------------------------------------------------------------------------
# The Voigt function V(x; sigma, gamma) (``core.voigt``; review notes, Eq. line_profile)
X = jnp.linspace(-60.0, 60.0, 4801)
PAIRS = [(s, g) for s in (0.3, 1.0, 3.0) for g in (0.003, 0.1, 1.0, 3.0)]


def test_exojax_and_convolution_against_wofz():
    worst = {"ExoJAX": 0.0, "convolution": 0.0, "unresolved": 0.0}
    dx_fine = float(X[1] - X[0]) / 4
    xn = np.asarray(X)
    fig = figures.curves(
        "The Voigt function of ExoJAX", "SciPy's wofz", residual="ratio", tol=1e-4, xlabel="x", ylabel="V(x; σ, γ)", logy=True
    )
    for s, g in PAIRS:
        ref = V.voigt_scipy(xn, np.asarray(s), np.asarray(g))
        core = ref > 1e-3 * ref.max()  # the line, not the far wings
        got = np.asarray(V.voigt_exojax(X, jnp.asarray(s), jnp.asarray(g)))
        fig.add(xn, got, ref, mask=core, label=f"σ = {s:g}, γ = {g:g}")
        worst["ExoJAX"] = max(worst["ExoJAX"], float(np.max(np.abs(got[core] / ref[core] - 1))))
        if g <= 1.0:  # the FFT convolution truncates the Lorentzian at the grid ends: compare |x| < 10 only
            got = np.asarray(V.voigt_convolution(X, jnp.asarray(s), jnp.asarray(g), oversample=4))
            mid = core & (np.abs(xn) < 10)
            key = "convolution" if g >= 2 * dx_fine else "unresolved"  # it needs a grid that resolves gamma
            worst[key] = max(worst[key], float(np.max(np.abs(got[mid] / ref[mid] - 1))))
    with fig:
        assert worst["ExoJAX"] <= 1e-4, worst
    assert worst["convolution"] <= 1e-10, worst  # oversample 4, gamma resolved
    assert worst["unresolved"] > 1e-3, worst  # the documented resolution requirement


def test_limits_area_and_gradients():
    xn = np.asarray(X)
    dx = float(X[1] - X[0])
    area = float(np.sum(np.asarray(V.voigt_exojax(X, jnp.asarray(1.0), jnp.asarray(1e-7)))) * dx)
    assert abs(area - 1) <= 1e-6  # unit area, Doppler-dominated
    xc = X[np.abs(xn) < 6.0]  # within 3 sigma: Lorentzian wings negligible
    G = np.asarray(V.voigt_exojax(xc, jnp.asarray(2.0), jnp.asarray(1e-8))) / np.asarray(V.gaussian(xc, 2.0))
    assert np.max(np.abs(G - 1)) <= 1e-4  # gamma -> 0: Gaussian
    far = np.abs(xn) > 1
    Lr = np.asarray(V.voigt_exojax(X, jnp.asarray(1e-4), jnp.asarray(1.0)))[far] / np.asarray(V.lorentzian(X, 1.0))[far]
    assert np.max(np.abs(Lr - 1)) <= 1e-3  # sigma -> 0: Lorentzian
    grad = jax.grad(lambda s, g: jnp.sum(V.voigt_exojax(X, s, g)), argnums=(0, 1))(jnp.asarray(2.0), jnp.asarray(0.5))
    assert all(np.isfinite(float(v)) for v in grad)
    assert np.max(np.abs(np.asarray(V.log10_voigt(X, 2.0, 0.5)) - np.log10(np.asarray(V.voigt_exojax(X, 2.0, 0.5))))) <= 1e-12


def test_profile_modes():
    """The line profiles and tau take ``PROFILE_MODES`` only; the FFT convolution (which needs an increasing uniform
    grid, which the frequency offsets of tau are not) and wofz stay standalone functions of ``core.voigt``."""
    assert PROFILE_MODES == ("ExoJAX", "harris")
    nu, s, g = jnp.tile(jnp.linspace(-5.0, 5.0, 11)[None], (2, 1)), jnp.ones(2), jnp.full(2, 0.1)
    for bad in ("convolution", "scipy_wofz", "voigt"):
        e = raises(ValueError, "voigt must be one of", voigt_line_profiles, nu, s, g, bad)
        assert "ExoJAX" in str(e) and "harris" in str(e) and "voigt_convolution" in str(e)
    lb = LineBundle(["HI-LyA"])
    pc = _pieces(lb, np.full(3, 0.25), np.full(3, 0.02), np.full(3, 1e4), np.zeros(3), np.full(3, 1e-10), 400.0)
    raises(ValueError, "voigt must be one of", compute_optical_depth, pc, np.linspace(0.0, 100.0, 11), lb, voigt="convolution")
    a = np.asarray(voigt_line_profiles(nu, s, g, "exojax"))  # case-insensitive
    assert np.array_equal(a, np.asarray(voigt_line_profiles(nu, s, g, "ExoJAX")))


# --------------------------------------------------------------------------- the first-order expansion (harris)
def _pieces(lb, a, length_cMpc, T, u_away_kms, n_com, velocity_span_kms):
    """``Pieces`` of one skewer from (N_p,) arrays (a_dagger = 0.25; the photon travels towards the observer)."""
    rows = lambda x: jnp.broadcast_to(jnp.asarray(x, dtype=float)[None, None], (lb.n_lines, 1, np.size(x)))
    one = lambda x: jnp.asarray(x, dtype=float)[None]
    z = np.zeros(np.size(a))
    return Pieces(
        a_dagger=one(np.full(np.size(a), 0.25)),
        scale_factor=one(a),
        length_m=one(np.asarray(length_cMpc) * phys.Mpc_to_m),
        temperature=rows(T),
        turbulence=rows(z),
        collisional=rows(z),
        los_velocity=rows(-np.asarray(u_away_kms)),
        number_density=rows(n_com),
        width_kms=rows(z),
        velocity_span_kms=jnp.asarray([float(velocity_span_kms)]),
    )


U = np.linspace(0.0, 60.0, 120001)


def H_exact(u, a):
    return np.real(wofz(u + 1j * a))


def test_expansion_accuracy():
    """|H_harris / H - 1| over u in [0, 60] for a <= 1e-3: the a^2 term in the core, the 5-term series at u = 6."""
    for a, tol_ in ((1e-5, 1e-5), (1e-4, 1e-5), (5e-4, 1e-5), (1e-3, 2e-5)):
        r = np.abs(np.asarray(V.harris_H(jnp.asarray(U), a)) / H_exact(U, a) - 1)
        assert r.max() < tol_, (a, r.max())
        core = U < 3
        assert r[core].max() < max(20 * a * a, 1e-6), (a, r[core].max())  # the a^2 term, or the table interpolation


@float64_only
def test_fourth_order_against_wofz():
    """``harris_H4`` (a <= 0.05) and the tiers of ``voigt_harris``: the first order below a = 1e-3, the fourth up to
    0.05, the exact function beyond, each within its stated accuracy of SciPy's wofz over u in [0, 5000]."""
    u = np.concatenate([np.linspace(0.0, 12.0, 4801), np.geomspace(12.0, 5000.0, 600)])
    with figures.curves(
        "Harris' fourth-order expansion H4(u, a)",
        "wofz",
        residual="ratio",
        xlabel="u",
        ylabel="H(u, a)",
        logx=True,
        logy=True,
        symlog_residual=1e-9,
    ) as fig:
        for a, tol4 in ((1.5e-3, 1e-7), (1e-2, 1e-7), (3e-2, 1e-7), (5e-2, 6e-7)):
            H4 = np.asarray(V.harris_H4(jnp.asarray(u), a))
            fig.add(u[1:], H4[1:], H_exact(u, a)[1:], tol=tol4, label=f"a = {a:g}")
            r = np.abs(H4 / H_exact(u, a) - 1)
            assert r.max() < tol4, (a, r.max())
    x = jnp.asarray(u * np.sqrt(2.0))  # sigma = 1
    for a, tol_ in ((1e-4, 1e-5), (5e-3, 1e-7), (0.2, 2e-6)):
        got = np.asarray(V.voigt_harris(x, 1.0, a * np.sqrt(2.0)))
        assert np.abs(got / V.voigt_scipy(np.asarray(x), 1.0, a * np.sqrt(2.0)) - 1).max() < tol_, a
    cheb = V._chebval(jnp.asarray(V._HARRIS_U[:-1] / 3.0 - 1.0), V._HARRIS_CHEB)  # the first order's H1 on [0, 6]
    assert np.abs(np.asarray(cheb) - V._HARRIS_H1[:-1]).max() < 2e-8


def test_matches_fake_spectra_table():
    """The same table as fastvoigt.h: H1(u_i) = 2 u_i Im w(u_i) - 2/sqrt(pi) at u_i = i 6/1024."""
    u = V._HARRIS_U
    h1_ref = 2 * u * np.imag(wofz(u)) - 2 / np.sqrt(np.pi)
    with figures.curves(
        "SkewerJAX's table of H1 (fake_spectra's fastvoigt.h)",
        "2u Im w(u) - 2/sqrt(π) from wofz",
        tol=1e-14,
        xlabel="u",
        ylabel="H1(u)",
    ) as fig:
        fig.add(u, V._HARRIS_H1, h1_ref, label="H1")
        assert np.abs(V._HARRIS_H1 - h1_ref).max() < 1e-14


def test_fallback_and_shapes():
    """a > a_max takes the exact path; x (N, N_v) with sigma, gamma (N, 1); unit area; scalar inputs."""
    x = jnp.linspace(-40.0, 40.0, 8001)
    sig = jnp.array([1.0, 1.0, 0.05, 1e-3])[:, None]
    gam = jnp.array([1e-4, 5e-3, 1.0, 1.0])[:, None]  # a = 7e-5 (expansion), 3.5e-3, 14, 707 (exact)
    Vh = np.asarray(V.voigt_harris(x[None], sig, gam))
    ref = np.stack([V.voigt_scipy(np.asarray(x), float(s), float(g)) for s, g in zip(sig[:, 0], gam[:, 0])])
    assert Vh.shape == (4, 8001)
    assert np.abs(Vh / ref - 1).max() < 2e-5
    assert np.abs(Vh[1] / ref[1] - 1).max() < 1e-6  # a = 3.5e-3: the fourth order, more accurate than the first
    assert (  # a = 14, 707: the exact function
        np.abs(
            Vh[2:] - np.stack([np.asarray(V.voigt_exojax(x, float(s), float(g))) for s, g in zip(sig[2:, 0], gam[2:, 0])])
        ).max()
        == 0
    )
    area = np.asarray(V.voigt_harris(jnp.linspace(-2e3, 2e3, 400001), 1.0, 1e-4)).sum() * 0.01
    assert abs(area - 1) < 2e-3  # the Lorentzian tails beyond 2000 sigma: 2 a / (pi 2000) ...
    assert np.ndim(V.voigt_harris(0.3, 1.0, 1e-4)) == 0


def test_jit_vmap_grad():
    f = lambda x, s, g: V.voigt_harris(x, s, g)
    x = jnp.linspace(-8.0, 8.0, 1001)
    eager = np.asarray(f(x, 1.0, 5e-4))
    assert np.allclose(np.asarray(jax.jit(f)(x, 1.0, 5e-4)), eager, rtol=1e-13, atol=0)  # XLA fusion: last-bit rounding only
    vm = np.asarray(jax.vmap(f, in_axes=(None, 0, 0))(x, jnp.array([1.0, 2.0]), jnp.array([5e-4, 5e-3])))
    # under vmap the branch test of voigt_harris becomes a select of both branches: the same values to the last bit
    assert np.abs(vm[0] - eager).max() <= 1e-14 * np.abs(eager).max()
    assert np.abs(vm[1] / V.voigt_scipy(np.asarray(x), 2.0, 5e-3) - 1).max() < 1e-5
    for argnum, h in ((1, 1e-6), (2, 1e-9)):  # d/dsigma, d/dgamma against central differences
        g = jax.grad(lambda *p: jnp.sum(f(*p)), argnums=argnum)(x, 1.0, 5e-4)
        p0 = [x, 1.0, 5e-4]
        lo, hi = list(p0), list(p0)
        lo[argnum] -= h
        hi[argnum] += h
        fd = (jnp.sum(f(*hi)) - jnp.sum(f(*lo))) / (2 * h)
        assert abs(float(g) / float(fd) - 1) < 1e-4, (argnum, float(g), float(fd))
    gx = jax.grad(lambda xx: f(xx, 1.0, 5e-4))(0.7)
    assert np.isfinite(float(gx))


def test_line_profiles_and_tau():
    """The mode through voigt_line_profiles and compute_optical_depth: tau within 1e-5 (relative) of the default."""
    lb = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    rng = np.random.default_rng(1)
    n = 200
    pc = _pieces(
        lb,
        np.full(n, 0.25),
        np.full(n, 0.02),
        rng.uniform(1e3, 1e5, n),
        rng.normal(0, 50, n),
        10 ** rng.uniform(-13, -9, n),
        400.0,
    )
    v = np.linspace(-500.0, 900.0, 2801)
    t_ex = np.asarray(compute_optical_depth(pc, v, lb, voigt="ExoJAX", resolution_tolerance=None))
    t_h = np.asarray(compute_optical_depth(pc, v, lb, voigt="harris", resolution_tolerance=None))
    live = t_ex > 1e-12
    assert np.abs(t_h[live] / t_ex[live] - 1).max() < 3e-5


# ----------------------------------------------------------------------------------------------------
# The integrated profile (``core.voigt_integral``), the windowed engine (``core.tau_engine``) and the cell crossings
def _H(u, a):
    return np.real(wofz(u + 1j * a))


@float64_only
def test_integrated_profile_against_quadrature():
    """<H> over an interval = the quadrature of Harris' expansion (exactly the function integrated: 1e-9) and of wofz
    (Harris' own truncation: 1e-6 at a = 1e-3, 2e-7 at a = 0.05)."""
    rng = np.random.default_rng(1)
    fig = figures.curves(
        "The mean of H over an interval (the integrated profile)",
        "the quadrature of wofz",
        xlabel="interval centre c (half-width h from 1e-3 to 16)",
        ylabel="<H> over [c - h, c + h]",
        logy=True,
    )
    with fig:
        for a, fourth, tol_wofz in ((1e-4, False, 2e-8), (1e-3, False, 1.1e-6), (1e-2, True, 5e-8), (0.05, True, 3e-7)):
            Hh = (lambda t: float(harris_H4(jnp.asarray(t), a))) if fourth else (lambda t: float(harris_H(jnp.asarray(t), a)))
            rec = []
            for _ in range(40):
                c, h = rng.uniform(-12, 12), 10 ** rng.uniform(-3, 1.2)
                got = float(vi.harris_mean(jnp.asarray(c - h), jnp.asarray(c + h), jnp.asarray(a), fourth=fourth))
                pts = [0.0] if c - h < 0 < c + h else None
                ref_h = quad(Hh, c - h, c + h, epsabs=1e-14, epsrel=1e-12, limit=400, points=pts)[0] / (2 * h)
                ref_w = quad(lambda t: _H(t, a), c - h, c + h, epsabs=1e-14, epsrel=1e-12, limit=400, points=pts)[0] / (2 * h)
                rec.append((c, got, ref_w))
                assert abs(got - ref_h) < 2e-8, (a, c, h)
                assert abs(got - ref_w) < tol_wofz, (a, c, h)
            c_, g_, w_ = np.array(sorted(rec)).T
            fig.add(c_, g_, w_, tol=tol_wofz, label=f"a = {a:g}" + (" (4th order)" if fourth else ""), points=True)


@float64_only
def test_cumulative_profile_is_the_integral():
    u = np.linspace(-20, 20, 4001)
    for a, fourth in ((3e-4, False), (0.03, True)):
        Phi = np.asarray(vi.harris_cumulative(jnp.asarray(u), a, fourth=fourth))
        dPhi = np.gradient(Phi, u)
        H = np.asarray((harris_H4 if fourth else harris_H)(jnp.asarray(u), a))
        assert np.max(np.abs(dPhi - H)) < 2e-4  # the finite difference
        assert abs(Phi[-1] - (np.sqrt(np.pi) / 2 - a * (2 / np.sqrt(np.pi)) * vi.dawson(20.0))) < 1e-9


def _synthetic(lines, j, n_sk, n_v, rng, n_per=150):
    lam, A21, mass = float(lines.lambda0_A[j]), float(lines.A21_GHz[j]), float(lines.mass_amu[j])
    n = n_sk * n_per
    T = 10 ** rng.uniform(3.6, 5.5, n)
    sig, gam = te.line_widths(T, np.zeros(n), np.zeros(n), lam, A21, mass)
    tau0 = 10 ** rng.uniform(-4, 1.5, n)
    tau0[rng.choice(n, 3, replace=False)] = 1e5  # damped absorbers: the whole grid
    c = te.LineContributions(
        np.repeat(np.arange(n_sk), n_per),
        rng.uniform(-100, n_v + 100, n),
        np.abs(rng.normal(2, 4, n)),
        tau0 * np.sqrt(2 * np.pi) * sig,
        sig,
        gam,
        None,
        rng.uniform(-1e-5, 1e-5, n),
    )
    return c, lam


def _dense(c, lam, v, n_sk, period=None):
    """Every contribution on every pixel (the reference of the window / far-wing partition)."""
    kappa = 1e4 / lam
    out = np.zeros((n_sk, v.size))
    delta = v[None, :] - c.vc[:, None]
    if period is not None:
        delta = np.mod(delta + 0.5 * period, period) - 0.5 * period
    s2 = np.sqrt(2) * c.sigma[:, None]
    x = -delta / phys.c_kms
    em1 = np.expm1(x)
    nu = kappa * phys.c_kms * em1
    half0 = kappa * c.width[:, None] / (2 * s2)
    h = half0 * (1 + em1)
    u = nu / s2 + h * half0 * s2 / (2 * kappa * phys.c_kms)
    a = c.gamma[:, None] / s2
    M = np.where(
        a > 1e-3,
        np.asarray(vi.harris_mean(jnp.asarray(u - h), jnp.asarray(u + h), jnp.asarray(a), fourth=True)),
        np.asarray(vi.harris_mean(jnp.asarray(u - h), jnp.asarray(u + h), jnp.asarray(a))),
    )
    hh = np.maximum(h, 1e-30)
    M1 = np.where(
        h >= vi.NARROW_HALF_WIDTH,
        np.asarray(vi.gaussian_moment_wide(jnp.asarray(u - hh), jnp.asarray(u + hh))),
        np.asarray(vi.gaussian_moment_narrow(jnp.asarray(u), jnp.asarray(h))),
    )
    g = c.tilt[:, None] - 1 / phys.c_kms
    M = M + g * s2 / (kappa * (1 + em1)) * M1
    np.add.at(out, c.row, c.amp[:, None] / (np.sqrt(np.pi) * s2) * M)
    return out


@float64_only
@pytest.mark.parametrize("period", [None, "grid", 777.7])
def test_windows_and_far_wings_equal_the_dense_sum(period, monkeypatch):
    """The window / far-wing partition (FFT of the Lorentz series) changes nothing but rounding and the wing bound
    (``wing_tolerance`` 1e-9 per contribution at its window's edge)."""
    monkeypatch.setattr(te, "SMALL_PROBLEM", 0)  # the windows even on a small problem
    lines = LineBundle(["HI-LyA", "SiIII-1206"])
    rng = np.random.default_rng(3)
    n_sk, n_v, dv = 4, 1200, 1.0
    v = (np.arange(n_v) + 0.5) * dv
    P = None if period is None else (n_v * dv if period == "grid" else period)
    fig = figures.curves(
        f"τ by windows and far wings (FFT), period {period}",
        "the dense sum over every pixel",
        tol=2e-7,
        xlabel="v",
        ylabel="tau",
        logy=True,
    )
    with fig:
        for j in range(2):
            c, lam = _synthetic(lines, j, n_sk, n_v, rng)
            tau, info = te.windowed_line_tau(
                c, v, n_sk, lam, period=None if P is None else np.full(n_sk, P), dtype=np.float64, return_info=True
            )
            ref = _dense(c, lam, v, n_sk, P)
            fig.add(v, np.asarray(tau)[0], ref[0], label=f"{lines.lines[j].id} skewer 0")
            assert np.max(np.abs(np.asarray(tau) - ref)) < 2e-7, (j, period)
            if period != 777.7:
                assert info["levels"] and info["D_x"] is not None  # windows were used


def test_wing_levels_bound_the_omitted_series():
    """The window of a contribution grows with its peak (the far term's omitted terms scale with tau_0)."""
    sig = np.full(3, 10.0)
    gam = np.full(3, 0.05)
    amp = np.array([1e-3, 1.0, 1e3]) * np.sqrt(2 * np.pi) * sig
    lev = te.wing_levels(amp, sig, gam, np.zeros(3), np.zeros(3), 8.2, 1.0, 1e-9)
    assert lev[0] <= lev[1] <= lev[2] and lev[0] < lev[2]


def test_engine_precisions_agree(monkeypatch):
    monkeypatch.setattr(te, "SMALL_PROBLEM", 0)
    lines = LineBundle(["HI-LyA"])
    rng = np.random.default_rng(5)
    v = (np.arange(800) + 0.5) * 1.0
    c, lam = _synthetic(lines, 0, 3, 800, rng, n_per=60)
    t = np.asarray(te.windowed_line_tau(c, v, 3, lam))
    ref = _dense(c, lam, v, 3)
    F, Fr = np.exp(-t), np.exp(-ref)
    assert np.max(np.abs(F - Fr)) < tol(1e-7, 2e-6)  # the wing tolerance (1e-9 per contribution) summed


def test_crossings_tile_the_path_and_are_the_nearest_cells():
    """The envelope's crossings tile [0, L], and the midpoint of every crossing is nearest to its cell's generator (a
    brute-force check over every generator, periodic box)."""
    rng = np.random.default_rng(7)
    box = 10.0
    pos = rng.uniform(0, box, (4000, 3))
    size = np.full(4000, (box**3 / 4000) ** (1 / 3))
    origin = np.array([[1.0, 0.0, 2.0], [7.5, 0.0, 9.9], [0.05, 0.0, 5.0]])
    paths = cx.StraightPaths(origin, np.tile([0.0, 1.0, 0.0], (3, 1)), np.full(3, box), box, 1)
    cr = cx.straight_crossings(paths, pos, size)
    for k in range(3):
        sl = slice(cr.start[k], cr.start[k + 1])
        lo, hi = cr.s_lo[sl], cr.s_hi[sl]
        assert lo[0] == 0.0 and hi[-1] == pytest.approx(box) and np.allclose(lo[1:], hi[:-1])
        mid = 0.5 * (lo + hi)
        x = origin[k][None, :] + mid[:, None] * np.array([0.0, 1.0, 0.0])
        d = x[:, None, :] - pos[None, :, :]
        d -= box * np.round(d / box)
        assert np.array_equal(np.argmin((d**2).sum(-1), axis=1), cr.cell[sl])


def test_general_directions_match_the_axis_kernel():
    """The brute-force candidates of a straight path in any direction give the axis kernel's crossings when the path
    is along an axis."""
    rng = np.random.default_rng(8)
    box = 8.0
    pos = rng.uniform(0, box, (3000, 3))
    size = np.full(3000, (box**3 / 3000) ** (1 / 3))
    p_axis = cx.StraightPaths(np.array([[2.0, 0.0, 3.0]]), np.array([[0.0, 1.0, 0.0]]), np.array([box]), box, 1)
    p_gen = cx.StraightPaths(p_axis.origin, p_axis.direction, p_axis.length, box, None)
    a = cx.straight_crossings(p_axis, pos, size)
    b = cx.straight_crossings(p_gen, pos, size)
    assert np.array_equal(a.cell, b.cell) and np.allclose(a.s_lo, b.s_lo)


def test_offset_lattice_buckets_and_tiles_wrap_the_box():
    """The default lattice (``modes.nested_grid``, offset 1/2) puts the skewers at the centres of the lattice squares:
    one skewer at the centre of every bucket of the reach test, none on a box face; the tiles are the squares of a
    G x G grid of the box, each holding its skewers; and the reach test, by buckets, finds exactly the (cell, skewer)
    pairs of a brute-force periodic test, including the cells within reach of a skewer across a box face."""
    from skewerjax.simulations import modes, stream

    rng = np.random.default_rng(9)
    box, n = 10.0, 8
    X, Z = modes.nested_grid(n, box)
    assert X.min() > 0 and X.max() < box and np.allclose(np.unique(X), (np.arange(n) + 0.5) * box / n)
    o = np.column_stack([X, np.zeros(n * n), Z])
    paths = cx.StraightPaths(o, np.tile([0.0, 1.0, 0.0], (n * n, 1)), np.full(n * n, box), box, 1)
    bstart, bcount, bitems, nb0, nb1, g0, g1, lo0, lo1 = cx._bucket_paths(
        o[:, 0], o[:, 2], box, n * n, np.ptp(o[:, 0]), np.ptp(o[:, 2])
    )
    assert np.all(bcount == 1)
    bucket = np.repeat(np.arange(nb0 * nb1), bcount)  # the bucket of every listed path: the one centred on it
    assert np.allclose((bucket // nb1 + 0.5) * g0, o[bitems, 0]) and np.allclose((bucket % nb1 + 0.5) * g1, o[bitems, 2])
    tile = stream.tile_skewers(paths, 16)  # G = 2: four squares of the box, 16 skewers each
    w = box / 2
    for k in range(4):
        sel = tile == k
        k0, k1 = np.floor(o[sel][:, [0, 2]] / w).astype(int).T
        assert sel.sum() == 16 and np.unique(k0).size == 1 and np.unique(k1).size == 1
    pos = rng.uniform(0, box, (4000, 3))
    pos[:200, 0] = rng.uniform(0, 0.3, 200)  # cells next to the face x = 0, within reach of skewers near x = box
    R = rng.uniform(0.05, 1.5, 4000)
    a = cx.line_pairs(paths, pos, R)
    d = np.hypot(*[(pos[:, None, k] - o[None, :, k] + 0.5 * box) % box - 0.5 * box for k in (0, 2)])
    within = {tuple(x) for x in np.argwhere(d <= R[:, None])}
    assert within == set(zip(a.cell.tolist(), a.path.tolist()))
    across = [(c, p) for c, p in within if abs(pos[c, 0] - o[p, 0]) > 0.5 * box]
    assert across  # pairs across the periodic face exist, and are found
    b = stream._Buckets(paths)
    assert np.array_equal(b.count(pos, R), np.bincount(a.cell, minlength=pos.shape[0]))
    # the pass's reach test (``_Buckets.tiles``): the same counts, and the tiles of every cell those of its pairs, each
    # once, in increasing order, the cells numbered among those within reach
    counts, cell, tl = b.tiles(pos, R, tile)
    assert np.array_equal(counts, b.count(pos, R)) and cell.dtype == tl.dtype == np.int32
    need = np.flatnonzero(counts > 0)
    key = np.unique(a.cell.astype(np.int64) * 4 + tile[a.path])  # the distinct (cell, tile), by cell then tile
    assert np.array_equal(need[cell], key // 4) and np.array_equal(tl, key % 4)


def test_contribution_profiles_and_far_series_add_up():
    """The read-only diagnostics of the pipeline notebooks: ``contribution_profiles`` (every contribution alone on every
    pixel) adds up to the engine's tau on every pixel, ``far_series`` (the far wing of each windowed contribution alone)
    adds up to ``far_wing_term``, and ``engine_profiles`` (each contribution as the engine adds it: exact on its window,
    its series beyond) adds up to the engine's tau, with and without the periodic wrap."""
    lines = LineBundle(["HI-LyA"])
    rng = np.random.default_rng(10)
    v = (np.arange(700) + 0.5) * 1.0
    c, lam = _synthetic(lines, 0, 3, 700, rng, n_per=30)
    prof = te.contribution_profiles(c, v, lam)
    full = np.asarray(te.windowed_line_tau(c, v, 3, lam, small_problem=np.inf), np.float64)
    assert prof.shape == (len(c), v.size)
    for k in range(3):
        np.testing.assert_allclose(prof[c.row == k].sum(0), full[k], rtol=tol(1e-10, 1e-5), atol=1e-12 * full[k].max())
    plan = te.window_plan(c, v, 3, lam, small_problem=0)
    far = te.far_wing_term(plan, 3)
    w = plan["win"]
    ser = te.far_series(plan, w)
    for k in range(3):
        np.testing.assert_allclose(
            ser[plan["c"].row[w] == k].sum(0), far[k], rtol=tol(1e-9, 1e-4), atol=1e-6 * np.abs(far[k]).max()
        )


def test_chords_are_fake_spectras_spheres():
    """Every sphere of radius h touching the line once, with z = sqrt(h^2 - r^2) (a brute-force check)."""
    rng = np.random.default_rng(9)
    box = 6.0
    pos = rng.uniform(0, box, (2000, 3))
    h = rng.uniform(0.1, 0.4, 2000)
    paths = cx.StraightPaths(np.array([[3.0, 0.0, 3.0]]), np.array([[0.0, 1.0, 0.0]]), np.array([box]), box, 1)
    ch = cx.straight_chords(paths, pos, h)
    d = pos - np.array([3.0, 3.0, 3.0])
    d -= box * np.round(d / box)
    r2 = d[:, 0] ** 2 + d[:, 2] ** 2
    touch = np.flatnonzero(r2 < h * h)
    assert np.array_equal(np.sort(ch.cell), touch)
    o = np.argsort(ch.cell)
    by_u = np.argsort(ch.u[o])
    with figures.curves(
        "The half-chords of the spheres touching a skewer",
        "sqrt(h² - r²) (fake_spectra's spheres)",
        residual="ratio",
        tol=1e-7,
        xlabel="position u of the sphere along the skewer [cMpc]",
        ylabel="half-chord z [cMpc]",
    ) as fig:
        fig.add(ch.u[o][by_u], ch.z[o][by_u], np.sqrt(h[touch] ** 2 - r2[touch])[by_u], label="chords", points=True)
        np.testing.assert_allclose(ch.z[o], np.sqrt(h[touch] ** 2 - r2[touch]))
    np.testing.assert_allclose(ch.u[o], d[touch, 1] + 3.0)


# ----------------------------------------------------------------------------------------------------
# The read-only diagnostics of the engine (notebooks 07 and 09) are what the engine computes: ``window_plan`` holds the
LINES = LineBundle(["HI-LyA", "SiIII-1206"])


def _contributions(j, n_sk, n_v, rng, n_per=80, width=True):
    lam, A21, mass = float(LINES.lambda0_A[j]), float(LINES.A21_GHz[j]), float(LINES.mass_amu[j])
    n = n_sk * n_per
    T = 10 ** rng.uniform(3.8, 5.0, n)
    sig, gam = te.line_widths(T, np.zeros(n), np.zeros(n), lam, A21, mass)
    tau0 = 10 ** rng.uniform(-3, 1.0, n)
    c = te.LineContributions(
        np.repeat(np.arange(n_sk), n_per),
        rng.uniform(0.1 * n_v, 0.9 * n_v, n),
        rng.uniform(0, 8, n) if width else np.zeros(n),
        tau0 * np.sqrt(2 * np.pi) * sig,
        sig,
        gam,
        None,
        rng.normal(0, 1e-5, n),
    )
    return c, lam


@float64_only
def test_plan_far_term_and_counts_are_the_engines():
    rng = np.random.default_rng(7)
    n_sk, n_v = 3, 900
    v = (np.arange(n_v) + 0.5) * 1.0
    c, lam = _contributions(0, n_sk, n_v, rng)
    plan = te.window_plan(c, v, n_sk, lam, small_problem=0)
    tau, info = te.windowed_line_tau(c, v, n_sk, lam, small_problem=0, return_info=True)
    full = np.asarray(te.windowed_line_tau(c, v, n_sk, lam))  # a small problem: every contribution on every pixel
    assert not plan["small"] and te.window_plan(c, v, n_sk, lam)["small"]
    win = plan["win"]
    assert {int(D): int(n) for D, n in zip(*np.unique(plan["D"][win], return_counts=True))} == info["levels"]
    assert plan["D_x"] == info["D_x"] and int(plan["full"].sum()) == info["n_full"]
    assert info["evaluations"] == int(np.sum(2 * plan["D"][win] + 1) + plan["full"].sum() * n_v)
    assert np.max(np.abs(np.asarray(tau) - full)) < 1e-8  # the windows and the FFT: exact to the tolerance
    far = te.far_wing_term(plan, n_sk)
    k = np.arange(-2 * n_v, 2 * n_v + 1)
    kern = np.stack([np.asarray(x, np.float64) for x in te.far_kernels(jnp.asarray(k * 1.0), "exact")])
    kern[:, np.abs(k) <= plan["D_x"]] = 0.0
    for s in range(n_sk):
        w = win[plan["c"].row[win] == s]
        direct = sum(plan["m"][q][w] @ kern[q][np.arange(n_v)[None, :] - plan["cpix"][w][:, None] + 2 * n_v] for q in range(4))
        assert np.max(np.abs(far[s] - direct)) < 1e-9 * np.abs(direct).max()


def test_per_cell_info_leaves_the_result_unchanged():
    rng = np.random.default_rng(3)
    n_sk, n_v = 2, 600
    v = (np.arange(n_v) + 0.5) * 1.0
    c, lam = _contributions(0, n_sk, n_v, rng, n_per=30, width=False)
    P = np.full(n_sk, n_v * 1.0)
    kw = dict(period=P, profile="midpoint", detuning="linear", tautail=1e-7, pixel_average=True)
    a = np.asarray(te.per_cell_line_tau(c, v, n_sk, lam, **kw))
    b, info = te.per_cell_line_tau(c, v, n_sk, lam, return_info=True, **kw)
    assert np.array_equal(a, np.asarray(b))
    n_cells = len(c)
    assert all(np.size(info[k]) == n_cells for k in ("row", "centre", "level_start", "level_end", "half_width", "core"))
    assert np.all(info["level_end"] >= info["level_start"]) and info["evaluations"] > 0 and info["walk_evaluations"] > 0
    whole = np.asarray(te.per_cell_line_tau(c, v, n_sk, lam, levels=(n_v,), **kw))  # one window: the whole grid
    assert np.max(np.abs(a - whole)) <= 1e-6 * np.abs(whole).max()


# ----------------------------------------------------------------------------------------------------
# The per-cell schemes of the windowed engine (``core.tau_engine.per_cell_line_tau``): the windows and their escalation change the cost, never the result
def _tau(pieces, v, lines, levels, **kw):
    saved = pc.WINDOW_LEVELS
    pc.WINDOW_LEVELS = levels
    try:
        return np.asarray(compute_optical_depth(pieces, v, lines, resolution_tolerance=None, **kw), dtype=np.float64)
    finally:
        pc.WINDOW_LEVELS = saved


def _setup():
    pieces, v, lines = ramp_pieces(n_skewers=5)
    cell = np.broadcast_to(np.arange(pieces.shape[-1]) // 3, pieces.scale_factor.shape)  # three pieces per cell
    import dataclasses

    import jax.numpy as jnp

    return dataclasses.replace(pieces, cell=jnp.asarray(cell)), v, lines


def test_windows_escalate_to_the_full_walk():
    pieces, v, lines = _setup()
    P = float(v.size * (v[1] - v[0]))
    for tautail in (1e-7, 1e-3):
        for kw in (dict(), dict(velocity_period=P), dict(pixel_average=True, velocity_period=P)):
            small = _tau(pieces, v, lines, (1, 2, 4, 8), tautail=tautail, **kw)  # every cell escalates
            whole = _tau(pieces, v, lines, (10**6,), tautail=tautail, **kw)  # one window: the whole walk
            scale = np.abs(whole).max()
            assert np.max(np.abs(small - whole)) <= tol(1e-12, 1e-5) * scale, (tautail, kw)
            assert np.any(small > 0)


def test_pixel_average_without_the_walk_covers_the_grid():
    pieces, v, lines = _setup()
    a = _tau(pieces, v, lines, (1,), pixel_average=True)
    b = _tau(pieces, v, lines, (10**6,), pixel_average=True)
    np.testing.assert_array_equal(a, b)  # without tautail the windows do not apply


# ----------------------------------------------------------------------------------------------------
# JAX-readiness: every public numerical function of ``skewerjax.core`` (and the GRF of ``simulations``) gives the eager
TOL = 1e-12
CASES = []  # (kind, name, fn -> (got, eager)), filled below


def rel(a, b):
    """max |a - b| / max |b| over the leaves of two pytrees (inf if shapes or finiteness differ)."""
    m = 0.0
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        dt = lambda z: np.complex128 if np.iscomplexobj(z) else np.float64
        x, y = np.asarray(x, dtype=dt(x)), np.asarray(y, dtype=dt(y))
        if x.shape != y.shape:
            return np.inf
        fin = np.isfinite(y)
        if not np.array_equal(np.isfinite(x), fin):
            return np.inf
        sc = max(float(np.max(np.abs(y[fin]), initial=0.0)), 1e-300)
        m = max(m, float(np.max(np.abs(x[fin] - y[fin]), initial=0.0)) / sc)
    return m


def check(name, kind, fn):
    CASES.append((kind, name, fn))


def jit_check(name, f, *args, static=()):
    check(name, "jit", lambda: (jax.jit(f, static_argnums=static)(*args), f(*args)))


def vmap_check(name, f, batch, in_axes=0):
    def run():
        got = jax.vmap(f, in_axes=in_axes)(*batch)
        n = jax.tree_util.tree_leaves(batch[0] if in_axes == 0 or in_axes[0] == 0 else batch[1])[0].shape[0]
        ax = in_axes if isinstance(in_axes, tuple) else (in_axes,) * len(batch)
        ref = [f(*[jax.tree_util.tree_map(lambda x: x[i], b) if a == 0 else b for b, a in zip(batch, ax)]) for i in range(n)]
        return got, jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *ref)

    check(name, "vmap", run)


rng = np.random.default_rng(11)
lb = LineBundle(["HI-LyA", "HI-LyB", "SiIII-1206"])
# cosmology and skewers
cos = Cosmology(
    H0=jnp.array([phys.H0] * 2),
    Omega_r_0=jnp.array([0.0, 9e-5]),
    Omega_m_0=jnp.array([1.0, 0.3089]),
    Omega_k_0=jnp.zeros(2),
    Omega_lambda_0=jnp.array([0.0, 0.69101]),
)
x = jnp.linspace(0.0, -400.0, 30)
jit_check("Cosmology.solve_a_of_x", lambda c, a, x_: c.solve_a_of_x(a, x_), cos, jnp.ones(2), x)
vmap_check(
    "Cosmology.solve_a_of_x (vmap over a0)", lambda a: cos.solve_a_of_x(a, x), (jnp.array([[1.0, 1.0], [0.5, 0.4], [0.3, 0.3]]),)
)
pts = jnp.asarray(rng.normal(size=(4, 12, 3)) * 10)
jit_check("photon_directions", skw.photon_directions, pts[0], 1)
vmap_check("photon_directions (skewers)", skw.photon_directions, (pts, jnp.array([1, -1, 1, -1])))
jit_check("comoving_distances", skw.comoving_distances, pts[0], 3.0, -1, True)
vmap_check(
    "comoving_distances (skewers)",
    skw.comoving_distances,
    (pts, jnp.arange(4.0), jnp.array([0, -1, 0, -1]), jnp.array([True, False, True, False])),
)
jit_check("path_geometry", path_geometry, pts)
vmap_check("path_geometry (skewers)", path_geometry, (pts,))
jit_check("line_elements", line_elements, pts)
sb = SkewerBundle(spatial_points=pts, a0=0.3, x0=0.0, ICs_defined_at_index=0, cosmologies=cos)
jit_check("SkewerBundle (pytree through jit)", lambda b: (b.line_elements, b.tangents, b.quadri_vectors), sb)
# gas cells (the container of every source)
Lk = 1e-3
pp = plane_points(Lk, "x", Lk / 2, 3, 16)
los = jnp.broadcast_to(jnp.array([0.0, 0.6, 0.8]), pp.shape)
gen = np.asarray(pp, dtype=np.float64).reshape(-1, 3)
ramp = lambda lo, hi, ax: lambda y: 10 ** (np.log10(lo) + (np.log10(hi) - np.log10(lo)) * y[:, ax] / Lk)
vramp = lambda y: np.stack([-50.0 + 130.0 * y[:, 0] / Lk, 0 * y[:, 0], 0 * y[:, 0]], -1)
F = cells_from_values(
    gen,
    None,
    {"HI": ramp(1e-9, 1e-3, 1), "SiIII": ramp(1e-9, 1e-3, 1)},
    temperature=ramp(1e4, 1e6, 2),
    velocity=vramp,
    turbulence=1.5,
    collisional=0.2,
    volumes=np.full(gen.shape[0], (Lk / 15) ** 3),
)
jit_check("Cells (pytree through jit)", lambda c: {sp: {k: 2.0 * v for k, v in f.items()} for sp, f in c.species.items()}, F)
vmap_check(
    "Cells (tree_map over a batch of containers)",
    lambda c: c.species["HI"]["temperature"] * 2.0,
    (jax.tree_util.tree_map(lambda x: jnp.stack([jnp.asarray(x)] * 3), F),),
)
key = jax.random.PRNGKey(0)
g3 = PowerLawGRF(A_s=2.0, k_0=1.0, n_s=-0.5, L=(10.0, 10.0, 20.0), N=(8, 8, 16))
jit_check("PowerLawGRF.sample", lambda g, k: g.sample(k, return_modes=True), g3, key)
vmap_check("PowerLawGRF.sample (keys)", lambda k: g3.sample(k), (jax.random.split(key, 3),))
jit_check("PowerLawGRF.variance", lambda g: g.variance(), g3)
vmap_check(
    "PowerLawGRF.power (n_s batch)",
    lambda n: PowerLawGRF(A_s=2.0, k_0=1.0, n_s=n, L=10.0, N=32).power(jnp.linspace(0, 3, 9)),
    (jnp.array([-1.0, -0.5, 0.5]),),
)
dgrid = PowerLawGRF(A_s=0.04, k_0=2.0, n_s=-1.25, L=(50.0,) * 3, N=(16,) * 3).sample(key)  # sigma = 0.11
pos_r = jnp.asarray(rng.uniform(-5, 60, size=(4, 9, 3)))
jit_check("interpolate_periodic (grid field at arbitrary points)", lambda g, p: interpolate_periodic(g, p, 50.0), dgrid, pos_r[0])
vmap_check("interpolate_periodic (batches of points)", lambda p: interpolate_periodic(dgrid, p, 50.0), (pos_r,))
# Voigt
xv = jnp.linspace(-50.0, 50.0, 201)
for nm, f in (
    ("gaussian", V.gaussian),
    ("lorentzian", V.lorentzian),
    ("voigt_exojax", V.voigt_exojax),
    ("voigt_convolution", V.voigt_convolution),
):
    jit_check(
        nm,
        (lambda f_: lambda a, b: f_(xv, a, b))(f) if nm.startswith("voigt") else (lambda f_: lambda a: f_(xv, a))(f),
        *((jnp.asarray(3.0), jnp.asarray(0.5)) if nm.startswith("voigt") else (jnp.asarray(3.0),)),
    )
for m in ("ExoJAX", "convolution"):
    jit_check(f"log10_voigt ({m})", lambda s, g, m=m: V.log10_voigt(xv, s, g, mode=m), jnp.asarray(3.0), jnp.asarray(0.5))
    vmap_check(
        f"log10_voigt ({m}, sigma batch)",
        lambda s, m=m: V.log10_voigt(xv, s, jnp.asarray(0.5), mode=m),
        (jnp.array([1.0, 3.0, 8.0]),),
    )
# spectral coordinates (vmap over skewers: batches of points)
vel = jnp.linspace(-300.0, 300.0, 64)
a_pts = jnp.asarray(rng.uniform(0.30, 0.32, size=(4, 10)))
vlos = jnp.asarray(rng.normal(size=(4, 3, 10)) * 100.0)
lam = lb.lambda0_A
jit_check("local_wavelength_A", sp_.local_wavelength_A, vel, lam, 0.31, a_pts[0], vlos[0])
vmap_check("local_wavelength_A (skewers)", lambda a, v: sp_.local_wavelength_A(vel, lam, 0.31, a, v), (a_pts, vlos))
jit_check(
    "local_wavelength_from_observed_A",
    sp_.local_wavelength_from_observed_A,
    sp_.line_wavelength_grid_A(vel, lb, 0.31, 0.5),
    0.5,
    a_pts[0],
    vlos[0],
)
jit_check("line_centre_velocity_kms", sp_.line_centre_velocity_kms, 0.31, a_pts[0], vlos[0])
vmap_check("line_centre_velocity_kms (skewers)", lambda a, v: sp_.line_centre_velocity_kms(0.31, a, v), (a_pts, vlos))
for det in ("exact", "linear"):
    for P in (None, 250.0):
        jit_check(
            f"frequency_offset_GHz ({det}, P={P})",
            lambda a, v: sp_.frequency_offset_GHz(vel, lam, 0.31, a, v, velocity_period=P, detuning=det),
            a_pts[0],
            vlos[0],
        )
    vmap_check(
        f"frequency_offset_GHz ({det}, skewers)",
        lambda a, v: sp_.frequency_offset_GHz(vel, lam, 0.31, a, v, detuning=det),
        (a_pts, vlos),
    )
jit_check("line_wavelength_grid_A", lambda l, a: sp_.line_wavelength_grid_A(vel, l, a, 0.9), lb, 0.31)
jit_check("velocities_in_line_frames", lambda l: sp_.velocities_in_line_frames(vel, l), lb)
# widths, profiles, tau
T3 = jnp.asarray(rng.uniform(1e3, 1e6, size=(4, 3, 10)))
tb3 = jnp.asarray(rng.uniform(0, 5e3, size=(4, 3, 10)))
co3 = jnp.asarray(rng.uniform(0, 1.0, size=(4, 3, 10)))
W = lambda T, tb, co: voigt_widths_GHz(T, tb, co, lam, lb.A21_GHz, lb.mass_amu)
jit_check("voigt_widths_GHz", W, T3[0], tb3[0], co3[0])
vmap_check("voigt_widths_GHz (skewers)", W, (T3, tb3, co3))
sg, gm = W(T3[0], tb3[0], co3[0])
jit_check("voigt_width_kms", voigt_width_kms, sg, gm, lam)
nu = sp_.frequency_offset_GHz(vel, lam, 0.31, a_pts[0], vlos[0]).reshape(30, 64)
jit_check(
    "voigt_line_profiles (ExoJAX)", lambda n, s, g: voigt_line_profiles(n, s, g, "ExoJAX"), nu, sg.reshape(-1), gm.reshape(-1)
)
jit_check(
    "voigt_line_profiles (harris)", lambda n, s, g: voigt_line_profiles(n, s, g, "harris"), nu, sg.reshape(-1), gm.reshape(-1)
)
jit_check(
    "line_profiles",
    lambda T, u, a, b: line_profiles(vel, b, temperature=T, los_velocity=u, scale_factor=a, a_dagger=0.31),
    T3[0, 0],
    vlos[0, 0],
    a_pts[0],
    lb,
)
vmap_check(
    "line_profiles (skewers)",
    lambda T, u, a: line_profiles(vel, lb, temperature=T, los_velocity=u, scale_factor=a, a_dagger=0.31),
    (T3[:, 0], vlos[:, 0], a_pts),
)
w_m = jnp.asarray(rng.uniform(0.5, 1.5, size=(4, 10))) * 1e20
n3 = jnp.asarray(rng.uniform(0, 1e-9, size=(4, 3, 10)))
K = lambda ad, a, lv, T, tb, co, n, w: od.optical_depth_kernel(
    vel, lam, lb.A21_GHz, lb.mass_amu, lb.f_osc, ad, a, lv, T, tb, co, n, w
)
args = (jnp.full((4, 10), 0.31), a_pts, vlos, T3, tb3, co3, n3, w_m)
check(
    "optical_depth_kernel (eager == jitted kernel)",
    "jit",
    lambda: (
        K(*[x[0] for x in args]),
        od.optical_depth_kernel.__wrapped__(vel, lam, lb.A21_GHz, lb.mass_amu, lb.f_osc, *[x[0] for x in args]),
    ),
)
vmap_check("optical_depth_kernel (skewers)", K, args)
S_ = od.Pieces(
    a_dagger=args[0],
    scale_factor=a_pts,
    length_m=w_m,
    temperature=jnp.moveaxis(T3, 0, 1),
    turbulence=jnp.moveaxis(tb3, 0, 1),
    collisional=jnp.moveaxis(co3, 0, 1),
    los_velocity=jnp.moveaxis(vlos, 0, 1),
    number_density=jnp.moveaxis(n3, 0, 1),
    width_kms=jnp.zeros((3, 4, 10)),
    velocity_span_kms=jnp.full(4, 500.0),
)
ref_tau = jnp.stack([K(*[x[i] for x in args]) for i in range(4)], axis=1)
check(
    "optical_depth_from_pieces (lax.map == per-skewer kernel)",
    "vmap",
    lambda: (od.optical_depth_from_pieces(S_, vel, lb), ref_tau),
)
check(
    "optical_depth_from_pieces (batch_size=2 vmap)",
    "vmap",
    lambda: (od.optical_depth_from_pieces(S_, vel, lb, batch_size=2), ref_tau),
)
check("optical_depth_from_pieces (v_chunk=20)", "jit", lambda: (od.optical_depth_from_pieces(S_, vel, lb, v_chunk=20), ref_tau))
P_ = jnp.full(4, 300.0)
ref_P = jnp.stack(
    [
        od.optical_depth_kernel(vel, lam, lb.A21_GHz, lb.mass_amu, lb.f_osc, *[x[i] for x in args], velocity_period=300.0)
        for i in range(4)
    ],
    axis=1,
)
check(
    "optical_depth_from_pieces (per-skewer traced velocity_period)",
    "vmap",
    lambda: (od.optical_depth_from_pieces(S_, vel, lb, velocity_period=P_), ref_P),
)
check(
    "compute_optical_depth (piece_chunk rows summed == all pieces)",
    "jit",
    lambda: (od.compute_optical_depth(S_, vel, lb, piece_chunk=3, resolution_tolerance=None), ref_tau),
)
sbq = SkewerBundle(
    spatial_points=pp, manual_scale_factors=jnp.broadcast_to(jnp.linspace(0.9, 0.9001, pp.shape[1]), (1,) + pp.shape[:2])
)
pcs = cell_pieces(F, lb, skewer_bundle=sbq, a_dagger=0.88)  # host geometry: the pieces of the cells
check(
    "compute_optical_depth (bundle + cells, midpoint) == the sum over cell_pieces",
    "jit",
    lambda: (
        od.compute_optical_depth(
            sbq, vel, lb, F, a_dagger=0.88, resolution_tolerance=None, profile_integration="midpoint", method="dense"
        ),
        od.optical_depth_from_pieces(pcs, vel, lb),
    ),
)
jit_check(
    "optical_depth_from_pieces (cell pieces and lines as pytrees, under jit)",
    lambda p, l: od.optical_depth_from_pieces(p, vel, l),
    pcs,
    lb,
)
jit_check(
    "optical_depth (reference line frame, velocity_period, under jit)",
    lambda p, l: od.compute_optical_depth(
        p, vel, l, resolution_tolerance=None, line_frame="reference", velocity_period=250.0, method="dense"
    ),
    pcs,
    lb,
)
tau_b = jnp.asarray(rng.uniform(0, 2, size=(3, 4, 64)))
vel_p = (jnp.arange(64) + 0.5) * 600.0 / 64  # one period of 600 km/s
jit_check("wrap_to_ref_line (no wrap, zero fill)", lambda t, l: od.wrap_to_ref_line(t, vel, l, fill_value=0.0), tau_b, lb)
jit_check("wrap_to_ref_line (periodic grid)", lambda t, l: od.wrap_to_ref_line(t, vel_p, l, velocity_period=600.0), tau_b, lb)
vmap_check(
    "wrap_to_ref_line (skewer batches)", lambda t: od.wrap_to_ref_line(t, vel, lb, fill_value=0.0), (tau_b[None].repeat(2, 0),)
)
# analytic
wl = sp_.line_wavelength_grid_A(vel, lb, 1.0)
one = jnp.ones(2)
jit_check("tau_static_natural", lambda w: an.tau_static_natural(w, lam, lb.A21_GHz, lb.f_osc, one, one * 1e-3, one * 1e-5), wl[0])
jit_check(
    "tau_static_thermal",
    lambda w: an.tau_static_thermal(w, lam, lb.mass_amu, lb.f_osc, one, one * 1e-3, one * 1e-5, one * 1e4),
    wl[0],
)
jit_check(
    "tau_radiation_natural",
    lambda w: an.tau_radiation_natural(w, lam, lb.A21_GHz, lb.f_osc, one, one * 0, -one * 5, one * 0, one * 1e-7),
    wl[0],
)
jit_check(
    "tau_radiation_thermal",
    lambda w: an.tau_radiation_thermal(w, lam, lb.f_osc, lb.mass_amu, one * 1e5, one, one * 0, -one * 5, one * 0, one * 1e-7),
    wl[0],
)
jit_check(
    "tau_mid_point",
    lambda l: an.tau_mid_point(l, jnp.array([1e4, 1e5]), jnp.array([1e-10, 1e-9]), jnp.array([0.1, 1.0]), 1.0),
    lb,
)
jit_check(
    "tau_mid_point_radiation_thermal",
    lambda l: an.tau_mid_point_radiation_thermal(l, jnp.array([1e4]), jnp.array([1e-10]), jnp.array([0.1, 1.0]), 1.0),
    lb,
)


@pytest.mark.parametrize("case", CASES, ids=[f"{k} {n}" for k, n, _ in CASES])
def test_jit_and_vmap_give_the_eager_result(case):
    kind, name, fn = case
    got, ref = fn()
    f64 = all(
        np.asarray(x).dtype in (np.float64, np.complex128)
        for x in jax.tree_util.tree_leaves((got, ref))
        if np.iscomplexobj(x) or np.issubdtype(np.asarray(x).dtype, np.floating)
    )
    # float64 results: the eager value to 1e-12; any float32 result (two routes, or float32 against a float64 reference):
    # float32 rounding
    assert rel(got, ref) <= (TOL if f64 else 2e-6), (kind, name, rel(got, ref))
