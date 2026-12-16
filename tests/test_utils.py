"""The figures, the architecture and the notebooks: every figure function of the core notebooks draws from small inputs
(Agg), the style's rules hold, the README's diagram is the one of utils.dag, and the notebooks' markdown math renders."""

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp  # noqa: E402
import matplotlib
import matplotlib.legend  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from skewerjax.core import Cosmology, LineBundle, SkewerBundle, phys  # noqa: E402
from skewerjax.core import crossings as cx  # noqa: E402
from skewerjax.simulations import PowerLawGRF  # noqa: E402
from skewerjax.utils import dag
from skewerjax.utils import plotting as pl  # noqa: E402

# ----------------------------------------------------------------------------------------------------
# Smoke tests of the plotting module: the style and every tutorial figure function draw without error (Agg)
matplotlib.use("Agg")


def setup_module():
    pl.use_style()


def teardown_function():
    plt.close("all")


def test_style_and_dag():
    # default: the paper style (white, no glow); "dark": black with the glow; same palette, FG / BG follow the style
    assert pl.THEME == "paper" and plt.rcParams["axes.facecolor"] == pl.BG == "white" and plt.rcParams["path.effects"] == []
    fig, ax = pl.plot_dag(("tau",))
    fig.canvas.draw()
    palette = dict(pl.PALETTE)
    pl.use_style("dark")
    assert pl.FG == "white" and pl.BG == "black" and isinstance(plt.rcParams["path.effects"][0], pl.NeonGlow)
    assert pl.ENTITY_COLORS["total"] == "white" and pl.CMAPS["sequential"] == "tol_iridescent_r" and pl.PALETTE == palette
    fig, ax = pl.plot_dag(("simulation", "fields"))
    fig.canvas.draw()
    pl.use_style()
    assert pl.FG == "black" and pl.ENTITY_COLORS["total"] == "black" and pl.CMAPS["sequential"] == "tol_iridescent"
    assert pl.CMAPS["density"] == "tol_rainbow_WhBr" and pl.CMAPS["density"] in matplotlib.colormaps
    nrm = pl._density_norm(np.array([-13.0, -12.0, -11.0]), decades=1.5)  # one norm for 04, 05, 10: tight, 0.05 dex pad
    assert np.isclose(nrm.vmin, -12.55) and np.isclose(nrm.vmax, -10.95)


def test_line_table_and_skewer_figures():
    lines = LineBundle(["HI-LyA", "SiIII-1206", "CIV-1548"], ref_line_id="HI-LyA")
    pl.plot_line_table(lines)[0].canvas.draw()
    t = jnp.linspace(0.0, 1.0, 50)
    pts = jnp.stack([5 + 3 * jnp.cos(6 * t), 5 + 3 * jnp.sin(6 * t), 10 * t], -1)[None]
    cosmo = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=1.0, Omega_k_0=0.0, Omega_lambda_0=0.0)
    sb = SkewerBundle(spatial_points=pts, a0=0.5, x0=0.0, cosmologies=cosmo)
    pl.plot_skewer_anatomy(sb, 0)[0].canvas.draw()


def test_cylinder():
    v = np.linspace(0, 100, 64)
    s = np.linspace(0, 10, 40)
    cloud = dict(axis=s, s_perp=0.1 * np.sin(s), t_perp=0.1 * np.cos(s), value=np.exp(s / 3))
    flux = dict(v=v, s_of_v=v / 10, edges=np.linspace(0, 10, 5), tau_bins={"Lya": (np.ones((4, 64)) * 0.1, "C0")})
    fig, (ax3, axf) = pl.plot_cylinder(s, {"n": (np.log10(1 + s), "C1")}, cloud=cloud, flux=flux, progress=0.5, radius=0.3)
    fig.canvas.draw()


def test_halo_sightlines_frame():
    """The frame of the animation of notebook 11 on toy inputs, in both styles."""
    lam = np.linspace(4600.0, 5100.0, 800)
    tau = np.stack(
        [5 * np.exp(-(((lam - 4870) / 40) ** 2)), np.exp(-(((lam - 4871) / 2) ** 2)), np.exp(-(((lam - 4872) / 1) ** 2))]
    )
    column = 10 ** np.random.default_rng(0).uniform(14.0, 21.0, (42, 68))
    paths = np.array([[[-3.0, b], [3.0, b]] for b in (0.0, 0.6, 1.2)])
    try:
        for theme in ("paper", "dark"):
            pl.use_style(theme)
            fig, ax = pl.plot_halo_sightlines(
                column, (3.4, 2.1), paths, 0.4, lam, np.exp(-tau), colors=pl.PALETTE_CYCLE[:3], labels=["a", "b", "c"],
                notes=["1", "2", "3"], rings=[(0.6, "R", "-")], cursor=4871.0, centre=4871.0, title="a frame",
            )  # fmt: skip
            assert len(ax["wide"]) == len(ax["zoom"]) == 3 and ax["zoom"][0].get_xlim() == (4859.0, 4883.0)
            _draw(fig)
            plt.close(fig)
    finally:
        pl.use_style()


def test_palette_fonts_and_backend():
    # every discrete colour is Tol's "bright" scheme (tol_colors colorsets["bright"]), in Tol's order
    assert pl.PALETTE == pl._TOL_BRIGHT_VENDORED and list(pl.PALETTE) == [
        "blue",
        "red",
        "green",
        "yellow",
        "cyan",
        "purple",
        "grey",
    ]
    allowed = set(pl.PALETTE.values()) | {pl.FG, pl.BG}
    assert set(pl.ENTITY_COLORS.values()) <= allowed
    assert {"tol_iridescent", "tol_iridescent_r", "tol_iridescentline"} <= set(matplotlib.colormaps)
    assert plt.rcParams["image.cmap"] == pl.CMAPS["sequential"]
    for hl in (("tau",), ("simulation", "fields")):
        fig, _ = pl.plot_dag(hl)
        assert pl.check_fonts(fig) == []
    assert plt.rcParams["legend.fontsize"] >= pl.FONT_MIN["legend"] and plt.rcParams["xtick.labelsize"] >= pl.FONT_MIN["tick"]
    assert pl.use_backend() == matplotlib.get_backend()  # outside IPython: unchanged


def test_figure_saver(tmp_path, monkeypatch):
    """``show_figure(name)`` saves the current figure in the notebook's folder and displays it; ``save=False`` only displays."""
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf().number))
    plt.close("all")
    show = pl.figure_saver("nb", folder=tmp_path)
    with pytest.raises(RuntimeError, match="no open figure"):
        show("01_nothing")
    fig = plt.figure()
    show("01_a_figure")
    pl.figure_saver("off", save=False, folder=tmp_path)("01_a_figure")
    assert shown == [fig.number] * 2
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png")] == ["nb/01_a_figure.png"]
    plt.close(fig)


def test_fifth_pass_figures():
    t = np.linspace(0, 1, 12)
    pts = np.stack([np.cos(3 * t), np.sin(3 * t), t], -1)
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    assert pl.plot_skewer_geometry_3d(ax, pts, highlight=5) is None  # scale_factors optional
    pl.plot_skewer_geometry_3d(ax, pts, scale_factors=1 - 0.01 * t)
    fig.canvas.draw()
    for theme in ("dark", "paper"):
        pl.use_style(theme)
        pl.plot_dag(("lines", "cosmology", "skewers"))[0].canvas.draw()


def test_gas_cells_along_a_skewer():
    """plot_gas_cells: the grid cubes and the Voronoi polyhedra crossed by one skewer through the periodic face."""
    from skewerjax.core import cells_from_values, cells_on_grid, select_cells, voronoi_volumes

    box, n = 4.0, 8
    rng = np.random.default_rng(0)
    vals = lambda m: dict(temperature=10 ** rng.uniform(4, 5, m), velocity=rng.normal(0, 50, (m, 3)))
    grid = cells_on_grid(box, {"HI": 10 ** rng.uniform(-13, -11, (n,) * 3), "SiIII": np.full((n,) * 3, 1e-14)}, **vals(n**3))
    gen = rng.uniform(0, box, (600, 3))
    vor = cells_from_values(gen, box, {"HI": 10 ** rng.uniform(-13, -11, 600)}, volumes=voronoi_volumes(gen, box), **vals(600))
    pts = np.array([3.0, 1.1, 2.3]) + np.linspace(0, 2.5, 30)[:, None] * np.array([1.0, 0.6, 0.4]) / np.linalg.norm(
        [1.0, 0.6, 0.4]
    )
    for cells, n_sp in ((grid, 2), (vor, 1)):
        near = select_cells(cells, pts[None])
        fig, axs, info = pl.plot_gas_cells(cells, near, pts)
        pl.add_panel_letters(axs)
        fig.canvas.draw()
        assert axs.shape == (n_sp, 3) and 0 < info["n_crossed"] <= info["n_selected"] == len(near)
        assert np.isclose(info["path_length"], 2.5)
        assert np.isfinite(info["arrow_scale"]) and info["arrow_scale"] > 0 and _arrows_outside(fig) <= 1e-9
        assert pl.round_speed(info["key_kms"]) == info["key_kms"]
    fig, _, info = pl.plot_gas_cells(vor, near, pts, arrow_scale=2e-3, view=(60.0, 10.0))  # the override, another view
    assert info["arrow_scale"] == 2e-3 and _arrows_outside(fig) <= 1e-9


def _arrows_outside(fig) -> float:
    """The largest distance of a drawn 3D arrow (quiver segments) beyond its panel's limits, in units of the span."""
    worst = 0.0
    for ax in fig.axes:
        if not hasattr(ax, "get_zlim"):
            continue
        lim = np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
        for c in ax.collections:
            seg = getattr(c, "_segments3d", None)
            if seg is not None and len(seg):
                p = np.asarray(seg, dtype=float).reshape(-1, 3)
                worst = max(worst, float((np.maximum(lim[:, 0] - p, p - lim[:, 1]) / (lim[:, 1] - lim[:, 0])).max()))
    return worst


def test_velocity_arrow_scale_and_fit():
    """velocity_arrow_scale: the 90th-percentile speed is 0.8 median cell sizes long (at least 6 % of the span), robust to
    an outlier, finite for any input, the override kept; round_speed: 1, 2 or 5 x 10^n; _fit_arrows: every tip inside
    the limits, which grow by at most 10 % of the span per side."""
    rng = np.random.default_rng(3)
    v = rng.normal(0, 100, (500, 3))
    h = rng.uniform(0.1, 0.3, 500)
    sc = pl.velocity_arrow_scale(v, h)
    assert np.isclose(sc * np.percentile(np.linalg.norm(v, axis=1), 90), 0.8 * np.median(h))
    v_out = v.copy()
    v_out[0] = 1e5  # one outlier barely changes the scale (a percentile, not the maximum)
    assert abs(pl.velocity_arrow_scale(v_out, h) / sc - 1) < 0.02
    assert np.isclose(pl.velocity_arrow_scale(v, h, span=100.0) * np.percentile(np.linalg.norm(v, axis=1), 90), 6.0)
    for bad in (np.zeros((4, 3)), np.full((4, 3), np.nan), np.zeros((0, 3))):
        x = pl.velocity_arrow_scale(bad, np.full(len(bad), 0.2))
        assert np.isfinite(x) and x > 0
    assert pl.velocity_arrow_scale(v, h, scale=0.003) == 0.003
    with pytest.raises(ValueError):
        pl.velocity_arrow_scale(v, h, scale=-1.0)
    assert [pl.round_speed(x) for x in (130.0, 170.0, 0.03, 4.0, 7.5e3)] == [100.0, 200.0, 0.02, 5.0, 1e4]
    assert pl.round_speed(0.6, below=True) == 0.5 and pl.round_speed(0.0) == 1.0
    assert pl.velocity_key_speed(v) in {50.0, 100.0, 200.0}
    starts = rng.uniform(0, 1, (200, 3))
    arrows = rng.normal(0, 0.5, (200, 3))
    fit, capped, lo, hi = pl._fit_arrows(starts, arrows, np.zeros(3), np.ones(3))
    tips = starts + fit
    assert np.all(tips >= lo - 1e-12) and np.all(tips <= hi + 1e-12) and capped.any()
    assert np.all(lo >= -0.1 - 1e-12) and np.all(hi <= 1.1 + 1e-12)
    assert np.allclose(fit[~capped], arrows[~capped])  # only the capped arrows are shortened, along their direction
    assert np.allclose(np.cross(fit[capped], arrows[capped]), 0.0, atol=1e-12)


def test_deposition_figures_on_voronoi_cells():
    """plot_deposition_cells and _rings from the parts of cell_pieces (notebook 07, section 8): the pieces of a periodic
    skewer through random Voronoi cells within half_range_cMpc of its seam, every piece's tau on one period with
    velocity_period; the same pieces and labels in both figures, one piece on the velocity seam, the ring windows
    centred on the seam, labels fit inside their elements or go next to them, stacked arrows never overlap each other or
    a label; the two ends of a skewer along y as well as along x."""
    from skewerjax.core import cell_pieces, cells_from_values, compute_optical_depth, voronoi_volumes

    box = 4.0
    rng = np.random.default_rng(1)
    gen = rng.uniform(0, box, (800, 3))
    vel = rng.normal(0, 30, (800, 3))
    vel[:, 0] = 150.0  # everything moves away: the end wraps
    cells = cells_from_values(
        gen,
        box,
        {"HI": 10 ** rng.uniform(-12, -10, 800)},
        temperature=10 ** rng.uniform(4, 4.5, 800),
        velocity=vel,
        volumes=voronoi_volumes(gen, box),
    )
    x = np.linspace(0.0, box, 41)
    cosmo = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=0.31, Omega_k_0=0.0, Omega_lambda_0=0.69)
    sb = SkewerBundle(
        spatial_points=jnp.asarray(np.stack([x, np.full_like(x, 2.0), np.full_like(x, 2.0)], -1)[None]),
        a0=0.25,
        ICs_defined_at_index=0,
        cosmologies=cosmo,
    )
    lya = LineBundle(["HI-LyA"])
    pieces, parts = cell_pieces(cells, lya, skewer_bundle=sb, return_parts=True)
    P = float(pieces.velocity_span_kms[0])
    v_ring = (np.arange(400) + 0.5) * P / 400
    dtau = np.asarray(
        compute_optical_depth(pieces, v_ring, lya, per_piece=True, velocity_period=True, resolution_tolerance=None)
    )[0, 0]
    infos = []
    for f in (
        lambda: pl.plot_deposition_cells(parts, sb, half_range_cMpc=0.6),
        lambda: pl.plot_deposition_rings(parts, sb, v_ring, dtau, period=P, half_range_cMpc=0.6, half_range_kms=0.25 * P),
    ):
        fig, axs, info = f()
        fig.canvas.draw()
        assert not pl.check_fonts(fig)
        assert np.isfinite(info["arrow_scale"]) and info["arrow_scale"] > 0 and _arrows_outside(fig) <= 1e-9
        infos.append(info)
    assert all(i["piece_labels"] == info["piece_labels"] and i["seam_piece"] == info["seam_piece"] for i in infos)
    assert set(axs) == {"c", "d", "e"} and all(n > 1 for n in info["n_cells"].values())
    assert np.allclose(info["window_deg"]["s"], 360 * 0.6 / box) and np.allclose(
        info["window_deg"]["v"], 90.0
    )  # centred: +-l, +-v_range
    assert len(info["piece_labels"]) == sum(info["n_pieces"].values())
    assert all(
        lab.rstrip("abcdefghijklmnopqrstuvwxyz") in info["labels"]["start"] + info["labels"]["end"]
        for lab in info["piece_labels"]
    )
    assert info["seam_piece"] in info["piece_labels"] and abs(info["seam_v_c"]) < 0.5 * P
    assert [pl._label_fit(w, h, "S1a", 13)[0] for w, h in ((1.0, 0.5), (0.3, 1.0), (0.05, 1.0))] == ["h", "v", None]
    x0 = np.array([0.0, 0.05, 0.1, 0.5])
    x1 = x0 + 0.2
    y = np.zeros(4)
    lev = pl._arrow_levels(x0, x1, y, pad=0.0, dy=1.0)  # the three overlapping arrows on three levels
    assert sorted(lev[:3]) == [0, 1, 2] and lev[3] == 0
    assert pl._arrow_levels(x0[3:], x1[3:], y[3:], pad=0.0, dy=1.0, boxes=[(0.55, 0.6, -0.2, 1.2)])[0] == 2  # above a label
    sb_y = SkewerBundle(  # the same skewer along y: the box faces of plot_deposition_cells follow the axis
        spatial_points=jnp.asarray(np.stack([np.full_like(x, 2.0), x, np.full_like(x, 2.0)], -1)[None]),
        a0=0.25,
        ICs_defined_at_index=0,
        cosmologies=cosmo,
    )
    _, parts_y = cell_pieces(cells, lya, skewer_bundle=sb_y, return_parts=True)
    fig, axs, info_y = pl.plot_deposition_cells(parts_y, sb_y, half_range_cMpc=0.6)
    fig.canvas.draw()
    assert all(n > 0 for n in info_y["n_cells"].values()) and _arrows_outside(fig) <= 1e-9


def test_quickstart_and_tutorial_figures():
    """The figure functions of a toy box and of notebooks 04 and 10 on toy inputs, and the small helpers (custom panel labels, the
    shading outside a velocity window)."""
    import jax

    from skewerjax.core import (
        bundle_frame,
        cell_pieces,
        cells_from_values,
        compute_optical_depth,
        tau_by_path_bins,
    )

    box = 4.0
    rng = np.random.default_rng(2)
    gen = rng.uniform(0, box, (500, 3))
    nH = 10 ** rng.uniform(-12, -10, 500)
    cells = cells_from_values(gen, box, {"HI": nH, "SiIII": 1e-4 * nH}, temperature=2e4, velocity=rng.normal(0, 30, (500, 3)))
    x = np.linspace(0.0, box, 61)
    cosmo = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=0.31, Omega_k_0=0.0, Omega_lambda_0=0.69)
    pts = np.stack([np.stack([x, np.full_like(x, y), np.full_like(x, 2.0)], -1) for y in (1.0, 2.0, 3.0)])
    sb = SkewerBundle(spatial_points=jnp.asarray(pts), a0=0.25, ICs_defined_at_index=0, cosmologies=cosmo)
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    pieces, parts = cell_pieces(cells, lines, skewer_bundle=sb, return_parts=True)
    P = float(pieces.velocity_span_kms[0])
    v = (np.arange(128) + 0.5) * P / 128
    tau = np.asarray(
        compute_optical_depth(pieces, v, lines, velocity_period=True, line_frame="reference", resolution_tolerance=None)
    )
    fig, axs = pl.plot_toy_box(cells, sb, lines, v, np.exp(-tau))  # without statistics: two panels
    fig.canvas.draw()
    assert len(axs) == 2
    k = 2 * np.pi * np.fft.rfftfreq(128, float(v[1] - v[0]))
    stats = SimpleNamespace(k=k, Pk_total=1 + k, Pk_pair={("Lya", "Lya"): 1 + 0.5 * k})  # what plot_toy_box reads of P1D
    fig, axs = pl.plot_toy_box(cells, sb, lines, v, np.exp(-tau), stats)
    fig.canvas.draw()
    assert axs[2].get_title() == "P1D over 3 skewers"
    frame = bundle_frame(sb)
    A_H = parts["absorbers"]["HI"]
    edges = np.linspace(0.0, box, 5)
    one = lambda lb: LineBundle([lb], ref_line_id=lb)
    tb = [
        np.asarray(tau_by_path_bins(parts["absorbers"][sp], one(l), v, frame, edges))[:, 0]
        for sp, l in (("HI", "HI-LyA"), ("SiIII", "SiIII-1206"))
    ]
    s = np.asarray(frame.s_grid[0])
    fig, axs, info = pl.plot_tau_stretches(
        edges, s, np.ones_like(s), v, tuple(tb), tuple(t.sum(0) for t in tb), frame, A_H, box=box
    )
    fig.canvas.draw()
    assert 0.0 <= info["s_max"] <= box and np.all(np.diff(info["vH_s"]) > 0)
    pv = {"n": nH[None, :61], "T": np.full((1, 61), 2e4), "v_los": np.zeros((1, 61))}
    slab = dict(sigma=rng.uniform(1.0, 10.0, (32, 32)), extent=(0.0, box, 0.0, box), axes=(1, 2))
    pl.plot_slab_and_skewer(slab, x, (pv, pv), box=box, y_sk=2.0, z_c=2.0, thick=0.5, x_mark=1.0, zoom=0.5)[0].canvas.draw()
    lo = np.sort(rng.uniform(0, box, 20))
    hi = lo + 0.05
    pl.plot_cell_crossings(lo, hi, nH[:20], np.full(20, 0.2), 0.01)[0].canvas.draw()
    pl.plot_voigt_of_piece(1e4, lines.lines)[0].canvas.draw()
    pl.plot_wrap_tiles(v, (tau[0, 0], tau[1, 0]), tau[:, :1], period=P, delta_v=float(lines.delta_v[1]), v_own=v[10], v_obs=v[5])[
        0
    ].canvas.draw()
    g1 = PowerLawGRF(A_s=1.0, k_0=1.0, n_s=0.5, L=10.0, N=64)
    g2 = PowerLawGRF(A_s=1.0, k_0=1.0, n_s=0.5, L=(5.0, 10.0), N=(8, 16))
    g3 = PowerLawGRF(A_s=1.0, k_0=1.0, n_s=0.5, L=(5.0,) * 3, N=(8,) * 3)
    key = jax.random.PRNGKey(0)
    fig, axs = pl.plot_grf_draws([(g, g.sample(key)) for g in (g1, g2, g3)], ["1D", "2D", "3D"])
    fig.canvas.draw()
    assert axs[1].get_ylabel() == "y (line of sight) [Mpc]" and axs[2].get_ylabel() == "y [Mpc]"
    fig, ax2 = plt.subplots(1, 2)
    pl.add_panel_letters(ax2, labels=["a1", "a2"], box=False)
    assert [t.get_text() for a in ax2 for t in a.texts] == ["(a1)", "(a2)"]


def test_quickstart_presentation_figures():
    """The four figures of notebook 00 on synthetic inputs (the maps of ``slab_projection``, a lattice of spectra, a
    curved path): they draw, keep the style's font floor, colour a weak line by its absorption, and name the lines."""
    rng = np.random.default_rng(5)
    box, n = 20.0, 32
    slab = lambda axes: dict(sigma=10 ** rng.normal(4, 0.5, (n, n)), axes=axes, extent=[0, box, 0, box], n_cells=n * n)
    g = (np.arange(4) + 0.5) * box / 4
    X, Z = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    cofm = np.column_stack([X, 0 * X, Z])
    th = np.linspace(0.0, np.pi, 50)
    arc = np.stack([box / 2 + 5 * np.cos(th), box / 2 + 5 * np.sin(th), np.full_like(th, g[1])], -1)
    v = np.linspace(0.0, 2000.0, 300)
    tau = np.stack([rng.lognormal(0.0, 1.5, (16, 300)), 1e-3 * rng.lognormal(0.0, 1.5, (16, 300))])
    ids = ["HI-LyA", "SiIII-1206"]
    fig, axs = pl.plot_quickstart_box(slab((1, 3)), slab((1, 2)), cofm, box, row_z=g[1], thick=1.0, path=arc, highlight=5)
    _draw(fig)
    assert len(axs[1].lines) >= 4 + 2  # the 4 skewers of the row, the highlighted one, the path
    fig, axs = pl.plot_quickstart_spectrum(v, tau[:, 5], ids)
    _draw(fig)
    assert [t.get_text() for t in axs[0].get_legend().get_texts()] == ["total", r"Ly$\alpha$", "Si III 1206"]
    fig, axs = pl.plot_quickstart_lattice(v, np.exp(-tau), ids, highlight=5)
    _draw(fig)
    assert axs[1].get_title().startswith("Si III 1206: 1 − F")  # the weak line as its absorption
    fig, axs = pl.plot_quickstart_curved(slab((1, 2)), arc, np.linspace(0, 2000, 50), v, tau[:, 0], ids, box=box)
    _draw(fig)
    plt.close("all")
    assert pl._quickstart_line_label("SiII-1193") == "Si II 1193" and pl._quickstart_line_label("CIV-1548") == "C IV 1548"


def test_no_matplotlib_colour_map_anywhere_in_the_package():
    """Every colour map of the package is one of the theme's (``CMAPS``, Tol's maps): no string naming another one
    (``cmap="seismic"``, ``"viridis"``, ...) in any source file, default or call, so that none can come back unnoticed."""
    import re
    from pathlib import Path

    import matplotlib

    root = Path(pl.__file__).resolve().parents[1]
    named = re.compile(r"""(?:cmap\w*\s*=\s*|get_cmap\(\s*|colormaps\[\s*)["']([A-Za-z_]+)["']""")
    builtin = set(matplotlib.colormaps) - {n for n in matplotlib.colormaps if n.startswith("tol_")}
    bad = []
    for path in root.rglob("*.py"):
        if "cloudy_tables" in path.parts:
            continue
        for k, line in enumerate(path.read_text().splitlines(), 1):
            bad += [f"{path.relative_to(root)}:{k}: {m}" for m in named.findall(line) if m in builtin or not m.startswith("tol_")]
    assert not bad, "colour maps outside the theme:\n" + "\n".join(bad)


# ----------------------------------------------------------------------------------------------------
# Smoke tests of the figures of the pipeline notebooks 07-09 (``utils.pipeline_plots``, Agg): every one draws from small
# synthetic inputs, and the figures that re-derive a step of the pipeline agree with the pipeline's own functions


def _draw(fig):
    fig.canvas.draw()
    assert not pl.check_fonts(fig)


def test_pipeline_maps_inputs_and_grids():
    from skewerjax.utils import pipeline_plots as pp

    for route in pp.PIPELINE_ROUTES:
        _draw(pp.plot_pipeline_map(route)[0])
    _draw(pp.plot_pipeline_map("gather", highlight=(3, 6))[0])
    assert len(pp.PIPELINE_SECTIONS) == 9 and all(len(v) == 9 for v in pp.PIPELINE_ROUTES.values())
    s = np.linspace(0.0, 10.0, 50)
    pts = np.stack([np.stack([np.full_like(s, x), s, np.full_like(s, z)], -1) for x, z in ((1, 1), (3, 7), (8, 2), (5, 5))])
    fig, axs, info = pp.plot_skewers_and_frame(pts, s, 0.25 * np.exp(-1e-3 * s), 0.25, box=10.0, drawn=[0, 2], highlight=1)
    _draw(fig)
    assert info["span"] > 0
    fig, axs, info = pp.plot_skewers_and_frame(pts, s, np.full_like(s, 0.25), 0.25, box=10.0, velfac=75.0)  # the snapshot frame
    _draw(fig)
    assert info["span"] == pytest.approx(750.0)
    X, Z = np.meshgrid(np.arange(8) + 0.5, np.arange(8) + 0.5, indexing="ij")
    sk = np.column_stack([X.ravel(), Z.ravel()])
    tile_of = ((X.ravel() >= 4) * 2 + (Z.ravel() >= 4)).astype(int)
    _draw(pp.plot_tiles_buckets(sk, tile_of, 8.0, 8)[0])
    assert len(set(pp.tile_colors(4))) == 4 and len(set(pp.piece_colors(6))) == 6
    assert pp.line_label("HI-LyA") == r"Ly$\alpha$" and pp.line_label("SiIII-1206") == "Si III 1206"


def test_stream_selection_figure_is_the_reach_test():
    """stream_reach_sketch finds, with the bucket arithmetic, exactly the skewers within reach (a brute-force check on the
    offset lattice, whose skewers sit at the bucket centres, across the periodic faces), and the figure draws."""
    from skewerjax.utils import pipeline_plots as pp

    rng = np.random.default_rng(4)
    box, n = 8.0, 8
    X, Z = np.meshgrid((np.arange(n) + 0.5) * box / n, (np.arange(n) + 0.5) * box / n, indexing="ij")
    sk = np.column_stack([X.ravel(), Z.ravel()])
    tile_of = ((X.ravel() >= 4) * 2 + (Z.ravel() >= 4)).astype(int)
    xy = rng.uniform(0, box, (300, 2))
    R = rng.uniform(0.05, 1.2, 300)
    for s in pp.stream_reach_sketch(sk, box, n, xy, R):
        d = np.hypot(*((np.array(s["xy"])[None, :] - sk + 0.5 * box) % box - 0.5 * box).T)
        assert set(s["reached"].tolist()) == set(np.flatnonzero(d <= s["reach"]).tolist())
        assert set(s["reached"].tolist()) <= set(s["candidates"].tolist())
    fig, axs, info = pp.plot_stream_selection(sk, tile_of, box, n, xy, R, picks=[0, 1, 2], region=((2.5, 5.5), (2.5, 5.5)))
    _draw(fig)
    assert 0 <= info["n_two_tiles"] <= info["n_needed"] <= info["n_region"]


def test_envelope_chords_and_cells_figures():
    """The envelope figure on real crossings (``crossings.straight_crossings``): the candidate that owns each crossing is
    the crossing's cell; the periodic images, the chords and the 3D cells draw."""
    from skewerjax.core import cells_from_values, voronoi_volumes
    from skewerjax.utils import pipeline_plots as pp

    rng = np.random.default_rng(6)
    box = 4.0
    gen = rng.uniform(0, box, (900, 3))
    cells = cells_from_values(
        gen,
        box,
        {"HI": 10 ** rng.uniform(-12, -10, 900)},
        temperature=np.full(900, 1e4),
        velocity=rng.normal(0, 30, (900, 3)),
        volumes=voronoi_volumes(gen, box),
    )
    size = np.asarray(cells.size_cMpc, float)
    paths = cx.StraightPaths(np.array([[1.3, 0.0, 2.1]]), np.array([[0.0, 1.0, 0.0]]), np.array([box]), box, 1)
    cr, pairs = cx.straight_crossings(paths, gen, size, return_pairs=True)
    own = pp.envelope_owners(pairs.u, pairs.r2, cr.s_lo, cr.s_hi)
    assert np.array_equal(pairs.cell[own], cr.cell)
    fig, axs, info = pp.plot_envelope(pairs.u, pairs.r2, cr.s_lo, cr.s_hi, s_range=(1.0, 2.0))
    _draw(fig)
    assert info["n_crossings"] >= 1
    img = np.flatnonzero(pairs.u < 0)
    if img.size:
        c = pairs.cell[img[0]]
        two = np.flatnonzero(pairs.cell == c)
        _draw(pp.plot_periodic_images(box, pairs.u[two], np.sqrt(pairs.r2[two]), 2.5 * size[c])[0])
    _draw(pp.plot_periodic_images(box, np.array([3.9, -0.1]), 0.2, 0.4, window=1.0)[0])
    _draw(pp.plot_cells_3d(cells, paths.origin[0], paths.direction[0], cr.s_lo, cr.s_hi, cr.cell, s_range=(1.0, 1.8))[0])
    ch = cx.straight_chords(paths, gen, size)
    _draw(pp.plot_chords(ch.u, ch.z, size[ch.cell], (1.0, 2.0), points=ch.points(1 / 8)[1].reshape(-1, 7))[0])
    m = (ch.u > 1.0) & (ch.u < 1.8)
    _draw(
        pp.plot_cells_3d(
            cells,
            paths.origin[0],
            paths.direction[0],
            (ch.u - ch.z)[m],
            (ch.u + ch.z)[m],
            ch.cell[m],
            s_range=(1.0, 1.8),
            chords=True,
        )[0]
    )


def test_contribution_and_engine_figures():
    from skewerjax.utils import pipeline_plots as pp

    rng = np.random.default_rng(7)
    v = np.arange(600.0)
    K = 5
    vc = np.sort(rng.uniform(150, 450, K))
    W = rng.uniform(2, 20, K)
    prof = np.exp(-0.5 * ((v[None, :] - vc[:, None]) / 8.0) ** 2) + 1e-6 / (1 + (v[None, :] - vc[:, None]) ** 2)
    lo = np.sort(rng.uniform(0, 1, K))
    hi = np.append(lo[1:], 1.2)
    v_rest = np.stack([np.linspace(0, 1.2, 20), 100 * np.linspace(0, 1.2, 20)])
    b = rng.uniform(5, 15, K)
    _draw(
        pp.plot_contributions(
            lo,
            hi,
            10 ** rng.uniform(-12, -11, K),
            vc - W / 2,
            vc + W / 2,
            v_rest,
            vc=vc,
            width=W,
            amp=rng.uniform(1, 10, K),
            b=b,
            gamma=np.full(K, 0.05),
            tilt=rng.normal(0, 1e-4, K),
        )[0]
    )
    sp = rng.uniform(0.5, 3, K)
    _draw(
        pp.plot_contributions(
            lo,
            hi,
            10 ** rng.uniform(-12, -11, K),
            vc,
            vc,
            v_rest,
            vc=vc,
            width=np.zeros(K),
            amp=np.ones(K) * 2,
            b=b,
            spacing=sp,
            s_points=np.linspace(lo, hi, 7).T,
            unit="chord",
            colors=pp.piece_colors(K),
        )[0]
    )
    _draw(pp.plot_span_average(v, prof[0], np.stack([prof[0] / 9] * 9), vc=float(vc[0]), width=float(W[0]))[0])
    cpix = np.round(vc[:3]).astype(int)
    _draw(pp.plot_windows(v, prof[:3], cpix, np.array([64, 16, 4]), wing_tolerance=1e-9, labels=["a", "b", "c"])[0])
    _draw(
        pp.plot_windows(v, prof[:3], cpix, np.array([64, 16, 4]), wing_tolerance=1e-9, labels=["a", "b", "c"], circular=True)[0]
    )
    series = np.where(np.abs(np.arange(600) - cpix[0]) > 8, 1e-6 / (1 + (v - vc[0]) ** 2), 0.0)
    one = dict(profile=prof[0], series=series, c=int(cpix[0]), D=64)
    _draw(pp.plot_far_wings(v, cpix, rng.uniform(1e-4, 1, 3), 1e-5 + 0 * v, prof.sum(0), one=one, D_x=8)[0])
    _draw(pp.plot_tau_sum(v, prof, prof.sum(0) + 0.01, v_range=(100.0, 500.0))[0])
    P = 600.0  # the wrap figures: pieces near the two ends of a grid of one period
    vc_w = np.array([-10.0, 15.0, 580.0, 598.0])
    near = lambda x, c: np.exp(-0.5 * (((x - c + 0.5 * P) % P - 0.5 * P) / 8.0) ** 2)
    v_ext = np.arange(-200.0, 800.0)
    t_ext = np.stack([np.exp(-0.5 * ((v_ext - c) / 8.0) ** 2) for c in vc_w])
    t_wr = np.stack([near(v, c) for c in vc_w])
    fig, axs, info = pp.plot_wrap(
        v,
        P,
        10.0,
        np.array([0.0, 0.3, 9.4, 9.8]),
        np.array([0.3, 0.6, 9.8, 10.0]),
        vc_w,
        v_ext,
        t_ext,
        t_wr,
        t_wr.sum(0),
        t_ext[:, 200:800].sum(0),
        half_kms=60.0,
        half_cMpc=1.0,
        window=dict(k=3, c=598, D=8),
    )
    _draw(fig)
    assert info["beyond"] == [int(info["numbers"][0])]  # the piece at v_c < 0 is the one beyond an end
    _draw(pp.plot_wrap_ring(v, P, vc_w, t_wr, t_wr.sum(0), half_kms=60.0, numbers=info["numbers"])[0])
    tau = np.stack([prof.sum(0), 1e-6 * prof.sum(0)])
    figs = [
        pp.plot_spectrum(v, tau, ["HI-LyA", "SiIII-1206"], xlabel="v", title="own")[0],
        pp.plot_spectrum(
            np.stack([v, v - 2270.0]), tau, ["HI-LyA", "SiIII-1206"], xlabel="v", title="global", edges=[[0, 600], [-2270, -1670]]
        )[0],
        pp.plot_spectrum(
            v, tau, ["HI-LyA", "SiIII-1206"], tau_alt=0.9 * tau, xlabel="v", title="wrap", main_label="a", alt_label="b"
        )[0],
    ]
    for f in figs:
        _draw(f)
    assert len({tuple(f.get_size_inches()) for f in figs}) == 1  # the same size and layout


def test_gather_matched_and_timeline_figures():
    from skewerjax.utils import pipeline_plots as pp

    rng = np.random.default_rng(8)
    bound = np.where(rng.random((32, 32)) < 0.5, rng.uniform(0, 2, (32, 32)), np.inf)
    xy = rng.uniform(0, 10, (400, 2))
    rad = rng.uniform(0.05, 0.6, 400)
    cand = rng.random(400) < 0.3
    dist = np.where(cand, rng.uniform(0, 1, 400), np.inf)
    _draw(
        pp.plot_gather_selection(
            bound,
            10.0,
            rng.uniform(4, 6, (20, 2)),
            xy,
            rad,
            cand,
            xy + 0.1,
            dist,
            picks=np.flatnonzero(cand)[:3],
            region=((2, 8), (2, 8)),
        )[0]
    )
    tt = np.linspace(0, 1, 60)
    helix = np.stack([np.cos(3 * tt), np.sin(3 * tt), 2 * tt], -1)
    sp = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(helix, axis=0), axis=1))])
    pieces = dict(s=0.5 * (sp[1:] + sp[:-1]), length=np.diff(sp), cell=np.arange(59) // 3)
    _draw(pp.plot_dual_segments(helix, sp, pieces, s_range=(0.5, 2.0), crossings=(sp[0:57:3], sp[3::3], np.arange(19)))[0])
    _draw(pp.plot_chord(0.3, 0.15, 12.0, 1e-4, 3.0, tau0=2.0)[0])  # fake_spectra 2aebe44: 7 points
    _draw(pp.plot_chord(0.3, 0.15, 12.0, 1e-4, 1.5, ngrid=16, tau0=2.0)[0])  # bee01c8: the trapezoid on 17 points
    off, w = pp.chord_offsets(16)
    assert off.size == 17 and np.isclose(w.sum(), 1.0) and np.isclose(pp.chord_offsets()[1].sum(), 1.0)
    o = np.arange(-300, 300)
    prof = 2.0 * np.exp(-0.5 * (o / 10.0) ** 2) + 1e-6 / (1 + (o / 50.0) ** 2)
    walk = np.where(prof > 1e-7, prof, 0.0)
    fig, axs, info = pp.plot_cell_walk(
        o,
        prof,
        walk,
        walk,
        tautail=1e-7,
        levels=np.array([4, 8, 16, 32, 64, 128, 256]),
        level_start=4,
        level_end=6,
        core=64,
        b_px=10.0,
    )
    _draw(fig)
    assert info["max_diff"] == 0.0
    rows = [
        dict(prep_start=k * 0.1, prep_end=k * 0.1 + 0.15, prep_thread=k % 3, tau_start=k * 0.2 + 0.15, tau_end=k * 0.2 + 0.3)
        for k in range(6)
    ]
    fig, ax, info = pp.plot_tile_timeline(rows)
    _draw(fig)
    assert info["overlap"] > 0


# ----------------------------------------------------------------------------------------------------
# The architecture as data (``utils.dag``) against the code and the README; the markdown math of the notebooks
REPO = Path(__file__).resolve().parents[1]


def _resolve(qualified: str):
    """The object of "package.module:name" (or the module of "package.module")."""
    import importlib

    mod, _, name = qualified.partition(":")
    m = importlib.import_module(mod)
    return getattr(m, name) if name else m


def test_the_dag_names_what_exists():
    """Every module, function and class the specification names exists; every edge joins two ingredients; every ingredient
    has a slot in the figure and a realm."""
    spec = dag.CORE_DAG
    for k, n in spec.nodes.items():
        mods = [m.strip() for m in n.module.split(",")]
        for m in mods:
            _resolve(m)
        for a in (a.strip() for a in n.api.split(",")):
            assert any(hasattr(_resolve(m), a) for m in mods), (k, a)
        assert k in spec.grid and (n.realm in spec.realms or n.realm == "external"), k
    for e in spec.edges + spec.external:
        assert e.a in spec.nodes and e.b in spec.nodes, e
        for i in e.impl:
            _resolve(i)
    assert set(spec.notebooks) <= set(spec.nodes)
    for k, nbs in spec.notebooks.items():
        for nb in nbs.split(", "):
            assert list((REPO / "notebooks").glob(f"{nb}_*.ipynb")), (k, nb)


def test_the_readme_diagrams_are_the_specification():
    """The README's generated blocks (the pipeline in Mermaid, the module tree) are those of ``utils.dag``: after a change
    of the specification or of a module docstring, paste ``dag.readme_blocks()`` into the README."""
    readme = (REPO / "README.md").read_text()
    for marker, text in dag.readme_blocks().items():
        assert dag.readme_block(readme, marker) == text.strip(), f"README block {marker!r} is out of date (dag.readme_blocks())"


def test_the_dag_figure_routes_every_edge():
    spec = dag.CORE_DAG
    box, lines, row = pl._dag_layout(spec.nodes, spec.notebooks, 13.0, spec.grid)
    for e in spec.edges:
        p = pl._dag_path(e.a, e.b, box, row, spec.routes.get((e.a, e.b)), (0.0, 0.0))
        assert len(p) >= 2 and all(np.isfinite(np.asarray(p)).ravel())
    ext = spec.extend(
        nodes={"x": dag.DagNode("x", "x", "x", "skewerjax.core.lines", "external", "LineBundle")}, grid={"x": (4, -2)}
    )
    assert "x" in ext.nodes and "x" in ext.grid and ext.edges == spec.edges
    with pytest.raises(ValueError, match="no slot"):
        pl.plot_dag(spec=spec._replace(grid={}))


def test_the_notebooks_markdown_math():
    """The markdown of every notebook renders in Jupyter (MathJax): balanced math, supported macros, display math on its
    own lines, no formula in Unicode or plain text (``markdown_math``)."""
    from markdown_math import check_markdown, check_notebook

    assert check_markdown("A $x^2$ and\n\n$$\ny = 1\n$$\n") == []
    assert check_markdown("an unbalanced $x") and check_markdown(r"$\pdv{f}{x}$") and check_markdown("alpha = 3")
    notebooks = sorted((REPO / "notebooks").glob("*.ipynb"))
    assert notebooks
    bad = [f"{p.name} cell {i}: {s}" for p in notebooks for i, s in check_notebook(str(p))]
    assert not bad, "\n".join(bad)


def test_the_notebooks_are_clean():
    """Every notebook is committed with its outputs cleared, runs on this repository's kernel and saves every figure
    in its own folder, numbered in the order of the notebook (``plotting.figure_saver``)."""
    import json
    import re

    for p in sorted((REPO / "notebooks").glob("*.ipynb")):
        nb = json.loads(p.read_text())
        assert nb["metadata"]["kernelspec"]["name"] == "sjx-core", p.name
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                assert c["outputs"] == [] and c["execution_count"] is None, (p.name, c.get("id"))
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        numbers = [int(i) for i in re.findall(r'\bshow_figure\(f?"(\d\d)_', code)]
        assert f'figure_saver("{p.stem}")' in code and "plt.show(" not in code, p.name
        assert numbers == list(range(1, len(re.findall(r"\bshow_figure\((?!name\))", code)) + 1)), p.name


# ----------------------------------------------------------------------------------------------------
# The modes of the streaming route and the lattices of the studies (``simulations.modes``)
def test_modes_and_nested_grids():
    from skewerjax.simulations import modes

    X, Z = modes.nested_grid(8, 10.0, offset=0)
    X4, Z4 = modes.nested_grid(4, 10.0, offset=0)
    pts = set(zip(X.round(9), Z.round(9)))
    assert len(pts) == 64 and set(zip(X4.round(9), Z4.round(9))) <= pts  # offset 0: every grid holds the coarser ones
    Xd, Zd = modes.nested_grid(8, 10.0)  # the default: the centres of the squares, (i + 1/2) L / n
    assert np.allclose(np.unique(Xd), (np.arange(8) + 0.5) * 1.25) and np.allclose(np.unique(Zd), np.unique(Xd))
    assert not set(zip(modes.nested_grid(4, 10.0)[0].round(9), modes.nested_grid(4, 10.0)[1].round(9))) <= set(
        zip(Xd.round(9), Zd.round(9))
    )
    for n in (4, 8, 16):
        Xn, Zn = modes.nested_grid(n, 10.0, offset=0)
        i = modes.reference_index(n)
        assert np.isclose(Xn[i], 2.5) and np.isclose(Zn[i], 2.5)
    with pytest.raises(ValueError, match="multiple of 4"):
        modes.reference_index(6)
    H = SimpleNamespace(a=0.25, velfac_kms_per_cMpc=80.0)
    d, m = modes.mode_options("default", 100, 2.0, H), modes.mode_options("matched", 100, 2.0, H)
    assert d["pieces"] == "crossings" and d["frame"] == "exact" and d["config"] == "default"
    assert m["pieces"] == "chords" and m["frame"] == "snapshot" and m["tau"]["velocity_period"] == 200.0
    assert (
        m["tau"]["a_eff"] == 0.25
        and m["tau"]["aH_ref"] == 80.0
        and m["tau"]["tautail"] == 1e-7
        and "resolution_tolerance" not in m["tau"]
    )
    assert modes.matched_tau(200.0, 0.25, 80.0)["resolution_tolerance"] is None
    assert set(modes.DEFAULT_CELLS) == set(modes.MATCHED_CELLS) == set(modes.MATCHED_V0_CELLS)
    # the versions: matched follows fake_spectra bee01c8 (PR 77), matched_v0 2aebe44 (before it); the version is in the spec
    v0 = modes.mode_options("matched_v0", 100, 2.0, H)
    assert d["fake_spectra"] is None and m["fake_spectra"] == "bee01c8" and v0["fake_spectra"] == "2aebe44"
    assert (m["config"], v0["config"]) == ("matched", "matched_v0") and modes.FAKE_SPECTRA == dict(
        matched="bee01c8", matched_v0="2aebe44"
    )
    # they differ in exactly the options PR 77 changed (FAKE_SPECTRA_CHANGES), each at its version's value
    cells = {mo: modes.mode_cells(mo) for mo in ("matched", "matched_v0")}
    spec = {mo: dict(cells[mo], **o["tau"]) for mo, o in (("matched", m), ("matched_v0", v0))}
    changed = {k for k in set(spec["matched"]) | set(spec["matched_v0"]) if spec["matched"].get(k) != spec["matched_v0"].get(k)}
    assert changed == set(modes.FAKE_SPECTRA_CHANGES)
    for k, (old, new) in modes.FAKE_SPECTRA_CHANGES.items():
        assert spec["matched_v0"].get(k) == old and spec["matched"].get(k) == new, k
    assert m["tau"]["chord_quadrature"] == "trapezoid" and m["tau"]["chord_weight"] is None
    assert v0["tau"]["chord_quadrature"] == "interior" and v0["tau"]["chord_weight"] == 1 / 8
    assert m["tau"]["tautail_metals"] == 1e-10 and v0["tau"]["tautail_metals"] is None
    # matched_v0 is the matched mode of before PR 77, option for option (its earlier results stay reproducible)
    assert modes.MATCHED_V0_CELLS == dict(
        mass_unit="proton",
        T_constants="fake_spectra",
        x_HI_model="fake_sf",
        cloudy_density="fake_spectra",
        cloudy_interpolation="cubic",
    )
    old = dict(modes.matched_tau(200.0, 0.25, 80.0, version="2aebe44"))
    assert old["b_constants"] == "fake_spectra" and old["tautail"] == 1e-7 and old["tautail_metals"] is None
    with pytest.raises(ValueError, match="mode must be"):
        modes.mode_options("matched_v1", 100, 2.0, H)
    with pytest.raises(ValueError, match="version must be"):
        modes.matched_tau(200.0, 0.25, 80.0, version="ff5844d")
    import inspect

    from skewerjax.simulations import stream

    params = inspect.signature(stream.tiles_optical_depth).parameters
    assert all(k in params for mo in (m, v0) for k in mo["tau"])  # every tau option is one of the tiles'


@pytest.mark.tng
@pytest.mark.slow
def test_midpoint_accuracy_converges_to_the_integrated_crossings():
    """The midpoint option on sampled pieces converges to the integrated crossings as the spacing falls (TNG50-4, 4
    skewers): its error falls with the spacing, and its pieces grow."""
    from skewerjax.simulations import ArepoHDF5Reader, modes
    from skewerjax.utils.paths import snapshot_dir

    rec = modes.midpoint_accuracy(ArepoHDF5Reader(snapshot_dir("TNG50-4"), 25), n=2, spacings=(0.25, 1.0, 4.0))
    m = rec["midpoint"]
    err = [m[k]["HI-LyA:rms_dF"] for k in ("0.25", "1", "4")]
    pieces = [m[k]["pieces_per_skewer"] for k in ("0.25", "1", "4")]
    assert err[0] < err[1] < err[2] and pieces[0] > pieces[1] > pieces[2] and rec["integrated"]["tau_s_per_skewer"] > 0


# ----------------------------------------------------------------------------------------------------
# The remaining figures of notebooks 02, 05 and 06, the style helpers, and small accessors (synthetic inputs)
def test_the_remaining_figures_and_helpers():
    import types

    from skewerjax import config
    from skewerjax.core import Cosmology, LineBundle, phys
    from skewerjax.core import voigt as V
    from skewerjax.simulations import PowerLawGRF

    h = phys.H0_over_c
    cosmo = Cosmology(
        H0=jnp.full(2, phys.H0),
        Omega_r_0=jnp.array([1.0, 0.0]),
        Omega_m_0=jnp.array([0.0, 1.0]),
        Omega_k_0=jnp.zeros(2),
        Omega_lambda_0=jnp.zeros(2),
    )
    x = np.linspace(0.0, 0.5 / h, 200)
    a = np.asarray(cosmo.solve_a_of_x(jnp.ones(2), jnp.asarray(x)))
    exact = {"radiation": 1 + h * x, "matter": (1 + 0.5 * h * x) ** 2}
    fig, axs = pl.plot_scale_factor_solutions(x, dict(zip(exact, a)), exact, {"radiation": "C0", "matter": "C1"}, h=h)
    fig.canvas.draw()
    xs = np.linspace(-5, 5, 256)
    sigma, gamma = np.array([1e-3, 1.0]), np.array([1.0, 1e-3])
    curves = {
        "scipy_wofz": np.stack([V.voigt_scipy(xs, s, g) for s, g in zip(sigma, gamma)]),
        "harris": np.stack([np.asarray(V.voigt_harris(jnp.asarray(xs), s, g)) for s, g in zip(sigma, gamma)]),
    }
    pl.plot_voigt_limits(xs, sigma, gamma, curves)[0].canvas.draw()
    rng = np.random.default_rng(0)
    nH, T = 10 ** rng.uniform(-6, 0, 2000), 10 ** rng.uniform(3.5, 7, 2000)
    grid = (np.linspace(-7, 1, 9), np.linspace(3, 8, 11), rng.uniform(-6, 0, (9, 11)))
    fig, axs, info = pl.plot_nH_T_fractions(nH, T, rng.uniform(0, 1, 2000), rng.uniform(0, 1e-3, 2000), nH > 0.1, grid, n_thr=0.1)
    fig.canvas.draw()
    fig, ax = plt.subplots()
    pl.residual_band(ax, 1e-3, label="tolerance")
    assert (
        pl.ten_power_formatter(100.0, 0) != "" and pl.ten_power_formatter(0.0, 0) == "0" and pl.ten_power_formatter(3.0, 0) == ""
    )
    assert pl.species_name("SiIII") == "Si III" and pl.species_name("gas") == "gas"
    mod = types.ModuleType("probe_theme")
    import sys

    sys.modules["probe_theme"] = mod
    pl.register_themed("probe_theme")
    pl.use_style("dark")
    assert mod.FG == "white" and mod.BG == "black"
    pl.use_style()
    assert mod.FG == "black"
    assert config.devices("cpu") and config.devices("gpu") is not None
    lb = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    assert abs(lb.ref_lambda0_A - 1215.67) < 0.01
    grf = PowerLawGRF(A_s=1.0, k_0=1.0, n_s=0.5, L=(5.0, 10.0), N=(8, 16))
    assert np.allclose(grf.k_min, (2 * np.pi / 5.0, 2 * np.pi / 10.0))
