"""The figures of the pipeline notebooks: 07 (the stream route), 08 (the gather route) and 09 (the matched pipeline).

The three notebooks have the same sections (``PIPELINE_SECTIONS``) and draw the same kind of figure with the same
function, parameterised by the pipeline: the route map, the inputs and the frame, the selection of the cells step by
step, the pieces of one skewer (the lower envelope of the crossings, the dual-segment pieces, the top-hat chords), the
cells of one skewer in 3D, the contributions of a stretch of one skewer, the windows, the far wings by FFT, the sum, and
the resulting spectra in their frames. The style (colours, fonts, panel letters) is that of ``utils.plotting``; every
function returns its figure and axes, and computes nothing that the pipeline does not compute itself (the inputs are the
pipeline's own objects or arrays taken from them).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from skewerjax.utils import plotting as _plotting
from skewerjax.utils.plotting import (
    CMAPS,
    ENTITY_COLORS,
    FONT_MIN,
    LABELS,
    MODE_STYLES,
    PALETTE,
    _check_option,
    _draw_cells_3d,
    _halo,
    _legend,
    _voronoi_faces,
    add_panel_letters,
    dark_3d,
    jnp_asarray,
    register_themed,
    species_color,
)

FG, BG, DIM, THEME = _plotting.FG, _plotting.BG, _plotting.DIM, _plotting.THEME  # rebound by ``use_style``
register_themed(__name__)

PIPELINES = ("stream", "gather", "matched")
PIPELINE_SECTIONS = (
    "Inputs",
    "Skewer geometry",
    "Finding and reading the cells",
    "Gas physics",
    "Organising memory",
    "The pieces of each skewer",
    "Contributions",
    r"The $\tau$ engine",
    "The result",
)
PIPELINE_ROUTES = {  # per pipeline: (body, "host" / "device") of sections 1-9
    "stream": (
        ("LineBundle, Cosmology;\nSkewerBundle: sampling points;\nbundle_frame: a(s); the grid v", "host"),
        ("choose_strategy: 'stream';\npaths_from_points: lines;\ntile_skewers; _Buckets", "host"),
        ("stream_cells, per block: the\ngeometry of every row; reach\ntest; the rest, needed rows", "host"),
        ("host_physics.species_fields\n(numba), on the needed\ncells, once per cell", "host"),
        ("StreamStore: a compact\nrecord per needed cell;\nthe cells of every tile", "host"),
        ("per tile: line_pairs (u, r$^2$);\nthe lower envelope:\nstraight_crossings", "host"),
        ("per tile:\ncrossing_contributions:\n$v_c$, W, A, $\\sigma$, $\\gamma$, tilt", "host"),
        ("windowed_line_tau:\nwindows + far wings by FFT;\nthe integrated profile", "device"),
        ("tiles_optical_depth: each\ntile's $\\tau$ into its rows;\nhost and device overlapped", "host"),
    ),
    "gather": (
        ("LineBundle, Cosmology;\nSkewerBundle: any paths;\nbundle_frame: a(s); the grid v", "host"),
        ("choose_strategy: 'gather';\npath_tree: k-d tree of the\npoints; a grid of bounds", "host"),
        ("select_cells_near_paths:\nprefilter; k-d tree query\n(2.5 h + ds/2); the rest", "host"),
        ("gas_to_cells (NumPy),\non the selected cells:\ncore.Cells", "host"),
        ("every selected cell\nin memory at once;\nno tiles", "host"),
        ("straight: line_pairs (by\nchunks) + envelope; curved:\ndual-segment pieces", "host"),
        ("straight:\ncrossing_contributions;\ncurved: from the Pieces", "host"),
        ("windowed_line_tau:\nwindows + far wings by FFT;\nthe same engine", "device"),
        ("compute_optical_depth:\nevery skewer in one call", "host"),
    ),
    "matched": (
        ("LineBundle, Cosmology;\nskewers (sampling points);\nSnapshotFrame; the grid v", "host"),
        ("choose_strategy: 'stream';\npaths_from_points: lines;\ntile_skewers; _Buckets", "host"),
        ("stream_cells, per block: the\ngeometry of every row; reach\ntest; the rest, needed rows", "host"),
        ("species_fields with\nMATCHED_CELLS (constants,\nH I and CLOUDY options)", "host"),
        ("StreamStore: a compact\nrecord per needed cell;\nthe cells of every tile", "host"),
        ("per tile: straight_chords:\nspheres of radius h, chords\n(line_pairs with reach h)", "host"),
        ("per tile:\nchord_contributions: $v_c$,\nspacing, A, $\\sigma$, $\\gamma$", "host"),
        ("per_cell_line_tau: each\nchord's points, linear\ndetuning, pixel average, walk", "device"),
        ("tiles_optical_depth: each\ntile's $\\tau$ into its rows;\none period of the box", "host"),
    ),
}
ROUTE_COLORS = {"stream": PALETTE["blue"], "gather": PALETTE["green"], "matched": PALETTE["red"]}


def chord_offsets(ngrid=None):
    """The points of one chord in units of its spacing, about its middle, and their weights (fractions of the column):
    fake_spectra 2aebe44's 7 interior points k - 4, k = 1..7, of 1/7 (``ngrid`` None), or bee01c8's ngrid + 1 points
    i - ngrid / 2, i = 0..ngrid, of 1 / ngrid, half at the two ends (``core.crossings.trapezoid_points``)."""
    if ngrid is None:
        return np.arange(1, 8) - 4.0, np.full(7, 1.0 / 7.0)
    n = int(ngrid)
    w = np.full(n + 1, 1.0 / n)
    w[[0, -1]] *= 0.5
    return np.arange(n + 1) - 0.5 * n, w


PIECE_CYCLE = ("blue", "red", "green", "yellow", "purple", "cyan")  # one colour per piece of a stretch, in path order


def tile_colors(n_tiles: int) -> list:
    """One colour per tile (``stream.tile_skewers``' ids), neighbouring tiles of the G x G grid in different colours."""
    cyc = [PALETTE[c] for c in ("blue", "red", "green", "yellow", "purple", "cyan")]
    G = max(int(round(np.sqrt(n_tiles))), 1)
    return [cyc[((t // G) + 2 * (t % G)) % len(cyc)] for t in range(int(n_tiles))]


def piece_colors(n: int) -> list:
    """``n`` colours for consecutive pieces of a stretch of one skewer (neighbours always differ)."""
    return [PALETTE[PIECE_CYCLE[i % len(PIECE_CYCLE)]] for i in range(int(n))]


def line_color(line_id: str, i: int = 0) -> str:
    """The colour of a line (``ENTITY_COLORS``: Lya blue, Si III red, ...)."""
    return ENTITY_COLORS.get(line_id, species_color(line_id, i))


def line_label(line_id: str) -> str:
    """A readable name of a line id ("HI-LyA" -> "Lyα", "SiIII-1206" -> "Si III 1206")."""
    names = {"HI-LyA": r"Ly$\alpha$", "HI-LyB": r"Ly$\beta$"}
    if line_id in names:
        return names[line_id]
    sp, _, lam = line_id.partition("-")
    head = sp.rstrip("IVX")
    return f"{head} {sp[len(head) :]} {lam}".strip()


# --------------------------------------------------------------------------- §0 the route
def plot_pipeline_map(route: str = "stream", *, highlight=None, figsize=(22, 7.4)):
    """The nine stages of one pipeline (notebooks 07-09), one box per section (``PIPELINE_SECTIONS``) with the
    functions it calls (``PIPELINE_ROUTES[route]``) and where it runs (host: grey; device: purple). For "gather" and
    "matched", the stages that differ from the stream route have a thick dashed edge in the pipeline's colour.
    ``highlight``: optional section numbers drawn bold (the others faded). Returns (fig, ax)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    _check_option("route", route, tuple(PIPELINE_ROUTES))
    steps = PIPELINE_ROUTES[route]
    base = PIPELINE_ROUTES["stream"]
    col = ROUTE_COLORS[route]
    face = {"host": PALETTE["grey"], "device": PALETTE["purple"]}
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.set(xlim=(0, 5), ylim=(-0.05, 2.05))
    ax.axis("off")
    W, Hb = 0.93, 0.80
    centres = [(0.5 + i, 1.55) for i in range(5)] + [(0.5 + i, 0.45) for i in range(4)]
    rnd = "round,pad=0.0,rounding_size=0.04"
    for i, ((body, where), (x, y)) in enumerate(zip(steps, centres)):
        differs = route != "stream" and (body != base[i][0] or where != base[i][1])
        alpha = 0.3 if (highlight is not None and (i + 1) not in set(highlight)) else 1.0
        ax.add_patch(
            FancyBboxPatch(
                (x - W / 2, y - Hb / 2),
                W,
                Hb,
                boxstyle=rnd,
                facecolor=face[where],
                alpha=0.25 * alpha,
                edgecolor="none",
                zorder=1,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (x - W / 2, y - Hb / 2),
                W,
                Hb,
                boxstyle=rnd,
                fill=False,
                edgecolor=col if differs else FG,
                lw=3.6 if differs else 1.4,
                ls="--" if differs else "-",
                alpha=alpha,
                zorder=2,
            )
        )
        title = PIPELINE_SECTIONS[i]
        if len(title) > 18:  # two lines: split at the space nearest to the middle
            sp = [k for k, ch in enumerate(title) if ch == " "]
            cut = min(sp, key=lambda k: abs(k - len(title) / 2))
            title = title[:cut] + "\n" + title[cut + 1 :]
        n_t = title.count("\n") + 1
        top = y + Hb / 2 - 0.045
        ax.text(
            x - W / 2 + 0.035,
            top,
            f"§{i + 1}",
            ha="left",
            va="top",
            fontsize=FONT_MIN["label"],
            fontweight="bold",
            color=col if differs else FG,
            alpha=alpha,
            zorder=3,
        )
        ax.text(
            x - W / 2 + 0.17,
            top,
            title,
            ha="left",
            va="top",
            fontsize=FONT_MIN["legend"] + 2,
            fontweight="bold",
            color=FG,
            alpha=alpha,
            linespacing=1.15,
            zorder=3,
        )
        ax.text(
            x - W / 2 + 0.035,
            top - 0.105 * n_t - 0.06,
            body,
            ha="left",
            va="top",
            fontsize=FONT_MIN["legend"],
            color=FG,
            alpha=alpha,
            linespacing=1.3,
            zorder=3,
        )
        ax.text(
            x + W / 2 - 0.03,
            y - Hb / 2 + 0.03,
            where,
            ha="right",
            va="bottom",
            fontsize=FONT_MIN["annotation"],
            color=PALETTE["purple"] if where == "device" else DIM,
            fontstyle="italic",
            alpha=alpha,
            zorder=3,
        )
    arrow = dict(arrowstyle="-|>", mutation_scale=22, color=FG, lw=1.8, zorder=4)
    for i in list(range(4)) + list(range(5, 8)):
        ax.add_patch(
            FancyArrowPatch(
                (centres[i][0] + W / 2, centres[i][1]),
                (centres[i + 1][0] - W / 2, centres[i + 1][1]),
                shrinkA=0,
                shrinkB=0,
                **arrow,
            )
        )
    y_gap = 0.5 * (centres[0][1] - Hb / 2 + centres[5][1] + Hb / 2)
    ax.plot(
        [centres[4][0], centres[4][0], centres[5][0], centres[5][0]],
        [centres[4][1] - Hb / 2, y_gap, y_gap, y_gap - 0.01],
        color=FG,
        lw=1.8,
        zorder=4,
    )
    ax.add_patch(FancyArrowPatch((centres[5][0], y_gap), (centres[5][0], centres[5][1] + Hb / 2), shrinkA=0, shrinkB=0, **arrow))
    y_out = 0.66
    ax.add_patch(FancyArrowPatch((centres[8][0] + W / 2, y_out), (4.18, y_out), shrinkA=0, shrinkB=0, **arrow))
    ax.text(
        4.55,
        y_out,
        "$\\tau$ (N$_{\\rm lines}$, N$_{\\rm sk}$, N$_v$)\nF = $e^{-\\tau}$",
        ha="center",
        va="center",
        fontsize=FONT_MIN["label"],
        color=FG,
        zorder=3,
        bbox=dict(boxstyle="round,pad=0.5", facecolor=BG, edgecolor=col, lw=2.4),
    )
    handles = [
        mpl.patches.Patch(facecolor=face["host"], alpha=0.3, edgecolor=FG, label="host: NumPy, numba"),
        mpl.patches.Patch(facecolor=face["device"], alpha=0.3, edgecolor=FG, label="device: JAX (CPU, GPU)"),
    ]
    if route != "stream":
        handles.append(mpl.patches.Patch(facecolor="none", edgecolor=col, lw=3.0, ls="--", label="differs from notebook 07"))
    _legend(ax, handles=handles, loc="lower right", bbox_to_anchor=(1.0, -0.03), fontsize=FONT_MIN["legend"])
    return fig, ax


# --------------------------------------------------------------------------- §1 inputs
def _box_edges(ax3, box):
    for ia in range(3):
        others = [i for i in range(3) if i != ia]
        for c0 in (0.0, box):
            for c1 in (0.0, box):
                q = np.zeros((2, 3))
                q[:, ia] = (0.0, box)
                q[:, others[0]], q[:, others[1]] = c0, c1
                ax3.plot(*q.T, color=DIM, lw=0.8, path_effects=[], zorder=1)


def plot_skewers_and_frame(
    points,
    s,
    a,
    a_dagger: float,
    *,
    box=None,
    drawn=None,
    highlight: int = 0,
    velfac=None,
    every: int | None = None,
    figsize=(22, 7.5),
):
    """The inputs of a pipeline (notebooks 07-09, section 1): (a) the skewers in 3D from their sampling points
    ``points`` (N_sk, N, 3) [cMpc], the indices ``drawn`` (default: all of them up to 64, else 64 evenly spaced),
    skewer ``highlight`` bold with its first point and the direction of the photons, in the periodic ``box`` (drawn when
    given); (b) the frame of that skewer: the scale factor at its sampling points ``s`` (N,) [cMpc] (every ``every``-th
    drawn), interpolated in ln a between them, and a_dagger; (c) the line centre of gas at rest along it,
    c ln(a_dagger / a(s)). ``velfac``: the matched pipeline's snapshot frame instead, one scale factor ``a_dagger`` =
    a_snap for the whole skewer and the line centre (aH) s, with (aH) = ``velfac`` [km/s per cMpc]. Returns
    (fig, axs, info) with info span: the line centre of gas at rest at the last point [km/s]."""
    from skewerjax.core.constants import phys

    p = np.asarray(points, dtype=np.float64)
    s, a = np.asarray(s, dtype=np.float64), np.asarray(a, dtype=np.float64)
    fig = plt.figure(figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0])
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    ax3.computed_zorder = False
    if drawn is None:
        drawn = np.unique(np.linspace(0, p.shape[0] - 1, min(64, p.shape[0])).round().astype(int))
    drawn = np.asarray(drawn, dtype=int)
    for k in drawn:
        if k != highlight:
            ax3.plot(*p[k].T, color=PALETTE["blue"], lw=1.0, alpha=0.6, path_effects=[], zorder=2)
    ph = p[highlight]
    ax3.plot(*ph.T, color=PALETTE["red"], lw=3.0, path_effects=[], zorder=4, label=f"skewer {highlight}")
    ax3.scatter(*ph[0], color=PALETTE["red"], s=80, edgecolors=FG, depthshade=False, zorder=5, label="its first point (s = 0)")
    d = ph[min(len(ph) - 1, max(1, len(ph) // 6))] - ph[0]
    ax3.quiver(
        *ph[len(ph) // 3], *(-d), color=FG, lw=2.2, arrow_length_ratio=0.35, zorder=6, label="the photons (towards the observer)"
    )
    if box:
        _box_edges(ax3, box)
    ax3.set(xlabel="x [cMpc]", ylabel="y [cMpc]")
    ax3.set_zlabel("z [cMpc]", labelpad=6)
    ax3.set_box_aspect(None, zoom=0.88)
    shown = f" ({drawn.size} drawn)" if drawn.size < p.shape[0] else ""
    ax3.set_title(
        f"{p.shape[0]:,} skewers{shown}, {p.shape[1]:,} sampling points each", loc="left", fontsize=FONT_MIN["title"] - 2
    )
    _legend(ax3, loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=FONT_MIN["legend"])
    dark_3d(ax3)
    ax = fig.add_subplot(gs[0, 1])
    ss = np.linspace(s[0], s[-1], 2000)
    if velfac is None:
        st = every or max(1, s.size // 40)
        ax.plot(ss, np.exp(np.interp(ss, s, np.log(a))), color=PALETTE["blue"], lw=2.0, label="a(s): interpolated in ln a")
        ax.plot(s[::st], a[::st], "o", color=FG, ms=6, label=f"solved at the sampling points (every {st}th drawn)")
        ax.axhline(a_dagger, color=PALETTE["red"], lw=1.6, ls="--", label=rf"$a_\dagger$ = {a_dagger:.5f}: the velocity axis")
        vc = phys.c_kms * np.log(a_dagger / np.exp(np.interp(ss, s, np.log(a))))
        vlab = r"$c\,\ln(a_\dagger / a(s))$"
    else:
        ax.plot(
            ss, np.full_like(ss, a_dagger), color=PALETTE["blue"], lw=2.4, label=rf"$a_{{\rm snap}}$ = {a_dagger:.5f} everywhere"
        )
        vc = float(velfac) * (ss - ss[0])
        vlab = rf"$(aH)\,s$, $(aH)$ = {float(velfac):.2f} km s$^{{-1}}$ cMpc$^{{-1}}$"
        ax.set_ylim(a_dagger * 0.98, a_dagger * 1.02)
    ax.set(xlabel=LABELS["s"], ylabel="scale factor a")
    ax.set_title(f"the frame of skewer {highlight}: a(s)", loc="left")
    _legend(ax, loc="lower left", fontsize=FONT_MIN["legend"])
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(ss, vc, color=PALETTE["blue"], lw=2.4, label=vlab)
    ax2.set(xlabel=LABELS["s"], ylabel=r"line centre of gas at rest [km s$^{-1}$]")
    ax2.set_title("where gas at rest absorbs", loc="left")
    _legend(ax2, loc="lower right", fontsize=FONT_MIN["legend"])
    add_panel_letters([ax3, ax, ax2])
    return fig, [ax3, ax, ax2], dict(span=float(vc[-1]))


# --------------------------------------------------------------------------- §2-§3 the stream route: tiles, buckets, the pass
def _wrap(d, box):
    return d - box * np.round(d / box) if box else d


def _grid_lines(ax, box, step, shift, **kw):
    """Lines x, z = k step - shift (in [0, box]) of a periodic grid."""
    for x in np.arange(-shift, box + 1e-9, step):
        if 0 <= x <= box:
            ax.axvline(x, **kw)
            ax.axhline(x, **kw)


def plot_tiles_buckets(sk_xy, tile_of, box: float, nb: int, *, figsize=(22, 10)):
    """The two grids the stream route lays on the plane perpendicular to the skewers (section 2): (a) the tiles
    (``tile_of`` (N_sk,), ``stream.tile_skewers``), the squares [k w, (k + 1) w) of a G x G grid of the periodic box
    (w = box / G), the skewers ``sk_xy`` (N_sk, 2) [cMpc] in the colour of their tile; (b) the buckets, the nb x nb grid
    of squares of side g = box / nb on which the pass looks up the skewers near a cell. Both grids cover the whole box.
    Returns (fig, axs)."""
    from matplotlib.patches import Rectangle

    sk_xy, tile_of = np.asarray(sk_xy, float), np.asarray(tile_of)
    n_t = int(tile_of.max()) + 1
    cols = tile_colors(n_t)
    G = max(int(round(np.sqrt(n_t))), 1)
    w = box / G
    fig, axs = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    ax = axs[0]
    for t in range(n_t):  # the square of every tile, from the position of its skewers
        k0, k1 = np.floor(np.mod(sk_xy[tile_of == t], box) / w).astype(int)[0]
        ax.add_patch(Rectangle((k0 * w, k1 * w), w, w, facecolor=cols[t], alpha=0.12, lw=0, zorder=0))
    _grid_lines(ax, box, w, 0.0, color=FG, lw=2.2, zorder=2)
    ax.scatter(sk_xy[:, 0], sk_xy[:, 1], c=[cols[t] for t in tile_of], s=26, lw=0, zorder=3)
    for t in range(n_t):
        m = tile_of == t
        c = sk_xy[m].mean(0)
        ax.text(
            c[0],
            c[1],
            f"tile {t}\n{int(m.sum())} skewers",
            ha="center",
            va="center",
            fontsize=FONT_MIN["annotation"] + 2,
            color=FG,
            fontweight="bold",
            path_effects=_halo(4.0),
            zorder=5,
        )
    ax.set(xlim=(0, box), ylim=(0, box), aspect="equal", xlabel=LABELS["x"], ylabel=LABELS["z"])
    ax.set_title(f"tiles: {G} x {G} squares of the box, computed one after the other", loc="left")
    ax = axs[1]
    g = box / nb
    _grid_lines(ax, box, g, 0.0, color=DIM, lw=0.9, zorder=1)
    ax.scatter(sk_xy[:, 0], sk_xy[:, 1], c=[cols[t] for t in tile_of], s=26, lw=0, zorder=3)
    ax.set(xlim=(0, box), ylim=(0, box), aspect="equal", xlabel=LABELS["x"], ylabel=LABELS["z"])
    ax.set_title(f"buckets: {nb} x {nb} squares of side {g:.2f} cMpc, about one skewer each", loc="left")
    add_panel_letters(axs)
    return fig, axs


def stream_reach_sketch(sk_xy, box: float, nb: int, cells_xy, reach):
    """What the reach test of the pass does for the cells ``cells_xy`` (K, 2) [cMpc] of reach ``reach`` (K,), with the
    same arithmetic as ``core.crossings``' axis kernel: per cell, the buckets its reach square overlaps (``buckets``:
    list of (i, j)), the skewers in them (``candidates``), their distances and those within reach (``reached``).
    Returns a list of dicts, one per cell."""
    sk_xy = np.asarray(sk_xy, float)
    g = box / nb
    b_sk = np.mod(np.floor(sk_xy / g).astype(int), nb)
    out = []
    for (x, z), r in zip(np.asarray(cells_xy, float), np.asarray(reach, float)):
        ia, ib = int(np.floor((x - r) / g)), int(np.floor((x + r) / g))
        ja, jb = int(np.floor((z - r) / g)), int(np.floor((z + r) / g))
        bk = [(i, j) for i in range(ia, min(ib, ia + nb - 1) + 1) for j in range(ja, min(jb, ja + nb - 1) + 1)]
        keys = {(i % nb, j % nb) for i, j in bk}
        cand = np.flatnonzero([(b0, b1) in keys for b0, b1 in b_sk])
        d = np.hypot(_wrap(x - sk_xy[cand, 0], box), _wrap(z - sk_xy[cand, 1], box))
        out.append(dict(buckets=bk, candidates=cand, distance=d, reached=cand[d <= r], reach=float(r), xy=(float(x), float(z))))
    return out


def plot_stream_selection(
    sk_xy,
    tile_of,
    box: float,
    nb: int,
    cells_xy,
    reach,
    *,
    picks,
    region,
    n_rows: int | None = None,
    figsize=(22, 21),
):
    """The reach test of the stream pass, step by step, on a ``region`` ((x0, x1), (z0, z1)) [cMpc] of the plane of the
    skewers (section 3). ``cells_xy`` (K, 2), ``reach`` (K,): the generators of a block of rows in the region and their
    reach R = 2.5 h; ``picks``: indices of a few of them followed one by one; ``tile_of`` the tile of every skewer.

    (a) a block is read: only the geometry of its rows, the generators and their reach; (b) each picked cell computes from
    its coordinates the buckets its reach square overlaps; (c) the skewers in those buckets are its candidates, and the
    exact distance in the plane keeps those within R; (d) every cell that reaches a skewer is needed, and is listed for
    the tiles of the skewers it reaches (two colours: a cell needed by two tiles); the others are dropped. Returns
    (fig, axs, info): per picked cell its buckets, candidates and reached skewers (``stream_reach_sketch``), and the
    counts of panel (d)."""
    from matplotlib.patches import Circle, Rectangle, Wedge

    sk_xy, tile_of = np.asarray(sk_xy, float), np.asarray(tile_of)
    cells_xy, reach = np.asarray(cells_xy, float), np.asarray(reach, float)
    picks = np.asarray(picks, dtype=int)
    g = box / nb
    n_t = int(tile_of.max()) + 1
    tcol = tile_colors(n_t)
    (x0, x1), (z0, z1) = region
    sk_in = (sk_xy[:, 0] > x0 - g) & (sk_xy[:, 0] < x1 + g) & (sk_xy[:, 1] > z0 - g) & (sk_xy[:, 1] < z1 + g)
    sketch = stream_reach_sketch(sk_xy, box, nb, cells_xy[picks], reach[picks])
    pick_col = [PALETTE[c] for c in ("purple", "green", "yellow", "cyan", "red", "blue")]
    fig, axs = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    axs = axs.ravel()

    def base(ax, title, *, tiles=False, skewers=True):
        _grid_lines(ax, box, g, 0.0, color=DIM, lw=0.9, zorder=1)
        if tiles:
            _grid_lines(ax, box, box / max(int(round(np.sqrt(tile_of.max() + 1))), 1), 0.0, color=FG, lw=2.8, zorder=2)
        if skewers:
            ax.scatter(*sk_xy[sk_in].T, marker="x", s=90, lw=2.4, color=FG, zorder=6)
        ax.set(xlim=(x0, x1), ylim=(z0, z1), aspect="equal", xlabel=LABELS["x"], ylabel=LABELS["z"])
        ax.set_title(title, loc="left", fontsize=FONT_MIN["title"])

    ax = axs[0]
    base(ax, f"(a) a block is read: {len(cells_xy):,} generators here (geometry only)")
    inr = (cells_xy[:, 0] > x0) & (cells_xy[:, 0] < x1) & (cells_xy[:, 1] > z0) & (cells_xy[:, 1] < z1)
    ax.scatter(*cells_xy[inr].T, s=7, color=PALETTE["grey"], lw=0, zorder=3)
    for k, i in enumerate(picks):
        ax.add_patch(Circle(cells_xy[i], reach[i], fill=False, color=pick_col[k % 6], lw=2.4, zorder=5))
        ax.scatter(*cells_xy[i], marker="*", s=420, color=pick_col[k % 6], edgecolors=FG, lw=1.0, zorder=7)
    from matplotlib.lines import Line2D

    _legend(
        ax,
        handles=[
            Line2D([], [], marker="x", ls="none", color=FG, ms=11, mew=2.4, label="a skewer (a point of this plane)"),
            Line2D([], [], marker="o", ls="none", color=PALETTE["grey"], ms=4, label="a generating point of the block"),
            Line2D(
                [],
                [],
                marker="*",
                ls="none",
                color=pick_col[0],
                mec=FG,
                ms=18,
                label="one followed in (b)-(c), with its reach R = 2.5 h",
            ),
        ],
        loc="lower left",
        fontsize=FONT_MIN["legend"],
    )
    ax = axs[1]
    base(ax, "(b) each cell looks up the buckets its reach overlaps")
    for k, (i, sk) in enumerate(zip(picks, sketch)):
        c = pick_col[k % 6]
        for bi, bj in sk["buckets"]:
            ax.add_patch(Rectangle((bi * g, bj * g), g, g, facecolor=c, alpha=0.22, lw=0, zorder=2))
        x, z = cells_xy[i]
        r = reach[i]
        ax.add_patch(Rectangle((x - r, z - r), 2 * r, 2 * r, fill=False, ls="--", color=c, lw=2.0, zorder=4))
        ax.add_patch(Circle((x, z), r, fill=False, color=c, lw=2.4, zorder=5))
        ax.scatter(x, z, marker="*", s=420, color=c, edgecolors=FG, lw=1.0, zorder=7)
        ax.text(
            x,
            z + r + 0.08 * g,
            f"{len(sk['buckets'])} bucket{'s' if len(sk['buckets']) > 1 else ''}",
            ha="center",
            va="bottom",
            fontsize=FONT_MIN["annotation"],
            color=FG,
            path_effects=_halo(3.5),
            zorder=9,
        )
    ax = axs[2]
    base(ax, "(c) the skewers of those buckets: the exact distance test")
    for k, (i, sk) in enumerate(zip(picks, sketch)):
        c = pick_col[k % 6]
        x, z = cells_xy[i]
        ax.add_patch(Circle((x, z), reach[i], fill=False, color=c, lw=2.4, zorder=5))
        ax.scatter(x, z, marker="*", s=420, color=c, edgecolors=FG, lw=1.0, zorder=7)
        for q, d in zip(sk["candidates"], sk["distance"]):
            sx, sz = x - _wrap(x - sk_xy[q, 0], box), z - _wrap(z - sk_xy[q, 1], box)
            ok = d <= reach[i]
            ax.plot([x, sx], [z, sz], color=c, lw=2.4 if ok else 1.4, ls="-" if ok else ":", zorder=4)
            ax.scatter(sx, sz, s=520, facecolors="none", edgecolors=c if ok else DIM, lw=3.0 if ok else 1.5, zorder=6)
        n_c, n_r = len(sk["candidates"]), len(sk["reached"])
        ax.text(
            x,
            z - reach[i] - 0.08 * g,
            f"{n_c} tested, {n_r} within R",
            ha="center",
            va="top",
            fontsize=FONT_MIN["annotation"],
            color=FG,
            path_effects=_halo(3.5),
            zorder=9,
        )
    ax = axs[3]
    base(ax, "(d) the needed cells, listed for the tiles of their skewers", tiles=True)
    reached = []
    for (x, z), r in zip(cells_xy, reach):
        d = np.hypot(_wrap(x - sk_xy[:, 0], box), _wrap(z - sk_xy[:, 1], box))
        reached.append(np.unique(tile_of[d <= r]))
    need = np.array([t.size > 0 for t in reached])
    two = np.array([t.size > 1 for t in reached])
    ax.scatter(*cells_xy[inr & ~need].T, s=8, color=DIM, lw=0, alpha=0.6, zorder=3)
    sel = np.flatnonzero(inr & need)
    size = 0.012 * (x1 - x0)
    for i in sel:
        t = reached[i]
        if t.size == 1:
            ax.add_patch(Circle(cells_xy[i], size, color=tcol[t[0]], lw=0, zorder=4))
        else:
            for m, tt in enumerate(t[:4]):
                ax.add_patch(
                    Wedge(
                        cells_xy[i],
                        2.2 * size,
                        360 * m / min(t.size, 4),
                        360 * (m + 1) / min(t.size, 4),
                        color=tcol[tt],
                        ec=FG,
                        lw=0.6,
                        zorder=5,
                    )
                )
    _legend(
        ax,
        handles=[
            Line2D([], [], marker="o", ls="none", color=tcol[0], ms=9, label="needed: listed for the tile of its skewer"),
            Line2D([], [], marker="o", ls="none", color=DIM, ms=4, label="dropped after reading its geometry"),
            mpl.patches.Patch(facecolor="none", edgecolor=FG, lw=2.6, label="the tiles"),
        ],
        loc="lower left",
        fontsize=FONT_MIN["legend"],
    )
    info = dict(picks=sketch, n_region=int(inr.sum()), n_needed=int((inr & need).sum()), n_two_tiles=int((inr & two).sum()))
    return fig, axs, info


# --------------------------------------------------------------------------- §6 the pieces of one skewer
def envelope_owners(u, r2, s_lo, s_hi):
    """The candidate (index into ``u``, ``r2``) that owns each crossing [s_lo, s_hi]: the generator nearest to its
    middle, the lowest line of the lower envelope there."""
    mid = 0.5 * (np.asarray(s_lo) + np.asarray(s_hi))
    return np.argmin((mid[:, None] - np.asarray(u)[None, :]) ** 2 + np.asarray(r2)[None, :], axis=1)


def plot_envelope(u, r2, s_lo, s_hi, *, s_range, n_rivals: int = 6, cell_ids=None, figsize=(22, 17)):
    """How the lower envelope finds the crossings of one straight skewer (section 6), on the stretch ``s_range`` [cMpc].
    ``u``, ``r2`` (K,): the candidates of the skewer (``crossings.CandidatePairs``: the coordinate along the skewer of
    each generator image's projection, and its squared distance from the line); ``s_lo``, ``s_hi``: its crossings.

    (a) the squared distance (s - u)^2 + r^2 from every point s of the stretch to the generators of the crossings
    (coloured) and to the ``n_rivals`` other candidates nearest to winning (grey): the nearest generator, the lowest
    curve, owns s; (b) the same after subtracting s^2, common to every candidate: straight lines -2 u s + u^2 + r^2 (s
    and u measured from the start of the stretch), whose lower envelope (black) has its corners where two cells meet,
    s* = (u_i + u_j)/2 + (r_i^2 - r_j^2) / (2 (u_i - u_j)); (c) the skewer seen from the side, on the same s axis: every
    candidate at (u, r), the crossings as coloured segments of the line, each joined to the generator that owns it.
    ``cell_ids``: optional labels of the candidates' cells (K,). Returns (fig, axs, info)."""
    u, r2 = np.asarray(u, float), np.asarray(r2, float)
    s_lo, s_hi = np.asarray(s_lo, float), np.asarray(s_hi, float)
    S0, S1 = s_range
    inn = (s_hi > S0) & (s_lo < S1)
    lo, hi = np.clip(s_lo[inn], S0, S1), np.clip(s_hi[inn], S0, S1)
    own = envelope_owners(u, r2, s_lo[inn], s_hi[inn])
    cols = piece_colors(lo.size)
    s = np.linspace(S0, S1, 1500)
    d2 = (s[None, :] - u[:, None]) ** 2 + r2[:, None]
    env = d2.min(0)
    others = np.setdiff1d(np.arange(u.size), own)
    near = others[np.argsort((d2[others] - env[None, :]).min(1))][:n_rivals]
    fig, axs = plt.subplots(
        3, 1, figsize=figsize, sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[1.0, 1.0, 1.15])
    )
    ax = axs[0]
    for i in near:
        ax.plot(s, d2[i], color=DIM, lw=1.4, zorder=2)
    for k, i in enumerate(own):
        ax.plot(s, d2[i], color=cols[k], lw=2.0, zorder=3)
    ax.plot(s, env, color=FG, lw=4.0, alpha=0.35, zorder=4, label="the lowest curve: the nearest generator")
    top = np.percentile(env, 99) * 2.2
    ax.set(ylim=(0, top), ylabel=r"$(s-u)^2 + r^2$ [cMpc$^2$]")
    ax.set_title("(a) the squared distance from every point of the skewer to each candidate generator", loc="left")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    ax = axs[1]
    sp = s - S0
    lines = -2.0 * (u[:, None] - S0) * sp[None, :] + (u[:, None] - S0) ** 2 + r2[:, None]
    lenv = lines.min(0)
    for i in near:
        ax.plot(s, lines[i], color=DIM, lw=1.4, zorder=2)
    for k, i in enumerate(own):
        ax.plot(s, lines[i], color=cols[k], lw=2.0, zorder=3)
    ax.plot(s, lenv, color=FG, lw=3.2, zorder=4, label="the lower envelope")
    corners = lo[1:]
    ax.scatter(
        corners,
        np.interp(corners, s, lenv),
        s=110,
        color=BG,
        edgecolors=FG,
        lw=2.0,
        zorder=5,
        label=r"its corners $s^*$: a face between two cells",
    )
    span = np.ptp(lenv)
    ax.set(ylim=(lenv.min() - 0.35 * span, lenv.max() + 0.6 * span), ylabel=r"$-2us + u^2 + r^2$ [cMpc$^2$]")
    ax.set_title(r"(b) minus $s^2$, the same for every candidate: straight lines, and their lower envelope", loc="left")
    _legend(ax, loc="lower left", fontsize=FONT_MIN["legend"])
    ax = axs[2]
    inr = (u > S0 - 0.5) & (u < S1 + 0.5)
    r = np.sqrt(r2)
    ax.scatter(u[inr], r[inr], s=30, color=DIM, lw=0, zorder=2, label="candidate generators (u, r)")
    ax.axhline(0.0, color=FG, lw=1.2, zorder=1)
    for k, (a_, b_, i) in enumerate(zip(lo, hi, own)):
        ax.plot([a_, b_], [0, 0], color=cols[k], lw=9, solid_capstyle="butt", zorder=4)
        m = 0.5 * (a_ + b_)
        ax.plot([u[i], m], [r[i], 0], color=cols[k], lw=1.6, ls="--", zorder=3)
        ax.scatter(u[i], r[i], s=150, color=cols[k], edgecolors=FG, lw=1.2, zorder=5)
        if cell_ids is not None:
            ax.text(
                u[i],
                r[i] + 0.03,
                str(cell_ids[i]),
                ha="center",
                va="bottom",
                fontsize=FONT_MIN["floor"],
                color=FG,
                path_effects=_halo(),
                zorder=6,
            )
    for c in corners:
        for a_ in axs:
            a_.axvline(c, color=DIM, lw=1.0, ls=":", zorder=0)
    ax.set(
        ylim=(-0.08, max(0.5, float(r[inr].max()) * 1.05) if inr.any() else 1.0),
        ylabel=r"distance $r$ from the skewer [cMpc]",
        xlabel=LABELS["s"],
        xlim=(S0, S1),
    )
    ax.set_title("(c) the skewer from the side: each crossing (coloured segment) and the generator that owns it", loc="left")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    return fig, axs, dict(n_crossings=int(lo.size), n_candidates=int(inr.sum()), owners=own)


def plot_periodic_images(L: float, u_img, r_img, reach_img, *, window: float = 1.5, figsize=(22, 6.5)):
    """Why a skewer across the whole periodic box can have two candidates for one generating point (section 6): the
    two ends of the skewer [0, L], seen from the side, ``window`` cMpc around each, with the two images of one
    generating point, at ``u_img`` (2,) (u and u -+ L: one near each end) and distance ``r_img`` from the line, and their
    reach ``reach_img`` (the same cell: the gas is periodic). Both have -R <= u <= L + R, so both are candidates; each can
    own a crossing near its own end. Returns (fig, axs)."""
    from matplotlib.patches import Circle

    u_img = np.asarray(u_img, float)
    r_img, reach_img = np.broadcast_to(r_img, (2,)), np.broadcast_to(reach_img, (2,))
    fig, axs = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    c = PALETTE["purple"]
    for ax, (x0, x1), name in zip(axs, ((L - window, L + window), (-window, window)), ("the end of the skewer", "its start")):
        ax.axhline(0, color=DIM, lw=1.0, zorder=0)
        ax.plot([max(x0, 0.0), min(x1, L)], [0, 0], color=FG, lw=4, zorder=2)
        for e in (0.0, L):
            if x0 <= e <= x1:
                ax.axvline(e, color=PALETTE["green"], lw=3.0, zorder=1)
                ax.text(
                    e + 0.03 * window,
                    0.04,
                    "box face: s = 0 ≡ L",
                    transform=ax.get_xaxis_transform(),
                    ha="left",
                    va="bottom",
                    fontsize=FONT_MIN["annotation"],
                    color=PALETTE["green"],
                    path_effects=_halo(),
                )
        for uu, rr, RR in zip(u_img, r_img, reach_img):
            if x0 - RR <= uu <= x1 + RR:
                ax.add_patch(Circle((uu, rr), RR, fill=False, color=c, lw=2.4, zorder=3))
                ax.scatter(uu, rr, marker="*", s=420, color=c, edgecolors=FG, zorder=5)
                ax.text(
                    uu,
                    rr + RR + 0.06,
                    f"image at u = {uu:.2f} cMpc",
                    ha="center",
                    va="bottom",
                    fontsize=FONT_MIN["annotation"],
                    color=FG,
                    path_effects=_halo(),
                    zorder=6,
                )
        R = float(np.max(reach_img))
        ax.set(xlim=(x0, x1), ylim=(-0.3, float(np.max(r_img)) + R + 0.5), aspect="equal", xlabel=LABELS["s"], ylabel="r [cMpc]")
        ax.set_title(name, loc="left")
    add_panel_letters(axs)
    return fig, axs


def plot_chords(u, z, h, s_range, *, points=None, densities=None, figsize=(22, 12)):
    """The top-hat spheres of the matched pipeline along one skewer (section 6), on the stretch ``s_range`` [cMpc]:
    every cell a sphere of radius ``h`` (K,) around its generator, whose projection on the line is at ``u`` (K,) and
    whose chord has half length ``z`` (K,) = sqrt(h^2 - r^2). (a) the skewer from the side: each sphere a circle of
    radius h centred at (u, r), cut by the line along its chord; (b) the chords, one row each, with their quadrature
    points (``points``: K sequences of path coordinates, e.g. from ``Chords.points``: fake_spectra bee01c8's ngrid + 1
    per chord, 2aebe44's 7); unlike the crossings, they overlap or leave gaps. ``densities`` (K,): optional n of each
    sphere, shown as the colour of its chord. Returns (fig, axs)."""
    from matplotlib.patches import Circle

    u, z, h = (np.asarray(x, float) for x in (u, z, h))
    r = np.sqrt(np.maximum(h * h - z * z, 0.0))
    S0, S1 = s_range
    inn = np.flatnonzero((u + z > S0) & (u - z < S1))
    inn = inn[np.argsort(u[inn])]
    cols = piece_colors(inn.size)
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[1.2, 1.0]))
    ax = axs[0]
    ax.axhline(0, color=FG, lw=1.5, zorder=4)
    for k, i in enumerate(inn):
        ax.add_patch(Circle((u[i], r[i]), h[i], facecolor=cols[k], alpha=0.12, edgecolor=cols[k], lw=1.8, zorder=2))
        ax.plot([u[i] - z[i], u[i] + z[i]], [0, 0], color=cols[k], lw=5, solid_capstyle="butt", zorder=5)
        ax.scatter(u[i], r[i], s=40, color=cols[k], edgecolors=FG, zorder=6)
    ax.set(ylim=(-float(h[inn].max()) * 1.05, float((r + h)[inn].max()) * 1.05), ylabel="r [cMpc] (stretched)")
    ax.set_title(
        "(a) every cell is a sphere of radius h around its generator (drawn stretched); the skewer cuts it along a chord",
        loc="left",
    )
    ax = axs[1]
    for k, i in enumerate(inn):
        ax.plot([u[i] - z[i], u[i] + z[i]], [k, k], color=cols[k], lw=6, solid_capstyle="butt", zorder=3)
        if points is not None:
            pk = np.asarray(points[i], float)
            ax.scatter(pk, np.full(pk.size, k), s=46 if pk.size <= 9 else 18, color=FG, zorder=4)
    ax.set(xlim=(S0, S1), xlabel=LABELS["s"], ylabel="chord (one row each)", ylim=(-0.8, inn.size - 0.2))
    ax.set_yticks([])
    ax.set_title("(b) the chords, with the points at which each is sampled: they overlap, and may leave gaps", loc="left")
    return fig, axs


def plot_cells_3d(
    cells, origin, direction, s_lo, s_hi, cell, *, s_range, chords=None, view=(18.0, -60.0), zoom: float = 1.0, figsize=(22, 12)
):
    """The generators and cells around a stretch ``s_range`` of one straight skewer, in 3D (section 6): the skewer
    (origin (3,), unit ``direction`` (3,)), its pieces [s_lo, s_hi] (indices ``cell`` into ``cells``, a ``core.Cells``)
    as coloured segments, each joined (dashed) to the generator that owns it, and the cells: their Voronoi polyhedra
    (translucent, from the generators around them; the pipeline never builds them, the figure does, to show what the
    crossings are), or with ``chords`` (the matched pipeline) the spheres of radius h around the generators. Returns
    (fig, ax)."""
    o, t = np.asarray(origin, float), np.asarray(direction, float)
    s_lo, s_hi, cell = np.asarray(s_lo, float), np.asarray(s_hi, float), np.asarray(cell)
    S0, S1 = s_range
    inn = np.flatnonzero((s_hi > S0) & (s_lo < S1))
    lo, hi = np.clip(s_lo[inn], S0, S1), np.clip(s_hi[inn], S0, S1)
    cols = piece_colors(inn.size)
    box = cells.box
    pos = np.asarray(cells.positions, float)[cell[inn]]
    mid = o + (0.5 * (lo + hi))[:, None] * t
    g = pos + box * np.round((mid - pos) / box) if box else pos
    size = np.asarray(cells.size_cMpc, float)[cell[inn]]
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d", computed_zorder=False)
    path = o + np.array([S0, S1])[:, None] * t
    if chords is None:
        faces = _voronoi_faces(cells, g, size)
        rgba = [mpl.colors.to_rgba(c) for c in cols]
        allv = np.concatenate([np.concatenate(f) for f in faces if f] + [path])
        lo3, hi3 = allv.min(0), allv.max(0)
        _draw_cells_3d(ax, faces, rgba, g, path, lo3, hi3, alpha=0.16, view=view, zoom=zoom, path_color=FG)
    else:
        uu = np.linspace(0, 2 * np.pi, 40)
        vv = np.linspace(0, np.pi, 20)
        for k, (gg, h) in enumerate(zip(g, size)):
            x = gg[0] + h * np.outer(np.cos(uu), np.sin(vv))
            y = gg[1] + h * np.outer(np.sin(uu), np.sin(vv))
            zz = gg[2] + h * np.outer(np.ones_like(uu), np.cos(vv))
            ax.plot_wireframe(x, y, zz, color=cols[k], lw=0.5, alpha=0.45, rstride=3, cstride=3)
        ax.plot(*path.T, color=FG, lw=2.6)
        ax.scatter(*g.T, s=22, color=FG, depthshade=False)
        allv = np.concatenate([g - size[:, None], g + size[:, None], path])
        lo3, hi3 = allv.min(0), allv.max(0)
        ax.set(xlim=(lo3[0], hi3[0]), ylim=(lo3[1], hi3[1]), zlim=(lo3[2], hi3[2]))
        ax.set_box_aspect(hi3 - lo3, zoom=zoom)
        ax.view_init(*view)
        for a_, lab in zip((ax.xaxis, ax.yaxis, ax.zaxis), "xyz"):
            a_.set_label_text(f"{lab} [cMpc]")
    for k in range(inn.size):
        seg = o + np.array([lo[k], hi[k]])[:, None] * t
        ax.plot(*seg.T, color=cols[k], lw=7, solid_capstyle="butt", zorder=10)
        m = o + 0.5 * (lo[k] + hi[k]) * t
        ax.plot(*np.stack([g[k], m]).T, color=cols[k], lw=1.8, ls="--", zorder=9)
        ax.scatter(*g[k], s=120, color=cols[k], edgecolors=FG, depthshade=False, zorder=11)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.fill = False
        a_.pane.set_edgecolor("none")
    ax.grid(False)
    for art in ax.collections + ax.lines:
        art.set_clip_on(False)
    return fig, ax


# --------------------------------------------------------------------------- §7 contributions of one skewer
def _span_limits(vc, width, spacing=None, pad: float = 40.0, ngrid=None):
    half = 3.0 if ngrid is None else 0.5 * np.asarray(ngrid, float)  # a chord's half extent, in spacings
    ext = 0.5 * np.asarray(width, float) + (half * np.abs(np.asarray(spacing, float)) if spacing is not None else 0.0)
    return float(np.min(vc - ext)) - pad, float(np.max(vc + ext)) + pad


def plot_contributions(
    s_lo,
    s_hi,
    n,
    v_lo,
    v_hi,
    v_rest,
    *,
    vc,
    width,
    amp,
    b,
    gamma=None,
    tilt=None,
    spacing=None,
    s_points=None,
    ngrid=None,
    line: str = "HI-LyA",
    species: str = "H I",
    unit: str = "crossing",
    colors=None,
    figsize=(22, 18),
):
    """What section 7 stores for every piece of a stretch of one skewer, for one line, in path order, one colour per
    piece. ``s_lo``, ``s_hi``, ``n`` (K,): the pieces along the skewer [cMpc] and their density [cm^-3]; ``v_lo``,
    ``v_hi`` (K,): the line centre at their two ends [km/s]; ``v_rest`` (2, M): (s, line centre of gas at rest) along the
    stretch; ``vc``, ``width``, ``amp`` (K,): the stored line centre, span W [km/s] and amplitude A [GHz]; ``b`` (K,):
    the Doppler width sqrt(2) sigma / kappa [km/s]; ``gamma``, ``tilt``: optional, printed in the legend (one gamma per
    line; the range of the tilts G).

    (a) the density of each piece along the skewer, constant within it; (b) the line centre along the skewer, the Hubble
    part common to all the gas (grey) plus each cell's peculiar velocity: each piece spans the line centres between its
    ends, the vertical extent W of its segment; (c) the stored contribution on the velocity axis: its span W (thick
    bar) around its line centre v_c (dot), at the height of its amplitude A, and its Doppler width b on each side (thin).
    ``spacing`` and ``s_points`` (the matched pipeline's chords): the points of each (``chord_offsets``: bee01c8's
    ngrid + 1 with ``ngrid`` (K,), 2aebe44's 7 without) at v_c + offset x spacing and at the path coordinates
    ``s_points`` (K sequences), instead of a span. Returns (fig, axs)."""
    s_lo, s_hi, n, v_lo, v_hi = (np.asarray(x, float) for x in (s_lo, s_hi, n, v_lo, v_hi))
    vc, width, amp, b = (np.asarray(x, float) for x in (vc, width, amp, b))
    K = s_lo.size
    cols = piece_colors(K) if colors is None else list(colors)
    fig, axs = plt.subplots(3, 1, figsize=figsize, layout="constrained", gridspec_kw=dict(height_ratios=[0.8, 1.0, 1.1]))
    ax = axs[0]
    for k in range(K):
        ax.fill_between([s_lo[k], s_hi[k]], [n[k], n[k]], 1e-30, color=cols[k], alpha=0.55 if spacing is None else 0.35, lw=0)
        ax.plot([s_lo[k], s_hi[k]], [n[k], n[k]], color=cols[k], lw=3)
        if s_points is not None:
            sk = np.asarray(s_points[k], float)
            ax.scatter(sk, np.full(sk.size, n[k]), s=28 if sk.size <= 9 else 12, color=FG, zorder=4)
    ax.set_yscale("log")
    ax.set(
        ylim=(n.min() / 3, n.max() * 3), ylabel=f"n of {species} [cm$^{{-3}}$]", xlabel=LABELS["s"], xlim=(s_lo.min(), s_hi.max())
    )
    ax.set_title(f"(a) the {unit}s of a stretch of the skewer: density and length", loc="left")
    ax = axs[1]
    ax.plot(*np.asarray(v_rest), color=DIM, lw=2.0, label="line centre of gas at rest", zorder=1)
    for k in range(K):
        if s_points is None:
            ax.plot([s_lo[k], s_hi[k]], [v_lo[k], v_hi[k]], color=cols[k], lw=6, solid_capstyle="butt", zorder=3)
        else:
            off = chord_offsets(None if ngrid is None else ngrid[k])[0]
            ax.scatter(
                np.asarray(s_points[k], float),
                vc[k] + off * spacing[k],
                s=40 if off.size <= 9 else 16,
                color=cols[k],
                edgecolors=FG,
                zorder=3,
            )
    if s_points is None:
        i = int(np.argmax(width))
        span = np.ptp(axs[0].get_xlim())
        right = s_hi[i] < axs[0].get_xlim()[1] - 0.15 * span
        x_ = s_hi[i] + 0.02 * span if right else s_lo[i] - 0.02 * span
        ax.annotate("", (x_, v_hi[i]), (x_, v_lo[i]), arrowprops=dict(arrowstyle="<->", color=FG, lw=2.0, shrinkA=0, shrinkB=0))
        ax.text(
            x_ + (0.01 if right else -0.01) * span,
            0.5 * (v_lo[i] + v_hi[i]),
            f"W = {width[i]:.1f} km/s",
            va="center",
            ha="left" if right else "right",
            fontsize=FONT_MIN["annotation"],
            color=FG,
            path_effects=_halo(),
        )
    ax.set(xlim=axs[0].get_xlim(), xlabel=LABELS["s"], ylabel=r"line centre $v_c$ [km s$^{-1}$]")
    ax.set_title(
        "(b) the line centre along the skewer: Hubble flow + each cell's peculiar velocity"
        + (f": a span W per {unit}" if s_points is None else ": the points of each chord"),
        loc="left",
    )
    _legend(ax, loc="upper left", fontsize=FONT_MIN["legend"])
    ax = axs[2]
    for k in range(K):
        lo_, hi_ = vc[k] - 0.5 * width[k], vc[k] + 0.5 * width[k]
        ax.plot([lo_ - b[k], lo_], [amp[k]] * 2, color=cols[k], lw=1.4, zorder=2)
        ax.plot([hi_, hi_ + b[k]], [amp[k]] * 2, color=cols[k], lw=1.4, zorder=2)
        if spacing is None:
            ax.plot([lo_, hi_], [amp[k]] * 2, color=cols[k], lw=8, solid_capstyle="butt", zorder=3)
        else:
            off = chord_offsets(None if ngrid is None else ngrid[k])[0]
            ax.scatter(
                vc[k] + off * spacing[k],
                [amp[k]] * off.size,
                s=30 if off.size <= 9 else 12,
                color=cols[k],
                edgecolors=FG,
                zorder=4,
            )
        ax.scatter(vc[k], amp[k], s=60, color=BG, edgecolors=FG, lw=1.6, zorder=5)
    from matplotlib.lines import Line2D

    extra = []
    if gamma is not None:
        extra.append(rf"$\gamma$ = {float(np.median(gamma)):.3g} GHz (every {unit} of this line)")
    if tilt is not None:
        tl = np.asarray(tilt, float)
        extra.append(rf"tilt G from {tl.min():.2g} to {tl.max():.2g} s/km")
    handles = [
        Line2D([], [], color=FG, lw=8, label="span W" if spacing is None else "the chord's points"),
        Line2D([], [], color=FG, lw=1.4, label="± Doppler width b beyond it"),
        Line2D([], [], marker="o", ls="none", mfc=BG, mec=FG, ms=9, label="line centre $v_c$"),
    ]
    handles += [Line2D([], [], ls="none", label=e) for e in extra]
    ax.set_yscale("log")
    ax.set(
        xlim=_span_limits(vc, width + 2 * b, spacing, ngrid=ngrid),
        ylim=(amp.min() / 4, amp.max() * 4),
        xlabel=LABELS["v_dagger"],
        ylabel=f"amplitude A [GHz] ({line_label(line)})",
    )
    ax.set_title(
        f"(c) what is stored for each {unit}: line centre, {'span' if spacing is None else 'the spacing of its points'} and amplitude, "
        "with its Doppler width",
        loc="left",
    )
    _legend(ax, handles=handles, loc="lower left", fontsize=FONT_MIN["legend"], ncols=2)
    return fig, axs


def plot_span_average(v, profile, points, *, vc: float, width: float, line: str = "HI-LyA", figsize=(22, 7)):
    """One crossing's profile as the engine computes it (section 8): the Voigt profile averaged over the line centres of
    its span W. ``profile`` (N_v,): the contribution; ``points`` (M, N_v): the profile of the same column put at M line
    centres equally spaced across the span (each with 1/M of it); their sum, the average of the profile over the span,
    is the integrated profile, which the engine evaluates in closed form at once. A few of them are drawn with the whole
    column, to show the profile moving across the span. Returns (fig, ax)."""
    v, profile, points = np.asarray(v, float), np.asarray(profile, float), np.asarray(points, float)
    M = len(points)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    for i, p in enumerate(points[:: max(1, M // 8)]):
        ax.plot(v, M * p, color=DIM, lw=1.3, label="the whole column at one line centre of the span" if i == 0 else None)
    ax.plot(v, points.sum(0), color=PALETTE["yellow"], lw=4.0, alpha=0.8, label=f"the average over {M} line centres of the span")
    ax.plot(v, profile, color=line_color(line), lw=2.0, ls="--", label="the integrated profile (closed form)")
    ax.axvspan(
        vc - 0.5 * width, vc + 0.5 * width, color=PALETTE["grey"], alpha=0.25, lw=0, label=f"the span W = {width:.1f} km/s"
    )
    half = max(4.0 * width, 60.0)
    ax.set(xlim=(vc - half, vc + half), xlabel=LABELS["v_dagger"], ylabel=r"$\tau$")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    ax.set_title(f"one crossing ({line_label(line)}): the profile averaged over the line centres of its span", loc="left")
    return fig, ax


# --------------------------------------------------------------------------- §8 the engine on one skewer
def _pixel_classes(n_v: int, c: int, D: int, D_x=None, circular: bool = False):
    """Signed pixel offsets j = k - c of every pixel k of a grid of ``n_v`` pixels from a contribution's centre pixel
    ``c`` (the nearest image when ``circular``), and the masks of the pixels inside its window |j| <= D and, with
    ``D_x``, inside the zone |j| <= D_x where the far kernel is zero."""
    j = np.arange(n_v) - int(c)
    if circular:
        j = np.mod(j + n_v // 2, n_v) - n_v // 2
    inside = np.abs(j) <= D
    return j, inside, (np.abs(j) <= D_x) if D_x is not None else None


def plot_windows(
    v,
    profiles,
    cpix,
    D,
    *,
    wing_tolerance: float,
    zoom: int = 1,
    line: str = "HI-LyA",
    labels=None,
    circular: bool = False,
    figsize=(22, 13),
):
    """The windows of a few contributions on the pixels of the velocity grid (section 8). ``profiles`` (k, N_v): each
    one's optical depth on every pixel of ``v``; ``cpix``, ``D`` (k,): its centre pixel and window half width
    (``tau_engine.window_plan``). (a) every contribution, its window shaded: the pixels inside it (filled markers)
    receive the exact evaluation, those beyond it (open markers) only the far-wing term; (b) the edge of the window of
    contribution ``zoom``, pixel by pixel. Returns (fig, axs)."""
    v, profiles = np.asarray(v, float), np.asarray(profiles, float)
    dv = float(v[1] - v[0])
    n_v = v.size
    cols = [PALETTE[c] for c in ("purple", "green", "yellow", "cyan")]
    fig, axs = plt.subplots(2, 1, figsize=figsize, layout="constrained", gridspec_kw=dict(height_ratios=[1.2, 1.0]))
    ax = axs[0]
    for k, (p, c, d) in enumerate(zip(profiles, np.asarray(cpix), np.asarray(D))):
        _, ins, _ = _pixel_classes(n_v, c, d, circular=circular)
        lab = (labels[k] if labels is not None else f"contribution {k}") + f": window ±{int(d)} px"
        ax.axvspan(v[max(c - d, 0)] - 0.5 * dv, v[min(c + d, n_v - 1)] + 0.5 * dv, color=cols[k % 4], alpha=0.10, lw=0)
        ax.plot(v[ins], p[ins], "o", color=cols[k % 4], ms=2.2, label=lab)
        ax.plot(v[~ins], p[~ins], "o", mfc="none", mec=cols[k % 4], ms=2.2, mew=0.6)
    ax.axhline(wing_tolerance, color=FG, lw=1.2, ls="--", label=f"wing_tolerance = {wing_tolerance:g}")
    ax.set_yscale("log")
    ax.set(
        ylim=(wing_tolerance * 1e-2, profiles.max() * 5),
        xlabel=LABELS["v_dagger"],
        ylabel=rf"$\tau$ ({line_label(line)})",
        xlim=(v[0], v[-1]),
    )
    ax.set_title(
        "(a) one marker per pixel: filled inside the window (exact profile), open beyond it (far-wing term only)", loc="left"
    )
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    ax = axs[1]
    p, c, d = profiles[zoom], int(np.asarray(cpix)[zoom]), int(np.asarray(D)[zoom])
    j, ins, _ = _pixel_classes(n_v, c, d, circular=circular)
    sel = (np.abs(np.abs(j) - d) <= 12) & (j > 0)
    col = cols[zoom % 4]
    ax.plot(j[sel & ins], p[sel & ins], "o", color=col, ms=9, label="pixels in the window: the exact profile")
    ax.plot(j[sel & ~ins], p[sel & ~ins], "o", mfc="none", mec=col, mew=2.0, ms=9, label="pixels beyond it: the far-wing term")
    ax.axvline(d + 0.5, color=FG, lw=1.6, ls=":", label=f"the window edge, |k - c| = D = {d}")
    ax.set_yscale("log")
    ax.set(xlabel="pixel offset k - c from the centre pixel", ylabel=r"$\tau$")
    ax.set_title(f"(b) the edge of the window of the {labels[zoom] if labels else ''} contribution, pixel by pixel", loc="left")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    return fig, axs


def plot_far_wings(
    v, cpix, m0, far, tau_windows, *, one, D_x: int, line: str = "HI-LyA", v_range=None, circular: bool = False, figsize=(22, 20)
):
    """The far wings of one skewer by one FFT (section 8). ``cpix``, ``m0`` (n,): the centre pixel and Lorentz weight w
    (the first of the four moments) that every windowed contribution deposits; ``far`` (N_v,): the far-wing term of the
    skewer (``tau_engine.far_wing_term``); ``tau_windows`` (N_v,): the sum of the windows (the engine's tau minus
    ``far``); ``one``: dict(profile, series, c, D) of one contribution: its exact optical depth on every pixel, its own
    far series (``tau_engine.far_series``), its centre pixel and window.

    (a) the deposits: w of every contribution, one stem per centre pixel; (b) one contribution, one marker per pixel in
    three classes: |k - c| <= D_x (the far kernel is zero: the window holds the exact profile), D_x < |k - c| <= D (the
    window holds the exact profile minus the series, the FFT adds the series back), |k - c| > D (the series only);
    (c) the same pixels near the window edge, the parts and their sum; (d) the skewer: the sum of the windows, the far
    term and tau. Returns (fig, axs)."""
    v = np.asarray(v, float)
    n_v = v.size
    col = line_color(line)
    fig, axs = plt.subplots(4, 1, figsize=figsize, layout="constrained")
    ax = axs[0]
    cp = np.clip(np.asarray(cpix), 0, n_v - 1)
    ax.vlines(v[cp], 0, m0, color=col, lw=1.2)
    ax.plot(v[cp], m0, "o", color=col, ms=3)
    ax.set_yscale("log")
    ax.set(
        xlim=(v[0], v[-1]),
        ylim=(np.min(m0[m0 > 0]) / 3, m0.max() * 3),
        xlabel=LABELS["v_dagger"],
        ylabel=r"deposit $w$ [km$^2$ s$^{-2}$]",
    )
    ax.set_title(
        f"(a) the {len(cpix):,} windowed contributions deposit their moments on their centre pixels (the first, w, shown)",
        loc="left",
    )
    p, ser, c, D = (np.asarray(one["profile"], float), np.asarray(one["series"], float), int(one["c"]), int(one["D"]))
    j, ins, core = _pixel_classes(n_v, c, D, D_x, circular=circular)
    ring = ins & ~core
    win = np.where(ins, p - ser, 0.0)
    ax = axs[1]
    gc, rc, oc = PALETTE["blue"], PALETTE["green"], PALETTE["red"]
    ax.plot(j[core], p[core], "o", color=gc, ms=3, label=f"|k - c| ≤ D_x = {D_x}: window, exact (far kernel zero)")
    ax.plot(j[ring], p[ring], "o", color=rc, ms=3, label=f"D_x < |k - c| ≤ D = {D}: window (exact − series) + FFT (series)")
    ax.plot(j[~ins], ser[~ins], "o", mfc="none", mec=oc, ms=3, label="|k - c| > D: the FFT's series only")
    ax.plot(j, p, color=FG, lw=5, alpha=0.18, label="its exact profile, for reference")
    ax.set_yscale("log")
    half = 3 * D
    ax.set(
        xlim=(-half, half),
        ylim=(max(ser[ser > 0].min() / 3, 1e-14) if (ser > 0).any() else 1e-14, p.max() * 30),
        xlabel="pixel offset k - c",
        ylabel=r"$\tau$",
    )
    ax.set_title("(b) one contribution, one marker per pixel: which part of the engine gives each pixel", loc="left")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    ax = axs[2]
    sel = (j > 0) & (np.abs(j - D) <= 10)
    ax.plot(j[sel], np.abs(win[sel]), "s", color=rc, ms=8, label="the window's value, |exact − series|")
    ax.plot(j[sel], ser[sel], "o", mfc="none", mec=oc, mew=1.8, ms=9, label="the FFT's series")
    ax.plot(
        j[sel],
        (win + ser)[sel],
        "x",
        color=FG,
        ms=10,
        mew=2,
        label="their sum: the exact profile in the window, the series beyond",
    )
    ax.plot(j[sel], p[sel], color=FG, lw=1.0, ls=":", label="the exact profile")
    ax.axvline(D + 0.5, color=FG, lw=1.4, ls="--")
    ax.set_yscale("log")
    small = np.abs(win[sel])[np.abs(win[sel]) > 0]
    ax.set(xlabel="pixel offset k - c", ylabel=r"$\tau$", ylim=((small.min() / 3) if small.size else None, p[sel].max() * 3))
    ax.set_title("(c) near the window edge: the window and the FFT share the pixels without counting any twice", loc="left")
    _legend(ax, loc="lower left", fontsize=FONT_MIN["legend"])
    ax = axs[3]
    tw, far = np.asarray(tau_windows, float), np.asarray(far, float)
    ax.plot(v, tw + far, color=FG, lw=5.0, alpha=0.25, label=r"$\tau$ = windows + far term")
    ax.plot(v, np.maximum(tw, 1e-12), color=PALETTE["blue"], lw=1.6, label="sum of the windows")
    ax.plot(v, np.maximum(far, 1e-12), color=PALETTE["red"], lw=2.0, ls="--", label="far-wing term (one FFT convolution)")
    ax.set_yscale("log")
    ax.set(
        xlim=v_range or (v[0], v[-1]),
        ylim=(max(far[far > 0].min() / 3, 1e-9) if (far > 0).any() else 1e-9, (tw + far).max() * 3),
        xlabel=LABELS["v_dagger"],
        ylabel=rf"$\tau$ ({line_label(line)})",
    )
    ax.set_title("(d) the whole skewer: the windows, the far wings of all the contributions, and their sum", loc="left")
    _legend(ax, loc="lower right", fontsize=FONT_MIN["legend"])
    return fig, axs


def plot_tau_sum(v, profiles, tau, *, v_range, line: str = "HI-LyA", unit: str = "crossing", colors=None, figsize=(22, 14)):
    """The sum of one skewer (section 8): the optical depth ``profiles`` (K, N_v) of the K pieces of a stretch, in path
    order and in their colours, stacked into the skewer's ``tau`` (N_v,) (which also holds every piece outside the
    stretch); (a) stacked, linear; (b) the flux F = exp(-tau). Returns (fig, axs)."""
    v, profiles, tau = np.asarray(v, float), np.asarray(profiles, float), np.asarray(tau, float)
    cols = piece_colors(profiles.shape[0]) if colors is None else list(colors)
    m = (v >= v_range[0]) & (v <= v_range[1])
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[1.4, 1.0]))
    ax = axs[0]
    ax.stackplot(v[m], profiles[:, m], colors=cols, alpha=0.8, lw=0)
    ax.plot(
        v[m],
        tau[m],
        "-o",
        color=FG,
        lw=1.6,
        ms=3.0,
        label=r"$\tau$ of the skewer on its pixels (dots; every piece, also those outside the stretch)",
    )
    ax.set(ylabel=rf"$\tau$ ({line_label(line)})", ylim=(0, tau[m].max() * 1.12))
    ax.set_title(f"(a) the contributions of the {unit}s of the stretch, stacked in path order: their sum is τ", loc="left")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    ax = axs[1]
    ax.plot(v[m], np.exp(-tau[m]), "-o", color=line_color(line), lw=1.8, ms=3.0)
    ax.set(ylabel=LABELS["F"], xlabel=LABELS["v_dagger"], ylim=(-0.03, 1.05), xlim=v_range)
    ax.set_title(r"(b) the transmitted flux $F = e^{-\tau}$", loc="left")
    return fig, axs


def plot_wrap(
    v,
    P: float,
    L: float,
    s_lo,
    s_hi,
    vc,
    v_ext,
    tau_ext,
    tau_wrap,
    tau_total_wrap,
    tau_total_nowrap,
    *,
    half_kms: float = 200.0,
    half_cMpc: float = 1.5,
    window=None,
    unit: str = "crossing",
    line: str = "HI-LyA",
    tau_floor: float = 1e-4,
    figsize=(22, 24),
):
    """The periodic wrap (``velocity_period=P``) of one skewer across the box, near its two ends (sections 8 of
    notebooks 07 and 09). Left column: the start of the skewer (s near 0) and of the spectrum (v near 0); right: its end
    (s near L, v near P). ``v`` (N_v,): the grid of one period, N_v dv = P; ``s_lo``, ``s_hi``, ``vc`` (K,): the pieces
    near the two ends and their line centres (on the axis of ``v``); ``v_ext`` (M,), ``tau_ext`` (K, M): each piece's
    optical depth without the wrap, on a grid that extends beyond both ends; ``tau_wrap`` (K, N_v): each one's optical
    depth with the wrap, as the engine computes it, on the pixels of ``v``; ``tau_total_wrap``, ``tau_total_nowrap``
    (N_v,): the skewer's tau with and without the wrap. ``window``: optional dict(k, c, D), one piece whose window of
    pixels c - D .. c + D crosses an end of the grid (its indices taken modulo N_v are marked).

    (a) the pieces along the skewer near its two ends (the two ends are one place: the box face); (b) without the wrap,
    each piece's profile on the true velocity axis: what falls beyond 0 or P is off the grid, lost; (c) with the wrap,
    the same pieces on the pixels of the grid: every pixel sees each piece through the nearest image of its line
    centre, so a piece beyond one end absorbs at the other, and a tail past one end re-enters at the other; (d) the
    skewer's tau on the pixels, with and without the wrap. Returns (fig, axs (4, 2), info)."""
    v, s_lo, s_hi, vc = (np.asarray(x, float) for x in (v, s_lo, s_hi, vc))
    tau_ext, tau_wrap = np.asarray(tau_ext, float), np.asarray(tau_wrap, float)
    v_ext = np.asarray(v_ext, float)
    K = s_lo.size
    order = np.argsort(np.where(s_lo > 0.5 * L, s_lo - L, s_lo))  # path order across the seam: the end first, then the start
    num = np.empty(K, int)
    num[order] = np.arange(1, K + 1)
    cols = [None] * K
    for r, i in enumerate(order):
        cols[i] = piece_colors(K)[r]
    fig, axs = plt.subplots(4, 2, figsize=figsize, layout="constrained", gridspec_kw=dict(height_ratios=[0.55, 1, 1, 1]))
    win = ((-half_kms, half_kms), (P - half_kms, P + half_kms))
    sw = ((0.0, half_cMpc), (L - half_cMpc, L))
    floor = tau_floor
    inside = lambda x, w: (x >= w[0]) & (x <= w[1])
    lane = np.zeros(K, int)  # overlapping pieces (the chords of the matched pipeline): one lane each, stacked
    ends = []
    for i in np.argsort(s_lo):
        free = [q for q, e in enumerate(ends) if e <= s_lo[i] + 1e-9]
        lane[i] = free[0] if free else len(ends)
        ends.append(s_hi[i]) if not free else ends.__setitem__(free[0], s_hi[i])
    n_lanes = int(lane.max()) + 1
    for col, (vw, s_w) in enumerate(zip(win, sw)):
        ax = axs[0, col]
        for i in range(K):
            if s_hi[i] > s_w[0] and s_lo[i] < s_w[1]:
                a_, b_ = max(s_lo[i], s_w[0]), min(s_hi[i], s_w[1])
                y0 = (lane[i] + 0.5) / n_lanes - 0.5
                ax.barh(y0, b_ - a_, left=a_, height=0.8 / n_lanes, color=cols[i], edgecolor=FG, lw=0.6)
                if b_ - a_ > 0.03 * half_cMpc:
                    ax.text(
                        0.5 * (a_ + b_),
                        y0,
                        str(num[i]),
                        ha="center",
                        va="center",
                        fontsize=FONT_MIN["floor"] if n_lanes > 2 else FONT_MIN["annotation"],
                        color=FG,
                        path_effects=_halo(),
                    )
        edge = 0.0 if col == 0 else L
        ax.axvline(edge, color=PALETTE["green"], lw=3)
        ax.set(
            xlim=(s_w[0] - (0.05 * half_cMpc if col == 0 else 0), s_w[1] + (0.05 * half_cMpc if col == 1 else 0)),
            ylim=(-0.6, 0.6),
            xlabel=LABELS["s"],
            yticks=[],
        )
        ax.set_title(
            f"(a{col + 1}) {unit}s near the {'start' if col == 0 else 'end'} of the skewer (green: the box face)", loc="left"
        )
        ongrid = inside(v, vw)
        for row, kind in ((1, "nowrap"), (2, "wrap")):
            ax = axs[row, col]
            ax.axvspan(vw[0], 0.0, color=PALETTE["grey"], alpha=0.2, lw=0) if col == 0 else ax.axvspan(
                P, vw[1], color=PALETTE["grey"], alpha=0.2, lw=0
            )
            ax.axvline(0.0 if col == 0 else P, color=FG, lw=1.4, ls="--")
            for i in range(K):
                if kind == "nowrap":
                    m = inside(v_ext, vw)
                    y = tau_ext[i, m]
                    if y.max(initial=0) > floor:
                        ax.plot(v_ext[m], np.maximum(y, floor * 0.1), color=cols[i], lw=1.8, ls="--")
                        if vw[0] <= vc[i] <= vw[1]:
                            ax.text(
                                vc[i],
                                tau_ext[i].max() * 1.4,
                                str(num[i]),
                                ha="center",
                                va="bottom",
                                fontsize=FONT_MIN["floor"],
                                color=FG,
                                path_effects=_halo(),
                            )
                else:
                    y = tau_wrap[i, ongrid]
                    if y.max(initial=0) > floor:
                        ax.plot(v[ongrid], np.maximum(y, floor * 0.1), "-o", color=cols[i], lw=1.2, ms=2.6)
                        kmax = np.argmax(y)
                        ax.text(
                            v[ongrid][kmax],
                            y[kmax] * 1.4,
                            str(num[i]),
                            ha="center",
                            va="bottom",
                            fontsize=FONT_MIN["floor"],
                            color=FG,
                            path_effects=_halo(),
                        )
            if kind == "wrap" and window is not None:
                n_v = v.size
                pix = np.mod(np.arange(window["c"] - window["D"], window["c"] + window["D"] + 1), n_v)
                pm = ongrid[pix]
                yv = tau_wrap[window["k"], pix[pm]]
                ax.plot(
                    v[pix[pm]],
                    np.maximum(yv, floor * 0.1),
                    "s",
                    mfc="none",
                    mec=FG,
                    mew=1.4,
                    ms=7,
                    zorder=6,
                    label=f"the window of {unit} {num[window['k']]}: pixels c ± {window['D']} taken modulo N_v",
                )
                _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
            ax.scatter(v[ongrid], np.full(ongrid.sum(), floor * 0.3), s=4, color=DIM, zorder=1)
            ax.set_yscale("log")
            ax.set(
                xlim=vw,
                ylim=(floor * 0.2, max(tau_ext.max(), tau_wrap.max()) * 4),
                xlabel=LABELS["v_dagger"],
                ylabel=r"$\tau$ of each " + unit,
            )
            where = "below 0" if col == 0 else "beyond P"
            ax.set_title(
                f"({'b' if row == 1 else 'c'}{col + 1}) "
                + (
                    f"no wrap: {where} is off the grid (shaded)"
                    if row == 1
                    else "the wrap: on the grid's pixels (dots), nearest image"
                ),
                loc="left",
            )
        ax = axs[3, col]
        ax.plot(v[ongrid], tau_total_nowrap[ongrid], "--", color=line_color(line), lw=1.6, label="velocity_period=None (no wrap)")
        ax.plot(v[ongrid], tau_total_wrap[ongrid], "-o", color=FG, lw=1.2, ms=2.6, label=f"velocity_period = P = {P:.1f} km/s")
        ax.axvspan(vw[0], 0.0, color=PALETTE["grey"], alpha=0.2, lw=0) if col == 0 else ax.axvspan(
            P, vw[1], color=PALETTE["grey"], alpha=0.2, lw=0
        )
        ax.set_yscale("log")
        ax.set(xlim=vw, xlabel=LABELS["v_dagger"], ylabel=rf"$\tau$ of the skewer ({line_label(line)})")
        ax.set_title(f"(d{col + 1}) the skewer's $\\tau$ on the pixels", loc="left")
        _legend(ax, loc="upper right" if col == 0 else "upper left", fontsize=FONT_MIN["legend"])
    beyond = [int(num[i]) for i in range(K) if vc[i] < 0 or vc[i] >= P]
    return fig, axs, dict(numbers=num, beyond=beyond)


def plot_wrap_ring(
    v,
    P: float,
    vc,
    tau_wrap,
    tau_total,
    *,
    half_kms: float = 200.0,
    tau_floor: float = 1e-4,
    unit: str = "crossing",
    numbers=None,
    figsize=(22, 9),
):
    """The wrap on the ring of velocities (notebooks 07 and 09, section 8). The grid of one period P is a circle: (a) the
    whole circle, angle 2 pi v / P with the seam v = 0 ≡ P at the top, radius growing as log10 tau from ``tau_floor``:
    the skewer's ``tau_total`` (N_v,), the sector of ``half_kms`` on each side of the seam shaded; (b) that sector
    unrolled: the pixels on a seam-centred axis (v for v < P / 2, v - P beyond), every piece's optical depth with the
    wrap ``tau_wrap`` (K, N_v) and the skewer's tau on them: on the ring there is no end, and each profile runs across
    the seam as one curve. ``vc`` (K,): the line centres (marked by their numbers, ``numbers``). Returns (fig, axs)."""
    v, vc = np.asarray(v, float), np.asarray(vc, float)
    tau_wrap, tau_total = np.asarray(tau_wrap, float), np.asarray(tau_total, float)
    K = vc.size
    num = np.arange(1, K + 1) if numbers is None else np.asarray(numbers)
    cols = [None] * K
    for i in range(K):
        cols[i] = piece_colors(K)[(int(num[i]) - 1) % K]
    fig = plt.figure(figsize=figsize, layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.2])
    ax = fig.add_subplot(gs[0, 0], projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    r = lambda t: np.log10(np.maximum(t, tau_floor)) - np.log10(tau_floor)
    th = 2 * np.pi * v / P
    ax.plot(np.r_[th, th[:1] + 2 * np.pi], r(np.r_[tau_total, tau_total[:1]]), color=FG, lw=1.2)
    deg = 2 * np.pi * half_kms / P
    tt = np.linspace(-deg, deg, 50)
    rmax = r(tau_total.max()) * 1.05
    ax.fill_between(tt, 0, rmax, color=PALETTE["grey"], alpha=0.35, lw=0)
    ax.set_rlim(0, rmax)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels([f"0 ≡ {P:.0f}", f"{P / 4:.0f}", f"{P / 2:.0f}", f"{3 * P / 4:.0f}"], fontsize=FONT_MIN["tick"] - 2)
    rt = np.arange(0, int(rmax) + 1, 2)
    ax.set_rticks(rt)
    ax.set_yticklabels([rf"$10^{{{int(t + np.log10(tau_floor))}}}$" for t in rt], fontsize=FONT_MIN["floor"])
    ax.set_title(
        "(a) the grid of one period as a circle: the skewer's τ (km/s)", loc="left", fontsize=FONT_MIN["title"] - 2, pad=30
    )
    ax = fig.add_subplot(gs[0, 1])
    x = np.where(v < 0.5 * P, v, v - P)  # the nearest image of every pixel about the seam
    m = np.abs(x) <= half_kms
    o = np.argsort(x[m])
    xs = x[m][o]
    for i in np.argsort(num):
        y = tau_wrap[i, m][o]
        if y.max(initial=0) <= tau_floor:
            continue
        ax.plot(xs, np.maximum(y, tau_floor * 0.1), "-o", color=cols[i], lw=1.2, ms=2.4)
        k = int(np.argmax(y))
        ax.text(
            xs[k], y[k] * 1.4, str(num[i]), ha="center", va="bottom", fontsize=FONT_MIN["floor"], color=FG, path_effects=_halo()
        )
    ax.plot(xs, tau_total[m][o], color=FG, lw=3.0, alpha=0.6, label=r"$\tau$ of the skewer")
    ax.scatter(xs, np.full(xs.size, tau_floor * 0.3), s=4, color=DIM)
    ax.axvline(0.0, color=FG, lw=1.4, ls="--")
    ax.text(
        -0.01 * half_kms,
        0.97,
        f"the seam, 0 ≡ P = {P:.1f} km/s",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=FONT_MIN["annotation"],
        color=FG,
        path_effects=_halo(),
    )
    ax.set_yscale("log")
    ax.set(
        xlim=(-half_kms, half_kms),
        ylim=(tau_floor * 0.2, max(tau_total[m].max(), tau_wrap.max()) * 4),
        xlabel=r"velocity about the seam [km s$^{-1}$]: $v - P$ on the left, $v$ on the right",
        ylabel=r"$\tau$",
    )
    ax.set_title(f"(b) the shaded sector unrolled: each {unit} on the pixels (dots), across the seam as one curve", loc="left")
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    return fig, [fig.axes[0], ax]


# --------------------------------------------------------------------------- §9 the result
def plot_spectrum(
    x,
    tau,
    line_ids,
    *,
    xlabel: str,
    title: str,
    tau_alt=None,
    alt_label: str = "",
    main_label: str = "",
    edges=None,
    x_range=None,
    tau_floor=None,
    figsize=(22, 11),
):
    """The optical depth and the flux of one skewer for every line (section 9), one colour per line: (a) tau (log), (b)
    F = exp(-tau). ``x``: (N,) or (N_lines, N) the axis of every line (velocity in some frame, or observed wavelength);
    ``tau`` (N_lines, N); ``tau_alt``: optional same shape, drawn dashed (e.g. without the periodic wrap),
    ``alt_label`` / ``main_label`` their legends; ``edges``: optional (N_lines, 2) the range each line was computed on
    (dash-dotted); ``tau_floor``: the bottom of the tau axis (default: from the faintest positive tau of the lines, so
    that every line shows); the legend sits below the axes. Every figure of section 9 has the same size and layout. Returns (fig, axs)."""
    tau = np.atleast_2d(np.asarray(tau, float))
    if tau_floor is None:  # the faint end of every line: a low percentile of its positive tau
        tau_floor = max(0.3 * min(float(np.percentile(r[r > 0], 2)) if (r > 0).any() else 1.0 for r in tau), 1e-14)
    X = np.broadcast_to(np.asarray(x, float), tau.shape)
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[1.0, 1.0]))
    for j, ln in enumerate(line_ids):
        c = line_color(ln, j)
        nm = line_label(ln)
        lab = nm + (f" {main_label}" if main_label else "")
        axs[0].plot(X[j], np.maximum(tau[j], tau_floor * 0.1), color=c, lw=1.8, label=lab)
        axs[1].plot(X[j], np.exp(-tau[j]), color=c, lw=1.8, label=lab)
        if tau_alt is not None:
            ta = np.atleast_2d(np.asarray(tau_alt, float))
            axs[0].plot(X[j], np.maximum(ta[j], tau_floor * 0.1), color=c, lw=1.6, ls="--", label=f"{nm} {alt_label}")
            axs[1].plot(X[j], np.exp(-ta[j]), color=c, lw=1.6, ls="--", label=f"{nm} {alt_label}")
        if edges is not None:
            for a_ in axs:
                for e in np.asarray(edges)[j]:
                    a_.axvline(e, color=c, ls="-.", lw=1.2, path_effects=[])
    axs[0].set_yscale("log")
    axs[0].set(ylim=(tau_floor, max(tau.max(), 1.0) * 3), ylabel=LABELS["tau"])
    axs[1].set(ylim=(-0.03, 1.08), ylabel=LABELS["F"], xlabel=xlabel)
    if x_range is not None:
        axs[1].set_xlim(*x_range)
    axs[0].set_title(title, loc="left")
    h, lab = axs[0].get_legend_handles_labels()
    _legend(fig, h, lab, loc="outside lower center", fontsize=FONT_MIN["legend"] + 1, ncols=4)
    add_panel_letters(axs)
    return fig, axs


# --------------------------------------------------------------------------- §3 and §6 of the gather route
def plot_gather_selection(bound, box: float, path_xy, cells_xy, rad, cand, near_xy, dist, *, picks, region, figsize=(22, 21)):
    """The selection of the gather route, step by step (notebook 08, section 3), on a ``region`` ((x0, x1), (y0, y1))
    [cMpc] of a thin slab of the box, projected along z. ``bound`` (n, n): the grid of distance bounds in the slab (the
    lower bound of the distance from each grid cell to the nearest sampling point [cMpc]; inf beyond r_cap);
    ``path_xy`` (M, 2): the sampling points in the slab; ``cells_xy`` (K, 2), ``rad`` (K,): the generating points of a
    block in the slab and their selection radius 2.5 h + ds/2; ``cand`` (K,) bool: passed the prefilter (their radius
    reaches the bound of their grid cell); ``near_xy`` (K, 2), ``dist`` (K,): the nearest sampling point of every
    candidate (the k-d tree query) and its distance (inf for the others); ``picks``: a few candidates followed in (c).

    (a) the grid of distance bounds and the sampling points; (b) the prefilter: the cells whose radius can reach the bound
    of their grid cell are candidates, the others are rejected from their geometry alone; (c) the exact query of the
    candidates against the k-d tree of the sampling points: the nearest point, within the radius or not; (d) the
    selected cells. Returns (fig, axs)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    cells_xy, rad, cand, dist = (
        np.asarray(cells_xy, float),
        np.asarray(rad, float),
        np.asarray(cand, bool),
        np.asarray(dist, float),
    )
    sel = cand & (dist <= rad)
    (x0, x1), (y0, y1) = region
    fig, axs = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    axs = axs.ravel()
    pc = PALETTE["purple"]

    def base(ax, title):
        ax.scatter(*np.asarray(path_xy).T, s=40, color=FG, marker="o", zorder=6)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xlabel=LABELS["x"], ylabel=LABELS["y"])
        ax.set_title(title, loc="left", fontsize=FONT_MIN["title"])

    ax = axs[0]
    b = np.where(np.isfinite(bound), bound, np.nan)
    im = ax.imshow(
        b.T, origin="lower", extent=(0, box, 0, box), cmap=CMAPS.get("sequential", "viridis"), interpolation="nearest", zorder=1
    )
    fig.colorbar(im, ax=ax, shrink=0.8, label="distance bound [cMpc]")
    base(ax, "(a) the grid of distance bounds around the sampling points (blank: beyond r_cap)")
    _legend(
        ax,
        handles=[Line2D([], [], marker="o", ls="none", color=FG, ms=7, label="sampling points of the paths")],
        loc="lower left",
        fontsize=FONT_MIN["legend"],
    )
    ax = axs[1]
    inr = (cells_xy[:, 0] > x0) & (cells_xy[:, 0] < x1) & (cells_xy[:, 1] > y0) & (cells_xy[:, 1] < y1)
    ax.scatter(*cells_xy[inr & ~cand].T, s=8, color=DIM, lw=0, zorder=3)
    ax.scatter(*cells_xy[inr & cand].T, s=26, color=pc, lw=0, zorder=4)
    base(ax, f"(b) the prefilter: {int((inr & cand).sum()):,} candidates, {int((inr & ~cand).sum()):,} rejected here")
    _legend(
        ax,
        handles=[
            Line2D([], [], marker="o", ls="none", color=pc, ms=7, label="candidate: its radius can reach the bound"),
            Line2D([], [], marker="o", ls="none", color=DIM, ms=4, label="rejected from its geometry alone"),
        ],
        loc="lower left",
        fontsize=FONT_MIN["legend"],
    )
    ax = axs[2]
    base(ax, "(c) the k-d tree query: the nearest sampling point, within the radius or not")
    for i in np.asarray(picks, int):
        ok = dist[i] <= rad[i]
        c = PALETTE["green"] if ok else PALETTE["red"]
        ax.add_patch(Circle(cells_xy[i], rad[i], fill=False, color=c, lw=2.4, zorder=5))
        ax.scatter(*cells_xy[i], marker="*", s=380, color=c, edgecolors=FG, zorder=7)
        ax.plot(
            [cells_xy[i, 0], near_xy[i, 0]], [cells_xy[i, 1], near_xy[i, 1]], color=c, lw=2.0, ls="-" if ok else ":", zorder=4
        )
        ax.scatter(*near_xy[i], s=110, facecolors=BG, edgecolors=c, lw=2.4, zorder=8)
    _legend(
        ax,
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                mfc=BG,
                mec=FG,
                mew=2.0,
                ms=10,
                label="its nearest sampling point (projected; it may lie outside the slab)",
            ),
            Line2D(
                [],
                [],
                marker="*",
                ls="none",
                color=PALETTE["green"],
                mec=FG,
                ms=17,
                label="selected: a point within 2.5 h + ds/2",
            ),
            Line2D(
                [],
                [],
                marker="*",
                ls="none",
                color=PALETTE["red"],
                mec=FG,
                ms=17,
                label="candidate, but no point within its radius",
            ),
        ],
        loc="lower left",
        fontsize=FONT_MIN["legend"],
    )
    ax = axs[3]
    ax.scatter(*cells_xy[inr & ~sel].T, s=8, color=DIM, lw=0, zorder=3)
    ax.scatter(*cells_xy[inr & sel].T, s=30, color=PALETTE["green"], lw=0, zorder=4)
    base(ax, f"(d) the selected cells: {int((inr & sel).sum()):,} here")
    return fig, axs


def plot_dual_segments(points, s_points, pieces, *, s_range, crossings=None, figsize=(22, 9)):
    """The pieces of a curved path (notebook 08, section 6): ``points`` (N, 3) [cMpc] its sampling points, ``s_points``
    (N,) their path coordinate, ``pieces`` dict(s, length, cell) (n,) of the path (centroid, length and cell of each
    piece), drawn over ``s_range`` (s0, s1) [cMpc], one colour per cell. (a) the stretch projected on the plane of its
    chord and of its bend (the distance across magnified): the sampling points, the ends of their dual segments (the
    midpoints between points) and the pieces; (b) the pieces along s, cut at the cell boundaries and at the ends of the
    dual segments (dotted), and, below, the same pieces joined per cell (``crossings``: (s_lo, s_hi, cell) of the path,
    ``core.deposition.cell_crossings``). Returns (fig, axs)."""
    p = np.asarray(points, float)
    sp = np.asarray(s_points, float)
    s, ln, cell = (np.asarray(pieces[k]) for k in ("s", "length", "cell"))
    live = ln > 0
    s, ln, cell = s[live], ln[live], cell[live]
    s0, s1 = s_range
    lo, hi = s - 0.5 * ln, s + 0.5 * ln
    m = (hi > s0) & (lo < s1)
    ucells = list(dict.fromkeys(cell[m][np.argsort(s[m])].tolist()))
    cyc = piece_colors(len(ucells))
    col = {c: cyc[i] for i, c in enumerate(ucells)}
    pos = lambda ss: np.stack([np.interp(ss, sp, p[:, k]) for k in range(3)], -1)
    fig, axs = plt.subplots(1, 2, figsize=figsize, layout="constrained", gridspec_kw=dict(width_ratios=[1.0, 1.5]))
    ax = axs[0]
    ref = pos(np.linspace(s0, s1, 200))
    c0 = ref.mean(0)
    e1 = ref[-1] - ref[0]
    e1 = e1 / np.linalg.norm(e1)
    dev = (ref - c0) - np.outer((ref - c0) @ e1, e1)
    e2 = dev[np.argmax(np.linalg.norm(dev, axis=1))]
    e2 = e2 / max(np.linalg.norm(e2), 1e-300)
    pr = lambda xyz: np.stack([(xyz - c0) @ e1, (xyz - c0) @ e2], -1)
    for i in np.flatnonzero(m):
        xy = pr(pos(np.linspace(max(lo[i], s0), min(hi[i], s1), 20)))
        ax.plot(xy[:, 0], xy[:, 1], color=col[cell[i]], lw=9, solid_capstyle="butt", alpha=0.85, zorder=2)
    inr = (sp >= s0) & (sp <= s1)
    q0 = pr(p[inr])
    ax.plot(q0[:, 0], q0[:, 1], "o", color=FG, ms=7, zorder=4, label="sampling points $x_i$")
    mids = 0.5 * (sp[1:] + sp[:-1])
    mm = mids[(mids > s0) & (mids < s1)]
    q = pr(pos(mm))
    ax.plot(q[:, 0], q[:, 1], "D", color=PALETTE["yellow"], mec=FG, ms=7, zorder=5, label=r"ends of the dual segments")
    ax.plot([], [], color=PALETTE["blue"], lw=9, label="a piece (colour: its cell)")
    yl = float(np.abs(pr(ref)[:, 1]).max())
    ax.set(
        xlabel="along the chord of the stretch [cMpc]",
        ylabel="across, towards the bend [cMpc]",
        ylim=(-2.5 * yl - 1e-3, 2.5 * yl + 1e-3),
    )
    ax.set_title(f"(a) {s1 - s0:.1f} cMpc of the path (across: magnified)", loc="left")
    _legend(ax, loc="upper left", fontsize=FONT_MIN["legend"])
    ax = axs[1]
    for i in np.flatnonzero(m):
        ax.barh(1.0, min(hi[i], s1) - max(lo[i], s0), left=max(lo[i], s0), height=0.6, color=col[cell[i]], edgecolor=FG, lw=0.8)
    for e in mm:
        ax.axvline(e, color=FG, lw=1.4, ls=":", zorder=3)
    ticks, labels = [1.0], ["the pieces"]
    if crossings is not None:
        clo, chi, cc = (np.asarray(x) for x in crossings)
        mc = (chi > s0) & (clo < s1)
        for a2, b2, c2 in zip(clo[mc], chi[mc], cc[mc]):
            ax.barh(
                0.0,
                min(b2, s1) - max(a2, s0),
                left=max(a2, s0),
                height=0.6,
                color=col.get(int(c2), PALETTE["grey"]),
                edgecolor=FG,
                lw=0.8,
            )
        ticks, labels = [1.0, 0.0], ["the pieces", "joined per cell"]
    ax.set_yticks(ticks, labels, fontsize=FONT_MIN["legend"] + 2)
    ax.set(xlim=(s0, s1), ylim=(-0.6, 1.6), xlabel=LABELS["s"])
    ax.set_title(
        f"(b) {int(m.sum())} pieces of {len(ucells)} cells, cut at the cell faces and at the ends of the dual segments (dotted)",
        loc="left",
    )
    return fig, axs


# --------------------------------------------------------------------------- §7-§8 of the matched pipeline
def plot_chord(h: float, r: float, b_kms: float, a: float, spacing_kms: float, *, ngrid=None, tau0: float = 1.0, figsize=(22, 8)):
    """fake_spectra's chord through one cell (notebook 09, section 7): (a) the sphere of radius h = V^(1/3) [cMpc] around
    the generator, the path at impact parameter r, the chord of half length z = sqrt(h^2 - r^2) and its points: with
    ``ngrid`` (fake_spectra bee01c8, the matched mode) the ngrid + 1 points s = u + z (2 i / ngrid - 1), i = 0..ngrid,
    each with 1 / ngrid of the cell's column (half at the two ends: the trapezoid); without (2aebe44, matched_v0) the 7
    points s = u + z (k/4 - 1), k = 1..7, each with 1/7; (b) the points' profiles, equally spaced in line centre
    (``spacing_kms``) (Doppler width ``b_kms``, damping ``a``; peak of the sum ``tau0``), and their sum: what the
    per-cell kernel generates from one contribution (its middle line centre, its spacing, its amplitude). Returns (fig,
    axs)."""
    from matplotlib.patches import Circle

    from skewerjax.core.voigt import harris_H4

    z = np.sqrt(max(h * h - r * r, 0.0))
    fig, axs = plt.subplots(1, 2, figsize=figsize, layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.4]})
    ax = axs[0]
    ax.add_patch(Circle((0, 0), h, fill=True, facecolor=PALETTE["grey"], alpha=0.25, edgecolor=FG, lw=2.0))
    ax.plot([0], [0], "*", color=FG, ms=16)
    ax.axhline(r, color=PALETTE["blue"], lw=2.2)
    ax.plot([-z, z], [r, r], color=PALETTE["red"], lw=5.0, solid_capstyle="butt")
    off, wts = chord_offsets(ngrid)  # in units of the spacing, about the middle
    npt = off.size
    sk = z * off / (0.5 * (npt + 1) if ngrid is None else 0.5 * int(ngrid))
    cols = [mpl.colormaps[CMAPS["sequential"]](0.2 + 0.7 * i / max(npt - 1, 1)) for i in range(npt)]
    ax.scatter(sk, np.full(npt, r), c=cols, s=110 if npt <= 9 else 40, zorder=5, edgecolor=FG)
    ax.annotate("", (0, r), (0, 0), arrowprops=dict(arrowstyle="<->", color=FG, lw=1.6))
    ax.text(0.03 * h, 0.5 * r, "r", fontsize=FONT_MIN["label"], color=FG)
    ax.annotate("", (h * np.cos(3.8), h * np.sin(3.8)), (0, 0), arrowprops=dict(arrowstyle="->", color=FG, lw=1.6))
    ax.text(
        0.55 * h * np.cos(3.8),
        0.55 * h * np.sin(3.8) - 0.12 * h,
        r"$h = V^{1/3}$",
        fontsize=FONT_MIN["label"],
        color=FG,
        ha="center",
    )
    ax.text(
        0.0,
        1.08 * h,
        r"chord $2z$, $z = \sqrt{h^2 - r^2}$; points "
        + (r"$s = u + z(k/4 - 1)$" if ngrid is None else rf"$s = u + z(2i/{int(ngrid)} - 1)$"),
        ha="center",
        fontsize=FONT_MIN["annotation"],
        color=FG,
    )
    ax.set(
        xlim=(-1.25 * h, 1.25 * h),
        ylim=(-1.25 * h, 1.3 * h),
        aspect="equal",
        xlabel="along the path [cMpc]",
        ylabel="across [cMpc]",
    )
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.set_title("the sphere, the path and its chord", loc="left")
    ax = axs[1]
    ext = (np.abs(off).max() + 1) * spacing_kms + 4 * b_kms
    v = np.linspace(-ext, ext, 801)
    ph = [np.asarray(harris_H4(jnp_asarray((v - o * spacing_kms) / b_kms), a), dtype=np.float64) for o in off]
    tot = np.sum([w * p_ for w, p_ in zip(wts, ph)], axis=0)
    sc = tau0 / tot.max()
    show = {0, npt // 2, npt - 1}
    for i, (w, p_, c) in enumerate(zip(wts, ph, cols)):
        ax.plot(
            v,
            sc * w * p_,
            color=c,
            lw=1.8 if npt <= 9 else 1.0,
            label=f"point {i + (1 if ngrid is None else 0)}" if i in show else None,
        )
    ax.plot(v, sc * tot, color=FG, lw=3.0, label="their sum: the cell's tau")
    ax.set(xlabel=r"$v - v_c$ [km s$^{-1}$]", ylabel=r"$\tau$")
    what = "7 points (2aebe44)" if ngrid is None else f"{npt} points (ngrid = {int(ngrid)}, the trapezoid)"
    ax.set_title(
        f"{what} equally spaced in line centre ({spacing_kms:.2f} km/s apart, b = {b_kms:.1f} km/s): one contribution, "
        f"{npt} on the device",
        loc="left",
        fontsize=FONT_MIN["title"] - 2,
    )
    _legend(ax, loc="upper right", fontsize=FONT_MIN["legend"])
    add_panel_letters(axs)
    return fig, axs


def plot_cell_walk(
    offsets,
    tau_profile,
    tau_walk,
    tau_full_walk,
    *,
    tautail: float,
    levels,
    level_start: int,
    level_end: int,
    core: int,
    b_px: float,
    figsize=(22, 10),
):
    """fake_spectra's per-cell walk on escalating windows (notebook 09, section 8), for one cell, against the pixel
    offset from its centre pixel (``offsets``): the cell's profile on every pixel (``tau_profile``: no early stop), the
    walk (``tau_walk``: the pixels kept up to and including the first one below ``tautail`` each way) and the full-grid
    walk (``tau_full_walk``); the windows of ``levels`` (half widths [pixels]) tried, from ``level_start`` to
    ``level_end`` (indices), and the core |j| < ``core`` evaluated point by point (the wings beyond, 10 Doppler widths
    out, from the cell's moments; 0: no split); ``b_px`` the Doppler width in pixels. Returns (fig, axs, info)."""
    o = np.asarray(offsets, float)
    tp, tw, tf = (np.asarray(x, float) for x in (tau_profile, tau_walk, tau_full_walk))
    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax = axs[0]
    ax.semilogy(o, np.maximum(tp, 1e-16), color=DIM, lw=1.6, ls=":", label="the cell's profile on every pixel")
    ax.semilogy(o, np.where(tw > 0, tw, np.nan), color=PALETTE["blue"], lw=3.0, label="the walk on its window")
    ax.semilogy(o, np.where(tf > 0, tf, np.nan), color=FG, label="the walk on the whole grid", **MODE_STYLES["reference"])
    ax.axhline(
        tautail, color=PALETTE["red"], lw=1.8, ls="-.", label=f"tautail = {tautail:.0e}: the walk stops at the first pixel below"
    )
    if core:
        ax.axvspan(-core, core, color=PALETTE["yellow"], alpha=0.15, lw=0, label=f"the core: {core} px each way, point by point")
    kept = np.flatnonzero(tw > 0)
    ax.set_ylim(tautail / 100, max(tp.max(), tw.max()) * 5)
    if kept.size:  # the last pixels of the walk ahead, one marker per pixel: it keeps the first one below tautail
        e = kept[-1]
        ins = ax.inset_axes([0.74, 0.36, 0.24, 0.5])
        z = slice(max(e - 6, 0), min(e + 5, o.size))
        ins.plot(o[z], tp[z], "o", mfc="none", mec=DIM, ms=7, label="not kept")
        kz = z.start + np.flatnonzero(tw[z] > 0)
        ins.plot(o[kz], tw[kz], "o", color=PALETTE["blue"], ms=7, label="kept")
        ins.plot(o[e], tw[e], "o", mfc="none", mec=PALETTE["red"], mew=2.4, ms=13, label="the first pixel below: kept, the last")
        ins.axhline(tautail, color=PALETTE["red"], lw=1.4, ls="-.")
        ins.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ins.set_title("the end of the walk ahead, pixel by pixel", fontsize=FONT_MIN["legend"] - 2)
        ins.tick_params(labelsize=FONT_MIN["floor"])
        ins.yaxis.get_offset_text().set_fontsize(FONT_MIN["floor"])
        _legend(ins, loc="upper left", bbox_to_anchor=(1.01, 0.42), bbox_transform=ax.transAxes, fontsize=FONT_MIN["legend"])
    ax.set_ylabel(r"$\tau$ of the cell")
    ax.set_title("the walk of fake_spectra, computed on a window around the cell", loc="left")
    _legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=FONT_MIN["legend"])
    ax = axs[1]
    for L in range(max(level_start, 0), max(level_end, 0) + 1):
        D = int(levels[L])
        last = L == level_end
        ax.barh(
            L,
            2 * D,
            left=-D,
            height=0.6,
            color=PALETTE["blue"] if last else PALETTE["grey"],
            alpha=0.9 if last else 0.5,
            edgecolor=FG,
        )
        ax.text(
            D,
            L,
            f"  D = {D} px" + (": the walk stops inside" if last else ": the walk reaches the edge, next level"),
            va="center",
            fontsize=FONT_MIN["annotation"],
        )
    if kept.size:
        for a_ in axs:
            a_.axvline(o[kept[0]], color=PALETTE["red"], lw=1.0)
            a_.axvline(o[kept[-1]], color=PALETTE["red"], lw=1.0)
    ax.set(
        xlabel="pixel offset from the cell's centre pixel",
        ylabel="window level",
        ylim=(max(level_end, 0) + 0.8, max(level_start, 0) - 0.8),
    )
    ax.set_title(f"the windows tried (Doppler width {b_px:.1f} px)", loc="left")
    add_panel_letters(axs)
    lim = max(int(levels[max(level_end, 0)]) * 1.15, 10)
    axs[0].set_xlim(-lim, lim * 1.6)
    return fig, axs, dict(max_diff=float(np.abs(tw - tf).max()), walk_px=int(kept.size))


# --------------------------------------------------------------------------- §8 the pipelining of the tiles
def plot_tile_timeline(rows, *, t_pass=None, figsize=(22, 8)):
    """The tiles' pipeline (notebook 07, section 8), from ``tiles_optical_depth``'s info rows (seconds from its t0):
    one line per tile, its preparation on the host (crossings and contributions; colour: the host thread) and the
    engine's sum (red). ``t_pass`` (t0, t1): the pass before the tiles, drawn as a band. Returns (fig, ax, info):
    info prep_s, tau_s (summed), wall_s (first start to last end), overlap (sum of the parts over the wall time)."""
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    threads = {}
    cyc = [PALETTE[c] for c in ("cyan", "green", "purple", "yellow", "blue")]
    t0 = min(r["prep_start"] for r in rows)
    for k, r in enumerate(rows):
        th = threads.setdefault(r["prep_thread"], len(threads))
        ax.barh(
            k, r["prep_end"] - r["prep_start"], left=r["prep_start"] - t0, height=0.38, color=cyc[th % len(cyc)], align="edge"
        )
        ts, te_ = (
            (r["tau_start"], r["tau_end"])
            if not isinstance(r["tau_start"], dict)
            else (r["tau_start"]["tau"], r["tau_end"]["tau"])
        )
        ax.barh(k - 0.4, te_ - ts, left=ts - t0, height=0.38, color=PALETTE["red"], align="edge")
    if t_pass is not None:
        ax.axvspan(t_pass[0] - t0, t_pass[1] - t0, color=PALETTE["yellow"], alpha=0.2, lw=0)
    ends = [(r["tau_end"]["tau"] if isinstance(r["tau_end"], dict) else r["tau_end"]) for r in rows]
    wall = max(ends) - t0
    prep = sum(r["prep_end"] - r["prep_start"] for r in rows)
    tau = sum(
        (r["tau_end"]["tau"] - r["tau_start"]["tau"]) if isinstance(r["tau_end"], dict) else (r["tau_end"] - r["tau_start"])
        for r in rows
    )
    ax.set(xlabel="time since the first tile started [s]", ylabel="tile", xlim=(0, wall * 1.02), ylim=(len(rows), -1))
    handles = [
        mpl.patches.Patch(color=cyc[i % len(cyc)], label=f"host thread {i + 1}: crossings + contributions of a tile")
        for i in range(len(threads))
    ]
    handles.append(mpl.patches.Patch(color=PALETTE["red"], label=r"the engine: the $\tau$ sum of a tile"))
    _legend(ax, handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=FONT_MIN["legend"])
    return fig, ax, dict(prep_s=prep, tau_s=tau, wall_s=wall, overlap=(prep + tau) / wall)
