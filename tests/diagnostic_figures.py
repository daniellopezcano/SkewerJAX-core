"""Diagnostic figures of the physics tests: the result, the reference and the residual, saved when the suite is run by
hand with ``pytest --figures`` (or ``SKEWERJAX_TEST_FIGURES=1``; ``docs/testing.md``, "Diagnostic figures").

Off by default: every call is then a no-op that returns at once, so the normal runs and CI stay as fast as before.
When on, a test opens a comparison before its checks and adds its arrays to it::

    with figures.curves("Lyα τ of static gas", "the closed form", xlabel=LABELS["v"], ylabel=LABELS["F"], tol=1e-6) as fig:
        fig.add(v, F, F_ref, label="HI-LyA")
        assert ...

The figure is written when the ``with`` block ends, also when a check inside it fails (the figure of a failing test is
the useful one). Each figure has (a) the result (thin, solid) over the reference (thick, light), (b) the residual with
the tolerance as a grey band, and a takeaway title computed from the residual itself ("... matches ... to 3e-07 (the
test allows 1e-06)", or "... DIFFERS from ..."), so that the title is true whatever the outcome. ``images`` draws 2D
arrays (e.g. the flux of a lattice of skewers, skewers x velocity): result, reference, residual side by side.

Where: ``tests/_figures/<run>/<test module>/<test>[__<name>].png``, ``<run>`` = ``YYYYmmdd-HHMMSS_<precision>`` (one
folder per run of pytest; ``tests/_figures/latest`` points to the last one); ``.gitignore`` keeps them out of git.

Nothing here can change a test's outcome: the arrays are copied to NumPy only when the figures are on, the drawing
uses its own ``matplotlib.figure.Figure`` (no pyplot, no backend, no global rcParams: the package's paper style is
applied in an ``rc_context``), every warning raised while drawing is silenced (some tests record warnings), and any
error of the drawing is caught and listed at the end of the run instead of being raised.
"""

from __future__ import annotations

import os
import re
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "_figures"
ENV = "SKEWERJAX_TEST_FIGURES"

_state = {"on": False, "run": None, "saved": [], "errors": []}


# --------------------------------------------------------------------------- the switch (conftest.py)
def configure(on: bool, precision: str) -> None:
    """Turn the figures on or off for this run (``conftest.pytest_configure``)."""
    _state["on"] = bool(on)
    _state["run"] = ROOT / f"{time.strftime('%Y%m%d-%H%M%S')}_{precision}" if on else None


def enabled() -> bool:
    return _state["on"]


def env_requests() -> bool:
    """``SKEWERJAX_TEST_FIGURES`` set to anything but '', '0', 'false', 'no', 'off'."""
    return os.environ.get(ENV, "").strip().lower() not in ("", "0", "false", "no", "off")


def summary() -> list[str]:
    """Lines for the end of the run (``conftest.pytest_terminal_summary``)."""
    if not _state["on"]:
        return []
    run = _state["run"]
    lines = [f"diagnostic figures: {len(_state['saved'])} in {run}" if _state["saved"] else "diagnostic figures: none saved"]
    lines += [f"  could not draw {name}: {err}" for name, err in _state["errors"]]
    return lines


# --------------------------------------------------------------------------- where a figure goes
def _current_test() -> tuple[str, str]:
    """(module, test) of the running test, from ``PYTEST_CURRENT_TEST`` ('tests/test_x.py::test_y[p] (call)')."""
    cur = os.environ.get("PYTEST_CURRENT_TEST", "outside_pytest::figure (call)").rsplit(" ", 1)[0]
    path, _, name = cur.partition("::")
    clean = lambda s: re.sub(r"[^A-Za-z0-9_.=+-]+", "-", s).strip("-")
    return clean(Path(path).stem), clean(name.replace("::", "."))


def _path(name: str | None) -> Path:
    module, test = _current_test()
    stem = test + (f"__{re.sub(r'[^A-Za-z0-9_.=+-]+', '-', name)}" if name else "")
    p = _state["run"] / module / f"{stem}.png"
    k = 2
    while p in _state["saved"]:  # the same test drawing twice under one name: number them
        p = p.with_name(f"{stem}_{k}.png")
        k += 1
    return p


def _link_latest() -> None:
    latest = ROOT / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(_state["run"].name, target_is_directory=True)
    except OSError:
        pass


# --------------------------------------------------------------------------- the style (no global state)
def _style():
    """The rcParams of the package's paper style and its colours, without touching pyplot or the module globals."""
    from skewerjax.utils import plotting as pl

    pl._register_tol_cmaps()
    font, rc = pl.matplotlib_paper_config()
    params = {f"font.{k}": v for k, v in font.items()} | dict(rc)
    return pl, params


def _color(pl, label, i):
    key = str(label).split(" ")[0] if label is not None else None
    if key in pl.ENTITY_COLORS and key not in ("total", "gas", "input", "fake_spectra", "analytic", "reference"):
        return pl.ENTITY_COLORS[key]
    return pl.PALETTE_CYCLE[i % len(pl.PALETTE_CYCLE)]


def _fmt(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}"


# --------------------------------------------------------------------------- comparisons
_RESIDUALS = {  # residual(result, reference), its axis label, its name in the title
    "difference": (lambda r, f: r - f, r"result $-$ reference", "result - reference"),
    "ratio": (lambda r, f: r / f - 1.0, r"result / reference $-$ 1", "result / reference - 1"),
    "relative": (
        lambda r, f: (r - f) / max(float(np.nanmax(np.abs(f))), 1e-300),
        r"(result $-$ reference) / max|reference|",
        "result - reference| / max|reference",
    ),
}
_KNOWN_LABELS = ("v", "F", "tau", "s", "n", "T", "dF")  # axis names that take the package's label (plotting.LABELS)


class _Comparison:
    """The figure of one comparison (``curves`` or ``images``): ``add`` the arrays, saved when the block ends."""

    def __init__(self, kind, subject, reference, *, name=None, residual="difference", tol=None, **opts):
        self.kind, self.subject, self.reference, self.name = kind, subject, reference, name
        self.residual, self.tol, self.opts, self.items = residual, tol, opts, []
        if residual not in _RESIDUALS:
            raise ValueError(f"residual must be one of {tuple(_RESIDUALS)}, got {residual!r}")

    def add(self, *arrays, label=None, tol=None, mask=None, **opts):
        """``curves``: add(x, result, reference); ``images``: add(result, reference). ``tol``: this entry's tolerance on
        the residual (default the figure's); ``mask``: where the residual counts (the rest is not drawn)."""
        if not _state["on"]:
            return self
        try:
            arr = [np.array(a, dtype=np.float64, copy=True) for a in arrays]
            m = None if mask is None else np.broadcast_to(np.asarray(mask, bool), arr[-1].shape).copy()
            self.items.append(dict(arrays=arr, label=label, tol=self.tol if tol is None else tol, mask=m, opts=opts))
        except Exception as e:  # noqa: BLE001
            _state["errors"].append((self.subject, f"{type(e).__name__}: {e}"))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if _state["on"] and self.items:
            self.save()
        return False  # a failing check inside the block still fails the test

    # the residual of every entry, its maximum where it counts, and the verdict
    def _residuals(self):
        fn = _RESIDUALS[self.residual][0]
        out = []
        with np.errstate(all="ignore"):
            for it in self.items:
                res, ref = it["arrays"][-2], it["arrays"][-1]
                d = fn(res, ref)
                if it["mask"] is not None:
                    d = np.where(it["mask"], d, np.nan)
                finite = np.isfinite(d)
                worst = float(np.max(np.abs(d[finite]))) if finite.any() else float("nan")
                out.append((d, worst, bool(np.array_equal(res, ref, equal_nan=True))))
        return out

    def _title(self, resid) -> str:
        """Two lines: the takeaway (what agrees with what, or that it does not), then the numbers behind it."""
        worst = max((w for _, w, _ in resid if np.isfinite(w)), default=float("nan"))
        tols = [it["tol"] for it in self.items]
        ok = all(t is None or (np.isfinite(w) and w <= t) for (_, w, _), t in zip(resid, tols))
        if all(same for *_, same in resid):
            return f"{self.subject} is bit-identical to {self.reference}\n(every element equal)"
        verb = "matches" if ok else "DIFFERS from"
        allowed = sorted({t for t in tols if t is not None})
        measure = f"max |{_RESIDUALS[self.residual][2]}| = {_fmt(worst)}"
        if len(allowed) == 1:
            tail = f"; the test allows {_fmt(allowed[0])}"
        elif allowed:
            tail = f"; the test allows {_fmt(allowed[0])} to {_fmt(allowed[-1])} by case" + ("" if ok else " (one case beyond)")
        else:
            tail = ""
        return f"{self.subject} {verb} {self.reference}\n{measure}{tail}"

    def save(self) -> None:
        path = None
        try:
            path = _path(self.name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig = self._draw()
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, dpi=80)
            _state["saved"].append(path)
            _link_latest()
        except Exception as e:  # noqa: BLE001
            _state["errors"].append((str(path or self.subject), f"{type(e).__name__}: {e}"))

    def _draw(self):
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        pl, params = _style()
        resid = self._residuals()
        with mpl.rc_context(params):
            if self.kind == "curves":
                fig = Figure(figsize=self.opts.get("figsize", (18, 10)), layout="constrained")
                FigureCanvasAgg(fig)
                ax = self._draw_curves(fig, pl, resid)
                ax.set_title(self._title(resid), fontsize=19)  # over the axes, clear of the legend at the right
            else:
                n = len(self.items)
                fig = Figure(figsize=self.opts.get("figsize", (22, 5.2 * n + 1.2)), layout="constrained")
                FigureCanvasAgg(fig)
                self._draw_images(fig, pl, resid)
                fig.suptitle(self._title(resid), fontsize=20)
        return fig

    def _draw_curves(self, fig, pl, resid):
        from matplotlib.lines import Line2D

        ax, axr = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[2.0, 1.2]))
        o = self.opts
        handles = []
        styles = ("-", "--", ":", "-.")
        for i, (it, (d, worst, _)) in enumerate(zip(self.items, resid)):
            x, res, ref = it["arrays"]
            c = _color(pl, it["label"], i)
            name = f"{it['label'] or 'result'} (max {_fmt(worst)})"
            if it["opts"].get("points"):  # scattered cases: markers, no lines between them
                ax.plot(x, ref, "o", color=c, ms=13, alpha=0.3, mew=0)
                (h,) = ax.plot(x, res, "o", color=c, ms=5, label=name)
                axr.plot(x, d, "o", color=c, ms=5)
            else:
                ls = styles[(i // len(pl.PALETTE_CYCLE)) % len(styles)]  # more series than colours: change the dash
                ax.plot(x, ref, color=c, **pl.MODE_STYLES["reference"])
                (h,) = ax.plot(x, res, color=c, ls=ls, lw=2.0, label=name)
                axr.plot(x, d, color=c, ls=ls, lw=1.8)
            handles.append(h)
        fg = pl.THEMES["paper"]["FG"]
        key = [
            Line2D([], [], color=fg, **pl.MODE_STYLES["default"], label=f"{o.get('result', 'SkewerJAX')} (thin)"),
            Line2D([], [], color=fg, **pl.MODE_STYLES["reference"], label=f"{self.reference} (thick, light)"),
        ]
        tols = {it["tol"] for it in self.items if it["tol"] is not None}
        finite = [np.nanmax(np.abs(d)) for d, *_ in resid if np.isfinite(d).any()]
        lim = max(finite, default=0.0)
        if len(tols) == 1:
            t = tols.pop()
            pl.residual_band(axr, t)
            key.append(Line2D([], [], color=pl.PALETTE["grey"], lw=10, alpha=0.25, label=f"tolerance ±{_fmt(t)}"))
            lim = lim or t
        else:
            axr.axhline(0.0, color=fg, lw=1.0)
        if lim > 0 and not o.get("symlog_residual"):
            axr.set_ylim(-1.3 * lim, 1.3 * lim)  # the residual itself fills the panel; a wider tolerance band covers it
        if o.get("logx"):
            ax.set_xscale("log")
            axr.set_xscale("log")
        if o.get("logy"):
            ax.set_yscale("log")
        if o.get("symlog_residual"):
            axr.set_yscale("symlog", linthresh=o["symlog_residual"])
        label = lambda k, default: pl.LABELS[k] if k in _KNOWN_LABELS else (k or default)
        ax.set_ylabel(label(o.get("ylabel"), "value"))
        axr.set_ylabel(_RESIDUALS[self.residual][1], fontsize=16)
        axr.set_xlabel(label(o.get("xlabel"), ""))
        many = len(handles) > 8
        fig.legend(handles=handles + key, loc="outside right upper", fontsize=12 if many else 14, ncols=1)
        pl.add_panel_letters([ax, axr])
        return ax

    def _draw_images(self, fig, pl, resid):
        o = self.opts
        axs = np.atleast_2d(fig.subplots(len(self.items), 3, squeeze=False))
        name = o.get("cmap", "sequential")  # "flux": the sequential map reversed (F = 1 light, absorption dark)
        cmap = pl.plt.get_cmap(pl.CMAPS["sequential"]).reversed() if name == "flux" else pl.CMAPS[name]
        for row, it, (d, worst, same) in zip(axs, self.items, resid):
            res, ref = it["arrays"]
            lo, hi = np.nanmin(ref), np.nanmax(ref)
            kw = dict(aspect="auto", origin="lower", interpolation="nearest", extent=it["opts"].get("extent", o.get("extent")))
            for ax, img, what in ((row[0], res, o.get("result", "SkewerJAX")), (row[1], ref, self.reference)):
                im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, **kw)
                ax.set_title(f"{it['label'] + ': ' if it['label'] else ''}{what}", fontsize=16)
            fig.colorbar(im, ax=row[:2], label=o.get("clabel", ""), shrink=0.9)
            # the residual's own scale (a tolerance far above it would leave the panel blank); the tolerance if it is 0
            lim = (float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 0.0) or (it["tol"] or 1e-300)
            im = row[2].imshow(d, cmap=pl.CMAPS["diverging_alt"], vmin=-lim, vmax=lim, **kw)
            row[2].set_title("bit-identical" if same else f"residual: max {_fmt(worst)}", fontsize=16)
            fig.colorbar(im, ax=row[2], label=_RESIDUALS[self.residual][1], shrink=0.9)
            for ax in row:
                ax.set_xlabel(pl.LABELS[o["xlabel"]] if o.get("xlabel") in _KNOWN_LABELS else o.get("xlabel", ""))
            row[0].set_ylabel(pl.LABELS[o["ylabel"]] if o.get("ylabel") in _KNOWN_LABELS else o.get("ylabel", ""))
        pl.add_panel_letters(axs.ravel())


def curves(subject: str, reference: str, **opts) -> _Comparison:
    """A figure of 1D comparisons: ``with curves(...) as fig: fig.add(x, result, reference, label=...)``.

    subject, reference : the takeaway title's words ("Lyα τ of static gas", "the closed form").
    opts : residual ("difference" (default), "ratio": result / reference - 1, "relative": over max |reference|), tol
        (the test's tolerance on that residual), name (a suffix of the file name), xlabel, ylabel (a key of
        ``plotting.LABELS``, e.g. "v", "F", "tau", or any text), logx, logy, symlog_residual (linthresh), legend_loc,
        figsize. ``add(..., points=True)``: markers instead of a line (scattered cases)."""
    return _Comparison("curves", subject, reference, **opts)


def images(subject: str, reference: str, **opts) -> _Comparison:
    """A figure of 2D comparisons, one row per ``add(result, reference, label=...)``: result, reference, residual.

    opts : as ``curves``, and extent (also per ``add``), cmap (a key of ``plotting.CMAPS``, or "flux": a transmission,
        absorption dark), clabel; ``result``: the
        name of the result's column (default "SkewerJAX")."""
    return _Comparison("images", subject, reference, **opts)
