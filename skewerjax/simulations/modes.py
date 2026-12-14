"""The modes of the streaming route on a snapshot, the lattices of skewers of the studies, and the accuracy of the
midpoint option against the integrated crossings.

* **default**: the package's choices (Voronoi cell crossings, the profile integrated over each crossing, the exact frame;
  the gas physics of ``DEFAULT_CELLS``);
* **matched**: fake_spectra's value of every option, at the version of fake_spectra it follows (``FAKE_SPECTRA``):
  bee01c8 (PR 77, ``MATCHED_CELLS``, ``matched_tau``): its chords and their quadrature, its frame, detuning, constants,
  per-cell early stop ``tautail`` (/ 1000 for metal lines) and pixel average. SkewerJAX-fake_spectra switches them one by
  one and compares the modes with fake_spectra itself;
* **matched_v0**: the matched mode as it was before fake_spectra's PR 77, following fake_spectra 2aebe44
  (``MATCHED_V0_CELLS``, ``matched_tau(..., version="2aebe44")``), kept so that earlier results stay reproducible. PR 77
  changed four of the options (``FAKE_SPECTRA_CHANGES``): the chord quadrature (7 interior points of weight 1/8, 7/8 of
  the column, -> the trapezoid on ``core.crossings.absorber_ngrid`` intervals, the whole column), the species masses
  (A m_p -> A m_u: number densities +0.73 %, b with the same mass), ``tautail`` of the metal lines (1e-7 -> 1e-10) and
  the density of the self-shielding fit (rho / m_p -> 0.76 rho / m_p). Every other option is unchanged. fake_spectra
  ff5844d, the base of PR 77 (the reference of SkewerJAX-fake_spectra's earlier results), has 2aebe44's options: between
  the two fake_spectra moved to float64 and changed its neighbour search, which are not options of this mode.

``mode_options`` gives the options of ``stream.tiles_optical_depth`` for each, with the version of fake_spectra
(``"fake_spectra"``, None for the default), and ``mode_cells`` the gas physics. ``nested_grid`` lays the skewers along y
on x, z = (i + 1/2) L / n by default (the centres of the squares of the lattice), or with ``offset=0`` on x, z = i L / n,
so that every grid holds the coarser ones and the reference skewer (L/4, L/4) (``reference_index``) belongs to every grid
with n a multiple of 4. ``midpoint_accuracy`` measures the error and the cost of the midpoint
option on sampled pieces against the integrated crossings (SkewerJAX-fake_spectra, notebook 14,
block C2).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

LINE_IDS = ("HI-LyA", "SiIII-1206")
AXIS = 2  # the skewers along y (fake_spectra's axis 2)
REFERENCE = (0.25, 0.25)  # the reference skewer (x, z) / L (SkewerJAX-fake_spectra, notebook 12)
MODES = ("default", "matched", "matched_v0")
FAKE_SPECTRA = {"matched": "bee01c8", "matched_v0": "2aebe44"}  # the fake_spectra commit each matched mode follows
FAKE_SPECTRA_CHANGES = {  # option: (2aebe44's value, bee01c8's value): what fake_spectra's PR 77 changed
    "mass_unit": ("proton", "amu"),
    "x_HI_model": ("fake_sf", "fake_sf_nH"),
    "chord_quadrature": ("interior", "trapezoid"),
    "chord_weight": (1.0 / 8.0, None),
    "b_constants": ("fake_spectra", "fake_spectra_amu"),
    "tautail_metals": (None, 1e-10),
}
DEFAULT_CELLS = dict(
    mass_unit="amu", T_constants="codata", x_HI_model="stored_sf", cloudy_density="hydrogen", cloudy_interpolation="linear"
)
MATCHED_CELLS = dict(  # fake_spectra bee01c8
    mass_unit="amu",
    T_constants="fake_spectra",
    x_HI_model="fake_sf_nH",
    cloudy_density="fake_spectra",
    cloudy_interpolation="cubic",
)
MATCHED_V0_CELLS = dict(MATCHED_CELLS, mass_unit="proton", x_HI_model="fake_sf")  # fake_spectra 2aebe44
MATCHED_PIECES = dict(deposition="tophat_chords", chord_quadrature="trapezoid", chord_weight=None)  # the gather route
MATCHED_V0_PIECES = dict(deposition="tophat_chords", chord_quadrature="interior", chord_weight=1.0 / 8.0)
DEFAULT_TAU = dict(
    velocity_period=False,
    voigt="harris",
    detuning="exact",
    a_eff=None,
    hubble_flow="exact",
    aH_ref=None,
    b_constants="codata",
    pixel_average=False,
    tautail=None,
    resolution_tolerance=0.25,
    piece_chunk=2048,
)
MIDPOINT_SPACINGS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)  # [km/s] the sampling of the midpoint option (block C2)


def matched_tau(v_period: float, a_snap: float, aH: float, version: str = "bee01c8") -> dict:
    """The tau options of the matched mode at fake_spectra ``version`` ("bee01c8", the matched mode, or "2aebe44",
    matched_v0), with the snapshot's values: one period of the box, fake_spectra's detuning, density conversion, Hubble
    flow, constants (``b_constants``: its k_B and species masses, ``FAKE_SPECTRA_CHANGES``) and per-cell schemes
    (``tautail`` 1e-7, and since bee01c8 ``tautail_metals`` 1e-10 for the metal lines)."""
    if version not in FAKE_SPECTRA.values():
        raise ValueError(f"version must be one of {tuple(FAKE_SPECTRA.values())}, got {version!r}.")
    new = version == "bee01c8"
    return dict(
        velocity_period=v_period,
        voigt="harris",
        detuning="linear",
        a_eff=a_snap,
        hubble_flow="linear",
        aH_ref=aH,
        b_constants="fake_spectra_amu" if new else "fake_spectra",
        pixel_average=True,
        tautail=1e-7,
        tautail_metals=1e-10 if new else None,
        resolution_tolerance=None,
    )


def mode_cells(mode: str) -> dict:
    """The gas physics (``gas_to_cells`` options) of ``mode`` ("default", "matched", "matched_v0")."""
    cells = dict(default=DEFAULT_CELLS, matched=MATCHED_CELLS, matched_v0=MATCHED_V0_CELLS)
    if mode not in cells:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    return dict(cells[mode])


def mode_options(mode: str, nbins: int, dv: float, H) -> dict:
    """The tile options of an entry's mode: "default" (Voronoi crossings, the integrated profile, the exact frame),
    "matched" (fake_spectra bee01c8's chords and every option at its value, ``matched_tau``) or "matched_v0" (the same at
    fake_spectra 2aebe44); ``H`` the snapshot's header. Returns dict(config (the name of the gas physics in the store:
    the mode), fake_spectra (the commit the mode follows, None for the default), pieces, frame, tau (the options of
    ``stream.tiles_optical_depth``))."""
    if mode == "default":
        return dict(config="default", fake_spectra=None, pieces="crossings", frame="exact", tau=dict(velocity_period=None))
    if mode not in FAKE_SPECTRA:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
    version = FAKE_SPECTRA[mode]
    mt = matched_tau(nbins * dv, H.a, H.velfac_kms_per_cMpc, version=version)
    mt.pop("resolution_tolerance")
    chords = MATCHED_PIECES if version == "bee01c8" else MATCHED_V0_PIECES
    tau = dict(mt, profile="midpoint", **{k: v for k, v in chords.items() if k != "deposition"})
    return dict(config=mode, fake_spectra=version, pieces="chords", frame="snapshot", tau=tau)


def nested_grid(n: int, box: float, *, offset: float = 0.5) -> tuple:
    """(X, Z) [cMpc] of the n^2 skewers x, z = (i + offset) box / n, i = 0 .. n - 1 (x outer).

    offset : 0.5 (default) puts every skewer at the centre of its square of the lattice, so that none lies on the faces
        of the box nor on the edges of the buckets and tiles of ``simulations.stream``; 0 puts them at i box / n, the
        lattices of the production runs: those are **nested**, every grid holding the coarser ones (and the reference
        skewer, ``reference_index``), which the offset lattices are not. Pass ``offset=0`` wherever nesting or stored
        skewers at i box / n matter."""
    g = (np.arange(n) + float(offset)) * box / n
    X, Z = np.meshgrid(g, g, indexing="ij")
    return X.ravel(), Z.ravel()


def reference_index(n: int) -> int:
    """The index of the reference skewer (``REFERENCE``) in ``nested_grid(n, ., offset=0)`` (n a multiple of 4)."""
    if n % 4:
        raise ValueError(f"the reference skewer (L/4, L/4) is on the grid only for n a multiple of 4, got {n}.")
    i, k = int(round(REFERENCE[0] * n)), int(round(REFERENCE[1] * n))
    return i * n + k


def midpoint_accuracy(reader, *, n: int = 8, spacings=MIDPOINT_SPACINGS) -> dict:
    """The midpoint option against the default (one process, the package's precision): the n^2 skewers of the nested
    grid through the snapshot of ``reader``, the dual-segment pieces with the midpoint profile (the earlier default) at
    every spacing of ``spacings`` [km/s] against the default (cell crossings, the integrated profile, which has no
    sampling): rms and max |dF| per line, the pieces per skewer and the tau time per skewer (compilation excluded) of
    each. Run it in float64 for the precision, in float32 for the times. Returns the record that
    the comparison of SkewerJAX-fake_spectra draws."""
    import jax

    from skewerjax import config
    from skewerjax.core import LineBundle, SkewerBundle, cell_pieces, compute_optical_depth
    from skewerjax.simulations import gas_to_cells, select_cells_near_paths

    jax.config.update("jax_default_device", jax.devices("cpu")[0])
    H = reader.header
    L, AH = H.box_cMpc, H.velfac_kms_per_cMpc
    X, Z = nested_grid(n, L, offset=0)  # the nested lattice of the comparisons
    cofm = np.column_stack([X, np.zeros_like(X), Z])
    nb, dv = H.pixel_grid(1.0)
    v = (np.arange(nb) + 0.5) * dv
    lines = LineBundle(list(LINE_IDS), ref_line_id="HI-LyA")
    fine = SkewerBundle.axis_aligned(cofm, AXIS, L, min(spacings) / AH, H.cosmology(), a_ref=H.a)
    cells = gas_to_cells(
        select_cells_near_paths(reader, fine.host["points"], mode="voronoi"), list(lines.species_keys), **DEFAULT_CELLS
    )
    coarse = SkewerBundle.axis_aligned(cofm, AXIS, L, 1.0 / AH, H.cosmology(), a_ref=H.a)

    def timed(fn):
        fn()  # compile
        t = time.perf_counter()
        out = np.asarray(fn())
        return out, time.perf_counter() - t

    ref, t_int = timed(lambda: compute_optical_depth(coarse, v, lines, cells, resolution_tolerance=None))
    rec = dict(
        sim=Path(reader.base).name,
        n=n,
        precision=config.get_precision(),
        integrated=dict(tau_s_per_skewer=t_int / n**2),
        midpoint={},
    )
    F0 = np.exp(-ref.astype(np.float64))
    for ds in spacings:
        b = SkewerBundle.axis_aligned(cofm, AXIS, L, ds / AH, H.cosmology(), a_ref=H.a)
        p = cell_pieces(cells, lines, skewer_bundle=b, deposition="voronoi_segments", a_data=H.a)
        tau, t = timed(lambda p=p: compute_optical_depth(p, v, lines, profile_integration="midpoint", resolution_tolerance=None))
        d = np.exp(-tau.astype(np.float64)) - F0
        rec["midpoint"][f"{ds:g}"] = dict(
            pieces_per_skewer=float((np.asarray(p.length_m) > 0).sum() / n**2),
            tau_s_per_skewer=t / n**2,
            **{f"{ln}:rms_dF": float(np.sqrt(np.mean(d[j] ** 2))) for j, ln in enumerate(LINE_IDS)},
            **{f"{ln}:max_dF": float(np.abs(d[j]).max()) for j, ln in enumerate(LINE_IDS)},
        )
    return rec


def midpoint_accuracy_process(
    snapshot,
    snapnum: int = 25,
    *,
    n: int = 8,
    spacings=MIDPOINT_SPACINGS,
    precision: str = "float64",
    timeout_s: float | None = 3600.0,
) -> dict:
    """``midpoint_accuracy`` in a fresh process (``python -m skewerjax.simulations.modes``) at ``precision``, on the CPU:
    the record, returned in memory (nothing is written). A fresh process keeps the precision and the compilation of this
    measurement apart from the caller's. ``snapshot``: the folder of the simulation (``DATA_DIR / "TNG50-4"``)."""
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ, SKEWERJAX_PRECISION=precision, JAX_PLATFORMS="cpu")
    args = json.dumps(dict(snapshot=str(snapshot), snapnum=int(snapnum), n=int(n), spacings=[float(s) for s in spacings]))
    p = subprocess.run(
        [sys.executable, "-m", "skewerjax.simulations.modes", args], capture_output=True, text=True, env=env, timeout=timeout_s
    )
    if p.returncode != 0:
        raise RuntimeError(f"midpoint_accuracy failed:\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def _main(argv=None):  # the worker of midpoint_accuracy_process: one record, printed as JSON on the last line
    import json
    import sys

    a = json.loads((argv or sys.argv[1:])[0])
    from skewerjax import config

    config.set_precision(config.get_precision())  # $SKEWERJAX_PRECISION (float64 turns x64 on before JAX computes)
    from skewerjax.simulations import ArepoHDF5Reader

    rec = midpoint_accuracy(ArepoHDF5Reader(a["snapshot"], a["snapnum"]), n=a["n"], spacings=tuple(a["spacings"]))
    print(json.dumps(rec))


if __name__ == "__main__":
    _main()
