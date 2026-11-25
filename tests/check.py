#!/usr/bin/env python
"""The quick end-to-end check of SkewerJAX-core (about 30 s on a CPU; exit status 1 on any failure):

1. **install**: the dependencies and the package import; JAX runs a jitted kernel on every platform it sees (a GPU is
   optional);
2. **toy**: a Gaussian random field on 30^3 grid cells, 4 x 4 straight skewers, Lya and Si III, tau periodic over the
   box. Checks: finite tau, 0 < <F> < 1, the absorption on one period equals the column of the pieces
   (``window_fraction`` = 1), and the column of the pieces equals the exact column of the grid cells along each skewer;
3. **TNG**: one skewer along y through TNG50-4 snapshot 25, the default route (``select_cells_near_paths``,
   ``gas_to_cells``, ``cell_pieces``, ``compute_optical_depth``). Checks: cells selected, finite tau, a mean Lya flux
   between 0.3 and 0.99 (z = 3), ``window_fraction`` = 1. Skipped (not failed) without the data in ``$SKEWERJAX_DATA``.

    python tests/check.py
"""

import importlib
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
REQUIRED = ("jax", "numpy", "scipy", "matplotlib", "diffrax", "exojax", "numba", "h5py", "skewerjax")


def report(checks: dict) -> bool:
    for k, ok in checks.items():
        print(f"[{'OK' if ok else 'FAIL'}] {k}")
    return all(checks.values())


def check_install() -> bool:
    ok = True
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
            print(f"[OK]   {name} {getattr(mod, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            ok = False
    if not ok:
        return False
    import jax
    import jax.numpy as jnp

    for sub in ("core", "simulations", "utils.plotting", "utils.dag", "config"):
        importlib.import_module(f"skewerjax.{sub}")
    print("[OK]   skewerjax: core, simulations, utils.plotting, utils.dag, config")
    for platform in ("cpu", "gpu"):
        try:
            dev = jax.devices(platform)[0]
        except RuntimeError:
            print(f"[skip] no {platform.upper()} device visible to JAX (JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')})")
            continue
        x = jax.device_put(jnp.ones((256, 256), jnp.float32), dev)
        f = jax.jit(lambda a: (a @ a).sum())
        f(x).block_until_ready()
        t = time.perf_counter()
        good = float(f(x).block_until_ready()) == 256.0**3
        print(f"[{'OK' if good else 'FAIL'}]   jitted matmul on {dev} in {(time.perf_counter() - t) * 1e3:.2f} ms")
        ok &= good
    return ok


def check_toy() -> bool:
    import jax
    import numpy as np

    from skewerjax.core import Cosmology, LineBundle, SkewerBundle, cell_pieces, compute_optical_depth, grid_skewer_points, phys
    from skewerjax.simulations import PowerLawGRF, grf_cells

    L, z, n_grid, n_sk, n_pts, n_pix = 20.0, 2.2, 30, 4, 512, 1024  # skewers between the cell faces
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    cosmo = Cosmology(H0=phys.H0, Omega_r_0=0.0, Omega_m_0=1.0, Omega_k_0=0.0, Omega_lambda_0=0.0)
    grf = PowerLawGRF(A_s=0.04, k_0=2.0, n_s=-1.25, L=(L,) * 3, N=(n_grid,) * 3)
    delta = np.maximum(np.asarray(grf.sample(jax.random.PRNGKey(0))), -0.9)
    n_bar = {"HI": 1e-12, "SiIII": 2e-14}
    cells = grf_cells(delta, grf, n_bar, temperature=1.5e4)
    points = np.asarray(grid_skewer_points(L, n_sk, n_pts, direction="y"), dtype=np.float64).reshape(n_sk**2, n_pts, 3)
    bundle = SkewerBundle(spatial_points=points, cosmologies=cosmo, a0=1 / (1 + z), x0=L)
    a_dagger = 1 / (1 + z)
    v_max = float(phys.c_kms * np.log(a_dagger / float(bundle.scale_factors[0, 0, 0])))
    v = (np.arange(n_pix) + 0.5) * v_max / n_pix
    pieces = cell_pieces(cells, lines, skewer_bundle=bundle, a_dagger=a_dagger)
    tau, info = compute_optical_depth(pieces, v, lines, velocity_period=True, resolution_tolerance=None, return_info=True)
    tau = np.asarray(tau, dtype=np.float64)
    F = np.exp(-tau)
    # the column of the pieces against the exact column of the grid cells crossed (each skewer crosses one row of cells
    # along y, from 0 to L: sum_j n_j dx)
    col = (np.asarray(pieces.number_density, dtype=np.float64)[0] * np.asarray(pieces.length_m, dtype=np.float64)).sum(-1)
    col /= phys.Mpc_to_cm / 100.0  # [cMpc cm^-3]
    ix = np.floor(points[:, 0, [0, 2]] / (L / n_grid)).astype(int)
    col_exact = n_bar["HI"] * (1 + delta)[ix[:, 0], :, ix[:, 1]].sum(-1) * (L / n_grid)
    print(f"toy box: <F> Lya {F[0].mean():.3f}, Si III {F[1].mean():.4f}; {pieces.shape[-1]} pieces per skewer")
    return report(
        {
            "toy: tau finite and >= 0": bool(np.all(np.isfinite(tau)) and tau.min() >= 0),
            "toy: 0 < <F> < 1 for every line": bool(np.all((F.mean((1, 2)) > 0) & (F.mean((1, 2)) < 1))),
            "toy: window_fraction = 1 on one period": bool(np.allclose(info["window_fraction"], 1.0, rtol=1e-3)),
            "toy: column of the pieces = column of the cells": bool(np.allclose(col, col_exact, rtol=1e-4)),
        }
    )


def check_tng() -> bool:
    import numpy as np

    from skewerjax.utils.paths import DATA_DIR

    if not (DATA_DIR / "TNG50-4" / "snapdir_025").is_dir():
        print(f"[skip] no TNG50-4 snapshot 25 in {DATA_DIR} ($SKEWERJAX_DATA)")
        return True
    from skewerjax.core import LineBundle, SkewerBundle, cell_pieces, compute_optical_depth
    from skewerjax.simulations import ArepoHDF5Reader, gas_to_cells, select_cells_near_paths

    reader = ArepoHDF5Reader(DATA_DIR / "TNG50-4", 25)
    H = reader.header
    L, AH = H.box_cMpc, H.velfac_kms_per_cMpc
    lines = LineBundle(["HI-LyA", "SiIII-1206"], ref_line_id="HI-LyA")
    bundle = SkewerBundle.axis_aligned(np.array([[L / 4, 0.0, L / 4]]), 2, L, 0.25 / AH, H.cosmology(), a_ref=H.a)
    gas = select_cells_near_paths(reader, bundle.host["points"])
    cells = gas_to_cells(gas, list(lines.species_keys))
    pieces = cell_pieces(cells, lines, skewer_bundle=bundle, a_data=H.a)
    nbins, dv = H.pixel_grid(1.0)
    v = (np.arange(nbins) + 0.5) * dv
    tau, info = compute_optical_depth(pieces, v, lines, velocity_period=True, return_info=True)
    tau = np.asarray(tau, dtype=np.float64)
    meanF = np.exp(-tau[0]).mean()
    return report(
        {
            f"TNG50-4: {len(gas):,} cells selected": len(gas) > 0,
            "TNG50-4: tau finite and >= 0": bool(np.all(np.isfinite(tau)) and tau.min() >= 0),
            f"TNG50-4: 0.3 < <F_Lya> = {meanF:.3f} < 0.99": bool(0.3 < meanF < 0.99),
            "TNG50-4: window_fraction = 1 on one period": bool(np.allclose(info["window_fraction"], 1.0, rtol=1e-3)),
        }
    )


def main() -> int:
    ok = check_install()
    ok = ok and check_toy()
    ok = ok and check_tng()
    print("check: PASS" if ok else "check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
