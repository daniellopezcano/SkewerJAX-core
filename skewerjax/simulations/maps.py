"""Maps of the gas for figures: the projection of a slab of a snapshot, streamed in blocks (``slab_projection``), the
section of the Voronoi cells by a plane (``voronoi_slice``), and the column density of a set of cells seen by a camera
in any direction (``camera_basis``, ``projected_column``). NumPy / SciPy."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from skewerjax.core.constants import phys
from skewerjax.core.selection import VORONOI_FACTOR
from skewerjax.simulations import gas_physics as gp


def slab_projection(
    reader,
    normal_axis: int,
    centre_cMpc: float,
    thickness_cMpc: float,
    n_pix: int = 512,
    *,
    temperature: bool = True,
    max_rows: int = 4_000_000,
) -> dict:
    """Gas surface density and mass-weighted temperature of the slab |x_normal - centre| < thickness / 2 (periodic).

    Cells are binned at their centres (no spreading over their volume): a display map, adequate when the pixel is not
    much smaller than the cells it shows. ``normal_axis`` is 1/2/3 = x/y/z, as the skewer axes.

    Returns
    -------
    dict with ``sigma`` (n_pix, n_pix) [Msun / ckpc^2] and, if ``temperature``, ``T_mw`` [K] (NaN in empty pixels),
    indexed [i, j] = (first, second in-plane axis); ``axes`` (the two in-plane axes, 1-based); ``extent`` [cMpc] for
    ``imshow(m.T, origin="lower", extent=extent)``; ``n_cells`` in the slab.
    """
    if normal_axis not in (1, 2, 3):
        raise ValueError(f"normal_axis must be 1, 2 or 3 (x, y, z), got {normal_axis}.")
    H = reader.header
    box = H.box_cMpc
    ax_n = normal_axis - 1
    ax_a, ax_b = [i for i in range(3) if i != ax_n]
    keys = ["Coordinates", "Masses"] + (["InternalEnergy", "ElectronAbundance"] if temperature else [])
    m_sum = np.zeros((n_pix, n_pix))
    mT_sum = np.zeros((n_pix, n_pix)) if temperature else None
    n_cells = 0
    edges = np.linspace(0.0, box, n_pix + 1)
    for _, _, raw in reader.iter_blocks(keys, max_rows=max_rows):
        x = reader.positions_cMpc(raw["Coordinates"])
        d = x[:, ax_n] - centre_cMpc
        d -= box * np.round(d / box)
        sel = np.abs(d) < 0.5 * thickness_cMpc
        if not np.any(sel):
            continue
        n_cells += int(sel.sum())
        m = np.asarray(raw["Masses"], dtype=np.float64)[sel] * 1e10 / H.h  # [Msun]
        h2, _, _ = np.histogram2d(x[sel, ax_a], x[sel, ax_b], bins=(edges, edges), weights=m)
        m_sum += h2
        if temperature:
            T = np.asarray(
                gp.temperature(
                    np.asarray(raw["InternalEnergy"], dtype=np.float64)[sel] * H.unit_velocity_cms**2,
                    np.asarray(raw["ElectronAbundance"], dtype=np.float64)[sel],
                )
            )
            h2, _, _ = np.histogram2d(x[sel, ax_a], x[sel, ax_b], bins=(edges, edges), weights=m * T)
            mT_sum += h2
    pix_ckpc2 = (box / n_pix * 1e3) ** 2
    out = dict(sigma=m_sum / pix_ckpc2, axes=(ax_a + 1, ax_b + 1), extent=(0.0, box, 0.0, box), n_cells=n_cells)
    if temperature:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["T_mw"] = np.where(m_sum > 0, mT_sum / m_sum, np.nan)
    return out


def voronoi_slice(cells, species: str, normal_axis: int, centre_cMpc: float, n_pix: int = 256, *, half_width=None) -> dict:
    """The section of the Voronoi cells of ``cells`` (``core.Cells`` with a periodic ``box``) by the plane
    x_normal = ``centre_cMpc``: at the centre of every pixel of an n_pix x n_pix grid of the plane, the comoving number
    density of ``species`` of the cell whose generating point is nearest (periodic): the Voronoi cell the pixel centre
    lies in, exactly (no smoothing, no projection). ``normal_axis`` is 1/2/3 = x/y/z, as the skewer axes.

    Only the generating points within ``half_width`` [cMpc] of the plane are searched (default ``VORONOI_FACTOR`` times
    the largest cell size, the radius within which the selection of the deposition finds every cell a point can lie in).

    Returns dict(n (n_pix, n_pix) [comoving cm^-3] indexed [i, j] = (first, second in-plane axis), pixel i centred on
    (i + 1/2) L / n_pix; v (n_pix, n_pix, 3) the peculiar velocity of the same cells [km/s]; axes (the two in-plane
    axes, 1-based); extent [cMpc] for ``imshow(n.T, origin="lower", extent=extent)``; n_cells searched)."""
    if normal_axis not in (1, 2, 3):
        raise ValueError(f"normal_axis must be 1, 2 or 3 (x, y, z), got {normal_axis}.")
    if cells.box is None:
        raise ValueError("voronoi_slice needs periodic cells (cells.box).")
    box = float(cells.box)
    ax_n = normal_axis - 1
    ax_a, ax_b = [i for i in range(3) if i != ax_n]
    pos = np.mod(np.asarray(cells.positions, dtype=np.float64), box)
    w = VORONOI_FACTOR * float(np.max(cells.size_cMpc)) if half_width is None else float(half_width)
    d = pos[:, ax_n] - centre_cMpc
    near = np.flatnonzero(np.abs(d - box * np.round(d / box)) <= w)
    c = (np.arange(n_pix) + 0.5) * box / n_pix
    q = np.zeros((n_pix * n_pix, 3))
    q[:, ax_a], q[:, ax_b] = np.repeat(c, n_pix), np.tile(c, n_pix)
    q[:, ax_n] = np.mod(centre_cMpc, box)
    owner = cKDTree(pos[near], boxsize=box).query(np.minimum(q, np.nextafter(box, 0.0)), workers=-1)[1]
    n = np.asarray(cells.species[species]["number_density"], dtype=np.float64)[near[owner]]
    v = np.asarray(cells.species[species]["velocity"], dtype=np.float64)[near[owner]]
    return dict(
        n=n.reshape(n_pix, n_pix),
        v=v.reshape(n_pix, n_pix, 3),
        axes=(ax_a + 1, ax_b + 1),
        extent=(0.0, box, 0.0, box),
        n_cells=int(near.size),
    )


def camera_basis(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """(3, 3) the rows (right, up, towards the camera) of a camera that orbits the third axis, in the coordinates of the
    data: at azimuth 0 and elevation 0 it looks along +e2, with e1 to the right and e3 up; the azimuth turns it about
    e3 and the elevation raises it above the e1-e2 plane. ``right x up = towards the camera`` (a right-handed frame).

    right = (cos az, sin az, 0), towards = (sin az cos el, -cos az cos el, sin el), up = towards x right
    = (-sin el sin az, sin el cos az, cos el). A point p is seen at (p . right, p . up), at depth p . towards.
    """
    az, el = np.radians(float(azimuth_deg)), np.radians(float(elevation_deg))
    right = np.array([np.cos(az), np.sin(az), 0.0])
    towards = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    return np.stack([right, np.cross(towards, right), towards])


def projected_column(
    positions, atoms, sizes, basis, half_width: float, half_height: float, n_pix: int = 800, *, a: float
) -> np.ndarray:
    """The column density of a set of cells seen through the camera ``basis`` (``camera_basis``): every cell's atoms
    spread over the screen by a Gaussian of its own size, summed per pixel, over the physical area of the pixel.

    positions : (M, 3) the cells' generating points [cMpc] relative to the centre of the view (unwrapped).
    atoms : (M,) the number of atoms of the species in each cell (n_com V, comoving density times comoving volume).
    sizes : (M,) the cells' sizes V^(1/3) [cMpc].
    basis : (3, 3) rows right, up, towards the camera; only the first two are used (the projection is along the third).
    half_width, half_height : the half extent of the view [cMpc]; n_pix pixels across its width (square pixels).
    a : the scale factor of the data, for the physical area of a pixel.

    The spreading: a cell of size h projects to a profile of width ~h, of variance h^2 / 12 per axis for a cube (and
    nearly as much, h^2 / 13.0, for a sphere of the same volume). The cells are grouped by octave of h in pixels,
    [2^k, 2^(k+1)), and every octave is smoothed by one Gaussian of sigma = h_k / sqrt(12) for its geometric mean
    h_k = 2^(k + 1/2) pixels; the cells smaller than a pixel by sigma = 0.5 pixel (an anti-aliasing). A display map: the
    atoms are conserved (up to those spread beyond the edges of the view), their exact distribution within a cell is not.

    Returns (n_y, n_pix) [physical cm^-2], row 0 at the bottom of the view: ``imshow(m, origin="lower",
    extent=(-half_width, half_width, -half_height, half_height))``.
    """
    pos = np.asarray(positions, dtype=np.float64)
    w = np.asarray(atoms, dtype=np.float64)
    pix = 2.0 * half_width / int(n_pix)
    n_x, n_y = int(n_pix), max(1, int(round(2.0 * half_height / pix)))
    q = pos @ np.asarray(basis, dtype=np.float64)[:2].T
    ix = np.floor((q[:, 0] + half_width) / pix).astype(np.int64)
    iy = np.floor((q[:, 1] + half_height) / pix).astype(np.int64)
    inside = (ix >= 0) & (ix < n_x) & (iy >= 0) & (iy < n_y)
    h_pix = np.asarray(sizes, dtype=np.float64) / pix
    octave = np.where(h_pix < 1.0, -1, np.floor(np.log2(np.maximum(h_pix, 1.0)))).astype(np.int64)
    out = np.zeros((n_y, n_x))
    for k in np.unique(octave[inside]):
        m = inside & (octave == k)
        img = np.bincount(iy[m] * n_x + ix[m], weights=w[m], minlength=n_x * n_y).reshape(n_y, n_x)
        sigma = 0.5 if k < 0 else 2.0 ** (k + 0.5) / np.sqrt(12.0)
        out += gaussian_filter(img, sigma, mode="constant")
    return out / (pix * a * phys.Mpc_to_cm) ** 2
