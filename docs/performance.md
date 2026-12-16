<a href="../README.md"><img src="skewerjax_icons/skewerjax-sticker-1024.png" alt="SkewerJAX" align="right" width="80"></a>

# Performance: how SkewerJAX computes many spectra fast

This document explains the design that makes SkewerJAX fast: what each part of the code does, why it is fast, what it
costs in accuracy, and which options keep the alternatives. It is written for a physicist who wants to know what
happens to the gas between the snapshot and τ, not for a software engineer.

**The notebooks.** Notebooks 07, 08 and 09 follow the stream, gather and matched pipelines step by step on TNG50-4:
what each stage computes, why it is done that way, and figures of the calculation on one skewer (the reach test, the
lower envelope, the contributions, the windows and the far wings, the per-cell walk).

**The measurements.** The timings quoted below were measured on TNG50-2 (snapshot 25, 1 km/s pixels, Lyα and Si III
1206, 32 CPU threads, float32, cold page cache). The section numbers (D1–D5, §3, §5, §7) are this document's.

## 2. The structural changes

### D2. Pieces are cell crossings, and each crossing absorbs with its profile integrated over it

**What it computes.** Inside one Voronoi cell the density n, the temperature T and the peculiar velocity are constant.
Along a straight path x(s) = x₀ + s t̂ the cells crossed and their boundaries are exact: the squared distance to a
generator g is (s − u_g)² + r_g², with u_g = t̂·(g − x₀) and r_g its distance from the line, so the nearest generator at
every s is the lowest of the straight lines −2u_g s + u_g² + r_g², and their lower envelope gives every crossing,
s* = (u_i + u_j)/2 + (r_i² − r_j²)/(2(u_i − u_j)) (`core.crossings`). A crossing [s_lo, s_hi] is one piece.

Across a crossing only the line centre moves, with the Hubble flow, v_c(s) = V_H(s) + v_pec, from v_lo = v_c(s_lo) to
v_hi = v_c(s_hi). The optical depth of the crossing is the integral of the profile over those line centres,

    τ_cr(v) = 𝒞 n ∫ a(s)⁻² φ(ν(v − v_c(s))) ds
            = A ∫ w(t) φ(ν(v − v_c,0 − t)) dt / W,    A = 𝒞 n ∫ a⁻² ds,   W = |v_hi − v_lo|,

with t the offset of the line centre from the middle of the span v_c,0 and w(t) the weight per unit line centre,
a(s)⁻² ds/dv_c, normalised to 1. In Doppler units u = ν / (√2 σ) the profile is the Voigt function, φ = H(a, u) /
(√(2π) σ), and the mean of H over an interval has a closed form in Harris' expansion H = Σ aⁿ H_n(u)
(`core.voigt_integral`). With w(u) = e^(−u²) + (2i/√π) F(u) on the real axis (F Dawson's function), H_n = Re[iⁿ w⁽ⁿ⁾/n!]
integrates to the imaginary part of the previous term:

    Φ(u) = ∫₀ᵘ H du = (√π/2) erf u − a (2/√π) F(u) + a² u e^(−u²) − a³ (2/(3√π)) [(1 − 2u²) F(u) + u]
                      + a⁴ (u/2 − u³/3) e^(−u²) + O(a⁵),

so that ⟨H⟩ over [u_lo, u_hi] = [Φ(u_hi) − Φ(u_lo)] / (u_hi − u_lo). The first order (a ≤ 10⁻³: every Lyα crossing)
keeps two terms, the fourth order (a ≤ 0.05: cold Si III) all five, as the point profile does (`core.voigt`). Where
a > 0.05 (very cold metal gas: rare) the crossing is integrated numerically, 3-point Gauss–Legendre on sub-pieces of
half a Doppler width with the exact (ExoJAX) function.

Three effects of first order in W/c and W V″/V′² make the weight w(t) non-uniform, and the integral keeps them:
- the comoving-to-physical factor a(s)⁻² changes along the cell: d ln a⁻²/dv_c = 2/c;
- the Hubble flow is slightly curved, so the line centres are uniform in s, not in v_c: d ln(ds/dv_c)/dv_c = −V″/V′²;
- the exact detuning ν = (c/λ)(e^(−Δ/c) − 1) maps the line centres to u with the Jacobian e^(−Δ/c), and the centre of
  the interval in u lies above u(v_c,0) by h W/(4c).

The first two are the *tilt* g of the contribution (`LineContributions.tilt`, `Pieces.tilt_a2`, `Pieces.tilt_flow`),
taken from the frame at the two ends and the middle of the crossing; the exact detuning adds −1/c. The integral is then

    τ_cr(v) = A / (√(2π) σ) [⟨H⟩ + g (dt/du) ⟨(u − ū) H⟩],

the first moment ⟨(u − ū)H⟩ of the Gaussian term in closed form, [(e^(−u_lo²) − e^(−u_hi²))/2 − ū (√π/2)(erf u_hi −
erf u_lo)] / (u_hi − u_lo). Without these terms Lyα differs from the converged result by rms ΔF = 2.3e-6 on TNG50-4
(τ ~ 1 makes Lyα sensitive to a relative error of 10⁻⁵); with them, by 2.4e-9.

**Numerics.** The difference of Φ loses precision for a narrow interval (Φ ~ 1, the difference ~ H Δu) and in the far
tails (erf → 1). So intervals of half width h ≥ 0.2 take the difference with the erf part written through erfc(|u|) on
each side of 0 (no cancellation), and narrower ones the Taylor series of the mean about the midpoint, ⟨H⟩ = H + (h²/6)H″ +
(h⁴/120)H⁗ + (h⁶/5040)H⁽⁶⁾, with the derivatives in closed form (Hermite polynomials of the Gaussian, Chebyshev series of
the Dawson terms). The Chebyshev degrees follow from the accuracy each term needs. Against numerical quadrature of
`scipy.special.wofz` the mean is exact to the accuracy of Harris' expansion itself (≤ 2e-7 of the peak for a ≤ 0.05,
1e-6 at a = 10⁻³ where the first order stops) (`tests/test_optical_depth.py`).

**Why it is faster.** A TNG50-2 skewer crosses ~1,230 cells; cutting them every 0.25 km/s made ~17,000 pieces. The
crossings need no sampling points, no k-NN queries and no selection radius in ds: the candidates of every skewer are the
cells whose generator lies within the reach 2.5 V^(1/3) of the line (the rule of every selection of the package; the
owners of the crossings lie within r/h ≤ 1.39 on TNG50-4), found by index arithmetic (§D1). The envelope over ~14,000
candidates per skewer takes ~1 ms.

**Accuracy.** The crossings are identical to the old exact envelope pieces joined per cell (64 TNG50-4 skewers: the
same cells, the same boundaries to 7e-15 cMpc). The integrated profile removes the discretisation error of the
midpoint sum, O(W²/12b²) per piece: against the converged result (the float64 midpoint sums at 0.125 and 0.0625 km/s,
Richardson-extrapolated) the new default agrees to rms ΔF 2e-9 in float64 and 4e-7 in float32 (Lyα; Si III 6e-8), while
the old default at its finest sampling, 0.125 km/s, differed from it by rms 7.7e-7 / max 9.6e-6 (Lyα; Si III max 2.7e-5,
its discretisation) in float64 and by rms 1.9e-6 / max 1.6e-5 from its own float64 in float32 (its rounding).

| against the converged result (64 TNG50-4 skewers) | Lyα rms / max ΔF | Si III rms / max ΔF |
|---|---|---|
| new default, float64 | 2.4e-9 / 1.8e-7 (both lines) | |
| new default, float32 (the package's precision) | 4.2e-7 / 4.4e-6 | 5.9e-8 / 7.1e-6 |
| old default (0.25 km/s), float32: what it computed | 3.9e-6 / 4.8e-5 | 7.3e-7 / 9.5e-5 |
| old default at 0.125 km/s, float64 (its discretisation) | 7.7e-7 / 9.6e-6 | 2.0e-7 / 2.7e-5 |
| old default at 0.125 km/s, float32 | 2.1e-6 / 2.1e-5 | 2.2e-7 / 3.6e-5 |
| old default at 0.125 km/s, float32 vs its own float64 (its rounding) | 1.9e-6 / 1.6e-5 | 1.3e-7 / 2.5e-5 |

The converged result is the float64 midpoint sum at 0.125 and 0.0625 km/s, Richardson-extrapolated. The spec's literal
reference, "the old default at 0.125 km/s", carries its own discretisation error (2.7e-5 at its worst Si III pixel) and,
in float32, its rounding (1.6e-5), so it cannot be matched to the target's 2e-5 by any code: the new default is compared
with the converged result, and so is the old default. Against the literal reference the new float32 default differs by
rms 8.6e-7 / max 1.5e-5 (Lyα) and 2.1e-7 / 2.8e-5 (Si III): the rms within the target's
1e-6, the Si III maximum above its 2e-5 by the reference's own error at that pixel.

**Options.** `profile_integration="midpoint"` (`core.compute_optical_depth`) evaluates every piece at its line centre;
`deposition="voronoi_segments"` (`core.cell_pieces`) keeps the old pieces cut at the dual segments of the sampling
points (curved paths always take them: §3). Both reproduce the old default.

### D3. A windowed engine with exact far wings

**What it computes.** The old sum evaluated every piece on every pixel. Most of those evaluations are far wings: the
Gaussian core of a contribution is negligible beyond a few Doppler widths. The engine (`core.tau_engine`) evaluates each
contribution exactly on a window of pixels around its line centre, |k − c| ≤ D, and adds the rest of its profile, the
Lorentz wing, analytically. Beyond the core the profile is Harris' asymptotic series; in the exact detuning
ν = −κ Δ′ (κ = 1/λ, Δ′ = c(1 − e^(−Δ/c))):

    A φ(ν) = w / Δ′² [1 + (3/2) b² / Δ′² + O(b⁴/Δ′⁴)],    w = A γ / (π κ²),   b = √2 σ / κ,

which is the same function of Δ for every contribution of a line up to the weights w and w b². So the far wings of all
the contributions of a skewer are one convolution: each contribution deposits four moments at its centre pixel c — w,
w δ, w (δ² + W²/12) and (3/2) w b² (δ the offset of its line centre from the pixel, W its extent) — and the deposits are
convolved, by FFT, with the kernels K, −K′, K″/2 and 1/Δ′⁴ (K = 1/Δ′²), set to zero within D_x pixels (the smallest
window of the line). Inside each window the kernel subtracts exactly what the FFT adds on its ring D_x < |k − c| ≤ D, so
the two parts never overlap: the result is the exact profile in the window and the asymptotic series beyond.

**Why truncation would not do.** Dropping the wings beyond a window misses the sum of the Lorentz wings of the whole
forest, (γ_v/π) Σ τ_int,i / Δ_i² ≈ 1.5e-3 / Δ_min [km/s]: ~1e-5 in τ everywhere for windows of ±150 km/s. That is an rms
ΔF of several 10⁻⁶, above the tolerance; the FFT costs ~1% of the engine.

**The window bound** (`wing_tolerance` ε, default 10⁻⁹, `compute_optical_depth`). At the first pixel outside the window,
at a distance Δ_e ≥ (D + 1) dv − |δ| − W/2 from every line centre of the piece, the far term omits at most a relative
3.75 (b/Δ_e)⁴ + 15 (b s/Δ_e²)² + 4 (s/Δ_e)³ + 5 (s/Δ_e)⁴ of the wing (s = |δ| + W/2) and the Gaussian core,
τ₀ e^(−(Δ_e/b)²). D is the smallest level of 4, 8, ..., 8192 pixels that brings w/Δ_e² × (relative error) + τ₀ e^(−Δ_e²/b²)
below ε; beyond it the omitted terms fall as Δ⁻⁶. A typical Lyα crossing (τ₀ ~ 1) takes D = 128–256 pixels at
1 km/s, a Si III one 4–16; a damped absorber whose window would exceed half the grid takes every pixel, with no far
term. With ε = 10⁻⁹ the windows and far wings reproduce the dense sum to 4e-8 in τ (float64,
`tests/test_optical_depth.py`). `return_info` reports the windows (`engine`: the levels used, D_x, the full-grid
contributions).

**Periodicity.** A `velocity_period` equal to the span of the grid (N_v dv, the periodic spectrum of a box) wraps the
window indices and makes the far convolution circular. Without a period the convolution is linear (zero-padded over half
a grid beyond each end; line centres farther off the grid take the whole grid). Any other period takes every pixel for
every contribution with the nearest image of each detuning (exact; the image boundary half a period from each line
centre does not fall on the pixel offsets of one shared kernel).

**On the CPU,** XLA's scatter-add is serial (5–7 ns per update, and it absorbs the evaluation it consumes), so the
kernels return their windows and the host adds them with a numba loop parallel over skewers (each thread owns its
skewers' rows). On a GPU the device scatter-adds (atomics). Small problems (N_contributions × N_v ≤ 2e7) take every
pixel: the same exact result with fewer kernels to compile.

**Unified with the per-cell schemes.** fake_spectra's early stop (`tautail`) and pixel average (`pixel_average`) are the
group mode of the same engine (`tau_engine.per_cell_line_tau`): the pieces of a cell form one absorber on a window
escalated until fake_spectra's walk stops inside it. `core.per_cell` is gone.

### D1. One read of the snapshot: the streaming route

**What it does.** The old route selected the cells near each batch of 1,024 skewers with a k-d tree over the
sampling points, after reading the positions of every cell, and read the other datasets of the cells it kept: each
batch re-read the snapshot (17 passes at 128² skewers). The streaming route (`simulations.stream`) reads the snapshot
once, in file order, in blocks of 2 million rows on parallel threads. For each block it

1. reads the geometry (positions, masses, densities: 32 bytes per cell) whole, and finds the cells within reach
   R = 2.5 V^(1/3) of some skewer by index arithmetic: the skewers of an axis are points of the plane perpendicular to
   it, bucketed on a grid of the plane, and a cell at (x, z) looks only at the buckets within ±R (numba; no tree, no
   sampling points), marking as it goes the tiles of the skewers it reaches (`core.crossings`' `axis_tiles`: no list
   of (cell, skewer) pairs is written);
2. reads the other datasets (velocities, internal energy, electron and H I abundances, metals, star formation: 68 bytes
   per cell) for those rows only: one contiguous read where they touch more than half the pages of the block, an indexed
   gather through a memory map otherwise;
3. computes the gas physics of those cells only, once per physics configuration (the default and the matched one share
   the pass), with fused loops (`simulations.host_physics`: the formulas of `gas_physics`, the same float32 values as
   `gas_to_cells`, numba without the GIL; the CLOUDY interpolation stays SciPy's), and keeps a compact record per needed cell
   (position, size and the peculiar velocity along the skewers' axis: 32 bytes; n and T of each species: 16 bytes per
   configuration for Lyα + Si III; the snapshot id, 8 bytes, only with `keep_ids=True`) with the tiles that need it
   (4 bytes per pair).

The skewers are then processed in **tiles** of about 1,024 neighbouring skewers (squares of the skewers' plane): the
store hands each tile its cells (a counting sort of the (cell, tile) pairs of the pass, done in place as the blocks
are copied into the store), and the host builds the crossings and contributions of the next tiles (`stream.
PREP_WORKERS` threads: 3 with the engine on the CPU, 4 on a GPU) while the engine sums tile k; the contributions read
the cells that the skewers cross only, not every candidate of the tile.

**Why it is faster.** The pass costs one read of the snapshot. TNG50-2 holds 1.2e9 cells (~120 GB of the datasets
needed); the NVMe disk reads ~2.5 GB/s cold, so ~50 s is the floor of any code that reads it. From 32² skewers up the cells within reach are spread over nearly every page of
every file, so the pass reads nearly everything and its cost no longer grows with N; below that, the rest is gathered
row by row and the pass reads less. The gas physics runs on the needed cells only: 23% of TNG50-2 at 128² skewers. Written as NumPy expressions it
writes a temporary array per operation, and many threads converting blocks at once were limited by that memory traffic
and the interpreter: 2.6× on 8 threads, nothing beyond (≈100 ns per cell for both configurations, ≥80 s of the 128²
pass). The fused loops take 30 ns per cell on 8 threads (8 s at 128²), so the pass is again bound by the disk.

| TNG50-2, cold page cache | old route | streaming route |
|---|---|---|
| 32² skewers, default CPU | 328 s (2 batches) | 59–63 s (pass ~52 s) |
| 128² skewers, default CPU | 3,015 s (17 batches) | 130 s (pass 74 s, shared with the matched physics) |

**Options.** `simulations.snapshot_optical_depth(..., strategy=)`: "stream" for axis-aligned straight skewers,
"gather" (the k-d tree selection followed by `core.compute_optical_depth`) for any path, "auto" (default) takes the
first when it applies. `tile_size` sets the skewers per tile (the memory of one tile against the fixed cost per tile; a tile never holds
more, also when the skewers are clustered in part of the box), `threads` the threads of the pass.


### D4. The matched mode on the same route

**What it computes.** The matched mode reproduces fake_spectra's own calculation: every cell is a sphere of radius
h = V^(1/3) touching the line along a chord of half length z = √(h² − r²), sampled at N + 1 points by the trapezoid
rule (N = `absorber_ngrid`: max(8, ⌈2 v_high/b⌉) doubled for the top hat, at most 256, so 16 to 256), in
fake_spectra's frame (the linear Hubble flow, its constants, its density conversion), and each cell is one absorber
whose walk over the pixels stops at the first pixel below `tautail` on each side (10⁻⁷, 10⁻¹⁰ for the metal lines),
with the trapezoid over each pixel for cells narrower than two pixels (`pixel_average`). That is fake_spectra bee01c8
(its pull request 77); `"matched_v0"` keeps 2aebe44, before it: 7 interior points per chord of weight 1/8 (7/8 of the
column, fixed in bee01c8), `tautail` 10⁻⁷ for every line, and the masses A m_p. The mode keeps all of it; what changed
is how it is computed.

- **The chords** come from the same candidate pairs as the crossings (`core.crossings.straight_chords`, reach h: the
  spheres that touch the line), in the same pass and tiles as the default (`simulations.stream`: the matched physics is
  the second configuration of the pass), with fake_spectra's periodic image (the one nearest the middle of the path).
- **One contribution per chord**: its points are equally spaced in line centre (the chord is straight and the flow
  linear), so a chord is its middle line centre, its spacing, its N (`LineContributions.ngrid`) and its total
  amplitude, and the kernel generates the points (`LineContributions.spacing`): the host prepares 17 to 257 times fewer
  rows (matched_v0: 7). Chords of similar N share a kernel of 2^m + 1 points (17, 33, …, 257), the extra points of
  weight zero.
- **The walk on a window** (`tau_engine.per_cell_line_tau`): each cell is evaluated on a window of pixels around its
  centre pixel sized from its peak and its damping wing (where τ₀ a / (√π u²) falls below `tautail`), the walk is a
  min / max reduction over the window (the first pixel below `tautail` each way), and a cell whose walk reaches the
  edge of its window is done again with the next window (4 … 32,768 pixels): the result is the full-grid walk's.
- **Core and wing**: beyond 10 Doppler widths from its extreme points every point of a cell is in its Lorentz wing, so
  there the cell is evaluated once per pixel from four moments of its points (the series of D3) instead of once per
  point; the core, 32–256 pixels, is evaluated point by point. With 8 Doppler widths instead of 10 the agreement with
  fake_spectra (2aebe44) degrades (Lyα rms 7.7e-7), with 10 it is unchanged.
- **On the CPU** the windows are added on the host in parallel over skewers (as in D3).

| matched_v0 (fake_spectra 2aebe44), CPU | τ per TNG50-2 skewer |
|---|---|
| old (dense per-cell walk, 7 pieces per chord) | 126 ms |
| windows, reductions, compact chords, core/wing, one CPU device | 8.8 ms |
| the same on two CPU devices (§5) | 6.3 ms |

**The two versions.** The matched mode of bee01c8 generates more points per chord: on TNG50-4 at z = 3 every Lyα
chord gets the minimum, N = 16 (17 points, against 7), and Si III, with a thermal width √28 times smaller, 16 to 76
(on a tile of notebook 09).
Measured in one run on the same store (`tiles_optical_depth`, Lyα and Si III, 32² skewers along y, 1 km/s pixels, one
CPU device, after compilation):

| τ per skewer, one CPU device | matched_v0 (2aebe44) | matched (bee01c8) |
|---|---|---|
| TNG50-4 | 4.9 ms | 9.2 ms |
| TNG50-2 | 13.0 ms | 21.7 ms |

so bee01c8's quadrature costs 1.7–1.9 times 2aebe44's. (The 13.0 ms of matched_v0 here against the 8.8 ms of the table
above: another run, other skewers and tiles; compare within a table.)

**Accuracy.** matched_v0 against fake_spectra (ff5844d, the base of PR 77, whose options are 2aebe44's) on 64 TNG50-4
skewers: Lyα rms ΔF 1.3e-7 (old 2.5e-7), max 3.9e-6; Si III rms 5e-9. Over every skewer of the timing runs above: Lyα
rms ΔF 6.7e-8 (16 skewers) to 1.9e-7 (16,384 and 65,536 TNG50-2 skewers; 2.0e-7 on TNG50-4 and -3), Si III 6e-9 to
3.3e-8, within the 3e-7 of the target. The largest single-pixel difference is 1.3e-4 (Lyα, 65,536 skewers). matched
against fake_spectra bee01c8, on the 16 TNG50-4 skewers of SkewerJAX-fake_spectra's `tests/check.py` (3 km/s pixels):
Lyα rms ΔF 1.1e-7 (max 4.0e-6), Si III 1.0e-8 (max 7.0e-7); matched_v0 against ff5844d on the same: 1.5e-7 (max
3.9e-6) and 1.0e-8. The larger runs have not been redone with bee01c8.


### D5. Fixed costs and few skewers

With few skewers the cost is the pass, which reads the geometry of every cell (32 bytes per cell: 38 GB for TNG50-2)
to find the cells within reach, and then the other datasets of a few rows only (gathered page by page).

| TNG50-2, default CPU, cold | old route | stream | gather (k-d tree) |
|---|---|---|---|
| 4² = 16 skewers | 28.5 s | 26.5 s | 27.5 s |
| 16² = 256 skewers | — | 62.7 s | 65.3 s |
| 32² = 1,024 skewers | 328 s | 59–63 s | — |

Three things keep the fixed cost low.

- **One pass**, as for many skewers (§D1). From about 16² skewers on, the rows needed touch most pages, and the pass reads
  nearly everything: 60 s cold is then the price of reading TNG50-2 once, whatever N.
- **Few compilations.** Every kernel has fixed shapes: the rows of a tile are padded to a power of two, the chunks of
  contributions have fixed sizes, and the far-wing domain is fixed per grid. The kernels compile once per process and
  window level, about 6 s for the default entry and 31 s for all three entries on both devices (timed apart from the
  run). Problems below 2e7 contributions × pixels take every pixel for every
  contribution: the same exact result from far fewer kernels.
- **No persistent caches by default.** Nothing is kept on disk between runs: no compiled kernels (numba without
  `cache=True`, no JAX compilation cache) and no snapshot data. A cold run is a first run. The JAX kernels can be kept
  in a folder (`skewerjax.config.configure_parallel(..., compilation_cache=folder)`, opt-in): on TNG50-4 (64² skewers)
  the first tiles of a process then take 5.9 s instead of 17.5 s on the GPU (1.6 s once compiled), 10.4 s instead of
  12.2 s on the CPU, where numba's compilation (not cached) is most of the rest; the tau is the same.

`strategy="auto"` takes the streaming route for axis-aligned skewers at any N: it is never slower than the gather route
in these measurements.


## 3. The routes

Every route ends in the same engine (`core.tau_engine`); they differ in how the gas reaches it.

| source | pieces | engine | when |
|---|---|---|---|
| snapshot, axis-aligned skewers (`simulations.snapshot_optical_depth`, `strategy="auto"` → "stream") | crossings (default) or chords (matched), per tile | windowed (default), per-cell (`tautail`, `pixel_average`) | many skewers; any grid of box-crossing skewers |
| snapshot, any other paths (`strategy="gather"`) | k-d tree selection, then as below | as below | straight paths in any direction, curved paths, light cones |
| `SkewerBundle` + `Cells`, straight paths (`core.compute_optical_depth`) | crossings (`core.crossings`) | windowed | notebooks, toy boxes, small samples |
| `SkewerBundle` + `Cells`, curved paths | the dual-segment pieces of the sampling points (`deposition="voronoi"` falls back to them; the crossings of a curved path are not straight-line envelopes) | windowed, integrated profile over each piece | light cones, curved paths |
| `Pieces` (`core.cell_pieces`, any deposition) | as given | windowed (uniform grid, concrete arrays) | custom depositions |
| under `jax.jit`, `per_piece=True`, non-uniform grid | as given | dense sum (every piece on every pixel, integrated profile) | differentiation, diagnostics |

The streaming route takes straight skewers along one axis of the box (the reach test is index arithmetic on the plane
perpendicular to it); `choose_strategy` sends everything else to the gather route, whose selection is the k-d tree of
the sampling points (`select_cells_near_paths`), unchanged. Curved skewers keep the general path: the sampled
dual-segment pieces (`voronoi_segments`), now summed by the windowed engine with the integrated profile over each
piece, so their accuracy no longer depends on the sampling as much as before (§D2) and their cost no longer scales with
N_pieces × N_v (§D3).


## 5. CPU and GPU

The host does the same work for every device: the pass, the crossings or chords, the contributions. Only the sum on
the pixels runs on the device, and its two forms differ.

- **CPU.** XLA's scatter-add on the CPU is serial, so the kernels return each contribution's window and the host adds
  the windows into the spectra with a numba loop that is parallel over skewers. XLA runs one computation at a time per
  device, on part of its thread pool. Exposing the CPU as two devices (`skewerjax.config.configure_devices`, default 2)
  lets the engine deal its chunks to both, so two kernels overlap and the cores stay busy. Matched-mode τ of 1,024
  TNG50-2 skewers takes 8.6 s on one device and 5.9 s on two (12.6 cores busy on average with one), with no gain
  beyond two. The default engine takes the same time on one or two devices and is slower on four.
- **GPU.** The kernels scatter-add on the device (atomics), and the spectra stay there until the tile ends. The host
  prepares the next tiles while the GPU sums the current one; the GPU's τ stage still includes the engine's host side
  (§7). The
  peak device memory is 1.3 GB at 128² TNG50-2 skewers (one tile of 1,024 skewers × 3,961 pixels × 2 lines, and the
  chunks in flight) and 2.4 GB at 256² (the far-wing convolution of the larger tiles).
- **One process per GPU.** Importing SkewerJAX starts JAX (exojax runs JAX code at import), and JAX on a GPU reserves
  75% of its memory at start unless `XLA_PYTHON_CLIENT_PREALLOCATE=false` is set. A second process on the same GPU,
  even one that computes nothing, then leaves the first ~1.4 GB of a 12 GB card (enough for the 256² point to run out
  of GPU memory). A process that only launches or coordinates runs should therefore run JAX on the CPU
  (`JAX_PLATFORMS=cpu`).
- **Agreement.** The GPU's scatter-add (atomics) adds in no fixed order, so a GPU run is not bit-reproducible: the same
  code twice on 64² TNG50-4 skewers differs by max |ΔF| 5.3e-6 (rms 1.3e-8, Lyα). The CPU's sum has a fixed order and
  is bit-reproducible. The two devices add in different orders. Over all 16,384 skewers at 128², GPU vs CPU differs by rms
  ΔF 4.1e-7 (Lyα) and 6e-9 (Si III), within the 2e-6 of the target; the largest single-pixel difference is 2e-4 (Lyα)
  and 3e-6 (Si III). Over all 65,536 skewers at 256²: rms 7.6e-7 and 1e-8, largest single-pixel difference 7.3e-4
  (Lyα) and 1.7e-5 (Si III).

### Several processes: the four settings

One switch, `skewerjax.config.configure_parallel(setting)`, called before JAX starts (or `$SKEWERJAX_PARALLEL`), sets the
devices, the threads and the distribution; the pipelines take it as their `parallel=` default (`simulations.stream.
snapshot_optical_depth`, `stream_optical_depth`), and the production script has `--parallel`:

| setting | where the steps run | how to run |
|---|---|---|
| `"auto"` (default) / `"cpu"`: one CPU node | the pass on threads over the blocks (numba without the GIL, SciPy's interpolation); the tiles: 3 host threads (`stream.PREP_WORKERS`) prepare the crossings or chords and the contributions, the engine runs in XLA on 2 CPU devices and its windows are added by a numba loop parallel over skewers | `python script.py` |
| `"gpu"`: one GPU node | the pass and the tiles' preparation on the host as above (4 preparing threads); the engine on the GPU (several GPUs of one node: `devices=config.devices("gpu")`, the chunks dealt to them) | `python script.py` |
| `"mpi-cpu"`: several CPU nodes | one MPI rank per node (or per socket), threads within it (the node's cores divided by its ranks: the pass's, numba's and XLA's) | `srun -N 4 --ntasks-per-node=1 --cpus-per-task=32 python script.py` |
| `"mpi-gpu"`: several GPU nodes | one rank per GPU, which sees only its GPU (`CUDA_VISIBLE_DEVICES` from its local rank) and its share of the cores | `srun -N 2 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=8 python script.py` |

```python
from skewerjax import config

config.configure_parallel("mpi-gpu", compilation_cache="/scratch/jax_cache")  # before anything imports JAX
from skewerjax.simulations import stream

tau = stream.snapshot_optical_depth(reader, bundle, v, lines)  # rank 0: the whole tau; the other ranks: None
```

Production runs (SkewerJAX-convergence): `python scripts/run_production.py --run NAME ... --device gpu --parallel mpi-gpu
--ranks 8 --mpi-launch srun` inside a SLURM allocation (`#SBATCH -N 2 --ntasks-per-node=4 --gpus-per-task=1
--cpus-per-task=8`): the launcher starts every run's ranks with `--mpi-launch` (default `mpirun -n <ranks>`); rank 0
writes the dataset, the others compute their tiles. The MPI settings need the optional extra `mpi` (mpi4py and an MPI
library: `environment.yml` installs conda-forge's openmpi; on a cluster, mpi4py built against the cluster's MPI).

**How the work is split** (`simulations.distributed`). The tiles of skewers are dealt to the ranks in contiguous ranges
(strips of the skewers' plane). A tile needs the cells within reach of its skewers and nothing else (its crossings are
the lower envelopes of those candidates, its chords and contributions follow from them): the ghost layer of a rank is
the reach around its strip, exact by construction, and no sum over ranks is needed. The blocks of the snapshot are dealt
to the ranks in turn, so the job reads every byte once; each rank tests its blocks against every skewer, reads the other
datasets of the rows within reach, computes their gas physics, and sends each needed cell to the ranks owning a tile
that needs it (one all-to-all of the compact records). Each rank's store is in the order of the snapshot ids, as the
one-process store, so the tau of every tile is the one-process tau: bit-identical on the CPU with 1, 2 and 4 ranks
(`tests/test_parallel.py`). The gather route gives each rank a contiguous share of the skewers and its own selection:
equal to rounding (max |ΔF| 1.5e-7 in float32 with 4 ranks). Rank 0 receives the whole tau. JAX's multi-process mode
and mpi4jax are not used: the exchange is host data and the tiles are independent, so no device collective is involved.

**Measured on this machine** (one node: 32 cores, one RTX 3060; TNG50-4, warm page cache):

| | |
|---|---|
| the pass (128² skewers) on 1, 2, 4, 8, 16, 32 threads | 11.2, 6.1, 4.1, 3.3, 2.9, 2.9 s: memory and disk bound beyond ~8 threads |
| stream, 128², 16 tiles, CPU: 1, 2, 4 MPI ranks on the one node | 33.2, 30.2, 31.7 s: one process already uses the 32 cores |
| stream, 128², GPU: 1 rank; 2 ranks sharing the one GPU | 16.3 s; 27.4 s (sharing a GPU only imitates two GPUs, for correctness) |
| production run, 32², CPU: one process; 4 ranks | 11 s, peak 4.0 GB; 13 s, peak 1.8 GB per rank: the same stored tau |

On one node MPI only divides the same cores, so it does not speed the run up; across nodes each rank adds its node's
cores (or GPUs) and disks to the tiles and to the read. *Extrapolation, not measured here:* with N nodes the tiles take
about 1/N of the time (they are independent and balanced), the pass about 1/N when the file system serves N readers at
full speed, plus the exchange of ~56-72 bytes per needed cell, the ids included (cells near the strips' edges go to two
ranks).


## 7. Limits and ideas

- **TNG50-4, matched mode.** On the smallest box the matched engine's τ (2.4 ms per skewer, 39 s at 128²; matched_v0,
  fake_spectra 2aebe44) dominates the matched entry (42.4 s, against 25.3 s for the default CPU entry). The targets of this work are for TNG50-2.
- **The pass is bound by the disk.** Cold, TNG50-2 reads at 2.5 GB/s: ~50 s for every page, which the pass reaches from
  ~256 skewers on. Below that it reads the geometry of every cell (38 GB) and the other datasets of a few rows; a
  spatially sorted snapshot, or an index of the cells by region, would read less.
- **Memory grows with the cells within reach.** The store holds 32 bytes per needed cell, 16 per physics
  configuration (Lyα + Si III) and 4 per (cell, tile) pair (it held 48, 16 and 8 until 2026-11: the full velocity
  vector and the ids, int64 pairs). With one configuration (H I): TNG50-2 at 256² 30.6 GB (was 44.5), at 512² 44.3 GB
  (was 64.6; 83% of the cells); the run's peak 38-39 and 53 GB (was 60 and 87). The peak no longer comes from the
  temporaries: the pass's reach test kept 32 bytes per (cell, skewer) pair on each of its 32 threads (30-39 GB on
  TNG50-3 and TNG50-4 at 512², whose large cells reach tens of skewers each: out of memory at 1024²), and the
  assembly sorted the (cell, tile) pairs with 28 bytes per pair beside the store (20 GB at 512²). float32 positions
  relative to the tile (12 bytes per cell less) would change the crossings beyond rounding; tiles processed as they
  complete would lower it further.
- **The GPU entry and the host.** On a GPU the engine's own host side (the window plan, the dispatch of the chunks) was
  half of its time per tile (TNG50-4, 1,024 skewers: 0.28 s, of which the window levels 0.11 s and the transfers of ~10
  arrays per chunk 0.1 s). The window levels are now one numba loop (0.079 → 0.002 s for Lyα, the same levels) and each
  chunk is one float and one integer transfer: the GPU's τ of 64² TNG50-4 skewers takes 0.8 s instead of 1.4 s (matched:
  3.4 s instead of 3.8 s). On TNG50-4 the tiles' preparation (crossings 0.14 s, contributions 0.07 s per tile) is below
  the engine's time. On TNG50-2 it is not: a tile holds 4-17 M candidate cells (512² to 128²) and its preparation took
  3-4 s, against 0.6 s of GPU engine, so the GPU waited for three host threads. Building the contributions from the
  crossed cells only (about 1.3 M per tile) and a fourth thread on a GPU (`stream.PREP_WORKERS`) shorten the tiles of
  256² from 78-85 s to 60 s; more threads add memory (~1 GB per tile in preparation) without speed, the GPU's own
  dispatch on the host being then the limit.
- **The matched mode** keeps fake_spectra's per-cell walk (`tautail`), which costs 6.3 ms per skewer, 1.7× the default
  engine (matched_v0, fake_spectra 2aebe44's 7 points per chord; bee01c8's 17 to 257 points cost 1.7–1.9 times more,
  D4); it exists to reproduce fake_spectra, not to be fast.
- **The accuracy target's literal reference.** Against the earlier default at 0.125 km/s in float64, the new default
  meets the rms (8.6e-7 ≤ 1e-6) but not the maximum for Si III (2.8e-5 > 2e-5): that reference is itself 2.7e-5 from the
  converged result at that pixel (§D2), so the comparison with the converged result is the meaningful one (rms 4.2e-7,
  max 4.4e-6 in float32).
