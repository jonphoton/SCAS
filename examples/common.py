#!/usr/bin/env python3
"""Shared setup for the SCAS examples.

Everything the examples need in one place: the cavity-array build, the
measured form-error screens, the AR coating stacks, and a one-line solve.
Each example script imports from here so the physics stays in view and the
bookkeeping does not.

The cavity array
----------------
A planar mirror, an aspheric singlet, a tube lens, a microlens array, and a
second planar mirror::

    M1(planar) --d1-- [S2 asphere S1] --d_tele-- [tube] --d_relay--
                                    [lenslet] --d_micro-- M2(planar)

In the code this is "telescope mode" with the asphere FLIPPED, so S2 faces
M1 and the asphere sits in the catseye arm carrying the ~1 um waist on M1.
Each lenslet of the array sees the same geometry, so one cell is solved and
the cell pitch enters only as an aperture; `ap_micro` is that cell radius.

  * asphere  AFL12-18 (src/AFL12-18.zmx), the original asphericon
    singlet: R1 5.347 mm, k -0.695, six even aspheric terms, spherical
    back R2 -18 mm, ct 7.5 mm, clear aperture 11.25 mm, fused silica at
    780 nm. Used in air -- there is nothing between the lens and the
    focus, and it was not designed for there to be.
  * tube     LA4579 (src/LA4579.zmx): f = 304.2 mm plano-convex fused silica.
  * lenslet  f_u = 4.8 mm at beta = d_micro / f_u = 0.5. beta < 1 detunes the
    lenslet-M2 catseye away from a perfect retroreflector, which is what
    lifts the round-trip mode degeneracy and makes the eigenmode isolated.
  * d1 is solved for the CENTRE of the stability window, so eps = 0 is a
    centred cavity and the usable range is roughly eps = -5..+5 um.

Form error
----------
`data/asphere_S{1,2}_height_error.csv` are measured height maps of this
asphere's two surfaces: (x_mm, y_mm, height_error_nm) on a regular
12-15 um grid over r <= 5.4 mm. One pass through the lens imprints

    phi(x, y) = 2 pi (n - 1) [h_S1(x, y) + h_S2(trace(x, y))] / lambda

with S2 pulled into S1 coordinates by the thick-lens ray trace, and the
asphere is crossed twice per round trip, so the screen enters the round-trip
operator as `F C F`.

A phase screen is unitary, so form error is not by itself a loss: in a
cavity with no apertures an aberrated mode is still an eigenmode and costs
no power. It becomes loss only by scattering light into angles the cavity
then throws away -- past the asphere rim, past the TIR cut on the backward
pass through the thick lens, or out of the lenslet cell. Every finesse here
is therefore reported with the aperture set that produced it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))

import catseye_fox_li as cfl                                   # noqa: E402
import hg2d_modal as hm                                        # noqa: E402
from zemax_parser import parse_zmx                             # noqa: E402

WL = cfl.wavelength                     # mm
WL_NM = WL * 1e6

S1_CSV = os.path.join(ROOT, 'data', 'asphere_S1_height_error.csv')
S2_CSV = os.path.join(ROOT, 'data', 'asphere_S2_height_error.csv')
COATING_JSON = os.path.join(ROOT, 'src', 'default_AR_coating.json')

# One cell of the microlens array. 150.6 um pitch is the cell that matches
# this build's magnification; the radius is what the solver needs.
AP_MICRO_DEFAULT = 0.1506 / 2.0         # mm

IMAGES = os.path.join(ROOT, 'images')


# ----------------------------------------------------------------- geometry
def config(f_u=4.8, beta=0.5, tube_zmx=None):
    """The cavity-array build, recomputed from the lens prescriptions.

    Returns a dict of the distances and apertures that `geometry()` needs.
    Nothing here is hand-entered: d_tele is the sum of the two front focal
    distances, d_relay is the tube lens's back focal distance, and d1 comes
    from solving trace(M_round_trip) = 0 for the centre of the stability
    window.
    """
    tube_zmx = tube_zmx or os.path.join(ROOT, 'src', 'LA4579.zmx')
    tube = parse_zmx(tube_zmx, wavelength_mm=WL)
    R2t = tube['R2'] if np.isfinite(tube['R2']) else 1e30
    M_t = cfl.thick_lens_abcd(tube['n_glass'], tube['R1'], R2t, tube['ct'])

    FFD_tube = -M_t[1, 1] / M_t[1, 0]
    FFD_asph = -cfl.M_fwd_lens[1, 1] / cfl.M_fwd_lens[1, 0]
    d_tele = FFD_asph + FFD_tube            # asphere S1 -> tube
    d_relay = tube['BFD']                   # tube -> lenslet
    d_micro = beta * f_u                    # lenslet -> M2

    # Centre of the stability window. With the telescope arm fixed,
    #   M_rt = M_tele_RT @ (P + 2 d1 Q),  trace = t0 + 2 d1 t1,
    # so d1 = -t0 / (2 t1) puts the half-trace at zero.
    M_micro = cfl._thin_lens_abcd(f_u)
    M_half = (cfl.mat_free(d_micro) @ M_micro @ cfl.mat_free(d_relay)
              @ M_t @ cfl.mat_free(d_tele))
    M_tele_RT = cfl._abcd_bwd(M_half) @ M_half
    M_bwd_a = cfl._abcd_bwd(cfl.M_fwd_lens)
    P = M_bwd_a @ cfl.M_fwd_lens
    Q = M_bwd_a @ np.array([[0.0, 1.0], [0.0, 0.0]]) @ cfl.M_fwd_lens
    t0 = np.trace(M_tele_RT @ P)
    t1 = np.trace(M_tele_RT @ Q)
    d1_center = -t0 / (2.0 * t1)

    return dict(M_fwd_tube=M_t, d_tele=d_tele, d_relay=d_relay,
                f_micro=f_u, d_micro=d_micro, beta=beta,
                L_cavity=d1_center + cfl.ct / 2.0,
                ap_tube=tube['clear_ap'] / 2.0,
                f_tube=-1.0 / M_t[1, 0], tube_name=tube['name'],
                f_asph=cfl.f_eff, ap_asph=cfl.aperture_radius)


def geometry(cfg, eps=0.0, ap_micro=AP_MICRO_DEFAULT, ap_asph=None,
             use_tube_ap=True, delta_micro=0.0):
    """Geometry dict for `modal_round_trip_2d`, or None if unstable.

    `eps` (mm) is the defocus of the asphere from the centred position.
    Both the tube clear aperture and the lenslet cell are mapped back to
    the S1 reference plane by beam-width ratio inside the solver, which then
    keeps whichever is tightest; `ap_asph` can additionally override the
    asphere's own rim.
    """
    g = cfl.hg2d_telescope_geometry(
        eps, cfg['L_cavity'],
        M_fwd_relay=cfg['M_fwd_tube'], d_tele=cfg['d_tele'],
        d_relay=cfg['d_relay'], f_micro=cfg['f_micro'],
        d_micro=cfg['d_micro'], delta_micro=delta_micro,
        ap_relay=(cfg['ap_tube'] if use_tube_ap else None),
        ap_micro=ap_micro, use_telescope=True, eps_target='asphere')
    if g is None:
        return None
    if ap_asph is not None:
        g['aperture_radius'] = min(g['aperture_radius'], ap_asph)
    return g


def simple_geometry(eps=0.0, L_cavity=10000.0, aperture_radius=None):
    """The plain two-mirror catseye: M1 -- d1 -- [S1 asphere S2] -- M2."""
    g = cfl.hg2d_telescope_geometry(eps, L_cavity, use_telescope=False)
    if g is not None and aperture_radius is not None:
        g['aperture_radius'] = min(g['aperture_radius'], aperture_radius)
    return g


# ----------------------------------------------------------------- coatings
def coating_tables(method='IBS', path=None):
    """Load the AR stack for both surfaces.

    `method` is the deposition process and it changes the physics, not just
    the bookkeeping: ALD is conformal, so every layer keeps its design
    thickness everywhere, while IBS is directional, so the layer thickness
    falls as cos(surface tilt). On an asphere that reaches >30 deg of tilt
    at the rim, IBS therefore detunes the stack towards the edge.
    """
    path = path or COATING_JSON
    s1 = hm.load_coating_stack(path)
    s2 = hm.load_coating_stack(path)
    s1['method'] = method
    s2['method'] = method
    return {'S1': s1, 'S2': s2}


# --------------------------------------------------------------- form error
_MAP_CACHE = {}
_PHASE_CACHE = {}


def load_map(path):
    """(height map on its own regular grid, grid coords, support radius).

    The CSV is a rectangular lattice sampled over a disk. Corners outside
    the measured disk are set to zero, which is the right screen value
    where the surface was never measured.
    """
    if path in _MAP_CACHE:
        return _MAP_CACHE[path]
    from scipy.interpolate import RegularGridInterpolator
    d = np.genfromtxt(path, delimiter=',', skip_header=1)
    x, y, h = d[:, 0], d[:, 1], d[:, 2]
    xu, yu = np.unique(x), np.unique(y)
    H = np.zeros((len(xu), len(yu)))
    H[np.searchsorted(xu, x), np.searchsorted(yu, y)] = h
    r_sup = float(np.hypot(x, y).max())
    # resample onto one square grid so the interpolator is isotropic
    lo, hi = min(xu.min(), yu.min()), max(xu.max(), yu.max())
    n = max(len(xu), len(yu))
    xs = np.linspace(lo, hi, n)
    itp = RegularGridInterpolator((xu, yu), H, method='linear',
                                  bounds_error=False, fill_value=0.0)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    Hs = itp(np.column_stack([X.ravel(), Y.ravel()])).reshape(n, n)
    Hs[np.hypot(X, Y) > r_sup] = 0.0
    _MAP_CACHE[path] = (Hs, xs, r_sup)
    return _MAP_CACHE[path]


def band_filter(H, xs, f_lo, f_hi, r_sup):
    """Keep only spatial frequencies f_lo <= |f| < f_hi, in cycles/mm.

    The map is zero outside the measured disk, so its FFT carries a rim step
    that leaks broadband. That leak does not reach the answer: the rim sits
    at r = 5.4 mm = 2.5 w_S1, where the mode intensity is ~4e-6 of peak. The
    disk mask is reapplied after filtering so no band can put signal where
    nothing was measured.
    """
    n = len(xs)
    f = np.fft.fftfreq(n, xs[1] - xs[0])
    FR = np.hypot(*np.meshgrid(f, f, indexing='ij'))
    out = np.fft.ifft2(np.fft.fft2(H) * ((FR >= f_lo) & (FR < f_hi))).real
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    out[np.hypot(X, Y) > r_sup] = 0.0
    return out


def map_stats(path, band=None):
    """RMS / peak-valley of a measured map, over the measured disk."""
    H, xs, r_sup = load_map(path)
    if band is not None:
        H = band_filter(H, xs, band[0], band[1], r_sup)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    z = H[np.hypot(X, Y) <= r_sup]
    return dict(rms_nm=float(z.std()), pv_nm=float(np.ptp(z)),
                r_support_mm=r_sup, n_grid=len(xs),
                dx_um=float((xs[1] - xs[0]) * 1e3),
                rms_waves_1pass=float((cfl.n_glass - 1.0) * z.std() / WL_NM))


def screen_phase(xs, gain=1.0, use_S1=True, use_S2=True, band=None,
                 n_lens=None):
    """Single-pass phase (rad) of the measured form error, on xs x xs.

    S2's map is pulled into S1 coordinates by the thick-lens ray trace
    (same azimuth, r_S2 = trace(r_S1)). Cached on the grid and the surface
    selection, because the same screen is re-projected for every N_max in a
    convergence sweep and the S2 trace over a ~1200^2 grid is the slowest
    step in the build; `gain` is applied after the cache since it only
    scales the result.
    """
    from scipy.interpolate import RegularGridInterpolator
    n_lens = cfl.n_glass if n_lens is None else n_lens
    key = (xs[0], xs[-1], len(xs), use_S1, use_S2, n_lens, band)
    if key in _PHASE_CACHE:
        return gain * _PHASE_CACHE[key]

    X, Y = np.meshgrid(xs, xs, indexing='ij')
    h_nm = np.zeros_like(X)

    if use_S1:
        H, xg, r_sup = load_map(S1_CSV)
        if band is not None:
            H = band_filter(H, xg, band[0], band[1], r_sup)
        itp = RegularGridInterpolator((xg, xg), H, method='linear',
                                      bounds_error=False, fill_value=0.0)
        h_nm += itp(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)

    if use_S2:
        H2, xg2, r_sup2 = load_map(S2_CSV)
        if band is not None:
            H2 = band_filter(H2, xg2, band[0], band[1], r_sup2)
        itp2 = RegularGridInterpolator((xg2, xg2), H2, method='linear',
                                       bounds_error=False, fill_value=0.0)
        R = np.hypot(X, Y).ravel()
        az = np.arctan2(Y.ravel(), X.ravel())
        R2 = cfl.trace_S1_to_S2_vec(R)
        ok = np.isfinite(R2)
        pts = np.zeros((len(R), 2))
        pts[ok, 0] = R2[ok] * np.cos(az[ok])
        pts[ok, 1] = R2[ok] * np.sin(az[ok])
        v = np.zeros(len(R))
        v[ok] = itp2(pts[ok])
        h_nm += v.reshape(X.shape)

    phi = 2.0 * np.pi * (n_lens - 1.0) * h_nm / WL_NM
    _PHASE_CACHE[key] = phi
    return gain * phi


def _basis_on_grid(N_max, w, xs):
    """BW (N_max^2, n^2): HG modes times the sqrt of trapezoid weights."""
    psi = hm._build_hg_modes_1d(N_max, w, xs)
    n = len(xs)
    dx = xs[1] - xs[0]
    wx = np.full(n, dx)
    wx[0] = wx[-1] = 0.5 * dx
    sw = np.sqrt(np.outer(wx, wx).ravel())
    BW = np.empty((N_max * N_max, n * n))
    for nx in range(N_max):
        blk = (psi[nx, :, None] * psi[:, None, :]).reshape(N_max, n * n)
        BW[nx * N_max:(nx + 1) * N_max, :] = blk * sw
    return BW


def form_matrix(N_max, w_S1, n_quad=800, r_grid=5.4, **kw):
    """F = the measured phase screen projected into the HG basis at S1.

    `exp(i phi) - 1` vanishes outside the measured disk, so

        F = I + proj(exp(i phi) - 1)

    is the same integral as projecting `exp(i phi)` over the whole mode
    extent, but with every quadrature point spent where the screen actually
    lives. That matters: the map is sampled at 17 um, and a grid spanning
    the full +-14 mm mode extent would need thousands of points before its
    step dropped below that -- below which the mid and high spatial
    frequencies, which are exactly what scatters, are aliased away.
    """
    xs = np.linspace(-r_grid, r_grid, n_quad)
    BW = _basis_on_grid(N_max, w_S1, xs)
    phi = screen_phase(xs, **kw)
    dF = hm.build_operator_from_basis(BW, (np.exp(1j * phi) - 1.0).ravel())
    return np.eye(N_max * N_max) + dF


# ------------------------------------------------- the small-waist plane
def single_pass_wavefront(theta, w_S1, d_short, n=256, half=2.6):
    """Pupil wavefront for ONE crossing of the asphere, asphere -> M1.

    Returns (X, Y, amp, W_waves). Piston, tilt and defocus are removed --
    a cavity absorbs those for free and they are not aberration as far as
    the spot is concerned. `amp` is the mode's field amplitude on the
    pupil, masked where the ray trace fails.

    WHY ONE CROSSING IS THE RIGHT COUNT FOR THIS PLANE. The catseye arm
    asphere -> M1 -> asphere has ABCD A = -1: it inverts. So the two
    crossings that cancel each other are the one BEFORE M1 and the one
    AFTER it, and M1 sits between them. Light arriving at the small-waist
    plane has therefore crossed the asphere exactly once since the last
    cancellation, and carries a full single pass of coma. The cancellation
    only completes once the beam has left M1 and crossed back -- which is
    why the beam entering the telescope arm is clean while the focus is
    not. (The telescope arm does NOT invert: its round-trip A is ~0, a
    Fourier transform, so it cannot do the cancelling.)
    """
    xs = np.linspace(-half * w_S1, half * w_S1, n)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    opl, _, _, ok = cfl.trace_catseye_half_2d(
        X, Y, theta, d_short, cfl.curv2, cfl.n_glass, cfl.ct,
        cfl.curv1, cfl.k1, cfl.asph1)
    amp = np.exp(-(X ** 2 + Y ** 2) / w_S1 ** 2) * ok
    wt = amp ** 2
    A = np.column_stack([np.ones(X.size), X.ravel(), Y.ravel(),
                         (X ** 2 + Y ** 2).ravel()])
    sw = np.sqrt(wt.ravel())
    c, *_ = np.linalg.lstsq(A * sw[:, None],
                            np.nan_to_num(opl).ravel() * sw, rcond=None)
    W = (np.nan_to_num(opl).ravel() - A @ c).reshape(X.shape) / WL
    return X, Y, amp, W


def atom_plane_psf(theta, w_S1, d_short, n=256, half=2.6, pad=8):
    """The spot at the small-waist plane, from the single-pass wavefront.

    Ordinary Fourier optics: the asphere turns the pupil field into its
    transform at the focus, so the PSF is |FFT(amp * exp(i k W))|^2 and
    the Strehl is its peak against the same pupil with W = 0. The scale
    follows from the transform, position = lambda * f * nu, and is checked
    against the paraxial waist on the way out.

    This deliberately does NOT go through the modal solver. The exact
    catseye operator collapses asphere -> M1 -> asphere into one object,
    so the field at the midpoint never exists inside it and the mode it
    reports at M1 has the odd aberration already cancelled away. That
    number is right for the finesse and wrong for the focus.

    Returns a dict: strehl, image, extent_um, w_ideal_um, wfe, odd, even,
    skew (along the tilt axis, y).
    """
    X, Y, amp, W = single_pass_wavefront(theta, w_S1, d_short, n, half)
    wt = amp ** 2
    f = lambda a: np.sqrt(np.sum(wt * a ** 2) / max(np.sum(wt), 1e-300))

    # Zero-pad before transforming. Without it the focal plane lands at
    # about one pixel per 1/e^2 radius, and a Strehl is a PEAK measurement,
    # so it would be reading sampling noise rather than the spot.
    N = n * pad
    lo = (N - n) // 2

    def _psf(phase):
        u = np.zeros((N, N), dtype=complex)
        u[lo:lo + n, lo:lo + n] = amp * np.exp(1j * phase)
        return np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u)))) ** 2

    P = _psf(2.0 * np.pi * W)
    P0 = _psf(np.zeros_like(W))
    dx = X[1, 0] - X[0, 0]
    dpos = WL * cfl.f_eff / (N * dx)            # mm per pixel at the focus
    # crop to a few waists so the image is legible and the moments are local
    w_id = WL * cfl.f_eff / (np.pi * w_S1)
    keep = max(16, int(6.0 * w_id / dpos))
    c0 = N // 2
    sl = slice(c0 - keep, c0 + keep)
    P, P0 = P[sl, sl], P0[sl, sl]
    n = P.shape[0]
    idx = np.arange(n) - n // 2
    m = P / P.sum()
    my = m.sum(axis=0)                           # tilt is along y
    cy = (my * idx).sum()
    var = (my * (idx - cy) ** 2).sum()
    skew = (my * (idx - cy) ** 3).sum() / var ** 1.5 if var > 0 else 0.0
    return dict(strehl=float(P.max() / P0.max()),
                image=P / P.max(), ideal=P0 / P0.max(),
                extent_um=float(n / 2 * dpos * 1e3),
                w_ideal_um=float(WL * cfl.f_eff / (np.pi * w_S1) * 1e3),
                wfe=float(f(W)),
                odd=float(f(0.5 * (W - W[::-1, ::-1]))),
                even=float(f(0.5 * (W + W[::-1, ::-1]))),
                skew=float(skew))


# -------------------------------------------------------------------- solve
def solve(g, N_max=14, F=None, mode='weyl', coatings=None, verbose=False):
    """(eigenvalue, round-trip loss, finesse) of the dominant mode."""
    ev, _, _ = hm.modal_round_trip_2d(
        N_max, WL, g, form_error_matrix=F, exact_catseye=True,
        catseye_mode=mode, coating_tables=coatings, verbose=verbose)
    lam = ev[0]
    a = abs(lam)
    loss = max(1.0 - a * a, 0.0)
    return lam, loss, (np.pi * a / loss if loss > 0 else np.inf)


def solve_evec(g, N_max=14, F=None, mode='weyl', coatings=None):
    """(eigenvalue, loss, finesse, dominant eigenvector) of the round trip.

    In vector (coating) mode the operator acts on 2*N^2 amplitudes -- the
    two polarization blocks -- so the larger block is returned, which is the
    mode's dominant polarization.
    """
    ev, evec, _ = hm.modal_round_trip_2d(
        N_max, WL, g, form_error_matrix=F, exact_catseye=True,
        catseye_mode=mode, coating_tables=coatings, verbose=False)
    lam = ev[0]
    a = abs(lam)
    loss = max(1.0 - a * a, 0.0)
    v = evec[:, 0]
    n2 = N_max * N_max
    if len(v) == 2 * n2:
        vx, vy = v[:n2], v[n2:]
        v = vx if np.linalg.norm(vx) >= np.linalg.norm(vy) else vy
    return lam, loss, (np.pi * a / loss if loss > 0 else np.inf), v


def solve_fundamental(g, N_max=14, F=None, mode='weyl', coatings=None):
    """(loss, finesse, eigenvector, was_dominant) of the FUNDAMENTAL.

    `solve` returns the mode with the largest |lambda| -- the lowest-loss
    one -- which is normally the fundamental and occasionally is not. At a
    transverse-mode degeneracy the fundamental can be hit so much harder
    than some other family that it stops being the survivor, and tracking
    |lambda|_max then silently switches to a different mode and reports its
    loss instead.

    This picks the eigenvector with the largest overlap on the (0,0) HG
    mode and returns that one, plus a flag saying whether it also happened
    to be the dominant one. Use it whenever the answer wanted is "what
    happens to the mode I am trying to use".
    """
    ev, evec, _ = hm.modal_round_trip_2d(
        N_max, WL, g, form_error_matrix=F, exact_catseye=True,
        catseye_mode=mode, coating_tables=coatings, verbose=False)
    n2 = N_max * N_max
    # |c_00|^2 of each eigenvector; in vector mode the two polarization
    # blocks both carry a (0,0) amplitude, so add them.
    if evec.shape[0] == 2 * n2:
        c00 = np.abs(evec[0, :]) ** 2 + np.abs(evec[n2, :]) ** 2
    else:
        c00 = np.abs(evec[0, :]) ** 2
    i = int(np.argmax(c00))
    a = abs(ev[i])
    loss = max(1.0 - a * a, 0.0)
    v = evec[:, i]
    if len(v) == 2 * n2:
        vx, vy = v[:n2], v[n2:]
        v = vx if np.linalg.norm(vx) >= np.linalg.norm(vy) else vy
    return loss, (np.pi * a / loss if loss > 0 else np.inf), v, i == 0


def mode_intensity(evec, N_max, w, n_pts=160, half_width=4.0):
    """(intensity, half-extent in mm) of an HG eigenvector on a square grid."""
    x_max = half_width * w
    x = np.linspace(-x_max, x_max, n_pts)
    psi = hm._build_hg_modes_1d(N_max, w, x)
    field = psi.T @ evec.reshape(N_max, N_max) @ psi
    return np.abs(field) ** 2, x_max


def finesse(loss):
    """F from round-trip power loss, in the low-loss limit used throughout."""
    return np.inf if loss <= 0 else np.pi * np.sqrt(1.0 - loss) / loss


CACHE_DIR = os.path.join(HERE, '.cache')


def cached(tag, build, fresh=None):
    """Run `build()` once and keep the result, so redrawing is free.

    These examples solve for a couple of minutes and then draw a figure.
    Without this, moving a label means solving again -- which is a silly
    way to spend two minutes, and exactly the trap this repo warns about
    elsewhere: do not recompute what you already know.

        data = C.cached('06_fov', compute_everything)

    `build` returns any picklable object. The result lands in
    `examples/.cache/<tag>.pkl` and is reused until you pass `--fresh` on
    the command line (or `fresh=True`), which is what you do whenever the
    PHYSICS changes. Changing only the plotting code does not need it.
    """
    import pickle
    if fresh is None:
        fresh = '--fresh' in sys.argv
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f'{tag}.pkl')
    if not fresh and os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                out = pickle.load(f)
            print(f"  [cache] reusing {os.path.relpath(path, ROOT)} "
                  f"-- pass --fresh to recompute")
            return out
        except Exception as exc:
            print(f"  [cache] ignoring unreadable cache ({exc})")
    out = build()
    try:
        with open(path, 'wb') as f:
            pickle.dump(out, f)
        print(f"  [cache] wrote {os.path.relpath(path, ROOT)}")
    except Exception as exc:
        print(f"  [cache] could not write cache ({exc})")
    return out


def use_plot_style():
    """Readable defaults. Called on import; the figures are meant to be
    looked at on a page, not squinted at."""
    import matplotlib.pyplot as plt
    # What matters for legibility on a page is points per inch of FIGURE
    # WIDTH, not points: enlarging the canvas and the font together leaves
    # the text exactly as small as it was. These sizes are paired with
    # deliberately narrow figures (~12-13 in) to put the suptitle near
    # 1.7 pt/in, against 1.05 for matplotlib's defaults at this size.
    plt.rcParams.update({
        'font.size': 16,
        'axes.titlesize': 18,
        'axes.labelsize': 17,
        'xtick.labelsize': 14.5,
        'ytick.labelsize': 14.5,
        'legend.fontsize': 13.5,
        'figure.titlesize': 21,
        'axes.titlepad': 9,
        'lines.linewidth': 2.2,
        'lines.markersize': 6.5,
    })


def atom_plane_scale(cfg):
    """Microns at the small-waist plane per mm of lenslet offset.

    Exact and linear: the chief ray entering the asphere at field angle
    theta lands at f_eff * theta on the focal plane, and the ray trace
    agrees with that to five digits. For the stock build it is 33.2 um per
    mm, so one 150.6 um lenslet cell steps the focus by 5.00 um.

    (Do not use the `delta_S1 - theta_S1 * d1` form that appears in some
    plotting code: it propagates the ray from S1 to M1 as if the asphere
    were not in the way and comes out ~5x short.)
    """
    g = geometry(cfg, delta_micro=1.0, ap_micro=0.0)
    return abs(cfl.f_eff * g['theta_S1']) * 1e3


def add_atom_axis(ax, um_per_mm, label='atom plane offset (um)'):
    """Top axis in microns at the small-waist plane, beside a mm x-axis."""
    sec = ax.secondary_xaxis(
        'top', functions=(lambda x: x * um_per_mm,
                          lambda u: u / max(um_per_mm, 1e-30)))
    sec.set_xlabel(label, fontsize=16, labelpad=6)
    sec.tick_params(labelsize=14)
    return sec


def add_atom_axis_from_tilt(ax, label='atom plane offset (um)'):
    """Same, for an axis whose units are field tilt in mrad.

    The focus sits at f_eff * theta, so mrad -> um is just f_eff in mm.
    """
    f_mm = cfl.f_eff
    sec = ax.secondary_xaxis(
        'top', functions=(lambda t: t * f_mm, lambda u: u / f_mm))
    sec.set_xlabel(label, fontsize=16, labelpad=6)
    sec.tick_params(labelsize=14)
    return sec


use_plot_style()


def savefig(fig, name):
    os.makedirs(IMAGES, exist_ok=True)
    out = os.path.join(IMAGES, name)
    fig.savefig(out, dpi=140, bbox_inches='tight', facecolor='white')
    print(f"  wrote {os.path.relpath(out, ROOT)}")
    return out
