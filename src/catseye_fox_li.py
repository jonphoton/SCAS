#!/usr/bin/env python3
"""
Cat's Eye Cavity Mode Solver -- Fox-Li + Generalized Collins

Computes eigenmodes via iterative round-trip propagation (Fox-Li method)
using the generalized Collins integral with the thick-lens ABCD matrix.

Round trip at M1:
  M1 --[Collins d1]--> S1 --[aperture]--> S1 --[Collins ABCD_fwd]--> M2
  M2 --[Collins ABCD_bwd]--> S1 --[aperture]--> S1 --[Collins d1]--> M1

where ABCD_fwd = mat_free(d2) @ M_fwd_lens is the full thick-lens+air ABCD
from S1 to M2, and ABCD_bwd is its reciprocal (A<->D swap).

The generalized Collins integral with ABCD [[A,B],[C,D]]:
  U_out(x2) = sqrt(1/(iλB)) * ∫ U_in(x1) *
              exp(iπ/(λB) * [A·x1² - 2·x1·x2 + D·x2²]) dx1

- 1D Cartesian (exploiting separability of HG modes)
"""

import numpy as np
import matplotlib
NON_INTERACTIVE = True
if NON_INTERACTIVE:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time


# ================================================================
# Parameters -- Ansys/Zemax ZAX-245040 (AFL12-18, modified for 780nm)
# ================================================================
wavelength = 780e-6  # mm

# Sellmeier for fused silica (C79-80 ≈ fused silica, Malitson 1965)
B1_s, C1_s = 0.6961663, 0.00467914826
B2_s, C2_s = 0.4079426, 0.01351206324
B3_s, C3_s = 0.8974794, 97.93400253

def sellmeier_n(wavelength_um):
    lam2 = wavelength_um**2
    return np.sqrt(1.0 + B1_s*lam2/(lam2 - C1_s)
                       + B2_s*lam2/(lam2 - C2_s)
                       + B3_s*lam2/(lam2 - C3_s))

n_glass = sellmeier_n(wavelength * 1e3)
k0 = 2 * np.pi / wavelength

# Surface 1 (curved, aspheric — convex)
R1 = 5.347
curv1 = 1.0 / R1
k1 = -0.695
asph1 = {4:  2.57200e-05,
         6: -1.40300e-06,
         8: -7.46480e-08,
         10: 8.77600e-10,
         12: -7.21200e-11,
         14: 8.74800e-13}

# Surface 2 (curved, spherical — convex on exit side, biconvex)
R2 = -18.0   # negative sign = biconvex convention
curv2 = 1.0 / R2
ct = 7.5
clear_ap = 11.25
aperture_radius = clear_ap / 2

# Cavity geometry
L = 500.0
epsilon = 0.002

# Paraxial ABCD helpers
def mat_free(d):
    return np.array([[1, d], [0, 1]])

def mat_refr(n1, n2, R):
    if np.isinf(R):
        return np.array([[1, 0], [0, n1/n2]])
    return np.array([[1, 0], [(n1-n2)/(n2*R), n1/n2]])

def thick_lens_abcd(n, R1, R2, ct):
    return mat_refr(n, 1.0, R2) @ mat_free(ct) @ mat_refr(1.0, n, R1)

M_fwd_lens = thick_lens_abcd(n_glass, R1, R2, ct)
f_eff = -1.0 / M_fwd_lens[1, 0]
BFD = -M_fwd_lens[0, 0] / M_fwd_lens[1, 0]
cell = None   # optional flat-window cell (dict with thickness, n_glass, ...)


def set_lens(R1_new, k1_new, asph1_new, R2_new, ct_new, clear_ap_new,
             n_glass_new=None, cell_new=None):
    """Replace current lens parameters and recompute ALL derived quantities.

    Parameters:
        R1_new: radius of curvature of S1 (mm)
        k1_new: conic constant of S1
        asph1_new: {power: coeff} dict for S1 asphere terms
        R2_new: radius of curvature of S2 (mm), use float('inf') for flat
        ct_new: center thickness (mm)
        clear_ap_new: clear aperture diameter (mm)
        n_glass_new: refractive index (if None, keeps current n_glass)
        cell_new: optional dict for a flat fused-silica window placed
                  between the lens and the focal plane.  Required keys:
                  'thickness', 'n_glass'.  Optional:
                  'air_gap_before' (lens S2 → cell front, mm),
                  'vacuum_after'   (cell back → focus, mm).
                  Pass cell_new={} or None to clear an existing cell.
    """
    global R1, curv1, k1, asph1, R2, curv2, ct, clear_ap, aperture_radius
    global n_glass, k0, M_fwd_lens, f_eff, BFD, cell
    global z_s1, z_s2, z_bfp, z_mirror2, d1, d2, d_eff
    global M_fwd_half, A_fwd, B_fwd, C_fwd, D_fwd
    global A_bwd, B_bwd, C_bwd, D_bwd, opl_half
    global M_bwd_lens, M_rt, A_rt, B_rt, D_rt
    global half_trace, gouy_phase, inv_q_imag, inv_q_real, w_eigen

    R1 = R1_new
    curv1 = 1.0 / R1 if np.isfinite(R1) and abs(R1) > 1e-15 else 0.0
    k1 = k1_new
    asph1 = dict(asph1_new)
    R2 = R2_new
    curv2 = 1.0 / R2 if np.isfinite(R2) and abs(R2) > 1e-15 else 0.0
    ct = ct_new
    clear_ap = clear_ap_new
    aperture_radius = clear_ap / 2.0

    if n_glass_new is not None:
        n_glass = n_glass_new
    k0 = 2 * np.pi / wavelength

    # Cell: a flat fused-silica window between lens and focus.  Stored
    # at module scope so other geometry/drawing code can see it.
    if cell_new and cell_new.get('thickness', 0) > 0:
        cell = dict(cell_new)
    else:
        cell = None

    M_fwd_lens = thick_lens_abcd(n_glass, R1, R2, ct)
    f_eff = -1.0 / M_fwd_lens[1, 0]
    BFD = -M_fwd_lens[0, 0] / M_fwd_lens[1, 0]

    # A flat window of thickness t with index n is paraxially equivalent
    # to a free-space slab of length t/n; the *physical* distance from
    # lens S2 to the focus therefore grows by t·(n−1)/n.
    if cell is not None:
        n_c = cell['n_glass']
        if n_c and n_c > 1.0:
            BFD = BFD + cell['thickness'] * (n_c - 1.0) / n_c

    # Recompute derived positions using current L, epsilon
    z_s1 = L - ct / 2
    z_s2 = L + ct / 2
    z_bfp = z_s2 + BFD
    z_mirror2 = z_bfp + epsilon
    d1 = z_s1
    d2 = z_mirror2 - z_s2
    d_eff = ct / n_glass + d2

    # Recompute ABCD half-trips
    M_fwd_half = mat_free(d2) @ M_fwd_lens
    A_fwd, B_fwd = M_fwd_half[0, 0], M_fwd_half[0, 1]
    C_fwd, D_fwd = M_fwd_half[1, 0], M_fwd_half[1, 1]
    A_bwd, B_bwd, C_bwd, D_bwd = D_fwd, B_fwd, C_fwd, A_fwd
    opl_half = n_glass * ct + d2

    # Recompute round-trip eigenmode
    M_bwd_lens = np.array([[M_fwd_lens[1, 1], M_fwd_lens[0, 1]],
                            [M_fwd_lens[1, 0], M_fwd_lens[0, 0]]])
    M_rt = mat_free(d1) @ M_bwd_lens @ mat_free(2 * d2) @ M_fwd_lens @ mat_free(d1)
    A_rt, B_rt, D_rt = M_rt[0, 0], M_rt[0, 1], M_rt[1, 1]
    half_trace = (A_rt + D_rt) / 2
    if abs(half_trace) < 1.0:
        gouy_phase = np.arccos(half_trace)
        inv_q_imag = -np.sqrt(1 - half_trace**2) / abs(B_rt)
        inv_q_real = (D_rt - A_rt) / (2 * B_rt)
        w_eigen = np.sqrt(abs(-wavelength / (np.pi * inv_q_imag)))
    else:
        # Unstable cavity at current L, epsilon — set safe defaults
        gouy_phase = 0.0
        inv_q_imag = -1e-6
        inv_q_real = 0.0
        w_eigen = 1.0


def set_wavelength(wavelength_new_mm):
    """Change operating wavelength and recompute all dependent globals.

    Updates wavelength, n_glass (via Sellmeier), k0, and then delegates to
    set_lens() to recompute M_fwd_lens, BFD, f_eff, w_eigen, etc.

    Parameters:
        wavelength_new_mm: new wavelength in mm (e.g. 780e-6 for 780 nm)
    """
    global wavelength, n_glass, k0
    wavelength = wavelength_new_mm
    n_glass = sellmeier_n(wavelength * 1e3)  # mm -> um for Sellmeier
    k0 = 2 * np.pi / wavelength
    # Re-evaluate cell-glass index at the new wavelength (if it has Sellmeier);
    # otherwise keep the previously-stored index.
    cell_kw = None
    if cell is not None:
        new_cell = dict(cell)
        gname = new_cell.get('glass_name')
        if gname:
            from zemax_parser import glass_index as _gi
            n_new = _gi(gname, wavelength)
            if n_new is not None:
                new_cell['n_glass'] = n_new
        cell_kw = new_cell
    # Recompute lens ABCD and all derived quantities at new n_glass
    set_lens(R1, k1, dict(asph1), R2, ct, clear_ap, n_glass_new=n_glass,
             cell_new=cell_kw)


# Derived positions
z_s1 = L - ct / 2
z_s2 = L + ct / 2
z_bfp = z_s2 + BFD
z_mirror2 = z_bfp + epsilon

d1 = z_s1          # M1 to S1 vertex (free space)
d2 = z_mirror2 - z_s2  # S2 to M2 (free space)
d_eff = ct / n_glass + d2  # effective air distance S1 -> M2

# ABCD for half-trips S1<->M2 (includes thick lens + air gap)
M_fwd_half = mat_free(d2) @ M_fwd_lens  # S1 -> M2
A_fwd, B_fwd = M_fwd_half[0, 0], M_fwd_half[0, 1]
C_fwd, D_fwd = M_fwd_half[1, 0], M_fwd_half[1, 1]
# Backward = reciprocal (A <-> D swap): M2 -> S1
A_bwd, B_bwd, C_bwd, D_bwd = D_fwd, B_fwd, C_fwd, A_fwd
# On-axis OPL for half-trip
opl_half = n_glass * ct + d2

# Eigenmode at M1 from paraxial ABCD
M_bwd_lens = np.array([[M_fwd_lens[1,1], M_fwd_lens[0,1]],
                        [M_fwd_lens[1,0], M_fwd_lens[0,0]]])
M_rt = mat_free(d1) @ M_bwd_lens @ mat_free(2*d2) @ M_fwd_lens @ mat_free(d1)
A_rt, B_rt, D_rt = M_rt[0,0], M_rt[0,1], M_rt[1,1]
half_trace = (A_rt + D_rt) / 2
gouy_phase = np.arccos(half_trace)
inv_q_imag = -np.sqrt(1 - half_trace**2) / abs(B_rt)
inv_q_real = (D_rt - A_rt) / (2 * B_rt)
w_eigen = np.sqrt(abs(-wavelength / (np.pi * inv_q_imag)))


# ================================================================
# Parametric cavity geometry for HG modal solver
# ================================================================

def hg_cavity_geometry(eps, L_cavity, wl=None, beta_tilt=0.0,
                       compute_frft_screens=False):
    """Compute all HG solver geometry for given (epsilon, L, tilt).

    Uses current lens globals (R1, k1, ct, etc.) but parameterizes the
    cavity geometry (d1, d2, eigenmode) by epsilon and L_cavity.

    Parameters:
        eps: mirror displacement from BFP (mm)
        L_cavity: M1-to-lens-center distance (mm)
        wl: wavelength (mm), defaults to module-level wavelength
        beta_tilt: M2 tilt angle (rad), default 0 (on-axis)
        compute_frft_screens: if True, compute angle-dependent cross-term
            coefficients for multi-screen FrFT catseye operator

    Returns:
        dict with all quantities needed by modal_round_trip(), or
        None if cavity is unstable.
    """
    if wl is None:
        wl = wavelength

    # Geometry
    _d1 = L_cavity - ct / 2.0
    _d2 = BFD + eps

    # Cell paraxial correction (a flat plate of thickness t, index n is
    # equivalent to free space of length t/n; the physical distance _d2 to
    # M2 includes the plate's thickness t, but the optical ABCD path is
    # t/n, so we subtract cell_shift = t·(n−1)/n from the free-space).
    _cell_shift = 0.0
    if cell is not None:
        _t = cell.get('thickness', 0.0)
        _nc = cell.get('n_glass', None)
        if _t > 0 and _nc and _nc > 1.0:
            _cell_shift = _t * (_nc - 1.0) / _nc
    _d2_paraxial = _d2 - _cell_shift

    # Forward half-trip ABCD: S1 -> M2 (cell included paraxially)
    _M_fwd_half = mat_free(_d2_paraxial) @ M_fwd_lens
    _A_fwd = _M_fwd_half[0, 0]
    _B_fwd = _M_fwd_half[0, 1]
    _C_fwd = _M_fwd_half[1, 0]
    _D_fwd = _M_fwd_half[1, 1]

    # Backward half = reciprocal
    _M_bwd_half = np.array([[_D_fwd, _B_fwd], [_C_fwd, _A_fwd]])

    # Round-trip ABCD at M1 (cell paraxial in cat's-eye arm)
    _M_bwd_lens = np.array([[M_fwd_lens[1, 1], M_fwd_lens[0, 1]],
                             [M_fwd_lens[1, 0], M_fwd_lens[0, 0]]])
    _M_rt = mat_free(_d1) @ _M_bwd_lens @ mat_free(2 * _d2_paraxial) @ M_fwd_lens @ mat_free(_d1)
    _half_trace = (_M_rt[0, 0] + _M_rt[1, 1]) / 2.0

    # Stability check
    if abs(_half_trace) >= 1.0:
        return None

    _gouy_phase = np.arccos(_half_trace)
    _inv_q_imag = -np.sqrt(1 - _half_trace**2) / abs(_M_rt[0, 1])
    _inv_q_real = (_M_rt[1, 1] - _M_rt[0, 0]) / (2 * _M_rt[0, 1])
    _w_M1 = np.sqrt(abs(-wl / (np.pi * _inv_q_imag)))

    # Beam parameters at each plane
    _q_M1 = 1.0 / (_inv_q_real + 1j * _inv_q_imag)
    _M_M1_to_S1 = mat_free(_d1)

    _q_S1 = _beam_at_plane(_q_M1, _M_M1_to_S1)
    _w_S1 = _w_from_q(_q_S1, wl)
    _R_S1 = 1.0 / np.real(1.0 / _q_S1)

    _q_M2 = _beam_at_plane(_q_S1, _M_fwd_half)
    _q_S1_bwd = _beam_at_plane(_q_M2, _M_bwd_half)

    # Gouy phases for each sub-propagation
    _gouy_M1_S1 = _gouy_from_abcd(_q_M1, _M_M1_to_S1)
    _gouy_S1_M2 = _gouy_from_abcd(_q_S1, _M_fwd_half)
    _gouy_M2_S1 = _gouy_from_abcd(_q_M2, _M_bwd_half)
    _gouy_S1_M1 = _gouy_from_abcd(_q_S1_bwd, _M_M1_to_S1)
    _gouy_catseye = _gouy_S1_M2 + _gouy_M2_S1
    _gouy_RT = _gouy_M1_S1 + _gouy_catseye + _gouy_S1_M1

    # Aberration table for this d2.  The bare ray-trace _trace_ray_half_trip
    # walks the full physical distance d2 (= BFD_with_cell when a cell exists)
    # as if it were all air.  If a cell is configured we ADD the cell's
    # angle-dependent OPL excess (= n·t/cos θ_g − t/cos γ) so the resulting
    # opl_tab represents the true OPL with the cell physically in the path;
    # the asphere's aspheric over-correction then cancels the cell's SA as
    # designed in the round-trip wavefront budget.  The paraxial wavefront
    # curvature uses _d2_paraxial (the paraxial-equivalent free-space length)
    # because _A_fwd, _C_fwd were computed from _M_fwd_half with the cell
    # paraxially included.
    r_tab = np.linspace(0, aperture_radius, 500)
    opl_tab = np.array([_trace_ray_half_trip(r, n_glass, ct, curv1, k1, asph1,
                                              _d2, curv2)
                         for r in r_tab])
    opl_tab = opl_tab + _cell_opd_tab(r_tab, n_glass, ct, curv1, k1, asph1, curv2)
    opl_on_axis = opl_tab[0]
    opd_paraxial = _A_fwd * _C_fwd / 2 * r_tab**2
    W_tab = (opl_tab - opl_on_axis) - opd_paraxial

    # Off-axis: cavity axis displacement from M2 tilt
    _delta_S1 = 0.0
    _theta_S1 = 0.0
    if abs(beta_tilt) > 1e-15:
        _delta_S1, _theta_S1 = compute_tilt_displacement(
            beta_tilt, _M_fwd_half, _M_bwd_lens, _d1)

    result = {
        'eps': eps, 'L_cavity': L_cavity,
        'd1': _d1, 'd2': _d2,
        'M_fwd_half': _M_fwd_half, 'M_bwd_half': _M_bwd_half,
        'M_rt': _M_rt,
        'A_fwd': _A_fwd, 'B_fwd': _B_fwd,
        'C_fwd': _C_fwd, 'D_fwd': _D_fwd,
        'half_trace': _half_trace, 'gouy_phase': _gouy_phase,
        'inv_q_real': _inv_q_real, 'inv_q_imag': _inv_q_imag,
        'q_M1': _q_M1, 'w_M1': _w_M1,
        'q_S1': _q_S1, 'w_S1': _w_S1, 'R_S1': _R_S1,
        'q_M2': _q_M2, 'q_S1_bwd': _q_S1_bwd,
        'gouy_M1_S1': _gouy_M1_S1, 'gouy_S1_M2': _gouy_S1_M2,
        'gouy_M2_S1': _gouy_M2_S1, 'gouy_S1_M1': _gouy_S1_M1,
        'gouy_catseye': _gouy_catseye, 'gouy_RT': _gouy_RT,
        'r_aberr': r_tab, 'W_aberr': W_tab,
        'aperture_radius': aperture_radius,
        'delta_S1': _delta_S1, 'theta_S1': _theta_S1,
        'beta_tilt': beta_tilt,
        # Keys for exact catseye operator
        'd_short': _d2,
        'c2_catseye': curv2,
        'catseye_lens_params': (n_glass, ct, curv1, k1, asph1),
    }

    if compute_frft_screens:
        from seidel_screens import build_catseye_cross_terms
        cross_coeffs, _, info = build_catseye_cross_terms(
            _trace_ray_half_trip_yt, n_glass, ct, curv1, k1, asph1,
            _d2, curv2, _w_S1, wl,
            beta_tilt=beta_tilt, A_fwd=_A_fwd, B_fwd=_B_fwd,
            delta_S1=_delta_S1, theta_S1=_theta_S1,
            r_perp=abs(_delta_S1))
        result['cross_coeffs'] = cross_coeffs
        if 'cross_coeffs_diff' in info:
            result['cross_coeffs_diff'] = info['cross_coeffs_diff']

    return result


def compute_tilt_displacement(beta_tilt, M_fwd_half, M_bwd_lens, d1):
    """Compute cavity axis displacement at S1 from M2 tilt angle.

    For flat M2 tilted by beta, each reflection adds 2*beta to the angle.
    The short-arm round-trip ABCD at S1 is M_bwd_half @ M_fwd_half,
    with an inhomogeneous offset from the tilt.

    Parameters:
        beta_tilt: M2 tilt angle (rad)
        M_fwd_half: ABCD from S1 to M2
        M_bwd_lens: reciprocal lens ABCD (M2->S1 lens part)
        d1: M1 to S1 distance (mm)

    Returns:
        delta_S1: beam displacement at S1 from lens axis (mm)
        theta_S1: beam tilt at S1 (rad)
    """
    # Short arm round-trip at S1: S1 -> M2 -> (tilt) -> M2 -> S1
    # The tilt at M2 adds (0, 2*beta) to the ray vector at M2.
    # Propagate this offset back to S1 via M_bwd_half (= reciprocal of M_fwd_half).
    A_fwd = M_fwd_half[0, 0]
    B_fwd = M_fwd_half[0, 1]
    C_fwd = M_fwd_half[1, 0]
    D_fwd = M_fwd_half[1, 1]

    # M_bwd_half = [[D, B], [C, A]]  (reciprocal)
    # offset at M2 is (0, 2*beta)
    # offset at S1 = M_bwd_half @ (0, 2*beta) = (B*2*beta, A*2*beta)
    delta_short = np.array([B_fwd * 2 * beta_tilt,
                            A_fwd * 2 * beta_tilt])

    # Short arm ABCD at S1
    M_short = np.array([[D_fwd, B_fwd], [C_fwd, A_fwd]]) @ M_fwd_half

    # Full round-trip at S1 includes the long arm: M1->S1 = free(d1), S1->M1 = free(d1)
    # Round-trip ABCD at S1: free(2*d1) @ M_short
    M_rt_S1 = mat_free(2 * d1) @ M_short

    # Offset through long arm: free(2*d1) @ delta_short
    delta_rt = np.array([[1.0, 2 * d1], [0.0, 1.0]]) @ delta_short

    # Solve (I - M_rt_S1) @ [y0; theta0] = delta_rt
    lhs = np.eye(2) - M_rt_S1
    axis = np.linalg.solve(lhs, delta_rt)
    return axis[0], axis[1]


# ================================================================
# Telescope geometry for 2D HG solver
# ================================================================

def _thin_lens_abcd(f):
    """ABCD for a thin lens of focal length f."""
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]])


def _abcd_bwd(M_fwd):
    """Backward ABCD: swap A <-> D."""
    return np.array([[M_fwd[1, 1], M_fwd[0, 1]],
                      [M_fwd[1, 0], M_fwd[0, 0]]])


def compute_short_arm_delta_tele(delta_micro, f_micro, d_micro,
                                  d_relay, M_fwd_relay, M_fwd_asph, d_tele):
    """Precompute inhomogeneous displacement vector from microlens shift.

    Builds the 3x3 augmented ABCD for the telescope short arm and
    extracts the 2-element inhomogeneous vector delta_short.

    This only depends on the short-arm geometry (not on d1 or eps),
    so it can be precomputed once per sweep.

    Returns:
        delta_short: (2,) array [Dy, Dtheta]
    """
    def _aug3(M2x2, dy=0.0, dtheta=0.0):
        A = np.eye(3)
        A[:2, :2] = M2x2
        A[0, 2] = dy
        A[1, 2] = dtheta
        return A

    F_asph = _aug3(M_fwd_asph)
    B_asph = _aug3(_abcd_bwd(M_fwd_asph))
    F_relay = _aug3(M_fwd_relay)
    B_relay = _aug3(_abcd_bwd(M_fwd_relay))
    F_tele = _aug3(mat_free(d_tele))
    F_drelay = _aug3(mat_free(d_relay))
    F_2dm = _aug3(mat_free(2.0 * d_micro))
    M_micro = _aug3(_thin_lens_abcd(f_micro),
                     dtheta=delta_micro / f_micro)

    M_short_aug = (B_asph @ F_tele @ B_relay @ F_drelay @ M_micro
                   @ F_2dm @ M_micro @ F_drelay @ F_relay @ F_tele @ F_asph)
    return M_short_aug[:2, 2].copy()


def compute_cavity_axis_displacement_tele(delta_short, M_short_2x2, d1):
    """Compute beam displacement at S1 due to microlens shift.

    Returns:
        Delta_S1: beam displacement at S1 (mm)
        theta_S1: beam tilt at S1 (rad)
    """
    d1_unfold = 2.0 * d1
    M_rt = mat_free(d1_unfold) @ M_short_2x2
    delta_rt = np.array([[1.0, d1_unfold], [0.0, 1.0]]) @ delta_short
    lhs = np.eye(2) - M_rt
    axis = np.linalg.solve(lhs, delta_rt)
    return axis[0], axis[1]


def compute_effective_aperture(q_S1, wl, M_fwd_asph, d_tele,
                                M_fwd_relay, d_relay,
                                ap_asph, ap_relay, ap_micro):
    """Compute effective aperture at S1 considering all telescope elements.

    Maps each element's aperture back to S1 via beam width ratios.
    Returns the minimum mapped aperture.
    """
    w_S1 = _w_from_q(q_S1, wl)
    radii = [ap_asph]

    # At relay entrance
    q_S2_asph = _beam_at_plane(q_S1, M_fwd_asph)
    q_relay_S1 = q_S2_asph + d_tele  # free-space q propagation
    w_relay = _w_from_q(q_relay_S1, wl)
    if w_relay > 1e-10:
        radii.append(ap_relay * w_S1 / w_relay)

    # At microlens
    if ap_micro > 0:
        q_relay_S2 = _beam_at_plane(q_relay_S1, M_fwd_relay)
        q_micro = q_relay_S2 + d_relay
        w_micro = _w_from_q(q_micro, wl)
        if w_micro > 1e-10:
            radii.append(ap_micro * w_S1 / w_micro)

    return min(radii)


def hg2d_telescope_geometry(eps, L_cavity, wl=None,
                             M_fwd_relay=None, d_tele=None, d_relay=None,
                             f_micro=None, d_micro=None,
                             delta_micro=0.0, ap_relay=None, ap_micro=0.0,
                             use_telescope=True, eps_target='asphere',
                             compute_frft_screens=False, beta_tilt=0.0):
    """Compute geometry for 2D HG solver with optional telescope.

    Telescope layout (flipped asphere, S2 faces M1):
      M1 --d1-- [Asphere] --d_tele-- [Relay] --d_relay-- [Micro] --d_micro-- M2
    Catseye arm: S1 → asphere → d1 → M1 (small waist ~1µm)
    Telescope arm: S1 → d_tele → relay → d_relay → micro → d_micro → M2

    Simple cat's eye:
      M1 --d1-- [Asphere] --d2-- M2

    Parameters:
        eps: defocus parameter (mm).
             eps_target='asphere': shifts d1 (long arm).
             Simple mode: d2 = BFD + eps.
        L_cavity: M1-to-asphere-center distance (mm)
        wl: wavelength (mm), defaults to module-level
        M_fwd_relay: forward ABCD of relay lens (telescope only)
        d_tele: air gap S2_asph -> S1_relay (telescope only)
        d_relay: air gap S2_relay -> micro lens (telescope only)
        f_micro: focal length of microlens (telescope only)
        d_micro: fixed distance micro -> M2 (telescope only)
        delta_micro: microlens displacement from axis (mm)
        ap_relay: relay aperture radius (mm)
        ap_micro: microlens aperture radius (mm)
        use_telescope: if True, full telescope; if False, simple cat's eye
        eps_target: 'asphere' or 'relay'

    Returns:
        dict with geometry for modal_round_trip_2d(), or None if unstable.
    """
    if wl is None:
        wl = wavelength

    # Compute distances (independent of M_fwd_asph)
    if use_telescope:
        if eps_target == 'relay':
            _d1 = L_cavity - ct / 2.0
            d_tele_eff = d_tele + eps
            d_relay_eff = d_relay - eps
            if _d1 < 0.001 or d_micro < 0.001:
                return None
            if d_tele_eff < 0.001 or d_relay_eff < 0.001:
                return None
        else:  # eps_target == 'asphere'
            _d1 = L_cavity - ct / 2.0 + eps
            d_tele_eff = d_tele
            d_relay_eff = d_relay
            if _d1 < 0.001 or d_micro < 0.001:
                return None
    else:
        _d2 = BFD + eps
        _d1 = L_cavity - ct / 2.0
        if _d1 < 0.001 or _d2 < 0.001:
            return None

    # Iterative ABCD refinement: on first pass use on-axis ABCD,
    # then refine using local ABCD at the displaced beam position.
    M_fwd_asph = M_fwd_lens  # module global (on-axis)
    _c1_local = 1.0 / R1 if abs(R1) > 1e-10 else 0.0
    _c2_local = 1.0 / R2 if np.isfinite(R2) and abs(R2) > 1e-10 else 0.0

    # Cat's-eye-arm cell correction: a flat fused-silica window of thickness
    # t and index n placed between the asphere and M1 is paraxially equivalent
    # to free space of length t/n.  The cell's PHYSICAL extent is t, but
    # the optical path it adds is t/n, so the cat's-eye round-trip free-space
    # is shorter than 2·d1 by 2·cell_shift  where  cell_shift = t·(n−1)/n.
    # (When BFD is set to BFD_no_cell + cell_shift, _d1 already includes the
    # cell's physical thickness in the M1 position, so the correction is
    # subtractive.)
    _cell_shift = 0.0
    if cell is not None:
        _t = cell.get('thickness', 0.0)
        _nc = cell.get('n_glass', None)
        if _t > 0 and _nc and _nc > 1.0:
            _cell_shift = _t * (_nc - 1.0) / _nc

    _d1_paraxial = _d1 - _cell_shift

    for _abcd_iter in range(3):
        if use_telescope:
            M_bwd_asph = _abcd_bwd(M_fwd_asph)
            M_bwd_relay = _abcd_bwd(M_fwd_relay)
            M_micro = _thin_lens_abcd(f_micro)

            # Catseye arm: S1 → asphere → d1_paraxial → M1 → d1_paraxial → asphere_bwd → S1
            # where the cell (if any) contributes t/n of paraxial free-space
            # instead of its physical thickness t.
            M_catseye = M_bwd_asph @ mat_free(2.0 * _d1_paraxial) @ M_fwd_asph
            _M_catseye_half = mat_free(_d1_paraxial) @ M_fwd_asph

            # Telescope arm: S1 → d_tele → relay → d_relay → micro → d_micro → M2
            _M_fwd_half = (mat_free(d_micro) @ M_micro @ mat_free(d_relay_eff)
                           @ M_fwd_relay @ mat_free(d_tele_eff))
            _M_tele_RT = (mat_free(d_tele_eff) @ M_bwd_relay @ mat_free(d_relay_eff)
                          @ M_micro @ mat_free(2.0 * d_micro)
                          @ M_micro @ mat_free(d_relay_eff) @ M_fwd_relay
                          @ mat_free(d_tele_eff))

            # Round trip from S1
            _M_rt = _M_tele_RT @ M_catseye
        else:
            # Cat's-eye (no telescope): the cell sits between asphere and M2.
            # _d2 = BFD + eps where BFD already includes the cell shift; the
            # paraxial free-space contribution of the cell is t/n instead of t.
            _d2_paraxial = _d2 - _cell_shift
            _M_fwd_half = mat_free(_d2_paraxial) @ M_fwd_asph
            M_short = _abcd_bwd(M_fwd_asph) @ mat_free(2.0 * _d2_paraxial) @ M_fwd_asph
            _M_rt = mat_free(2.0 * _d1) @ M_short
        _half_trace = (_M_rt[0, 0] + _M_rt[1, 1]) / 2.0

        if abs(_half_trace) >= 1.0:
            return None

        _gouy_phase = np.arccos(np.clip(_half_trace, -1, 1))
        _inv_q_imag = -np.sqrt(max(1.0 - _half_trace**2, 0.0)) / abs(_M_rt[0, 1])
        _inv_q_real = (_M_rt[1, 1] - _M_rt[0, 0]) / (2.0 * _M_rt[0, 1])
        _q_S1 = 1.0 / (_inv_q_real + 1j * _inv_q_imag)
        _w_S1 = _w_from_q(_q_S1, wl)
        _R_S1 = np.abs(_q_S1)**2 / _q_S1.real if abs(_q_S1.real) > 1e-20 else float('inf')

        if use_telescope:
            # Beam at M1 (through asphere catseye half-trip)
            _q_M1 = _beam_at_plane(_q_S1, _M_catseye_half)
            _w_M1 = _w_from_q(_q_M1, wl)

            # Gouy: catseye arm (S1 → asphere → M1 → asphere → S1)
            _gouy_S1_cat = _gouy_from_abcd(_q_S1, _M_catseye_half)
            _gouy_cat_S1 = _gouy_from_abcd(_q_M1, _abcd_bwd(_M_catseye_half))
            _gouy_catseye = _gouy_S1_cat + _gouy_cat_S1

            # Gouy: telescope arm (S1 → d_tele → relay → micro → M2 → back)
            # The round trip is M_tele_RT @ M_catseye (catseye acts first),
            # so the beam entering the telescope arm is the catseye-returned
            # beam q_ret = M_catseye∘q_S1 = -conj(q_S1) (same w, opposite R),
            # NOT the eigen-q q_S1 heading into the catseye.
            _q_ret = _beam_at_plane(_q_S1, M_catseye)
            _q_M2 = _beam_at_plane(_q_ret, _M_fwd_half)
            _gouy_S1_tele = _gouy_from_abcd(_q_ret, _M_fwd_half)
            _gouy_tele_S1 = _gouy_from_abcd(_q_M2, _abcd_bwd(_M_fwd_half))
            _gouy_RT = _gouy_catseye + _gouy_S1_tele + _gouy_tele_S1
        else:
            _q_M1 = _q_S1 - _d1
            _w_M1 = _w_from_q(_q_M1, wl)

            # Gouy phases via sub-propagation
            _M_M1_to_S1 = mat_free(_d1)
            _gouy_M1_S1 = _gouy_from_abcd(_q_M1, _M_M1_to_S1)
            _q_M2 = _beam_at_plane(_q_S1, _M_fwd_half)
            _gouy_S1_M2 = _gouy_from_abcd(_q_S1, _M_fwd_half)
            _M_bwd_half = _abcd_bwd(_M_fwd_half)
            _gouy_M2_S1 = _gouy_from_abcd(_q_M2, _M_bwd_half)
            _q_S1_bwd = _beam_at_plane(_q_M2, _M_bwd_half)
            _gouy_S1_M1 = _gouy_from_abcd(_q_S1_bwd, _M_M1_to_S1)
            _gouy_catseye = _gouy_S1_M2 + _gouy_M2_S1
            _gouy_RT = _gouy_M1_S1 + _gouy_catseye + _gouy_S1_M1

        # Off-axis displacement
        _delta_S1 = 0.0
        _theta_S1 = 0.0
        if use_telescope and abs(delta_micro) > 1e-15:
            # Telescope arm augmented ABCD (no asphere wrapping)
            delta_tele_RT = compute_short_arm_delta_tele(
                delta_micro, f_micro, d_micro,
                d_relay_eff, M_fwd_relay, np.eye(2), d_tele_eff)
            # Solve fixed point: (I - M_rt) @ v = delta_tele_RT
            lhs = np.eye(2) - _M_rt
            axis = np.linalg.solve(lhs, delta_tele_RT)
            _delta_S1, _theta_S1 = axis[0], axis[1]
        if not use_telescope and abs(beta_tilt) > 1e-15:
            _M_bwd_lens = _abcd_bwd(M_fwd_asph)
            _delta_S1, _theta_S1 = compute_tilt_displacement(
                beta_tilt, _M_fwd_half, _M_bwd_lens, _d1)

        # If no displacement, no need to refine ABCD
        if abs(_delta_S1) < 1e-10 and abs(_theta_S1) < 1e-10:
            break

        # Compute local ABCD at displaced position for next iteration
        M_fwd_asph_new = compute_local_abcd(
            _delta_S1, _theta_S1, n_glass, ct,
            _c1_local, k1, asph1, c2=_c2_local)
        if np.allclose(M_fwd_asph_new, M_fwd_asph, atol=1e-12):
            break
        M_fwd_asph = M_fwd_asph_new

    # --- Telescope mode: reference plane at S1 (flipped asphere) ---
    # The asphere is in the catseye arm (S1 → asphere → M1).  The telescope
    # arm goes directly from S1 through free space to the relay + micro.
    # No S2 remapping needed — all quantities are naturally at S1.
    if use_telescope:
        # Aberration table: forward trace (S1 → asphere → BFD) plus the cell
        # OPL excess (so the asphere's design over-correction cancels with
        # the cell's SA as intended).  d2 is BFD (which includes the cell-
        # shift to keep M1 at the physical focal plane); the paraxial ABCD
        # used to subtract opd_paraxial uses BFD − cell_shift so it
        # represents the actual paraxial wavefront curvature with cell.
        _d2_aberr = BFD
        r_tab = np.linspace(0, aperture_radius, 500)
        opl_tab = np.array([_trace_ray_half_trip(
            r, n_glass, ct, curv1, k1, asph1, _d2_aberr, curv2)
            for r in r_tab])
        opl_tab = opl_tab + _cell_opd_tab(
            r_tab, n_glass, ct, curv1, k1, asph1, curv2)
        opl_on_axis = opl_tab[0]
        _M_fwd_aberr = mat_free(_d2_aberr - _cell_shift) @ M_fwd_lens
        _A_fwd_aberr = _M_fwd_aberr[0, 0]
        _C_fwd_aberr = _M_fwd_aberr[1, 0]
        opd_paraxial = _A_fwd_aberr * _C_fwd_aberr / 2 * r_tab**2
        W_tab = (opl_tab - opl_on_axis) - opd_paraxial

        # Effective aperture
        _ap = aperture_radius
        if ap_relay is not None:
            _ap = compute_effective_aperture(
                _q_S1, wl, np.eye(2), d_tele_eff,
                M_fwd_relay, d_relay_eff,
                aperture_radius,
                ap_relay if ap_relay is not None else 100.0,
                ap_micro)

        result = {
            'eps': eps, 'L_cavity': L_cavity,
            'd1': _d1,
            'M_fwd_half': _M_fwd_half,
            'M_rt': _M_rt,
            'half_trace': _half_trace, 'gouy_phase': _gouy_phase,
            'q_M1': _q_M1, 'w_M1': _w_M1,
            'q_S1': _q_S1, 'w_S1': _w_S1, 'R_S1': _R_S1,
            # Far arm = telescope: S1 → M2 → S1
            'gouy_M1_S1': _gouy_tele_S1,
            'gouy_S1_M1': _gouy_S1_tele,
            # Catseye = asphere + M1 arm (diagnostic)
            'gouy_S1_M2': _gouy_S1_cat,
            'gouy_M2_S1': _gouy_cat_S1,
            'gouy_catseye': _gouy_catseye,
            'gouy_RT': _gouy_RT,
            'r_aberr': r_tab, 'W_aberr': W_tab,
            'aperture_radius': _ap,
            'delta_S1': _delta_S1, 'theta_S1': _theta_S1,
            'beta_tilt': beta_tilt,
            'use_telescope': use_telescope,
            # Exact catseye parameters (telescope: S2 faces M1)
            'd_short': _d1,
            'c2_catseye': curv2,  # S2 curvature (R2=-18 for AFL12-18)
            'catseye_lens_params': (n_glass, ct, curv1, k1, asph1),
        }

        if compute_frft_screens:
            from seidel_screens import build_catseye_cross_terms
            # Cross-terms: forward trace (S1 → asphere → BFD), matching W(r).
            _A_cat = _M_fwd_aberr[0, 0]
            _B_cat = _M_fwd_aberr[0, 1]
            cross_coeffs, _, info = build_catseye_cross_terms(
                _trace_ray_half_trip_yt, n_glass, ct, curv1, k1, asph1,
                _d2_aberr, curv2, _w_S1, wl,
                beta_tilt=0.0, A_fwd=_A_cat, B_fwd=_B_cat,
                delta_S1=_delta_S1, theta_S1=_theta_S1,
                r_perp=abs(_delta_S1))
            result['cross_coeffs'] = cross_coeffs
            if 'cross_coeffs_diff' in info:
                result['cross_coeffs_diff'] = info['cross_coeffs_diff']

        return result

    # --- Simple mode: reference plane at S1 ---
    # Trace through full physical d2 (which includes cell-shift), then add
    # cell OPL excess.  Paraxial wavefront uses (d2 − cell_shift) which is
    # the paraxial-equivalent free space.
    _d2_aberr = BFD + eps
    r_tab = np.linspace(0, aperture_radius, 500)
    opl_tab = np.array([_trace_ray_half_trip(r, n_glass, ct, curv1, k1, asph1,
                                              _d2_aberr, curv2)
                         for r in r_tab])
    opl_tab = opl_tab + _cell_opd_tab(
        r_tab, n_glass, ct, curv1, k1, asph1, curv2)
    opl_on_axis = opl_tab[0]
    _A_fwd_aberr = (mat_free(_d2_aberr - _cell_shift) @ M_fwd_lens)[0, 0]
    _C_fwd_aberr = (mat_free(_d2_aberr - _cell_shift) @ M_fwd_lens)[1, 0]
    opd_paraxial = _A_fwd_aberr * _C_fwd_aberr / 2 * r_tab**2
    W_tab = (opl_tab - opl_on_axis) - opd_paraxial

    # Forward half-trip ABCD elements (for FrFT screen cross-terms)
    _A_fwd = _M_fwd_half[0, 0]
    _B_fwd = _M_fwd_half[0, 1]

    # Effective aperture
    _ap = aperture_radius

    result = {
        'eps': eps, 'L_cavity': L_cavity,
        'd1': _d1,
        'M_fwd_half': _M_fwd_half,
        'M_rt': _M_rt,
        'half_trace': _half_trace, 'gouy_phase': _gouy_phase,
        'q_M1': _q_M1, 'w_M1': _w_M1,
        'q_S1': _q_S1, 'w_S1': _w_S1, 'R_S1': _R_S1,
        'gouy_M1_S1': _gouy_M1_S1, 'gouy_S1_M2': _gouy_S1_M2,
        'gouy_M2_S1': _gouy_M2_S1, 'gouy_S1_M1': _gouy_S1_M1,
        'gouy_catseye': _gouy_catseye, 'gouy_RT': _gouy_RT,
        'r_aberr': r_tab, 'W_aberr': W_tab,
        'aperture_radius': _ap,
        'delta_S1': _delta_S1, 'theta_S1': _theta_S1,
        'beta_tilt': beta_tilt,
        'use_telescope': use_telescope,
        # Exact catseye parameters (simple mode: S2 may be curved)
        'd_short': _d2,
        'c2_catseye': curv2,
        'catseye_lens_params': (n_glass, ct, curv1, k1, asph1),
    }

    if compute_frft_screens:
        from seidel_screens import build_catseye_cross_terms
        cross_coeffs, _, info = build_catseye_cross_terms(
            _trace_ray_half_trip_yt, n_glass, ct, curv1, k1, asph1,
            _d2_aberr, curv2, _w_S1, wl,
            beta_tilt=beta_tilt, A_fwd=_A_fwd, B_fwd=_B_fwd,
            delta_S1=_delta_S1, theta_S1=_theta_S1,
            r_perp=abs(_delta_S1))
        result['cross_coeffs'] = cross_coeffs
        if 'cross_coeffs_diff' in info:
            result['cross_coeffs_diff'] = info['cross_coeffs_diff']

    return result


def hg2d_is_stable(eps, L_cavity, M_fwd_relay=None, d_tele=None, d_relay=None,
                    f_micro=None, d_micro=None, use_telescope=True,
                    eps_target='asphere', **kwargs):
    """Fast ABCD-only stability check (no ray tracing).

    Returns True if the cavity is stable at this eps, False otherwise.
    """
    M_fwd_asph = M_fwd_lens

    if use_telescope:
        if eps_target == 'relay':
            _d1 = L_cavity - ct / 2.0
            d_tele_eff = d_tele + eps
            d_relay_eff = d_relay - eps
            if _d1 < 0.001 or d_micro < 0.001:
                return False
            if d_tele_eff < 0.001 or d_relay_eff < 0.001:
                return False
        else:
            _d1 = L_cavity - ct / 2.0 + eps
            d_tele_eff = d_tele
            d_relay_eff = d_relay
            if _d1 < 0.001 or d_micro < 0.001:
                return False

        # Cell paraxial correction (see hg2d_telescope_geometry comment)
        _cell_shift = 0.0
        if cell is not None:
            _t = cell.get('thickness', 0.0)
            _nc = cell.get('n_glass', None)
            if _t > 0 and _nc and _nc > 1.0:
                _cell_shift = _t * (_nc - 1.0) / _nc
        _d1_paraxial = _d1 - _cell_shift

        M_bwd_asph = _abcd_bwd(M_fwd_asph)
        M_bwd_relay = _abcd_bwd(M_fwd_relay)
        M_micro = _thin_lens_abcd(f_micro)

        # Catseye arm: S1 → asphere → d1_paraxial → M1 → d1_paraxial → asphere_bwd → S1
        M_catseye = M_bwd_asph @ mat_free(2.0 * _d1_paraxial) @ M_fwd_asph
        # Telescope arm round trip: S1 → d_tele → relay → micro → M2 → back
        M_tele_RT = (mat_free(d_tele_eff) @ M_bwd_relay @ mat_free(d_relay_eff)
                     @ M_micro @ mat_free(2.0 * d_micro)
                     @ M_micro @ mat_free(d_relay_eff) @ M_fwd_relay
                     @ mat_free(d_tele_eff))
        _M_rt = M_tele_RT @ M_catseye
    else:
        _d2 = BFD + eps
        _d1 = L_cavity - ct / 2.0
        if _d1 < 0.001 or _d2 < 0.001:
            return False
        # Cell paraxial correction in cat's-eye-only mode
        _cell_shift = 0.0
        if cell is not None:
            _t = cell.get('thickness', 0.0)
            _nc = cell.get('n_glass', None)
            if _t > 0 and _nc and _nc > 1.0:
                _cell_shift = _t * (_nc - 1.0) / _nc
        _d2_paraxial = _d2 - _cell_shift
        M_short = _abcd_bwd(M_fwd_asph) @ mat_free(2.0 * _d2_paraxial) @ M_fwd_asph
        _M_rt = mat_free(2.0 * _d1) @ M_short
    _half_trace = (_M_rt[0, 0] + _M_rt[1, 1]) / 2.0
    return abs(_half_trace) < 1.0


# ================================================================
# Vectorized asphere sag
# ================================================================

def asphere_sag_vec(r, c, kappa, coeffs):
    """Even asphere sag z(r), vectorized."""
    r2 = r * r
    inner = 1.0 - (1.0 + kappa) * c**2 * r2
    inner = np.maximum(inner, 1e-30)
    z = c * r2 / (1.0 + np.sqrt(inner))
    for power, coeff in coeffs.items():
        z = z + coeff * np.power(r, power)
    return z


# ================================================================
# Collins integral (1D Fresnel propagation)
# ================================================================

def collins_propagate_1d(U, dx_in, d, wl):
    """
    1D Fresnel propagation over free-space distance d.
    Single-FFT chirp-z method. Returns (U_out, dx_out).
    Output grid: dx_out = wl * |d| / (N * dx_in).
    """
    N = len(U)
    k = 2 * np.pi / wl
    dx_out = wl * abs(d) / (N * dx_in)

    j = np.arange(N) - N // 2
    x_in = j * dx_in
    x_out = j * dx_out

    # Input chirp
    chirp_in = np.exp(1j * np.pi * x_in**2 / (wl * d))
    g = U * chirp_in

    # Centered DFT
    G = dx_in * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(g)))

    # Output chirp + normalization (includes on-axis phase exp(ikd))
    chirp_out = np.exp(1j * np.pi * x_out**2 / (wl * d))
    C = np.exp(1j * k * d) / np.sqrt(1j * wl * d)

    return C * chirp_out * G, dx_out


# ================================================================
# Wavefront aberration from ray tracing
# ================================================================

def _gamma_at_S2(r, ng, ct_val, c1, kappa1, coeffs1, c2=0.0):
    """Trace a parallel ray at height r through the asphere (S1 entry, S2 exit)
    and return the exit angle gamma (in radians) measured from the +z axis.
    This is the same trace as _trace_ray_half_trip but returns gamma instead
    of OPL — used by the cell OPL correction in the cat's-eye arm.
    """
    r = abs(r)
    sag_r = float(asphere_sag_vec(np.array([r]), c1, kappa1, coeffs1)[0])
    sp = _sag_deriv(r, c1, kappa1, coeffs1)

    alpha = np.arctan(sp)
    sin_theta_t = np.sin(alpha) / ng
    if abs(sin_theta_t) >= 1.0:
        return 0.0          # TIR fallback
    theta_t = np.arcsin(sin_theta_t)
    beta = alpha - theta_t          # ray angle in glass from z

    cos_beta = np.cos(beta); sin_beta = np.sin(beta)
    if cos_beta < 1e-10:
        return 0.0

    if abs(c2) < 1e-15:
        # Flat S2
        sin_gamma = ng * np.sin(beta)
        if abs(sin_gamma) >= 1.0:
            return 0.0
        return float(np.arcsin(sin_gamma))

    # Curved S2: Newton iteration to find intersection
    t = (ct_val - sag_r) / cos_beta
    for _ in range(20):
        r_ray = r - t * sin_beta
        z_ray = sag_r + t * cos_beta
        r_abs = abs(r_ray); r2 = r_abs * r_abs
        inner = 1.0 - c2 * c2 * r2
        if inner < 1e-30:
            break
        sqrt_inner = np.sqrt(inner)
        sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
        z_S2 = ct_val + sag_S2
        f = z_ray - z_S2
        dsag_dr = c2 * r_abs / sqrt_inner
        sign_r = 1.0 if r_ray >= 0 else -1.0
        dz_S2_dt = dsag_dr * (-sin_beta * sign_r)
        df_dt = cos_beta - dz_S2_dt
        if abs(df_dt) < 1e-30:
            break
        t_new = t - f / df_dt
        if abs(t_new - t) < 1e-12:
            break
        t = t_new

    r_S2 = r - t * sin_beta
    r_S2_abs = abs(r_S2); r2_S2 = r_S2_abs * r_S2_abs
    inner_S2 = max(1.0 - c2 * c2 * r2_S2, 1e-30)
    dsag_S2_dr = c2 * r_S2_abs / np.sqrt(inner_S2)
    alpha_2 = np.arctan(abs(dsag_S2_dr))
    theta_i2 = beta + alpha_2
    sin_theta_t2 = ng * np.sin(theta_i2)
    if abs(sin_theta_t2) >= 1.0:
        return 0.0
    theta_t2 = np.arcsin(sin_theta_t2)
    return float(theta_t2 - alpha_2)


def _cell_opl_excess(gamma, t_cell, n_cell):
    """OPL excess (vs equivalent air) for a ray crossing a flat-flat cell
    of thickness t_cell and index n_cell at angle gamma from the cell normal.
       excess(gamma) = n·t/cos(theta_g)  −  t/cos(gamma)
    with sin(theta_g) = sin(gamma)/n.  At gamma=0 this gives the paraxial
    (n−1)·t offset.  The caller subtracts the on-axis value to leave only
    the radius-dependent aberration contribution.
    """
    cos_g = np.cos(gamma)
    if cos_g < 1e-10:
        return 0.0
    sin_g = np.sin(gamma)
    if abs(sin_g) / n_cell >= 1.0:
        return 0.0
    cos_tg = np.sqrt(1.0 - (sin_g / n_cell) ** 2)
    return n_cell * t_cell / cos_tg - t_cell / cos_g


def _cell_opd_tab(r_tab, ng, ct_val, c1, kappa1, coeffs1, c2):
    """For each radius r, compute the cell OPL contribution (above the
    on-axis value).  Returns zeros if no cell is configured."""
    if cell is None:
        return np.zeros_like(r_tab)
    t_c = cell.get('thickness', 0.0)
    n_c = cell.get('n_glass', None)
    if not t_c or not n_c or n_c <= 1.0:
        return np.zeros_like(r_tab)
    out = np.empty_like(r_tab)
    gamma0 = _gamma_at_S2(0.0, ng, ct_val, c1, kappa1, coeffs1, c2)
    on_axis = _cell_opl_excess(gamma0, t_c, n_c)
    for i, r in enumerate(r_tab):
        gamma = _gamma_at_S2(r, ng, ct_val, c1, kappa1, coeffs1, c2)
        out[i] = _cell_opl_excess(gamma, t_c, n_c) - on_axis
    return out


def _sag_deriv(r, c, kappa, coeffs):
    """Derivative of asphere sag d(sag)/dr."""
    r2 = r * r
    denom = np.sqrt(max(1.0 - (1.0 + kappa) * c**2 * r2, 1e-30))
    dz = c * r / denom
    for power, coeff in coeffs.items():
        dz += power * coeff * r**(power - 1)
    return dz


def _sag_deriv_vec(r, c, kappa, coeffs):
    """Vectorized derivative of asphere sag d(sag)/dr.  r is ndarray."""
    r2 = r * r
    denom = np.sqrt(np.maximum(1.0 - (1.0 + kappa) * c**2 * r2, 1e-30))
    dz = c * r / denom
    for power, coeff in coeffs.items():
        dz = dz + power * coeff * np.power(r, power - 1)
    return dz


def _trace_ray_opl(r_in, ng, ct_val, c1, kappa1, coeffs1):
    """Trace a ray at height |r_in| (parallel to z) through the thick lens.
    Returns OPL from z=0 (S1 vertex) to z=ct (S2 plano surface)."""
    r = abs(r_in)
    sag_r = float(asphere_sag_vec(np.array([r]), c1, kappa1, coeffs1)[0])
    sp = _sag_deriv(r, c1, kappa1, coeffs1)
    alpha = np.arctan(sp)
    sin_theta_t = np.sin(alpha) / ng
    theta_t = np.arcsin(min(sin_theta_t, 1.0))
    beta = alpha - theta_t  # refracted ray angle from z
    cos_beta = np.cos(beta)
    if cos_beta < 1e-10:
        return ng * ct_val  # fallback
    glass_geom = (ct_val - sag_r) / cos_beta
    return sag_r + ng * glass_geom


def _trace_ray_half_trip(r_in, ng, ct_val, c1, kappa1, coeffs1, d2_val, c2=0.0):
    """Trace ray from S1 (height r_in, zero angle) through lens + air to M2.

    c2: curvature of S2 (0 = flat/plano, negative = biconvex right surface).
    Returns total OPL from S1 reference plane to M2.
    """
    r = abs(r_in)
    sag_r = float(asphere_sag_vec(np.array([r]), c1, kappa1, coeffs1)[0])
    sp = _sag_deriv(r, c1, kappa1, coeffs1)

    # Refraction at S1 (air -> glass)
    alpha = np.arctan(sp)
    sin_theta_t = np.sin(alpha) / ng
    if sin_theta_t >= 1.0:
        return ng * ct_val + d2_val  # TIR fallback
    theta_t = np.arcsin(sin_theta_t)
    beta = alpha - theta_t  # ray angle from z in glass

    cos_beta = np.cos(beta)
    sin_beta = np.sin(beta)
    if cos_beta < 1e-10:
        return ng * ct_val + d2_val

    if abs(c2) < 1e-15:
        # --- Flat S2 (original plano behavior) ---
        glass_geom = (ct_val - sag_r) / cos_beta
        opl_lens = sag_r + ng * glass_geom
        sin_gamma = ng * np.sin(beta)
        if abs(sin_gamma) >= 1.0:
            return opl_lens + d2_val
        gamma = np.arcsin(sin_gamma)
        opl_air = d2_val / np.cos(gamma)
        return opl_lens + opl_air

    # --- Curved S2: find ray-surface intersection via Newton iteration ---
    # Ray in glass: z(t) = sag_r + t*cos_beta, r(t) = r - t*sin_beta
    # S2 surface:   z_S2(r') = ct + c2*r'^2 / (1 + sqrt(1 - c2^2*r'^2))
    t = (ct_val - sag_r) / cos_beta  # initial guess (flat S2)
    for _ in range(20):
        r_ray = r - t * sin_beta
        z_ray = sag_r + t * cos_beta
        r_abs = abs(r_ray)
        r2 = r_abs * r_abs
        inner = 1.0 - c2**2 * r2
        if inner < 1e-30:
            break
        sqrt_inner = np.sqrt(inner)
        sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
        z_S2 = ct_val + sag_S2
        f = z_ray - z_S2
        # Derivative: df/dt = cos_beta - dz_S2/dt
        dsag_dr = c2 * r_abs / sqrt_inner
        sign_r = 1.0 if r_ray >= 0 else -1.0
        dz_S2_dt = dsag_dr * (-sin_beta * sign_r)
        df_dt = cos_beta - dz_S2_dt
        if abs(df_dt) < 1e-30:
            break
        t_new = t - f / df_dt
        if abs(t_new - t) < 1e-12:
            break
        t = t_new

    # Glass OPL
    opl_glass = ng * t

    # S2 surface properties at intersection
    r_S2 = r - t * sin_beta
    r_S2_abs = abs(r_S2)
    r2_S2 = r_S2_abs * r_S2_abs
    inner_S2 = max(1.0 - c2**2 * r2_S2, 1e-30)
    sag_S2 = c2 * r2_S2 / (1.0 + np.sqrt(inner_S2))

    # Surface normal angle at S2 (outward normal tilted from z)
    dsag_S2_dr = c2 * r_S2_abs / np.sqrt(inner_S2)
    alpha_2 = np.arctan(abs(dsag_S2_dr))  # angle of outward normal from z

    # Angle of incidence at S2: ray at beta toward axis, normal at alpha_2 away
    theta_i2 = beta + alpha_2
    sin_theta_t2 = ng * np.sin(theta_i2)
    if abs(sin_theta_t2) >= 1.0:
        return sag_r + opl_glass + d2_val  # TIR fallback
    theta_t2 = np.arcsin(sin_theta_t2)
    gamma = theta_t2 - alpha_2  # exit ray angle from z-axis

    # Air OPL from S2 surface to M2 (d2 measured from S2 vertex)
    dz_air = d2_val - sag_S2  # z-distance from S2 surface to M2
    cos_gamma = np.cos(gamma)
    if cos_gamma < 1e-10:
        return sag_r + opl_glass + d2_val
    opl_air = dz_air / cos_gamma

    return sag_r + opl_glass + opl_air


def _trace_ray_asphere_yt(y_in, theta_in, ng, ct_val, c1, kappa1, coeffs1, c2=0.0):
    """Trace a meridional ray through the thick asphere (S1 → S2).

    Parameters:
        y_in: ray height at S1 reference plane (z=0), mm
        theta_in: ray slope dy/dz at S1 (in air), rad
        ng: glass refractive index
        ct_val: center thickness, mm
        c1: curvature of S1 (1/R1), 1/mm
        kappa1: conic constant of S1
        coeffs1: {power: coeff} dict for even asphere terms on S1
        c2: curvature of S2 (1/R2), 1/mm (0 for flat)

    Returns:
        (y_out, theta_out): ray height and slope at S2 reference plane (z=ct)
    """
    # --- Step 1: Find ray intersection with S1 surface ---
    # Ray in air: y(z) = y_in + theta_in * z
    # S1 surface: z = sag(|y|)
    # Newton: f(z) = z - sag(|y_in + theta_in * z|) = 0
    z_int = float(asphere_sag_vec(np.array([abs(y_in)]), c1, kappa1, coeffs1)[0])
    for _ in range(20):
        y_int = y_in + theta_in * z_int
        sag_y = float(asphere_sag_vec(np.array([abs(y_int)]), c1, kappa1, coeffs1)[0])
        f = z_int - sag_y
        sp_y = _sag_deriv(abs(y_int), c1, kappa1, coeffs1)
        if y_int < 0:
            sp_y = -sp_y  # dz/dy for negative y
        df = 1.0 - sp_y * theta_in
        if abs(df) < 1e-30:
            break
        z_new = z_int - f / df
        if abs(z_new - z_int) < 1e-14:
            break
        z_int = z_new
    y_int = y_in + theta_in * z_int

    # --- Step 2: Refraction at S1 (air → glass) ---
    # n̂ = (-dz/dy, 1)/norm points into glass (direction of propagation)
    sp = _sag_deriv(abs(y_int), c1, kappa1, coeffs1)
    if y_int < 0:
        sp = -sp
    norm_n = np.sqrt(1.0 + sp * sp)
    ny = -sp / norm_n
    nz = 1.0 / norm_n

    # Incoming ray direction (unit vector)
    norm_d = np.sqrt(1.0 + theta_in * theta_in)
    dy_in = theta_in / norm_d
    dz_in = 1.0 / norm_d

    # cos(θ_i) = d_i · n̂  (both point roughly in +z)
    cos_i = dy_in * ny + dz_in * nz
    sin_i_sq = max(0.0, 1.0 - cos_i * cos_i)
    sin_i = np.sqrt(sin_i_sq)

    # Snell: sin_t = sin_i / ng
    sin_t = sin_i / ng
    if abs(sin_t) >= 1.0:
        return y_in, theta_in  # TIR fallback
    cos_t = np.sqrt(1.0 - sin_t * sin_t)

    # Vector Snell's law: d_t = (n1/n2)*d_i + (cos_θt - n1/n2*cos_θi)*n̂
    # with n̂ pointing into medium 2 (glass)
    ratio = 1.0 / ng
    factor = cos_t - ratio * cos_i
    dy_glass = ratio * dy_in + factor * ny
    dz_glass = ratio * dz_in + factor * nz
    theta_glass = dy_glass / dz_glass if abs(dz_glass) > 1e-30 else 0.0

    # --- Step 3: Propagation to S2 and refraction ---
    if abs(c2) < 1e-15:
        # Flat S2 at z = ct
        dz_path = ct_val - z_int
        y_S2 = y_int + theta_glass * dz_path

        # Refraction at flat S2 (glass → air), normal along z
        norm_g = np.sqrt(dy_glass * dy_glass + dz_glass * dz_glass)
        sin_glass = abs(dy_glass) / norm_g
        sin_air = ng * sin_glass
        if abs(sin_air) >= 1.0:
            return y_S2, theta_glass  # TIR
        cos_air = np.sqrt(1.0 - sin_air * sin_air)
        sign = 1.0 if dy_glass >= 0 else -1.0
        theta_out = sign * sin_air / cos_air
        return y_S2, theta_out

    # --- Curved S2: find intersection with spherical surface ---
    # S2 surface: z_S2(y) = ct + c2*y^2 / (1 + sqrt(1 - c2^2*y^2))
    # Ray in glass: z(t) = z_int + t*dz_glass, y(t) = y_int + t*dy_glass
    t = (ct_val - z_int) / dz_glass if abs(dz_glass) > 1e-30 else 0.0
    for _ in range(20):
        y_ray = y_int + t * dy_glass
        z_ray = z_int + t * dz_glass
        r2 = y_ray * y_ray
        inner = 1.0 - c2 * c2 * r2
        if inner < 1e-30:
            break
        sqrt_inner = np.sqrt(inner)
        sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
        z_S2 = ct_val + sag_S2
        f = z_ray - z_S2
        # df/dt = dz_glass - dz_S2/dt
        dsag_dr = c2 * y_ray / sqrt_inner
        dz_S2_dt = dsag_dr * dy_glass
        df_dt = dz_glass - dz_S2_dt
        if abs(df_dt) < 1e-30:
            break
        t_new = t - f / df_dt
        if abs(t_new - t) < 1e-12:
            break
        t = t_new

    y_S2 = y_int + t * dy_glass
    z_S2 = z_int + t * dz_glass

    # S2 surface normal at intersection
    # n̂ = (-dsag/dy, 1)/norm points into air (direction of propagation at S2)
    r2_S2 = y_S2 * y_S2
    inner_S2 = max(1.0 - c2 * c2 * r2_S2, 1e-30)
    sqrt_S2 = np.sqrt(inner_S2)
    dsag_S2 = c2 * y_S2 / sqrt_S2  # dz_S2/dy (signed)
    norm_S2 = np.sqrt(1.0 + dsag_S2 * dsag_S2)
    ny_S2 = -dsag_S2 / norm_S2  # into air (+z side)
    nz_S2 = 1.0 / norm_S2

    # Refraction at S2 (glass → air)
    norm_g2 = np.sqrt(dy_glass * dy_glass + dz_glass * dz_glass)
    dy_g_n = dy_glass / norm_g2
    dz_g_n = dz_glass / norm_g2
    cos_i2 = dy_g_n * ny_S2 + dz_g_n * nz_S2
    sin_i2_sq = max(0.0, 1.0 - cos_i2 * cos_i2)
    sin_i2 = np.sqrt(sin_i2_sq)
    sin_t2 = ng * sin_i2
    if abs(sin_t2) >= 1.0:
        return y_S2, theta_glass  # TIR
    cos_t2 = np.sqrt(1.0 - sin_t2 * sin_t2)

    # Vector Snell's law: d_t = (ng/1)*d_i + (cos_θt - ng*cos_θi)*n̂
    ratio2 = ng
    factor2 = cos_t2 - ratio2 * cos_i2
    dy_out = ratio2 * dy_g_n + factor2 * ny_S2
    dz_out = ratio2 * dz_g_n + factor2 * nz_S2
    theta_out = dy_out / dz_out if abs(dz_out) > 1e-30 else 0.0

    # Map y to S2 vertex plane (z = ct)
    y_out = y_S2 + theta_out * (ct_val - z_S2)
    return y_out, theta_out


def compute_local_abcd(y0, theta0, ng, ct_val, c1, kappa1, coeffs1, c2=0.0,
                       delta=1e-5):
    """Compute local ABCD matrix at (y0, theta0) via central finite differences.

    Traces rays at (y0 ± δ, theta0) and (y0, theta0 ± δ) through the thick
    asphere to extract the Jacobian of the (y_out, theta_out) mapping.

    Returns:
        2x2 numpy array [[A, B], [C, D]]
    """
    # Central differences for y
    y_p, th_p = _trace_ray_asphere_yt(y0 + delta, theta0, ng, ct_val,
                                       c1, kappa1, coeffs1, c2)
    y_m, th_m = _trace_ray_asphere_yt(y0 - delta, theta0, ng, ct_val,
                                       c1, kappa1, coeffs1, c2)
    A = (y_p - y_m) / (2.0 * delta)
    C = (th_p - th_m) / (2.0 * delta)

    # Central differences for theta
    y_p2, th_p2 = _trace_ray_asphere_yt(y0, theta0 + delta, ng, ct_val,
                                         c1, kappa1, coeffs1, c2)
    y_m2, th_m2 = _trace_ray_asphere_yt(y0, theta0 - delta, ng, ct_val,
                                         c1, kappa1, coeffs1, c2)
    B = (y_p2 - y_m2) / (2.0 * delta)
    D = (th_p2 - th_m2) / (2.0 * delta)

    return np.array([[A, B], [C, D]])


def _trace_ray_half_trip_yt(y_in, theta_in, ng, ct_val, c1, kappa1, coeffs1,
                             d2_val, c2=0.0):
    """Trace meridional ray at arbitrary (y, theta) through half-trip, returning OPL.

    Half-trip: S1 reference plane (z=0) → asphere S1 → glass → S2 → air → M2.
    Combines vector Snell's law refraction (from _trace_ray_asphere_yt) with
    OPL tracking (from _trace_ray_half_trip).

    Parameters:
        y_in: ray height at S1 reference plane (z=0), mm
        theta_in: ray slope dy/dz at S1 (in air), rad
        ng: glass refractive index
        ct_val: center thickness, mm
        c1: curvature of S1 (1/R1), 1/mm
        kappa1: conic constant of S1
        coeffs1: {power: coeff} dict for even asphere terms on S1
        d2_val: air gap from S2 vertex to M2, mm
        c2: curvature of S2 (1/R2), 1/mm (0 for flat)

    Returns:
        Total OPL from S1 reference plane to M2 (mm).
    """
    # --- Step 1: Find ray intersection with S1 surface ---
    # Ray in air: y(z) = y_in + theta_in * z, z increasing
    z_int = float(asphere_sag_vec(np.array([abs(y_in)]), c1, kappa1, coeffs1)[0])
    for _ in range(20):
        y_int = y_in + theta_in * z_int
        sag_y = float(asphere_sag_vec(np.array([abs(y_int)]), c1, kappa1, coeffs1)[0])
        f = z_int - sag_y
        sp_y = _sag_deriv(abs(y_int), c1, kappa1, coeffs1)
        if y_int < 0:
            sp_y = -sp_y
        df = 1.0 - sp_y * theta_in
        if abs(df) < 1e-30:
            break
        z_new = z_int - f / df
        if abs(z_new - z_int) < 1e-14:
            break
        z_int = z_new
    y_int = y_in + theta_in * z_int

    # OPL in air from z=0 to S1 surface
    norm_d_in = np.sqrt(1.0 + theta_in * theta_in)
    dz_in = 1.0 / norm_d_in
    opl_air_pre = z_int / dz_in  # geometric path (n_air = 1)

    # --- Step 2: Refraction at S1 (air → glass) via vector Snell's law ---
    sp = _sag_deriv(abs(y_int), c1, kappa1, coeffs1)
    if y_int < 0:
        sp = -sp
    norm_n = np.sqrt(1.0 + sp * sp)
    ny = -sp / norm_n
    nz = 1.0 / norm_n

    dy_in = theta_in / norm_d_in
    cos_i = dy_in * ny + dz_in * nz
    sin_i_sq = max(0.0, 1.0 - cos_i * cos_i)
    sin_i = np.sqrt(sin_i_sq)
    sin_t = sin_i / ng
    if abs(sin_t) >= 1.0:
        return opl_air_pre + ng * ct_val + d2_val  # TIR fallback
    cos_t = np.sqrt(1.0 - sin_t * sin_t)

    ratio = 1.0 / ng
    factor = cos_t - ratio * cos_i
    dy_glass = ratio * dy_in + factor * ny
    dz_glass = ratio * dz_in + factor * nz

    # --- Step 3: Propagation through glass to S2 ---
    if abs(c2) < 1e-15:
        # Flat S2 at z = ct
        if abs(dz_glass) < 1e-30:
            return opl_air_pre + ng * ct_val + d2_val
        t_glass = (ct_val - z_int) / dz_glass
        opl_glass = ng * t_glass
        y_S2 = y_int + dy_glass * t_glass
        z_S2 = ct_val

        # Refraction at flat S2 (glass → air), normal = (0, 1)
        cos_i2 = dz_glass  # d_glass · (0,1)
        sin_i2_sq = max(0.0, 1.0 - cos_i2 * cos_i2)
        sin_t2 = ng * np.sqrt(sin_i2_sq)
        if abs(sin_t2) >= 1.0:
            return opl_air_pre + opl_glass + d2_val
        cos_t2 = np.sqrt(1.0 - sin_t2 * sin_t2)
        factor2 = cos_t2 - ng * cos_i2
        dy_out = ng * dy_glass + factor2 * 0.0  # ny_S2 = 0
        dz_out = ng * dz_glass + factor2 * 1.0  # nz_S2 = 1
        # Normalize (should already be unit, but ensure)
        norm_out = np.sqrt(dy_out * dy_out + dz_out * dz_out)
        if norm_out > 1e-30:
            dz_out /= norm_out

        # Air OPL from S2 to M2
        if abs(dz_out) < 1e-10:
            return opl_air_pre + opl_glass + d2_val
        opl_air_post = d2_val / dz_out
        return opl_air_pre + opl_glass + opl_air_post

    # --- Curved S2: Newton iteration for ray–surface intersection ---
    if abs(dz_glass) < 1e-30:
        return opl_air_pre + ng * ct_val + d2_val
    t = (ct_val - z_int) / dz_glass  # initial guess
    for _ in range(20):
        y_ray = y_int + t * dy_glass
        z_ray = z_int + t * dz_glass
        r2 = y_ray * y_ray
        inner = 1.0 - c2 * c2 * r2
        if inner < 1e-30:
            break
        sqrt_inner = np.sqrt(inner)
        sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
        z_S2_surf = ct_val + sag_S2
        f = z_ray - z_S2_surf
        dsag_dr = c2 * y_ray / sqrt_inner
        dz_S2_dt = dsag_dr * dy_glass
        df_dt = dz_glass - dz_S2_dt
        if abs(df_dt) < 1e-30:
            break
        t_new = t - f / df_dt
        if abs(t_new - t) < 1e-12:
            break
        t = t_new

    opl_glass = ng * t
    y_S2 = y_int + t * dy_glass
    z_S2 = z_int + t * dz_glass

    # S2 surface normal at intersection
    r2_S2 = y_S2 * y_S2
    inner_S2 = max(1.0 - c2 * c2 * r2_S2, 1e-30)
    sqrt_S2 = np.sqrt(inner_S2)
    dsag_S2 = c2 * y_S2 / sqrt_S2
    norm_S2 = np.sqrt(1.0 + dsag_S2 * dsag_S2)
    ny_S2 = -dsag_S2 / norm_S2
    nz_S2 = 1.0 / norm_S2

    # Refraction at S2 (glass → air)
    cos_i2 = dy_glass * ny_S2 + dz_glass * nz_S2
    sin_i2_sq = max(0.0, 1.0 - cos_i2 * cos_i2)
    sin_t2 = ng * np.sqrt(sin_i2_sq)
    if abs(sin_t2) >= 1.0:
        sag_S2_val = c2 * r2_S2 / (1.0 + sqrt_S2)
        return opl_air_pre + opl_glass + d2_val
    cos_t2 = np.sqrt(1.0 - sin_t2 * sin_t2)

    ratio2 = ng
    factor2 = cos_t2 - ratio2 * cos_i2
    dy_out = ratio2 * dy_glass + factor2 * ny_S2
    dz_out = ratio2 * dz_glass + factor2 * nz_S2

    # Air OPL from S2 surface to M2 at z = ct + d2
    sag_S2_val = c2 * r2_S2 / (1.0 + sqrt_S2)
    dz_to_M2 = d2_val - sag_S2_val
    if abs(dz_out) < 1e-10:
        return opl_air_pre + opl_glass + d2_val
    opl_air_post = dz_to_M2 / dz_out

    return opl_air_pre + opl_glass + opl_air_post


def _trace_ray_half_trip_yt_vec(y_in, theta_in, ng, ct_val, c1, kappa1,
                                 coeffs1, d2_val, c2=0.0, r_perp=0.0,
                                 return_state=False, return_aoi=False,
                                 return_tilt=False):
    """Vectorized ray trace at arrays of (y, theta).

    Same physics as _trace_ray_half_trip_yt but operates on 1-D arrays
    (or any broadcastable ndarrays) of y_in and theta_in simultaneously.

    When r_perp > 0, models a sagittal ray at fixed perpendicular offset
    from the lens axis.  The effective radial position on the asphere is
    r_eff = sqrt(y^2 + r_perp^2), and the surface slope in y is
    (dz/dr)(y / r_eff).  For r_perp=0 this reduces to the meridional trace.

    Parameters:
        y_in: ndarray of ray heights at S1 reference plane (mm)
        theta_in: ndarray of ray slopes dy/dz at S1 (rad), same shape as y_in
        (remaining parameters same as scalar version)
        return_state: if True, return (OPL, y_M2, theta_M2) giving the
            full ray state at the M2 mirror plane.
        return_aoi: if True, append (aoi_S1, aoi_S2) in radians to the
            return tuple.  aoi_S1 is the air-side AOI at S1, aoi_S2 at S2.

    Returns:
        OPL: ndarray of total OPL from S1 reference plane to M2 (mm),
             same shape as y_in.
        If return_state=True: (OPL, y_M2, theta_M2) where y_M2 and theta_M2
             are the ray position and slope at M2.
        If return_aoi=True: additional (aoi_S1, aoi_S2) appended to tuple.
    """
    y_in = np.asarray(y_in, dtype=float)
    theta_in = np.asarray(theta_in, dtype=float)
    shape = np.broadcast_shapes(y_in.shape, theta_in.shape)
    y_in = np.broadcast_to(y_in, shape).copy()
    theta_in = np.broadcast_to(theta_in, shape).copy()
    flat_y = y_in.ravel()
    flat_th = theta_in.ravel()
    N = flat_y.size

    # Fallback OPL used for TIR or degenerate rays
    opl_fallback = ct_val + ng * ct_val + d2_val

    # --- Step 1: Newton iteration to find ray-surface intersection on S1 ---
    rp2 = r_perp * r_perp  # perpendicular offset squared (0 for meridional)
    z_int = asphere_sag_vec(np.sqrt(flat_y * flat_y + rp2), c1, kappa1, coeffs1)
    for _ in range(20):
        y_int = flat_y + flat_th * z_int
        r_eff = np.sqrt(y_int * y_int + rp2)
        sag_y = asphere_sag_vec(r_eff, c1, kappa1, coeffs1)
        f = z_int - sag_y
        r_eff_safe = np.where(r_eff < 1e-30, 1.0, r_eff)
        sp_y = _sag_deriv_vec(r_eff, c1, kappa1, coeffs1) * y_int / r_eff_safe
        df = 1.0 - sp_y * flat_th
        # Protect against zero derivative
        safe = np.abs(df) > 1e-30
        z_new = np.where(safe, z_int - f / np.where(safe, df, 1.0), z_int)
        converged = np.abs(z_new - z_int) < 1e-14
        z_int = z_new
        if np.all(converged):
            break
    y_int = flat_y + flat_th * z_int

    # OPL in air from z=0 to S1 surface
    norm_d_in = np.sqrt(1.0 + flat_th * flat_th)
    dz_in = 1.0 / norm_d_in
    opl_air_pre = z_int * norm_d_in  # z / (1/norm) = z * norm

    # --- Step 2: Refraction at S1 (air -> glass) via vector Snell's law ---
    r_eff_post = np.sqrt(y_int * y_int + rp2)
    r_eff_post_safe = np.where(r_eff_post < 1e-30, 1.0, r_eff_post)
    sp = _sag_deriv_vec(r_eff_post, c1, kappa1, coeffs1) * y_int / r_eff_post_safe
    norm_n = np.sqrt(1.0 + sp * sp)
    ny = -sp / norm_n
    nz = 1.0 / norm_n

    dy_in = flat_th / norm_d_in
    cos_i = dy_in * ny + dz_in * nz
    sin_i_sq = np.maximum(0.0, 1.0 - cos_i * cos_i)
    sin_t = np.sqrt(sin_i_sq) / ng
    tir_mask = np.abs(sin_t) >= 1.0
    sin_t = np.where(tir_mask, 0.0, sin_t)  # placeholder for TIR rays
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))

    # AOI at S1 (air side)
    if return_aoi:
        aoi_S1 = np.arccos(np.clip(np.abs(cos_i), 0.0, 1.0))
    # Surface tilt at S1 (angle between surface normal and optical axis)
    if return_tilt:
        tilt_S1 = np.arccos(np.clip(np.abs(nz), 0.0, 1.0))

    ratio = 1.0 / ng
    factor = cos_t - ratio * cos_i
    dy_glass = ratio * dy_in + factor * ny
    dz_glass = ratio * dz_in + factor * nz

    # --- Step 3: Propagation through glass to S2 ---
    if abs(c2) < 1e-15:
        # --- Flat S2 at z = ct ---
        dz_glass_safe = np.where(np.abs(dz_glass) < 1e-30, 1.0, dz_glass)
        t_glass = (ct_val - z_int) / dz_glass_safe
        opl_glass = ng * t_glass
        y_S2 = y_int + dy_glass * t_glass

        # Refraction at flat S2 (glass -> air), normal = (0, 1)
        cos_i2 = dz_glass
        sin_i2_sq = np.maximum(0.0, 1.0 - cos_i2 * cos_i2)
        sin_t2 = ng * np.sqrt(sin_i2_sq)
        tir2_mask = np.abs(sin_t2) >= 1.0
        sin_t2_safe = np.where(tir2_mask, 0.0, sin_t2)
        cos_t2 = np.sqrt(np.maximum(0.0, 1.0 - sin_t2_safe * sin_t2_safe))

        factor2 = cos_t2 - ng * cos_i2
        dy_out = ng * dy_glass  # ny_S2 = 0
        dz_out = ng * dz_glass + factor2 * 1.0
        norm_out = np.sqrt(dy_out * dy_out + dz_out * dz_out)
        norm_out = np.where(norm_out < 1e-30, 1.0, norm_out)
        dz_out = dz_out / norm_out

        dz_out_safe = np.where(np.abs(dz_out) < 1e-10, 1.0, dz_out)
        opl_air_post = d2_val / dz_out_safe

        opl = opl_air_pre + opl_glass + opl_air_post
        # Apply fallbacks for degenerate rays
        opl = np.where(tir_mask, opl_air_pre + ng * ct_val + d2_val, opl)
        opl = np.where(tir2_mask & ~tir_mask,
                       opl_air_pre + opl_glass + d2_val, opl)
        # AOI at S2 (air-side angle, via Snell from glass-side cos_i2)
        if return_aoi:
            aoi_S2 = np.arccos(np.clip(cos_t2, 0.0, 1.0))
            aoi_S1_out = aoi_S1.reshape(shape)
            aoi_S2_out = aoi_S2.reshape(shape)
        # Surface tilt at S2: flat S2 → tilt = 0
        if return_tilt:
            tilt_S1_out = tilt_S1.reshape(shape)
            tilt_S2_out = np.zeros(shape)
        if return_state:
            # Ray state at M2: position and slope in air after S2
            dy_out_n = dy_out / norm_out  # already normalized dz_out above
            theta_air = dy_out_n / dz_out_safe
            y_M2 = y_S2 + theta_air * d2_val  # flat S2: propagate from z=ct to M2
            # Fallback for TIR rays
            theta_air = np.where(tir_mask | tir2_mask, 0.0, theta_air)
            y_M2 = np.where(tir_mask | tir2_mask, 0.0, y_M2)
            ret = [opl.reshape(shape), y_M2.reshape(shape),
                   theta_air.reshape(shape)]
            if return_aoi:
                ret.extend([aoi_S1_out, aoi_S2_out])
            if return_tilt:
                ret.extend([tilt_S1_out, tilt_S2_out])
            return tuple(ret)
        ret = [opl.reshape(shape)]
        if return_aoi:
            ret.extend([aoi_S1_out, aoi_S2_out])
        if return_tilt:
            ret.extend([tilt_S1_out, tilt_S2_out])
        return tuple(ret) if len(ret) > 1 else ret[0]

    # --- Curved S2: Newton iteration for ray-surface intersection ---
    dz_glass_safe = np.where(np.abs(dz_glass) < 1e-30, 1.0, dz_glass)
    t = (ct_val - z_int) / dz_glass_safe
    for _ in range(20):
        y_ray = y_int + t * dy_glass
        z_ray = z_int + t * dz_glass
        r2 = y_ray * y_ray + rp2
        inner = 1.0 - c2 * c2 * r2
        inner = np.maximum(inner, 1e-30)
        sqrt_inner = np.sqrt(inner)
        sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
        z_S2_surf = ct_val + sag_S2
        f = z_ray - z_S2_surf
        dsag_dr = c2 * y_ray / sqrt_inner
        dz_S2_dt = dsag_dr * dy_glass
        df_dt = dz_glass - dz_S2_dt
        safe = np.abs(df_dt) > 1e-30
        t_new = np.where(safe, t - f / np.where(safe, df_dt, 1.0), t)
        converged = np.abs(t_new - t) < 1e-12
        t = t_new
        if np.all(converged):
            break

    opl_glass = ng * t
    y_S2 = y_int + t * dy_glass

    # S2 surface normal at intersection
    r2_S2 = y_S2 * y_S2 + rp2
    inner_S2 = np.maximum(1.0 - c2 * c2 * r2_S2, 1e-30)
    sqrt_S2 = np.sqrt(inner_S2)
    dsag_S2 = c2 * y_S2 / sqrt_S2
    norm_S2 = np.sqrt(1.0 + dsag_S2 * dsag_S2)
    ny_S2 = -dsag_S2 / norm_S2
    nz_S2 = 1.0 / norm_S2

    # Refraction at S2 (glass -> air)
    cos_i2 = dy_glass * ny_S2 + dz_glass * nz_S2
    sin_i2_sq = np.maximum(0.0, 1.0 - cos_i2 * cos_i2)
    sin_t2 = ng * np.sqrt(sin_i2_sq)
    tir2_mask = np.abs(sin_t2) >= 1.0
    sin_t2_safe = np.where(tir2_mask, 0.0, sin_t2)
    cos_t2 = np.sqrt(np.maximum(0.0, 1.0 - sin_t2_safe * sin_t2_safe))

    ratio2 = ng
    factor2 = cos_t2 - ratio2 * cos_i2
    dy_out = ratio2 * dy_glass + factor2 * ny_S2
    dz_out = ratio2 * dz_glass + factor2 * nz_S2

    # Air OPL from S2 surface to M2
    sag_S2_val = c2 * r2_S2 / (1.0 + sqrt_S2)
    dz_to_M2 = d2_val - sag_S2_val
    dz_out_safe = np.where(np.abs(dz_out) < 1e-10, 1.0, dz_out)
    opl_air_post = dz_to_M2 / dz_out_safe

    opl = opl_air_pre + opl_glass + opl_air_post
    opl = np.where(tir_mask, opl_air_pre + ng * ct_val + d2_val, opl)
    opl = np.where(tir2_mask & ~tir_mask,
                   opl_air_pre + opl_glass + d2_val, opl)
    # AOI at S2 (air-side angle, via Snell from glass-side cos_i2)
    if return_aoi:
        aoi_S2 = np.arccos(np.clip(cos_t2, 0.0, 1.0))
        aoi_S1_out = aoi_S1.reshape(shape)
        aoi_S2_out = aoi_S2.reshape(shape)
    # Surface tilt at S2 (curved)
    if return_tilt:
        tilt_S1_out = tilt_S1.reshape(shape)
        tilt_S2_out = np.arccos(np.clip(np.abs(nz_S2), 0.0, 1.0)).reshape(shape)
    if return_state:
        # Ray state at M2: position and slope in air after S2
        norm_out = np.sqrt(dy_out * dy_out + dz_out * dz_out)
        norm_out = np.where(norm_out < 1e-30, 1.0, norm_out)
        dy_out_n = dy_out / norm_out
        dz_out_n = dz_out / norm_out
        dz_out_n_safe = np.where(np.abs(dz_out_n) < 1e-10, 1.0, dz_out_n)
        theta_air = dy_out_n / dz_out_n_safe
        # Propagate from S2 surface to M2: distance dz_to_M2 along z
        y_M2 = y_S2 + theta_air * dz_to_M2
        # Fallback for TIR rays
        theta_air = np.where(tir_mask | tir2_mask, 0.0, theta_air)
        y_M2 = np.where(tir_mask | tir2_mask, 0.0, y_M2)
        ret = [opl.reshape(shape), y_M2.reshape(shape),
               theta_air.reshape(shape)]
        if return_aoi:
            ret.extend([aoi_S1_out, aoi_S2_out])
        if return_tilt:
            ret.extend([tilt_S1_out, tilt_S2_out])
        return tuple(ret)
    ret = [opl.reshape(shape)]
    if return_aoi:
        ret.extend([aoi_S1_out, aoi_S2_out])
    if return_tilt:
        ret.extend([tilt_S1_out, tilt_S2_out])
    return tuple(ret) if len(ret) > 1 else ret[0]


# ================================================================
# Reverse ray trace: S2 → backward asphere → air → M1
# ================================================================

def _trace_ray_half_trip_reverse(r_in, ng, ct_val, c1, kappa1, coeffs1,
                                  d1_val, c2=0.0):
    """Trace ray from S2 (height r_in, zero angle) backward through lens to M1.

    Reverse of _trace_ray_half_trip: enters at S2 vertex reference plane,
    traverses the asphere backward (S2 → glass → S1), then propagates
    through air distance d1_val to flat mirror M1.

    Uses forward z coordinates: z=0 at S1 vertex, z=ct at S2 vertex.
    The ray enters at z=ct going LEFT (-z direction).

    Returns total OPL from S2 reference plane to M1.
    """
    r = abs(r_in)

    # --- S2 entering surface (spherical, curvature c2) ---
    if abs(c2) < 1e-15:
        # Flat S2
        sag_S2_r = 0.0
        alpha_S2 = 0.0
    else:
        r2 = r * r
        inner = 1.0 - c2**2 * r2
        if inner < 1e-30:
            return ng * ct_val + d1_val
        sqrt_inner = np.sqrt(inner)
        sag_S2_r = c2 * r2 / (1.0 + sqrt_inner)
        sp_S2 = c2 * r / sqrt_inner
        alpha_S2 = np.arctan(abs(sp_S2))

    # Refraction at S2 (air → glass from right side)
    sin_theta_t = np.sin(alpha_S2) / ng
    if sin_theta_t >= 1.0:
        return ng * ct_val + d1_val
    theta_t = np.arcsin(sin_theta_t)
    beta = alpha_S2 - theta_t  # ray angle from -z in glass

    cos_beta = np.cos(beta)
    sin_beta = np.sin(beta)
    if cos_beta < 1e-10:
        return ng * ct_val + d1_val

    # Air gap from S2 vertex to S2 surface: -sag_S2_r (positive for c2 < 0)
    opl_air_pre = -sag_S2_r

    # --- Glass propagation: Newton iteration for S1 intersection ---
    # Ray in glass (forward z coords):
    #   z(t) = (ct + sag_S2_r) - t*cos_beta  (going left)
    #   y(t) = r - t*sin_beta                 (going inward)
    # S1 surface: z = sag_S1(|y|)
    z_start = ct_val + sag_S2_r  # z_fwd of S2 surface
    t = z_start / cos_beta  # initial guess: S1 at z=0

    for _ in range(20):
        r_ray = r - t * sin_beta
        z_ray = z_start - t * cos_beta
        r_abs = abs(r_ray)
        sag_S1 = float(asphere_sag_vec(np.array([r_abs]), c1, kappa1, coeffs1)[0])
        f = z_ray - sag_S1
        dsag_dr = _sag_deriv(r_abs, c1, kappa1, coeffs1)
        sign_r = 1.0 if r_ray >= 0 else -1.0
        # df/dt = -cos_beta - dsag/dr * dr/dt = -cos_beta + dsag_dr * sin_beta * sign_r
        df_dt = -cos_beta + dsag_dr * sin_beta * sign_r
        if abs(df_dt) < 1e-30:
            break
        t_new = t - f / df_dt
        if abs(t_new - t) < 1e-12:
            break
        t = t_new

    opl_glass = ng * t

    # --- Refraction at S1 (glass → air from inside) ---
    r_S1 = r - t * sin_beta
    r_S1_abs = abs(r_S1)
    sag_S1_val = float(asphere_sag_vec(np.array([r_S1_abs]), c1, kappa1, coeffs1)[0])
    dsag_S1_dr = _sag_deriv(r_S1_abs, c1, kappa1, coeffs1)
    alpha_S1 = np.arctan(abs(dsag_S1_dr))

    # Angle of incidence at S1: ray at beta from -z, surface normal at alpha_S1
    # from -z (outward, toward air on the left). Both deflections are in opposite
    # transverse directions, so theta_i = beta + alpha_S1.
    theta_i1 = beta + alpha_S1
    sin_theta_t1 = ng * np.sin(theta_i1)
    if abs(sin_theta_t1) >= 1.0:
        return opl_air_pre + opl_glass + d1_val
    theta_t1 = np.arcsin(sin_theta_t1)
    gamma = theta_t1 - alpha_S1  # exit ray angle from -z in air

    # --- Air propagation to M1 at distance d1 from S1 vertex ---
    # S1 surface at z_fwd = sag_S1_val, M1 at z_fwd = -d1_val
    # z-distance (going left): sag_S1_val + d1_val
    dz_air = sag_S1_val + d1_val
    cos_gamma = np.cos(gamma)
    if cos_gamma < 1e-10:
        return opl_air_pre + opl_glass + d1_val
    opl_air_post = dz_air / cos_gamma

    return opl_air_pre + opl_glass + opl_air_post


def _trace_ray_half_trip_yt_vec_reverse(y_in, theta_in, ng, ct_val, c1, kappa1,
                                         coeffs1, d1_val, c2=0.0, r_perp=0.0):
    """Vectorized reverse ray trace at arrays of (y, theta).

    Reverse of _trace_ray_half_trip_yt_vec: enters at S2 reference plane,
    traverses the asphere backward (S2 → glass → S1), then propagates
    through air distance d1_val to flat mirror M1.

    When r_perp > 0, models a sagittal ray at fixed perpendicular offset.
    The effective radial position on the asphere surfaces is
    r_eff = sqrt(y^2 + r_perp^2).

    Parameters:
        y_in: ndarray of ray heights at S2 reference plane (mm)
        theta_in: ndarray of ray slopes dy/dz at S2 (rad), same shape as y_in
                  (positive theta = ray tilted toward +y, going LEFT)
        ng, ct_val, c1, kappa1, coeffs1, d1_val, c2: asphere lens parameters
        r_perp: perpendicular offset for sagittal trace (mm), default 0

    Returns:
        OPL: ndarray of total OPL from S2 reference plane to M1 (mm).
    """
    y_in = np.asarray(y_in, dtype=float)
    theta_in = np.asarray(theta_in, dtype=float)
    shape = np.broadcast_shapes(y_in.shape, theta_in.shape)
    y_in = np.broadcast_to(y_in, shape).copy()
    theta_in = np.broadcast_to(theta_in, shape).copy()
    flat_y = y_in.ravel()
    flat_th = theta_in.ravel()
    N = flat_y.size

    opl_fallback = ct_val + ng * ct_val + d1_val
    rp2 = r_perp * r_perp

    # --- Step 1: Newton iteration for ray-S2 intersection ---
    # S2 surface: z_fwd = ct + sag_S2(r), where sag_S2 = c2*r²/(1+√(1-c2²r²))
    # The ray enters from the right at z = ct (S2 vertex), going LEFT.
    # In reversed coordinates: z_rev = ct - z_fwd, z_rev increases leftward.
    # z_rev(S2 surface) = -sag_S2(r)
    # Ray in air (going left, parametrized by z_rev):
    #   y(z_rev) = y_in + theta_in * z_rev
    # (theta_in is the slope in the -z_fwd direction, same as +z_rev direction)
    if abs(c2) < 1e-15:
        # Flat S2 at z = ct: no iteration, intersection at z_rev = 0
        y_int_S2 = flat_y.copy()
        z_rev_S2 = np.zeros(N)
        opl_air_pre = np.zeros(N)
        # Refraction at flat S2: use vector Snell's law
        norm_d_in = np.sqrt(1.0 + flat_th * flat_th)
        dz_in = 1.0 / norm_d_in  # component along z_rev (+leftward)
        dy_in = flat_th / norm_d_in
        # Normal: (0, 1) in z_rev direction (into glass)
        cos_i = dz_in
        sin_i_sq = np.maximum(0.0, 1.0 - cos_i * cos_i)
        sin_t = np.sqrt(sin_i_sq) / ng
        tir_mask = np.abs(sin_t) >= 1.0
        sin_t = np.where(tir_mask, 0.0, sin_t)
        cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))
        ratio = 1.0 / ng
        factor = cos_t - ratio * cos_i
        # d_glass = ratio*d_in + factor*n_hat; n_hat = (0, 1)
        dy_glass = ratio * dy_in
        dz_glass = ratio * dz_in + factor * 1.0
    else:
        # Curved S2: Newton for ray-surface intersection
        # z_rev_S2 = -sag_S2(r_eff)
        r_eff0 = np.sqrt(flat_y * flat_y + rp2)
        sag0 = c2 * r_eff0**2 / (1.0 + np.sqrt(np.maximum(
            1.0 - c2**2 * r_eff0**2, 1e-30)))
        z_rev_S2 = -sag0  # initial guess
        for _ in range(20):
            y_int = flat_y + flat_th * z_rev_S2
            r_eff = np.sqrt(y_int * y_int + rp2)
            r2 = r_eff * r_eff
            inner = np.maximum(1.0 - c2**2 * r2, 1e-30)
            sqrt_inner = np.sqrt(inner)
            sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
            f = z_rev_S2 - (-sag_S2)  # z_rev = -sag_S2 at surface
            # df/dz_rev = 1 - d(-sag_S2)/dz_rev
            # d(-sag_S2)/dz_rev = -(dsag/dr_eff)*(dr_eff/dy)*(dy/dz_rev)
            dsag_dr = c2 * r_eff / sqrt_inner
            r_eff_safe = np.where(r_eff < 1e-30, 1.0, r_eff)
            dr_dy = y_int / r_eff_safe
            df = 1.0 + dsag_dr * dr_dy * flat_th
            safe = np.abs(df) > 1e-30
            z_new = np.where(safe, z_rev_S2 - f / np.where(safe, df, 1.0),
                             z_rev_S2)
            converged = np.abs(z_new - z_rev_S2) < 1e-14
            z_rev_S2 = z_new
            if np.all(converged):
                break
        y_int_S2 = flat_y + flat_th * z_rev_S2

        # OPL in air from S2 vertex to S2 surface
        norm_d_in = np.sqrt(1.0 + flat_th * flat_th)
        opl_air_pre = z_rev_S2 * norm_d_in  # z_rev / (1/norm) = z_rev * norm

        # Refraction at S2 (air → glass) via vector Snell's law
        # S2 surface normal: pointing into glass (+z_rev direction)
        # In forward z: S2 sag slope = c2*y/√(inner). In z_rev, slope is negated.
        r_eff_post = np.sqrt(y_int_S2 * y_int_S2 + rp2)
        r_eff_post_safe = np.where(r_eff_post < 1e-30, 1.0, r_eff_post)
        inner_S2 = np.maximum(1.0 - c2**2 * r_eff_post**2, 1e-30)
        sqrt_S2 = np.sqrt(inner_S2)
        # Slope of S2 in forward z: dsag/dy = c2*y/√(inner)
        # In z_rev coords, slope is negated: dz_rev_surface/dy = -dsag/dy
        sp_S2 = -(c2 * y_int_S2 / sqrt_S2)  # slope in z_rev coords (signed)
        norm_n = np.sqrt(1.0 + sp_S2 * sp_S2)
        ny = -sp_S2 / norm_n
        nz = 1.0 / norm_n

        dz_in = 1.0 / norm_d_in
        dy_in = flat_th / norm_d_in
        cos_i = dy_in * ny + dz_in * nz
        sin_i_sq = np.maximum(0.0, 1.0 - cos_i * cos_i)
        sin_t = np.sqrt(sin_i_sq) / ng
        tir_mask = np.abs(sin_t) >= 1.0
        sin_t = np.where(tir_mask, 0.0, sin_t)
        cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))
        ratio = 1.0 / ng
        factor = cos_t - ratio * cos_i
        dy_glass = ratio * dy_in + factor * ny
        dz_glass = ratio * dz_in + factor * nz

    # --- Step 2: Glass propagation to S1, Newton iteration ---
    # In z_rev coords: S2 surface at z_rev_S2, S1 vertex at z_rev = ct,
    # S1 surface at z_rev = ct - sag_S1(r_eff)
    # Ray in glass: z_rev(t) = z_rev_S2 + t*dz_glass, y(t) = y_int_S2 + t*dy_glass
    # Find t where z_rev(t) = ct - sag_S1(r_eff(t))
    if abs(c2) < 1e-15:
        # For flat S2, z_rev_S2 = 0
        z_start = np.zeros(N)
    else:
        z_start = z_rev_S2

    dz_glass_safe = np.where(np.abs(dz_glass) < 1e-30, 1.0, dz_glass)
    # Initial guess: S1 at z_rev = ct (vertex)
    t = (ct_val - z_start) / dz_glass_safe
    for _ in range(20):
        y_ray = y_int_S2 + t * dy_glass
        z_rev_ray = z_start + t * dz_glass
        r_eff = np.sqrt(y_ray * y_ray + rp2)
        sag_S1 = asphere_sag_vec(r_eff, c1, kappa1, coeffs1)
        z_rev_S1 = ct_val - sag_S1  # S1 surface in z_rev coords
        f = z_rev_ray - z_rev_S1
        # df/dt = dz_glass - d(z_rev_S1)/dt
        # d(z_rev_S1)/dt = -dsag_S1/dr * dr/dt
        r_eff_safe = np.where(r_eff < 1e-30, 1.0, r_eff)
        dsag_dr = _sag_deriv_vec(r_eff, c1, kappa1, coeffs1) * y_ray / r_eff_safe
        dz_S1_dt = -dsag_dr * dy_glass
        df_dt = dz_glass - dz_S1_dt
        safe = np.abs(df_dt) > 1e-30
        t_new = np.where(safe, t - f / np.where(safe, df_dt, 1.0), t)
        converged = np.abs(t_new - t) < 1e-12
        t = t_new
        if np.all(converged):
            break

    opl_glass = ng * t
    y_S1 = y_int_S2 + t * dy_glass

    # --- Step 3: Refraction at S1 (glass → air) ---
    # S1 surface normal in z_rev coords: points into air (+z_rev direction,
    # i.e., further LEFT, toward M1)
    # S1 sag in z_rev: z_rev_S1 = ct - sag_S1(r). Slope:
    # dz_rev_S1/dy = -dsag_S1/dy = -dsag_S1/dr * y/r_eff
    r_eff_S1 = np.sqrt(y_S1 * y_S1 + rp2)
    r_eff_S1_safe = np.where(r_eff_S1 < 1e-30, 1.0, r_eff_S1)
    sp_S1 = -(_sag_deriv_vec(r_eff_S1, c1, kappa1, coeffs1)
              * y_S1 / r_eff_S1_safe)  # slope in z_rev
    norm_S1 = np.sqrt(1.0 + sp_S1 * sp_S1)
    ny_S1 = -sp_S1 / norm_S1
    nz_S1 = 1.0 / norm_S1

    # Glass → air: Snell's law
    cos_i2 = dy_glass * ny_S1 + dz_glass * nz_S1
    sin_i2_sq = np.maximum(0.0, 1.0 - cos_i2 * cos_i2)
    sin_t2 = ng * np.sqrt(sin_i2_sq)
    tir2_mask = np.abs(sin_t2) >= 1.0
    sin_t2_safe = np.where(tir2_mask, 0.0, sin_t2)
    cos_t2 = np.sqrt(np.maximum(0.0, 1.0 - sin_t2_safe * sin_t2_safe))

    ratio2 = ng
    factor2 = cos_t2 - ratio2 * cos_i2
    dy_out = ratio2 * dy_glass + factor2 * ny_S1
    dz_out = ratio2 * dz_glass + factor2 * nz_S1

    # --- Step 4: Air propagation to M1 ---
    # In z_rev coords: S1 surface at z_rev = ct - sag_S1,
    # M1 at z_rev = ct + d1_val
    # z_rev distance: d1_val + sag_S1(r_eff_S1)
    sag_S1_val = asphere_sag_vec(r_eff_S1, c1, kappa1, coeffs1)
    dz_to_M1 = d1_val + sag_S1_val
    dz_out_safe = np.where(np.abs(dz_out) < 1e-10, 1.0, dz_out)
    opl_air_post = dz_to_M1 / dz_out_safe

    opl = opl_air_pre + opl_glass + opl_air_post
    opl = np.where(tir_mask, opl_air_pre + ng * ct_val + d1_val, opl)
    opl = np.where(tir2_mask & ~tir_mask,
                   opl_air_pre + opl_glass + d1_val, opl)
    return opl.reshape(shape)


def build_opl_table(ng, ct_val, c1, kappa1, coeffs1, d2_val, c2,
                    r_max, theta_max, n_r=200, n_theta=31):
    """Build 2D OPL lookup table and per-radius paraxial tilt.

    Parameters:
        ng, ct_val, c1, kappa1, coeffs1, c2: asphere lens parameters
        d2_val: air gap S2 vertex to M2 (mm)
        r_max: max radial position on asphere (mm)
        theta_max: max meridional chief ray angle (rad)
        n_r, n_theta: grid dimensions (n_theta should be odd for theta=0 on grid)

    Returns:
        r_arr: (n_r,) radial positions
        theta_arr: (n_theta,) angle positions
        OPL_2d: (n_r, n_theta) OPL values
        opl_zero: (n_r,) OPL at theta=0 for each r
        tilt_arr: (n_r,) dOPL/dtheta at theta=0 for each r
    """
    r_arr = np.linspace(0, r_max, n_r)
    # Ensure odd n_theta so theta=0 is on the grid
    if n_theta % 2 == 0:
        n_theta += 1
    theta_arr = np.linspace(-theta_max, theta_max, n_theta)
    R_grid, TH_grid = np.meshgrid(r_arr, theta_arr, indexing='ij')
    OPL_2d = _trace_ray_half_trip_yt_vec(
        R_grid, TH_grid, ng, ct_val, c1, kappa1, coeffs1, d2_val, c2)

    # Zero-angle OPL (theta=0 column)
    j0 = n_theta // 2
    opl_zero = OPL_2d[:, j0].copy()

    # Per-radius tilt and focus: dOPL/dtheta, d²OPL/dtheta² at theta=0
    dtheta = theta_arr[j0 + 1] - theta_arr[j0]
    tilt_arr = (OPL_2d[:, j0 + 1] - OPL_2d[:, j0 - 1]) / (2.0 * dtheta)
    focus_arr = (OPL_2d[:, j0 + 1] - 2.0 * OPL_2d[:, j0]
                 + OPL_2d[:, j0 - 1]) / (dtheta * dtheta)

    return r_arr, theta_arr, OPL_2d, opl_zero, tilt_arr, focus_arr


def _trace_ray_short_arm(r_in, ng, ct_val, c1, kappa1, coeffs1, d2_val):
    """Trace ray through the full short arm: S1 → lens → 2*d2 → lens → S1'.

    For the unfolded cavity, the short arm is two lens traversals with
    2*d2 air gap in between. The first traversal enters at the curved S1
    surface; the second exits at the curved S1' surface (same profile).

    Sign convention: a converging lens (positive curvature) deflects rays at
    r > 0 TOWARD the axis. The slope in glass/air is NEGATIVE for r > 0.

    Input: ray at height r_in, angle 0 (parallel to z).
    Returns: (total_OPL, r_out) where r_out is the signed height at S1'.
    """
    r = abs(r_in)
    if r < 1e-15:
        # On-axis ray: no deflection, simple OPL
        return 2 * (ng * ct_val + d2_val), 0.0

    sag_r = float(asphere_sag_vec(np.array([r]), c1, kappa1, coeffs1)[0])
    sp = _sag_deriv(r, c1, kappa1, coeffs1)

    # --- Forward lens: S1 → S2 ---
    # Refraction at S1 (air→glass, curved surface with positive curvature)
    # Surface normal tilts toward -r; ray bends toward normal (toward axis).
    alpha = np.arctan(sp)  # surface normal angle from z
    sin_theta_t = np.sin(alpha) / ng
    if abs(sin_theta_t) >= 1.0:
        return 2 * (ng * ct_val + d2_val), -r  # TIR fallback
    theta_t = np.arcsin(sin_theta_t)
    beta = alpha - theta_t  # magnitude of ray angle from z in glass

    cos_beta = np.cos(beta)
    if cos_beta < 1e-10:
        return 2 * (ng * ct_val + d2_val), -r

    # Glass propagation to S2 (flat surface at z=ct)
    # Ray slope is -tan(beta) (toward axis)
    dz_glass_fwd = ct_val - sag_r
    glass_geom_fwd = dz_glass_fwd / cos_beta
    r_S2 = r - dz_glass_fwd * np.tan(beta)  # ray converges toward axis
    opl_fwd_lens = sag_r + ng * glass_geom_fwd

    # Refraction at S2 (glass→air, flat surface)
    # Normal along z, Snell: n*sin(beta) = sin(gamma)
    sin_gamma = ng * np.sin(beta)
    if abs(sin_gamma) >= 1.0:
        return opl_fwd_lens + 2 * d2_val + ng * ct_val, -r
    gamma = np.arcsin(sin_gamma)

    # --- Air gap: S2 → S2' (distance 2*d2) ---
    # Ray slope is -tan(gamma) (still toward axis)
    opl_air = 2 * d2_val / np.cos(gamma)
    r_S2p = r_S2 - 2 * d2_val * np.tan(gamma)

    # --- Backward lens: S2' → S1' ---
    # In the unfolded picture, the second lens is identical to the first
    # but traversed from flat (S2') to curved (S1') surface.
    # The ray enters at S2' with slope -tan(gamma) (toward axis).

    # Refraction at S2' (flat surface, air→glass)
    # Snell: sin(gamma) = n*sin(delta)
    delta = np.arcsin(np.sin(gamma) / ng)  # magnitude of angle in glass
    cos_delta = np.cos(delta)
    # Ray slope in glass: -tan(delta) (still toward axis)

    # Glass propagation from S2' to S1' (curved surface)
    # S1' has same sag profile as S1. The glass extends from z=0 (S2')
    # to z = ct - sag(r_S1p) at the curved surface.
    # The ray arrives at S1' at height:
    #   r_S1p = r_S2p - (ct - sag(r_S1p)) * tan(delta)  [implicit]
    # Use Newton iteration.
    r_S1p = r_S2p - ct_val * np.tan(delta)  # initial guess
    for _ in range(15):
        sag_S1p = float(asphere_sag_vec(np.array([abs(r_S1p)]), c1, kappa1, coeffs1)[0])
        # f(r_S1p) = r_S1p - r_S2p + (ct - sag(|r_S1p|)) * tan(delta) = 0
        f = r_S1p - r_S2p + (ct_val - sag_S1p) * np.tan(delta)
        sp_S1p = _sag_deriv(abs(r_S1p), c1, kappa1, coeffs1)
        if r_S1p < 0:
            sp_S1p = -sp_S1p  # d(sag(|r|))/dr for negative r
        df = 1.0 + sp_S1p * np.tan(delta)
        if abs(df) < 1e-30:
            break
        r_S1p_new = r_S1p - f / df
        if abs(r_S1p_new - r_S1p) < 1e-12:
            break
        r_S1p = r_S1p_new

    sag_S1p = float(asphere_sag_vec(np.array([abs(r_S1p)]), c1, kappa1, coeffs1)[0])
    glass_geom_bwd = (ct_val - sag_S1p) / cos_delta
    opl_bwd_glass = ng * glass_geom_bwd

    # Refraction at S1' (glass→air, curved surface)
    # OPL through the thin surface layer at S1': sag(|r_S1p|) in air
    opl_bwd_refr = sag_S1p

    total_opl = opl_fwd_lens + opl_air + opl_bwd_glass + opl_bwd_refr
    return total_opl, r_S1p


def _trace_catseye_scalar(r_in, ng, ct_val, c1, kappa1, coeffs1,
                           d_short, c2=0.0):
    """Trace one ray at normal incidence through full catseye round-trip.

    S1(curved) → glass → S2 → air d_short → Mirror(flat) → air d_short →
    S2 → glass → S1'.

    For flat S2 (|c2| < 1e-15): delegates to _trace_ray_short_arm.
    For curved S2: computes OPL via 2 × half-trip, and r_out via forward trace
    + mirror symmetry + backward trace through the asphere.

    Parameters:
        r_in: ray height at S1 reference plane (mm), >= 0
        ng, ct_val, c1, kappa1, coeffs1: lens parameters
        d_short: air gap from S2 vertex to mirror (mm)
        c2: curvature of S2 (1/R2), 1/mm (0 for flat)

    Returns:
        (total_OPL, r_out): OPL in mm, signed height at S1' (mm)
    """
    if abs(c2) < 1e-15:
        return _trace_ray_short_arm(r_in, ng, ct_val, c1, kappa1, coeffs1,
                                     d_short)

    # --- Curved S2 path ---
    r = abs(r_in)
    if r < 1e-15:
        return 2 * (ng * ct_val + d_short), 0.0

    # OPL: use 2× half-trip (exact by mirror symmetry for flat M2)
    opl_half = _trace_ray_half_trip_yt(r, 0.0, ng, ct_val, c1, kappa1,
                                        coeffs1, d_short, c2)
    total_opl = 2.0 * opl_half

    # Forward trace to get (y_S2, theta_S2) at S2 vertex plane
    # theta_S2 is dy/dz in the +z direction (forward, in air after S2)
    y_S2, theta_S2 = _trace_ray_asphere_yt(r, 0.0, ng, ct_val, c1, kappa1,
                                             coeffs1, c2)

    # Use UNFOLDED picture: after 2*d_short air gap, the ray position at S2'
    # is shifted from the forward exit position.  The direction for the
    # backward trace through the original lens is (theta_S2, -1)/norm.
    y_S2p = y_S2 + 2.0 * d_short * theta_S2   # unfolded position
    norm_d = np.sqrt(1.0 + theta_S2**2)
    dy_bwd = theta_S2 / norm_d   # same dy as forward exit
    dz_bwd = -1.0 / norm_d       # going in -z (toward S1)

    # --- Step 1: Propagate from S2 vertex plane (z=ct) to S2 surface ---
    # S2 surface at z = ct + sag_S2(y). For c2 < 0, surface is on -z side.
    # Newton: find t such that z_start + dz_bwd*t = ct + sag_S2(y_start + dy_bwd*t)
    y_surf_S2 = y_S2p  # initial guess at unfolded position
    for _ in range(20):
        r2_s = y_surf_S2 * y_surf_S2
        inn_s = max(1.0 - c2 * c2 * r2_s, 1e-30)
        sqrt_s = np.sqrt(inn_s)
        sag_s = c2 * r2_s / (1.0 + sqrt_s)
        # t such that z = ct + sag_s: t = sag_s / dz_bwd (since z_start=ct)
        t_s = sag_s / dz_bwd if abs(dz_bwd) > 1e-30 else 0.0
        y_new = y_S2p + dy_bwd * t_s
        if abs(y_new - y_surf_S2) < 1e-13:
            break
        y_surf_S2 = y_new

    r2_s2 = y_surf_S2 * y_surf_S2
    inner_s2 = max(1.0 - c2 * c2 * r2_s2, 1e-30)
    sqrt_s2 = np.sqrt(inner_s2)
    sag_S2_val = c2 * r2_s2 / (1.0 + sqrt_s2)

    # --- Step 2: Refract at S2 (air → glass, going in -z) ---
    # S2 surface normal: for surface z = ct + sag(y), outward normal
    # (pointing toward +z, into air) is n̂_air = (-dsag/dy, 1)/norm.
    # For backward refraction (air → glass), we need n̂ into glass = -n̂_air.
    dsag = c2 * y_surf_S2 / sqrt_s2
    norm_n = np.sqrt(1.0 + dsag * dsag)
    # n̂ into glass (toward S1, roughly -z):
    ny_into_glass = dsag / norm_n
    nz_into_glass = -1.0 / norm_n

    cos_i = dy_bwd * ny_into_glass + dz_bwd * nz_into_glass
    if cos_i < 0:
        ny_into_glass = -ny_into_glass
        nz_into_glass = -nz_into_glass
        cos_i = -cos_i
    sin_i_sq = max(0.0, 1.0 - cos_i**2)
    sin_t = np.sqrt(sin_i_sq) / ng
    if abs(sin_t) >= 1.0:
        return total_opl, np.inf  # TIR at S2 backward — ray lost
    cos_t = np.sqrt(1.0 - sin_t**2)

    ratio = 1.0 / ng
    factor = cos_t - ratio * cos_i
    dy_glass = ratio * dy_bwd + factor * ny_into_glass
    dz_glass = ratio * dz_bwd + factor * nz_into_glass

    # --- Step 3: Propagate through glass from S2 to S1 surface ---
    z_start = ct_val + sag_S2_val
    y_start = y_surf_S2

    # Newton: find S1 surface intersection z = sag(|y|)
    if abs(dz_glass) < 1e-30:
        return total_opl, -r
    t_guess = -z_start / dz_glass  # guess: z = 0 (S1 vertex)
    r_S1p = y_start + dy_glass * t_guess

    for _ in range(20):
        sag_S1p = float(asphere_sag_vec(np.array([abs(r_S1p)]), c1, kappa1,
                                          coeffs1)[0])
        t_surf = (sag_S1p - z_start) / dz_glass
        y_surf = y_start + dy_glass * t_surf
        f = r_S1p - y_surf
        sp_S1p = _sag_deriv(abs(r_S1p), c1, kappa1, coeffs1)
        if r_S1p < 0:
            sp_S1p = -sp_S1p
        df = 1.0 - (dy_glass / dz_glass) * sp_S1p
        if abs(df) < 1e-30:
            break
        r_S1p_new = r_S1p - f / df
        if abs(r_S1p_new - r_S1p) < 1e-12:
            break
        r_S1p = r_S1p_new

    # --- Step 4: Refract at S1' (glass → air, curved aspheric surface) ---
    y_S1 = r_S1p
    sag_S1 = float(asphere_sag_vec(np.array([abs(y_S1)]), c1, kappa1,
                                     coeffs1)[0])
    sp_S1 = _sag_deriv(abs(y_S1), c1, kappa1, coeffs1)
    if y_S1 < 0:
        sp_S1 = -sp_S1

    # S1 surface normal pointing into air (roughly -z direction):
    # n̂_air = (dsag/dy, -1)/norm = (sp_S1, -1)/norm
    norm_s1 = np.sqrt(1.0 + sp_S1 * sp_S1)
    ny_air = sp_S1 / norm_s1
    nz_air = -1.0 / norm_s1

    # Normalize glass direction
    norm_g = np.sqrt(dy_glass**2 + dz_glass**2)
    dy_g_n = dy_glass / norm_g
    dz_g_n = dz_glass / norm_g

    # cos(θ_i) with outward normal
    cos_i_s1 = dy_g_n * ny_air + dz_g_n * nz_air
    if cos_i_s1 < 0:
        ny_air, nz_air = -ny_air, -nz_air
        cos_i_s1 = -cos_i_s1
    sin_i_s1_sq = max(0.0, 1.0 - cos_i_s1**2)
    sin_t_s1 = ng * np.sqrt(sin_i_s1_sq)
    if abs(sin_t_s1) >= 1.0:
        return total_opl, np.inf  # TIR at S1 backward — ray lost
    cos_t_s1 = np.sqrt(1.0 - sin_t_s1**2)

    # Vector Snell: glass → air
    factor_s1 = cos_t_s1 - ng * cos_i_s1
    dy_exit = ng * dy_g_n + factor_s1 * ny_air
    dz_exit = ng * dz_g_n + factor_s1 * nz_air
    theta_exit = dy_exit / dz_exit if abs(dz_exit) > 1e-30 else 0.0

    # Map to S1 reference plane (z = 0)
    r_out = y_S1 + theta_exit * (0.0 - sag_S1)

    return total_opl, r_out


def _trace_catseye_round_trip_1d(r_arr, ng, ct_val, c1, kappa1, coeffs1,
                                  d_short, c2=0.0):
    """Vectorized: trace rays at normal incidence through full catseye round-trip.

    S1(curved) → glass → S2 → air d_short → Mirror → air d_short →
    S2 → glass → S1'.

    Parameters:
        r_arr: 1D array of radial positions at S1 (mm), r >= 0
        ng: glass refractive index
        ct_val: center thickness (mm)
        c1: curvature of S1 (1/R1), 1/mm
        kappa1: conic constant of S1
        coeffs1: {power: coeff} dict for asphere terms on S1
        d_short: air gap from S2 vertex to catseye mirror (mm)
        c2: curvature of S2 (1/R2), 1/mm (0 for flat)

    Returns:
        r_out: 1D array of output radial positions at S1' (mm)
        opl: 1D array of total OPL (mm)
        jacobian: 1D array of |dr_out/dr_in| (dimensionless)
    """
    r = np.asarray(r_arr, dtype=float)
    n = len(r)

    # --- OPL: 2 × vectorized half-trip (exact by mirror symmetry) ---
    opl = 2.0 * _trace_ray_half_trip_yt_vec(
        r, np.zeros_like(r), ng, ct_val, c1, kappa1, coeffs1, d_short, c2)
    # On-axis: avoid numeric noise
    opl[r < 1e-15] = 2.0 * (ng * ct_val + d_short)

    if abs(c2) < 1e-15:
        # --- Flat S2: r_out from existing scalar short-arm trace ---
        # For flat S2, retroreflection is nearly perfect; use scalar fallback
        # (the flat case is already fast, <1ms for 500 points)
        r_out = np.empty(n)
        for i in range(n):
            _, r_out[i] = _trace_ray_short_arm(
                r[i], ng, ct_val, c1, kappa1, coeffs1, d_short)
    else:
        # --- Curved S2: vectorized forward + backward trace ---
        r_out = _trace_catseye_rout_vec(r, ng, ct_val, c1, kappa1, coeffs1,
                                         d_short, c2)

    # --- TIR handling ---
    tir_mask = ~np.isfinite(r_out)
    if np.any(tir_mask):
        valid = ~tir_mask
        if np.any(valid):
            last_valid = np.max(np.where(valid)[0])
            r_out[tir_mask] = r_out[last_valid] * 2.0
        else:
            r_out[tir_mask] = 1e6

    # --- Jacobian from array gradient (no extra ray traces) ---
    jacobian = np.zeros(n)
    valid = ~tir_mask
    if np.sum(valid) > 2:
        # Use np.gradient on valid portion
        dr = r[1] - r[0] if n > 1 else 1e-5
        grad = np.gradient(r_out, dr)
        jacobian[valid] = np.abs(grad[valid])
        # Fix r=0 point: use forward difference
        if r[0] < 1e-12 and n > 1 and valid[1]:
            jacobian[0] = abs(r_out[1] / r[1]) if r[1] > 1e-15 else 1.0

    return r_out, opl, jacobian


def _trace_catseye_rout_vec(r, ng, ct_val, c1, kappa1, coeffs1,
                              d_short, c2):
    """Vectorized: compute r_out for catseye round-trip with curved S2.

    Traces S1→glass→S2→air(2*d_short)→S2→glass→S1 in the unfolded picture.
    Returns signed r_out array (negative = retroreflected across axis).
    """
    n = len(r)
    r_out = np.full(n, np.inf)  # default: TIR

    # Skip r=0 (trivially r_out=0)
    active = r > 1e-15
    if not np.any(active):
        r_out[:] = 0.0
        return r_out
    r_out[r < 1e-15] = 0.0

    ra = r[active]

    # =====================================================================
    # FORWARD TRACE: S1 → glass → S2 (get y_S2, dy_glass, dz_glass)
    # =====================================================================
    # Step 1: Newton for S1 surface intersection (ray at theta=0)
    z_int = asphere_sag_vec(ra, c1, kappa1, coeffs1)
    y_int = ra.copy()  # theta=0 so y doesn't change with z
    # (For theta=0, the S1 Newton iteration converges in one step since
    #  y_int = r_in independent of z_int. Just need correct sag.)
    z_int = asphere_sag_vec(ra, c1, kappa1, coeffs1)

    # Step 2: Snell at S1 (air → glass, normal incidence theta=0)
    sp = _sag_deriv_vec(ra, c1, kappa1, coeffs1)
    norm_n = np.sqrt(1.0 + sp * sp)
    ny = -sp / norm_n  # normal into glass
    nz = 1.0 / norm_n

    # Incoming direction: (0, 1) (normal incidence)
    cos_i = nz  # dot product of (0,1) with (ny, nz) = nz
    sin_i_sq = np.maximum(0.0, 1.0 - cos_i * cos_i)
    sin_t = np.sqrt(sin_i_sq) / ng
    tir1 = sin_t >= 1.0
    sin_t = np.where(tir1, 0.0, sin_t)
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))

    ratio = 1.0 / ng
    factor = cos_t - ratio * cos_i
    dy_glass = factor * ny  # ratio * 0 + factor * ny
    dz_glass = ratio * 1.0 + factor * nz

    # Step 3: Glass propagation to curved S2 (Newton)
    dz_safe = np.where(np.abs(dz_glass) < 1e-30, 1.0, dz_glass)
    t = (ct_val - z_int) / dz_safe
    for _ in range(20):
        y_ray = y_int + t * dy_glass
        z_ray = z_int + t * dz_glass
        r2 = y_ray * y_ray
        inner = np.maximum(1.0 - c2 * c2 * r2, 1e-30)
        sqrt_inner = np.sqrt(inner)
        sag_S2 = c2 * r2 / (1.0 + sqrt_inner)
        z_S2 = ct_val + sag_S2
        f = z_ray - z_S2
        dsag_dr = c2 * y_ray / sqrt_inner
        df_dt = dz_glass - dsag_dr * dy_glass
        safe = np.abs(df_dt) > 1e-30
        t_new = np.where(safe, t - f / np.where(safe, df_dt, 1.0), t)
        converged = np.abs(t_new - t) < 1e-12
        t = t_new
        if np.all(converged):
            break

    y_S2 = y_int + t * dy_glass
    z_S2 = z_int + t * dz_glass  # z position at S2 surface

    # Step 4: Snell at S2 (glass → air)
    r2_S2 = y_S2 * y_S2
    inner_S2 = np.maximum(1.0 - c2 * c2 * r2_S2, 1e-30)
    sqrt_S2 = np.sqrt(inner_S2)
    dsag_S2 = c2 * y_S2 / sqrt_S2
    norm_S2 = np.sqrt(1.0 + dsag_S2 * dsag_S2)
    ny_S2 = -dsag_S2 / norm_S2  # into air
    nz_S2 = 1.0 / norm_S2

    norm_g = np.sqrt(dy_glass * dy_glass + dz_glass * dz_glass)
    norm_g = np.where(norm_g < 1e-30, 1.0, norm_g)
    dy_g_n = dy_glass / norm_g
    dz_g_n = dz_glass / norm_g
    cos_i2 = dy_g_n * ny_S2 + dz_g_n * nz_S2
    sin_i2_sq = np.maximum(0.0, 1.0 - cos_i2 * cos_i2)
    sin_t2 = ng * np.sqrt(sin_i2_sq)
    tir2 = sin_t2 >= 1.0
    sin_t2 = np.where(tir2, 0.0, sin_t2)
    cos_t2 = np.sqrt(np.maximum(0.0, 1.0 - sin_t2 * sin_t2))

    factor2 = cos_t2 - ng * cos_i2
    dy_out = ng * dy_g_n + factor2 * ny_S2
    dz_out = ng * dz_g_n + factor2 * nz_S2
    dz_out_safe = np.where(np.abs(dz_out) < 1e-30, 1.0, dz_out)
    theta_S2 = dy_out / dz_out_safe  # slope in air after S2

    # =====================================================================
    # BACKWARD TRACE: unfolded S2' → S2 → glass → S1
    # =====================================================================
    # Map y_S2 from surface to S2 vertex plane (z=ct), then unfold
    # _trace_ray_asphere_yt returns y at vertex: y_vtx = y_surf + theta*(ct - z_surf)
    y_S2_vtx = y_S2 + theta_S2 * (ct_val - z_S2)
    y_S2p = y_S2_vtx + 2.0 * d_short * theta_S2
    norm_d = np.sqrt(1.0 + theta_S2 * theta_S2)
    dy_bwd = theta_S2 / norm_d
    dz_bwd = -1.0 / norm_d  # going in -z

    # Step 5: Newton for S2 backward surface intersection
    y_surf_S2 = y_S2p.copy()
    for _ in range(20):
        r2_s = y_surf_S2 * y_surf_S2
        inn_s = np.maximum(1.0 - c2 * c2 * r2_s, 1e-30)
        sqrt_s = np.sqrt(inn_s)
        sag_s = c2 * r2_s / (1.0 + sqrt_s)
        dz_bwd_safe = np.where(np.abs(dz_bwd) < 1e-30, 1.0, dz_bwd)
        t_s = sag_s / dz_bwd_safe
        y_new = y_S2p + dy_bwd * t_s
        converged = np.abs(y_new - y_surf_S2) < 1e-13
        y_surf_S2 = y_new
        if np.all(converged):
            break

    r2_s2 = y_surf_S2 * y_surf_S2
    inner_s2 = np.maximum(1.0 - c2 * c2 * r2_s2, 1e-30)
    sqrt_s2 = np.sqrt(inner_s2)
    sag_S2_val = c2 * r2_s2 / (1.0 + sqrt_s2)

    # Step 6: Snell at S2 backward (air → glass)
    dsag = c2 * y_surf_S2 / sqrt_s2
    norm_nb = np.sqrt(1.0 + dsag * dsag)
    ny_ig = dsag / norm_nb    # normal into glass
    nz_ig = -1.0 / norm_nb

    cos_ib = dy_bwd * ny_ig + dz_bwd * nz_ig
    # Flip normal where cos_i < 0
    flip = cos_ib < 0
    ny_ig = np.where(flip, -ny_ig, ny_ig)
    nz_ig = np.where(flip, -nz_ig, nz_ig)
    cos_ib = np.abs(cos_ib)

    sin_ib_sq = np.maximum(0.0, 1.0 - cos_ib * cos_ib)
    sin_tb = np.sqrt(sin_ib_sq) / ng
    tir_bwd_S2 = sin_tb >= 1.0
    sin_tb = np.where(tir_bwd_S2, 0.0, sin_tb)
    cos_tb = np.sqrt(np.maximum(0.0, 1.0 - sin_tb * sin_tb))

    ratio_b = 1.0 / ng
    factor_b = cos_tb - ratio_b * cos_ib
    dy_gl = ratio_b * dy_bwd + factor_b * ny_ig
    dz_gl = ratio_b * dz_bwd + factor_b * nz_ig

    # Step 7: Glass propagation to S1 (Newton for asphere intersection)
    z_start = ct_val + sag_S2_val
    y_start = y_surf_S2
    dz_gl_safe = np.where(np.abs(dz_gl) < 1e-30, 1.0, dz_gl)
    t_guess = -z_start / dz_gl_safe
    r_S1p = y_start + dy_gl * t_guess

    for _ in range(20):
        sag_S1p = asphere_sag_vec(np.abs(r_S1p), c1, kappa1, coeffs1)
        t_surf = (sag_S1p - z_start) / dz_gl_safe
        y_surf = y_start + dy_gl * t_surf
        f = r_S1p - y_surf
        sp_S1p = _sag_deriv_vec(np.abs(r_S1p), c1, kappa1, coeffs1)
        sp_S1p = np.where(r_S1p < 0, -sp_S1p, sp_S1p)
        dy_dz = dy_gl / dz_gl_safe
        df = 1.0 - dy_dz * sp_S1p
        safe = np.abs(df) > 1e-30
        r_new = np.where(safe, r_S1p - f / np.where(safe, df, 1.0), r_S1p)
        converged = np.abs(r_new - r_S1p) < 1e-12
        r_S1p = r_new
        if np.all(converged):
            break

    # Step 8: Snell at S1 backward (glass → air)
    y_S1 = r_S1p
    sag_S1 = asphere_sag_vec(np.abs(y_S1), c1, kappa1, coeffs1)
    sp_S1 = _sag_deriv_vec(np.abs(y_S1), c1, kappa1, coeffs1)
    sp_S1 = np.where(y_S1 < 0, -sp_S1, sp_S1)

    norm_s1 = np.sqrt(1.0 + sp_S1 * sp_S1)
    ny_air = sp_S1 / norm_s1   # into air
    nz_air = -1.0 / norm_s1

    norm_gl = np.sqrt(dy_gl * dy_gl + dz_gl * dz_gl)
    norm_gl = np.where(norm_gl < 1e-30, 1.0, norm_gl)
    dy_g_n2 = dy_gl / norm_gl
    dz_g_n2 = dz_gl / norm_gl

    cos_is1 = dy_g_n2 * ny_air + dz_g_n2 * nz_air
    flip_s1 = cos_is1 < 0
    ny_air = np.where(flip_s1, -ny_air, ny_air)
    nz_air = np.where(flip_s1, -nz_air, nz_air)
    cos_is1 = np.abs(cos_is1)

    sin_is1_sq = np.maximum(0.0, 1.0 - cos_is1 * cos_is1)
    sin_ts1 = ng * np.sqrt(sin_is1_sq)
    tir_bwd_S1 = sin_ts1 >= 1.0
    sin_ts1 = np.where(tir_bwd_S1, 0.0, sin_ts1)
    cos_ts1 = np.sqrt(np.maximum(0.0, 1.0 - sin_ts1 * sin_ts1))

    factor_s1 = cos_ts1 - ng * cos_is1
    dy_exit = ng * dy_g_n2 + factor_s1 * ny_air
    dz_exit = ng * dz_g_n2 + factor_s1 * nz_air
    dz_exit_safe = np.where(np.abs(dz_exit) < 1e-30, 1.0, dz_exit)
    theta_exit = dy_exit / dz_exit_safe

    # Map to S1 reference plane (z=0)
    r_out_active = y_S1 + theta_exit * (0.0 - sag_S1)

    # Mark TIR rays
    any_tir = tir1 | tir2 | tir_bwd_S2 | tir_bwd_S1
    r_out_active = np.where(any_tir, np.inf, r_out_active)

    r_out[active] = r_out_active
    return r_out


def trace_S1_to_S2_vec(r_S1):
    """Map radial positions from S1 to S2 through the thick lens (normal incidence).

    Uses the current module-level lens parameters (set by set_lens()).
    Returns the radial position at S2 for each input position at S1.
    Points that undergo TIR are mapped to NaN.

    Parameters:
        r_S1: 1D array of radial positions at S1 (mm), non-negative

    Returns:
        r_S2: 1D array of radial positions at S2 (mm)
    """
    r = np.asarray(r_S1, dtype=float).ravel()
    n = len(r)
    r_S2_out = np.full(n, np.nan)

    active = r > 1e-15
    r_S2_out[~active] = 0.0
    if not np.any(active):
        return r_S2_out

    ra = r[active]

    # S1 surface intersection at theta=0
    z_int = asphere_sag_vec(ra, curv1, k1, asph1)
    sp = _sag_deriv_vec(ra, curv1, k1, asph1)
    norm_n = np.sqrt(1.0 + sp * sp)
    nz = 1.0 / norm_n  # normal z-component

    # Snell at S1 (air → glass)
    cos_i = nz
    sin_i_sq = np.maximum(0.0, 1.0 - cos_i * cos_i)
    sin_t = np.sqrt(sin_i_sq) / n_glass
    tir = sin_t >= 1.0
    sin_t = np.where(tir, 0.0, sin_t)
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))

    ny = -sp / norm_n
    ratio = 1.0 / n_glass
    factor = cos_t - ratio * cos_i
    dy_glass = factor * ny
    dz_glass = ratio * 1.0 + factor * nz

    # Glass propagation to S2 (Newton iteration for curved S2)
    dz_safe = np.where(np.abs(dz_glass) < 1e-30, 1.0, dz_glass)
    t_param = (ct - z_int) / dz_safe
    for _ in range(20):
        y_ray = ra + t_param * dy_glass
        z_ray = z_int + t_param * dz_glass
        r2 = y_ray * y_ray
        inner = np.maximum(1.0 - curv2 * curv2 * r2, 1e-30)
        sqrt_inner = np.sqrt(inner)
        sag_S2 = curv2 * r2 / (1.0 + sqrt_inner)
        z_S2 = ct + sag_S2
        f = z_ray - z_S2
        dsag_dr = curv2 * y_ray / sqrt_inner
        df_dt = dz_glass - dsag_dr * dy_glass
        safe = np.abs(df_dt) > 1e-30
        t_new = np.where(safe, t_param - f / np.where(safe, df_dt, 1.0),
                         t_param)
        converged = np.abs(t_new - t_param) < 1e-12
        t_param = t_new
        if np.all(converged):
            break

    y_S2 = ra + t_param * dy_glass
    y_S2 = np.where(tir, np.nan, y_S2)
    r_S2_out[active] = y_S2
    return r_S2_out


def _trace_catseye_backward_yt_vec(y_M2, theta_M2, ng, ct_val, c1, kappa1,
                                     coeffs1, d_short, c2=0.0):
    """Vectorized backward half-trip: M2 → air → S2 → glass → S1.

    Traces rays starting at the M2 mirror plane with position y_M2 and
    slope theta_M2 (after mirror reflection), backward through the air gap,
    curved/flat S2 surface, glass, and aspheric S1 surface.

    Parameters:
        y_M2: ndarray of ray heights at M2 plane (mm)
        theta_M2: ndarray of ray slopes at M2 (going backward, toward S2)
        ng, ct_val, c1, kappa1, coeffs1: lens parameters
        d_short: air gap from S2 vertex to M2 (mm)
        c2: curvature of S2 surface (1/mm), 0 for flat

    Returns:
        (y_out, theta_out, OPL_bwd): ndarrays at S1 reference plane (z=0).
            y_out: position, theta_out: slope (going in -z direction),
            OPL_bwd: optical path length from M2 to S1 ref plane.
    """
    y_M2 = np.asarray(y_M2, dtype=float)
    theta_M2 = np.asarray(theta_M2, dtype=float)
    shape = np.broadcast_shapes(y_M2.shape, theta_M2.shape)
    y_M2 = np.broadcast_to(y_M2, shape).ravel().copy()
    theta_M2 = np.broadcast_to(theta_M2, shape).ravel().copy()

    # --- Propagate from M2 to S2 vertex plane ---
    # The ray goes backward (in -z direction) from M2 at z = ct + d_short
    # to S2 vertex at z = ct.  Distance = d_short along z.
    y_S2p = y_M2 - theta_M2 * d_short  # position at S2 vertex plane
    opl_air = d_short * np.sqrt(1.0 + theta_M2 * theta_M2)

    # Direction cosines (going in -z).
    # For a ray with slope θ = dy/dz going in -z, the unit direction vector is
    # (-θ, -1)/√(1+θ²) so that dy/dz = (-θ)/(-1) = θ.
    norm_d = np.sqrt(1.0 + theta_M2 * theta_M2)
    dy_bwd = -theta_M2 / norm_d   # note sign: -θ for -z direction
    dz_bwd = -1.0 / norm_d  # negative: going backward

    # --- Step 5: Newton for S2 backward surface intersection ---
    if abs(c2) > 1e-15:
        y_surf_S2 = y_S2p.copy()
        for _ in range(20):
            r2_s = y_surf_S2 * y_surf_S2
            inn_s = np.maximum(1.0 - c2 * c2 * r2_s, 1e-30)
            sqrt_s = np.sqrt(inn_s)
            sag_s = c2 * r2_s / (1.0 + sqrt_s)
            dz_bwd_safe = np.where(np.abs(dz_bwd) < 1e-30, 1.0, dz_bwd)
            t_s = sag_s / dz_bwd_safe
            y_new = y_S2p + dy_bwd * t_s
            converged = np.abs(y_new - y_surf_S2) < 1e-13
            y_surf_S2 = y_new
            if np.all(converged):
                break

        r2_s2 = y_surf_S2 * y_surf_S2
        inner_s2 = np.maximum(1.0 - c2 * c2 * r2_s2, 1e-30)
        sqrt_s2 = np.sqrt(inner_s2)
        sag_S2_val = c2 * r2_s2 / (1.0 + sqrt_s2)
        z_S2_surf = ct_val + sag_S2_val

        # Adjust air OPL: from M2 to S2 surface (not vertex)
        dz_M2_to_S2 = d_short - sag_S2_val
        opl_air = dz_M2_to_S2 / np.where(np.abs(dz_bwd) < 1e-30, 1.0,
                                           np.abs(dz_bwd))

        # --- Step 6: Snell at S2 backward (air → glass) ---
        dsag = c2 * y_surf_S2 / sqrt_s2
        norm_nb = np.sqrt(1.0 + dsag * dsag)
        ny_ig = dsag / norm_nb
        nz_ig = -1.0 / norm_nb

        cos_ib = dy_bwd * ny_ig + dz_bwd * nz_ig
        flip = cos_ib < 0
        ny_ig = np.where(flip, -ny_ig, ny_ig)
        nz_ig = np.where(flip, -nz_ig, nz_ig)
        cos_ib = np.abs(cos_ib)

        sin_ib_sq = np.maximum(0.0, 1.0 - cos_ib * cos_ib)
        sin_tb = np.sqrt(sin_ib_sq) / ng
        tir_bwd_S2 = sin_tb >= 1.0
        sin_tb = np.where(tir_bwd_S2, 0.0, sin_tb)
        cos_tb = np.sqrt(np.maximum(0.0, 1.0 - sin_tb * sin_tb))

        ratio_b = 1.0 / ng
        factor_b = cos_tb - ratio_b * cos_ib
        dy_gl = ratio_b * dy_bwd + factor_b * ny_ig
        dz_gl = ratio_b * dz_bwd + factor_b * nz_ig

        z_start = z_S2_surf
    else:
        # Flat S2 at z = ct
        y_surf_S2 = y_S2p
        sag_S2_val = np.zeros_like(y_M2)
        z_S2_surf = ct_val
        tir_bwd_S2 = np.zeros(len(y_M2), dtype=bool)

        # Snell at flat S2 (air → glass), normal = (0, -1)
        cos_ib = -dz_bwd  # dot with (0, -1)
        sin_ib_sq = np.maximum(0.0, 1.0 - cos_ib * cos_ib)
        sin_tb = np.sqrt(sin_ib_sq) / ng
        tir_bwd_S2 = sin_tb >= 1.0
        sin_tb = np.where(tir_bwd_S2, 0.0, sin_tb)
        cos_tb = np.sqrt(np.maximum(0.0, 1.0 - sin_tb * sin_tb))

        ratio_b = 1.0 / ng
        factor_b = cos_tb - ratio_b * cos_ib
        dy_gl = ratio_b * dy_bwd  # flat S2 normal has ny=0
        dz_gl = ratio_b * dz_bwd + factor_b * (-1.0)

        z_start = ct_val

    # --- Step 7: Glass propagation to S1 (Newton for asphere intersection) ---
    y_start = y_surf_S2
    dz_gl_safe = np.where(np.abs(dz_gl) < 1e-30, 1.0, dz_gl)
    t_guess = -z_start / dz_gl_safe
    r_S1p = y_start + dy_gl * t_guess

    for _ in range(20):
        sag_S1p = asphere_sag_vec(np.abs(r_S1p), c1, kappa1, coeffs1)
        t_surf = (sag_S1p - z_start) / dz_gl_safe
        y_surf = y_start + dy_gl * t_surf
        f = r_S1p - y_surf
        sp_S1p = _sag_deriv_vec(np.abs(r_S1p), c1, kappa1, coeffs1)
        sp_S1p = np.where(r_S1p < 0, -sp_S1p, sp_S1p)
        dy_dz = dy_gl / dz_gl_safe
        df = 1.0 - dy_dz * sp_S1p
        safe = np.abs(df) > 1e-30
        r_new = np.where(safe, r_S1p - f / np.where(safe, df, 1.0), r_S1p)
        converged = np.abs(r_new - r_S1p) < 1e-12
        r_S1p = r_new
        if np.all(converged):
            break

    # Glass OPL from S2 surface to S1 surface
    y_S1 = r_S1p
    sag_S1 = asphere_sag_vec(np.abs(y_S1), c1, kappa1, coeffs1)
    t_glass = (sag_S1 - z_start) / dz_gl_safe
    opl_glass = ng * np.abs(t_glass)

    # --- Step 8: Snell at S1 backward (glass → air) ---
    sp_S1 = _sag_deriv_vec(np.abs(y_S1), c1, kappa1, coeffs1)
    sp_S1 = np.where(y_S1 < 0, -sp_S1, sp_S1)
    norm_s1 = np.sqrt(1.0 + sp_S1 * sp_S1)
    ny_air = sp_S1 / norm_s1
    nz_air = -1.0 / norm_s1

    norm_gl = np.sqrt(dy_gl * dy_gl + dz_gl * dz_gl)
    norm_gl = np.where(norm_gl < 1e-30, 1.0, norm_gl)
    dy_g_n2 = dy_gl / norm_gl
    dz_g_n2 = dz_gl / norm_gl

    cos_is1 = dy_g_n2 * ny_air + dz_g_n2 * nz_air
    flip_s1 = cos_is1 < 0
    ny_air = np.where(flip_s1, -ny_air, ny_air)
    nz_air = np.where(flip_s1, -nz_air, nz_air)
    cos_is1 = np.abs(cos_is1)

    sin_is1_sq = np.maximum(0.0, 1.0 - cos_is1 * cos_is1)
    sin_ts1 = ng * np.sqrt(sin_is1_sq)
    tir_bwd_S1 = sin_ts1 >= 1.0
    sin_ts1 = np.where(tir_bwd_S1, 0.0, sin_ts1)
    cos_ts1 = np.sqrt(np.maximum(0.0, 1.0 - sin_ts1 * sin_ts1))

    factor_s1 = cos_ts1 - ng * cos_is1
    dy_exit = ng * dy_g_n2 + factor_s1 * ny_air
    dz_exit = ng * dz_g_n2 + factor_s1 * nz_air
    dz_exit_safe = np.where(np.abs(dz_exit) < 1e-30, 1.0, dz_exit)
    theta_exit = dy_exit / dz_exit_safe

    # Map to S1 reference plane (z=0)
    y_out = y_S1 + theta_exit * (0.0 - sag_S1)

    # OPL from S1 surface to S1 reference plane
    opl_air_post = sag_S1 * np.sqrt(1.0 + theta_exit * theta_exit)

    opl_bwd = opl_air + opl_glass + opl_air_post

    # Mark TIR rays
    any_tir = tir_bwd_S2 | tir_bwd_S1
    y_out = np.where(any_tir, 0.0, y_out)
    theta_exit = np.where(any_tir, 0.0, theta_exit)
    opl_bwd = np.where(any_tir, ng * ct_val + d_short, opl_bwd)

    return (y_out.reshape(shape), theta_exit.reshape(shape),
            opl_bwd.reshape(shape))


def _trace_catseye_round_trip_phase_space_vec(y_in, theta_in, ng, ct_val,
                                                c1, kappa1, coeffs1,
                                                d_short, c2=0.0):
    """Full catseye round-trip in phase space: (y, θ) → (y', θ', OPL).

    Chains: forward half-trip → mirror reflection → backward half-trip.

    Parameters:
        y_in, theta_in: ndarrays of ray state at S1 reference plane
        ng, ct_val, c1, kappa1, coeffs1, d_short, c2: lens/cavity params

    Returns:
        (y_out, theta_out, OPL_rt): ndarrays at S1 reference plane.
    """
    # Forward half-trip: S1 → M2
    OPL_fwd, y_M2, theta_M2 = _trace_ray_half_trip_yt_vec(
        y_in, theta_in, ng, ct_val, c1, kappa1, coeffs1, d_short, c2,
        return_state=True)

    # Mirror reflection at M2 (flat): y unchanged, theta flips sign
    y_M2_refl = y_M2
    theta_M2_refl = -theta_M2

    # Backward half-trip: M2 → S1
    y_out, theta_out, OPL_bwd = _trace_catseye_backward_yt_vec(
        y_M2_refl, theta_M2_refl, ng, ct_val, c1, kappa1, coeffs1,
        d_short, c2)

    OPL_rt = OPL_fwd + OPL_bwd
    return y_out, theta_out, OPL_rt


def catseye_round_trip_tables(geometry, n_pts=500):
    """Precompute catseye round-trip lookup tables for exact operator.

    Exploits rotational symmetry: traces rays on 1D radial grid.

    Parameters:
        geometry: dict from hg2d_telescope_geometry() with keys:
            'catseye_lens_params': (ng, ct, c1, kappa1, coeffs1)
            'd_short': air gap from S2 to catseye mirror (mm)
            'c2_catseye': curvature of S2 (0 for flat)
            'aperture_radius': aperture radius (mm)
        n_pts: number of radial points

    Returns:
        dict with:
            'r_in': 1D array of input radii (mm)
            'r_out': 1D array of output radii (mm)
            'opl': 1D array of total OPL (mm)
            'opl_on_axis': on-axis OPL (mm)
            'jacobian': 1D array of |dr_out/dr_in|
            'interp_r_out': callable r → r_out (for interpolation)
            'interp_opl': callable r → OPL (for interpolation)
            'interp_jacobian': callable r → jacobian (for interpolation)
    """
    params = geometry['catseye_lens_params']
    ng, ct_val, c1, kappa1, coeffs1 = params
    d_short = geometry['d_short']
    c2 = geometry.get('c2_catseye', 0.0)
    ap = geometry['aperture_radius']

    r_arr = np.linspace(0, ap * 1.05, n_pts)  # slightly beyond aperture
    r_out, opl, jacobian = _trace_catseye_round_trip_1d(
        r_arr, ng, ct_val, c1, kappa1, coeffs1, d_short, c2)

    opl_on_axis = opl[0]

    # --- AOI and surface tilt at S1 and S2 from forward half-trip at θ=0 ---
    # By retroreflection symmetry, forward and backward AOIs are identical
    # for the 1D normal-incidence case.
    result_aoi = _trace_ray_half_trip_yt_vec(
        r_arr, np.zeros_like(r_arr), ng, ct_val, c1, kappa1, coeffs1,
        d_short, c2, return_aoi=True, return_tilt=True)
    # result_aoi = (opl_half, aoi_S1, aoi_S2, tilt_S1, tilt_S2)
    aoi_S1 = result_aoi[1]
    aoi_S2 = result_aoi[2]
    tilt_S1 = result_aoi[3]
    tilt_S2 = result_aoi[4]

    # Find TIR onset: first radius where Jacobian drops to zero
    tir_idx = np.where(jacobian == 0.0)[0]
    r_tir = float(r_arr[tir_idx[0]]) if len(tir_idx) > 0 else np.inf

    # Build interpolation functions.
    # If TIR exists, truncate the tables to just before TIR so the
    # cubic spline doesn't see the post-TIR discontinuity.  Without
    # truncation, spline coefficients in the valid region are
    # contaminated by Gibbs-like oscillation from the TIR step.
    from scipy.interpolate import interp1d
    if len(tir_idx) > 0:
        i_cut = tir_idx[0]  # first zero-Jacobian index
        r_fit = r_arr[:i_cut]
        rout_fit = r_out[:i_cut]
        opl_fit = opl[:i_cut]
        jac_fit = jacobian[:i_cut]
        aoi_S1_fit = aoi_S1[:i_cut]
        aoi_S2_fit = aoi_S2[:i_cut]
        tilt_S1_fit = tilt_S1[:i_cut]
        tilt_S2_fit = tilt_S2[:i_cut]
    else:
        r_fit, rout_fit, opl_fit, jac_fit = r_arr, r_out, opl, jacobian
        aoi_S1_fit, aoi_S2_fit = aoi_S1, aoi_S2
        tilt_S1_fit, tilt_S2_fit = tilt_S1, tilt_S2

    # Use safe fill values beyond table range (not cubic extrapolation,
    # which diverges wildly).  J=0 triggers the bad-ray guard in the
    # operator builder; OPL=on-axis and r_out=0 are neutral defaults.
    interp_r_out = interp1d(r_fit, rout_fit, kind='cubic',
                             bounds_error=False, fill_value=0.0)
    interp_opl = interp1d(r_fit, opl_fit, kind='cubic',
                           bounds_error=False, fill_value=float(opl_on_axis))
    # Linear for Jacobian: cubic splines oscillate wildly near the steep
    # TIR gradient, especially at coarse table spacing.  Linear is
    # stable and accurate enough (J varies slowly except near TIR,
    # where the aperture clamp already clips).
    interp_jac = interp1d(r_fit, jac_fit, kind='linear',
                           bounds_error=False, fill_value=0.0)

    # AOI interpolators: cubic, fill with π/2 (grazing) beyond range
    interp_aoi_S1 = interp1d(r_fit, aoi_S1_fit, kind='cubic',
                              bounds_error=False, fill_value=np.pi / 2)
    interp_aoi_S2 = interp1d(r_fit, aoi_S2_fit, kind='cubic',
                              bounds_error=False, fill_value=np.pi / 2)
    # Surface tilt interpolators: cubic, fill with π/2 beyond range
    interp_tilt_S1 = interp1d(r_fit, tilt_S1_fit, kind='cubic',
                               bounds_error=False, fill_value=np.pi / 2)
    interp_tilt_S2 = interp1d(r_fit, tilt_S2_fit, kind='cubic',
                               bounds_error=False, fill_value=np.pi / 2)

    return {
        'r_in': r_arr,
        'r_out': r_out,
        'opl': opl,
        'opl_on_axis': opl_on_axis,
        'jacobian': jacobian,
        'r_tir': r_tir,
        'aoi_S1': aoi_S1,
        'aoi_S2': aoi_S2,
        'tilt_S1': tilt_S1,
        'tilt_S2': tilt_S2,
        'interp_r_out': interp_r_out,
        'interp_opl': interp_opl,
        'interp_jacobian': interp_jac,
        'interp_aoi_S1': interp_aoi_S1,
        'interp_aoi_S2': interp_aoi_S2,
        'interp_tilt_S1': interp_tilt_S1,
        'interp_tilt_S2': interp_tilt_S2,
    }


def compute_aberration_table(n_pts=500):
    """Precompute wavefront aberration W(r) for the full half-trip S1 -> M2.

    W(r) = OPL_half_trip(r) - OPL_on_axis - A_f*C_f/2 * r^2

    Uses the full ray-traced OPL through the thick aspheric lens AND the
    air gap to M2.  The Collins ABCD integral for M_fwd_half already handles
    the paraxial part (including the lens focusing quadratic), so the
    aberration is only the small residual (~0.001 waves at 1-sigma).
    """
    r_tab = np.linspace(0, aperture_radius, n_pts)
    opl_tab = np.array([_trace_ray_half_trip(r, n_glass, ct, curv1, k1, asph1, d2, curv2)
                        for r in r_tab])

    opl_on_axis = opl_tab[0]
    opd_paraxial = A_fwd * C_fwd / 2 * r_tab**2
    W_tab = (opl_tab - opl_on_axis) - opd_paraxial  # in mm

    return r_tab, W_tab


# Precompute aberration table
_r_aberr, _W_aberr = compute_aberration_table()


def aberration_phase(r_arr, wl):
    """Return exp(ik*W(r)) aberration phase for array of radii."""
    W = np.interp(np.abs(r_arr), _r_aberr, _W_aberr, right=0.0)
    return np.exp(1j * (2 * np.pi / wl) * W)


# ================================================================
# Generalized Collins integral
# ================================================================

def collins_abcd_1d(U, dx_in, A, B, D, wl, opl=0.0):
    """
    Generalized Collins integral for arbitrary ABCD system (1D).

    U_out(x2) = sqrt(1/(iλB)) * exp(ik*opl) *
                ∫ U_in(x1) * exp(iπ/(λB) * [A·x1² - 2·x1·x2 + D·x2²]) dx1

    Parameters:
        U: input field
        dx_in: input grid spacing
        A, B, D: ABCD matrix elements (B != 0)
        wl: wavelength
        opl: on-axis optical path length (for correct phase)

    Returns: (U_out, dx_out)
    Output grid: dx_out = wl * |B| / (N * dx_in)
    """
    N = len(U)
    k = 2 * np.pi / wl
    dx_out = wl * abs(B) / (N * dx_in)

    j = np.arange(N) - N // 2
    x_in = j * dx_in
    x_out = j * dx_out

    # Input chirp: exp(iπ A x1² / (λB))
    chirp_in = np.exp(1j * np.pi * A * x_in**2 / (wl * B))
    g = U * chirp_in

    # Centered DFT
    G = dx_in * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(g)))

    # Output chirp: exp(iπ D x2² / (λB))
    chirp_out = np.exp(1j * np.pi * D * x_out**2 / (wl * B))

    # Normalization with on-axis phase
    C_norm = np.exp(1j * k * opl) / np.sqrt(1j * wl * B)

    return C_norm * chirp_out * G, dx_out


# ================================================================
# Round trip
# ================================================================

def round_trip(U, dx_M1, wl, ng, ct_val, c1, kappa1, coeffs1,
               aperture, d1_val, d2_val, verbose=False,
               include_aberration=True):
    """Full round trip M1 -> ... -> M1. Returns U at M1.

    Uses generalized Collins integral with thick-lens ABCD + aberration
    correction from ray tracing:
      M1 --[Collins d1]--> S1 --[clip+aberr]--> [Collins ABCD_fwd]--> M2
      M2 --[Collins ABCD_bwd]--> S1 --[clip+aberr]--> [Collins d1]--> M1
    """
    N = len(U)

    # 1. Collins free space: M1 -> S1
    U, dx_S = collins_propagate_1d(U, dx_M1, d1_val, wl)
    if verbose:
        print(f"  M1->S1: dx_S = {dx_S*1e3:.3f} um")

    # 2. Aperture clip + aberration at S1
    j = np.arange(N) - N // 2
    x_S = j * dx_S
    U[np.abs(x_S) > aperture] = 0
    if include_aberration:
        U *= aberration_phase(x_S, wl)

    # 3. Collins ABCD: S1 -> M2 (thick lens + air gap)
    U, dx_M2 = collins_abcd_1d(U, dx_S, A_fwd, B_fwd, D_fwd, wl, opl_half)
    if verbose:
        print(f"  S1->M2: dx_M2 = {dx_M2*1e6:.1f} nm")

    # 4. Flat mirror reflection (no phase change)

    # 5. Collins ABCD: M2 -> S1' (reciprocal path)
    U, dx_S2 = collins_abcd_1d(U, dx_M2, A_bwd, B_bwd, D_bwd, wl, opl_half)

    # 6. Aperture clip + aberration at S1'
    x_S2 = j * dx_S2
    U[np.abs(x_S2) > aperture] = 0
    if include_aberration:
        U *= aberration_phase(x_S2, wl)

    # 7. Collins free space: S1' -> M1
    U, dx_final = collins_propagate_1d(U, dx_S2, d1_val, wl)
    if verbose:
        print(f"  S1->M1: dx = {dx_final*1e3:.4f} mm (expect {dx_M1*1e3:.4f})")

    return U


# ================================================================
# HG-basis modal round-trip solver
# ================================================================

def _beam_at_plane(q_M1, abcd):
    """Propagate complex beam parameter q through ABCD matrix.
    Returns q_out = (A*q + B) / (C*q + D).
    """
    A, B = abcd[0, 0], abcd[0, 1]
    C, D = abcd[1, 0], abcd[1, 1]
    return (A * q_M1 + B) / (C * q_M1 + D)


def _w_from_q(q, wl):
    """Extract beam radius w from complex beam parameter q."""
    return np.sqrt(-wl / (np.pi * np.imag(1.0 / q)))


def _gouy_from_abcd(q_in, abcd):
    """Compute Gouy phase accumulated through ABCD system.

    The Gouy phase change is -arg(A + B/q_in), where A, B are the
    ABCD matrix elements and q_in is the input beam parameter.

    For free space: -arg(1 + d/q) = arctan(d/z_R) as expected.
    For a system with a focus: properly tracks the pi phase jump.
    """
    A, B = abcd[0, 0], abcd[0, 1]
    return -np.angle(A + B / q_in)


def build_x_operator(N_max, w):
    """Build position operator x in HG basis (tridiagonal).

    ⟨m|x|n⟩ = (w/2) [√(n+1) δ_{m,n+1} + √n δ_{m,n-1}]

    For the HG modes used throughout (ψ₀ ∝ exp(-x²/w²), w = 1/e² intensity
    radius, dimensionless argument ξ = x√2/w), the ladder relation
    ξ ψ_n = √(n/2) ψ_{n-1} + √((n+1)/2) ψ_{n+1} gives matrix elements
    (w/2)·√(n+1), verified against direct quadrature of the mode functions.

    Parameters:
        N_max: number of HG modes (0 to N_max-1)
        w: beam radius at this plane (mm)

    Returns:
        (N_max, N_max) complex matrix
    """
    x = np.zeros((N_max, N_max))
    for n in range(N_max - 1):
        x[n, n + 1] = w / 2.0 * np.sqrt(n + 1)
        x[n + 1, n] = w / 2.0 * np.sqrt(n + 1)
    return x


def build_x4_matrix(N_max, w):
    """Build x^4 operator in HG basis (bandwidth ±4).

    Computed as x_mat @ x_mat @ x_mat @ x_mat.

    Parameters:
        N_max: number of HG modes
        w: beam radius at this plane (mm)

    Returns:
        (N_max, N_max) matrix
    """
    x = build_x_operator(N_max, w)
    x2 = x @ x
    return x2 @ x2


def build_x6_matrix(N_max, w):
    """Build x^6 operator in HG basis (bandwidth ±6).

    Computed as x^4 @ x^2.

    Parameters:
        N_max: number of HG modes
        w: beam radius at this plane (mm)

    Returns:
        (N_max, N_max) matrix
    """
    x = build_x_operator(N_max, w)
    x2 = x @ x
    x4 = x2 @ x2
    return x4 @ x2


def _build_hg_modes(N_max, w, x):
    """Build HG mode functions via recurrence relation.

    Returns:
        psi: (N_max, len(x)) array of mode functions
    """
    n_pts = len(x)
    xi = x * np.sqrt(2) / w
    psi = np.zeros((N_max, n_pts))
    psi[0] = (np.pi**0.5 * w / np.sqrt(2))**(-0.5) * np.exp(-xi**2 / 2)
    if N_max > 1:
        psi[1] = np.sqrt(2) * xi * psi[0]
    for n in range(1, N_max - 1):
        psi[n + 1] = (np.sqrt(2.0 / (n + 1)) * xi * psi[n]
                      - np.sqrt(n / (n + 1)) * psi[n - 1])
    return psi


def build_clip_matrix(N_max, w, R_curvature, aperture, wl, delta=0.0):
    """Build aperture clipping matrix in HG basis.

    C[m,n] = integral_{x_lo}^{x_hi} psi_m(x) psi_n(x) dx

    For a hard aperture much larger than the beam (a >> w), this is
    nearly identity. The off-diagonal elements couple modes and cause
    diffraction loss. Wavefront curvature cancels in psi_m* psi_n.

    Parameters:
        N_max: number of HG modes
        w: beam radius at clipping plane (mm)
        R_curvature: wavefront radius of curvature at clipping plane (mm)
        aperture: half-width of hard aperture (mm)
        wl: wavelength (mm)
        delta: beam displacement from aperture center (mm), default 0.
               Positive delta means beam shifted right of aperture center.
               Integration limits become [-(aperture+delta), (aperture-delta)]
               in beam-centered coordinates.

    Returns:
        (N_max, N_max) real matrix (symmetric only when delta=0)
    """
    # In beam coordinates, aperture is at [-a-delta, a-delta]
    x_lo = -(aperture + delta)
    x_hi = aperture - delta

    n_quad = max(4000, 20 * N_max)
    x = np.linspace(x_lo, x_hi, n_quad)

    psi = _build_hg_modes(N_max, w, x)

    # Trapezoidal weights
    trap_w = np.ones(n_quad) * (x[1] - x[0])
    trap_w[0] = trap_w[-1] = 0.5 * (x[1] - x[0])

    # C = psi @ diag(trap_w) @ psi.T  (vectorized)
    psi_w = psi * np.sqrt(trap_w)
    C = psi_w @ psi_w.T

    return C


def build_aberration_screen(N_max, w, wl, seidel_coeffs,
                            r_aberr=None, W_aberr=None, delta=0.0):
    """Build aberration phase screen matrix in HG basis.

    A[m,n] = integral psi_m(x) exp(ikW(x)) psi_n(x) dx

    where W(x) is the position-dependent wavefront aberration from
    the ray-traced table (includes all orders, not just degree 4).

    Parameters:
        N_max: number of HG modes
        w: beam radius at S1 (mm)
        wl: wavelength (mm)
        seidel_coeffs: unused (kept for API compatibility)
        r_aberr: radial aberration table positions (mm), or None for globals
        W_aberr: wavefront aberration table values (mm OPL), or None for globals
        delta: beam displacement from lens axis (mm), default 0 (on-axis)

    Returns:
        (N_max, N_max) complex Hermitian matrix
    """
    if r_aberr is None:
        r_aberr = _r_aberr
    if W_aberr is None:
        W_aberr = _W_aberr

    k0_val = 2 * np.pi / wl

    n_quad = max(4000, 20 * N_max)
    x_max = w * np.sqrt(2 * (N_max + 1))
    x = np.linspace(-x_max, x_max, n_quad)

    psi = _build_hg_modes(N_max, w, x)

    # Aberration phase from ray-traced table
    # Off-axis: beam at position x is at lens position (x + delta)
    W = np.interp(np.abs(x + delta), r_aberr, W_aberr, right=0.0)
    phase = np.exp(1j * k0_val * W)

    # Trapezoidal weights
    dx_q = x[1] - x[0]
    trap_w = np.ones(n_quad) * dx_q
    trap_w[0] = trap_w[-1] = 0.5 * dx_q

    # A = psi @ diag(trap_w * phase) @ psi.T  (vectorized)
    psi_wph = psi * (np.sqrt(trap_w) * phase)
    psi_w = psi * np.sqrt(trap_w)
    A_mat = psi_wph @ psi_w.T

    return A_mat


def build_form_error_matrix(N_max, w, h_screen, x_screen, delta=0.0):
    """Build form error phase screen matrix in HG basis.

    F[m,n] = integral psi_m(x) exp(i*h(x)) psi_n(x) dx

    where h(x) is a random 1D phase screen in radians (form error at S1).

    Parameters:
        N_max: number of HG modes
        w: beam radius at S1 (mm)
        h_screen: 1D phase screen in radians, h(x_screen)
        x_screen: 1D coordinate array for the screen (mm)
        delta: beam displacement from lens axis (mm), default 0.
               In beam coordinates, screen position is (x + delta).

    Returns:
        (N_max, N_max) complex matrix
    """
    n_quad = max(4000, 20 * N_max)
    x_max = w * np.sqrt(2 * (N_max + 1))
    x = np.linspace(-x_max, x_max, n_quad)

    psi = _build_hg_modes(N_max, w, x)

    # Interpolate screen onto quadrature grid
    # Off-axis: beam at position x is at lens position (x + delta)
    h_interp = np.interp(x + delta, x_screen, h_screen, left=0.0, right=0.0)
    phase = np.exp(1j * h_interp)

    # Trapezoidal weights
    dx_q = x[1] - x[0]
    trap_w = np.ones(n_quad) * dx_q
    trap_w[0] = trap_w[-1] = 0.5 * dx_q

    # F = psi @ diag(trap_w * phase) @ psi.T
    psi_wph = psi * (np.sqrt(trap_w) * phase)
    psi_w = psi * np.sqrt(trap_w)
    F = psi_wph @ psi_w.T

    return F


def build_seidel_screen_matrix(N_max, w, wl, coeff_x4):
    """Build a quartic phase screen exp(i k0 a x^4) in HG basis.

    Parameters:
        N_max: number of HG modes
        w: beam radius at this plane (mm)
        wl: wavelength (mm)
        coeff_x4: quartic coefficient a (mm OPL = a·x^4)

    Returns:
        (N_max, N_max) complex matrix
    """
    from scipy.linalg import expm
    k0_val = 2 * np.pi / wl
    x4 = build_x4_matrix(N_max, w)
    return expm(1j * k0_val * coeff_x4 * x4)


def build_frft_matrix(N_max, gouy_angle):
    """Build fractional Fourier transform matrix in HG basis (diagonal).

    FrFT |n⟩ = exp(-i(n + 1/2) α) |n⟩

    Parameters:
        N_max: number of HG modes
        gouy_angle: Gouy phase accumulated (rad)

    Returns:
        (N_max, N_max) diagonal complex matrix
    """
    n = np.arange(N_max)
    return np.diag(np.exp(-1j * (n + 0.5) * gouy_angle))


def modal_round_trip(N_max, wl, geometry=None, form_error_matrix=None,
                     verbose=True):
    """Build full round-trip matrix in HG basis and eigendecompose.

    The round trip at M1:
      M1 --[FrFT]--> S1 --[clip+aberr+form]--> S1 --[FrFT cat's eye]--> S1
      S1 --[clip+aberr+form]--> S1 --[FrFT]--> M1

    The Gouy phase for each sub-propagation is computed from -arg(A+B/q),
    which properly handles focus crossings (pi jumps).

    Parameters:
        N_max: number of HG modes to include
        wl: wavelength (mm)
        geometry: dict from hg_cavity_geometry(), or None to use module globals
        form_error_matrix: (N_max, N_max) complex matrix from
            build_form_error_matrix(), or None (no form error).
            Applied at S1 on both forward and backward passes.
        verbose: print diagnostics

    Returns:
        eigenvalues: (N_max,) complex array, sorted by |lambda| descending
        eigenvectors: (N_max, N_max) columns are mode coefficients in HG basis
        info: dict with intermediate matrices and parameters
    """
    if geometry is not None:
        # Use geometry dict
        _w_S1 = geometry['w_S1']
        _R_S1 = geometry['R_S1']
        _ap = geometry['aperture_radius']
        _gouy_1 = geometry['gouy_M1_S1']
        _gouy_catseye = geometry['gouy_catseye']
        _gouy_4 = geometry['gouy_S1_M1']
        _gouy_RT = geometry['gouy_RT']
        _gouy_phase_val = geometry['gouy_phase']
        _w_M1 = geometry['w_M1']
        _q_M1 = geometry['q_M1']
        _r_ab = geometry['r_aberr']
        _W_ab = geometry['W_aberr']
        _delta = geometry['delta_S1']
        _M_rt_val = geometry['M_rt']
    else:
        # Backward compatibility: use module globals
        _q_M1 = 1.0 / (inv_q_real + 1j * inv_q_imag)
        M_M1_to_S1 = mat_free(d1)
        _M_bwd_half_loc = np.array([[D_fwd, B_fwd], [C_fwd, A_fwd]])
        q_S1_fwd = _beam_at_plane(_q_M1, M_M1_to_S1)
        _w_S1 = _w_from_q(q_S1_fwd, wl)
        _R_S1 = 1.0 / np.real(1.0 / q_S1_fwd)
        _gouy_1 = _gouy_from_abcd(_q_M1, M_M1_to_S1)
        q_M2_loc = _beam_at_plane(q_S1_fwd, M_fwd_half)
        gouy_2 = _gouy_from_abcd(q_S1_fwd, M_fwd_half)
        gouy_3 = _gouy_from_abcd(q_M2_loc, _M_bwd_half_loc)
        q_S1_bwd = _beam_at_plane(q_M2_loc, _M_bwd_half_loc)
        _gouy_4 = _gouy_from_abcd(q_S1_bwd, M_M1_to_S1)
        _gouy_catseye = gouy_2 + gouy_3
        _gouy_RT = _gouy_1 + _gouy_catseye + _gouy_4
        _gouy_phase_val = gouy_phase
        _w_M1 = w_eigen
        _ap = aperture_radius
        _r_ab = _r_aberr
        _W_ab = _W_aberr
        _delta = 0.0
        _M_rt_val = M_rt

    if verbose:
        print(f"\n--- HG Modal Round Trip ---")
        print(f"  N_max = {N_max} modes")
        print(f"  w_M1 = {_w_M1:.4f} mm")
        print(f"  w_S1 = {_w_S1:.4f} mm  (at S1, before lens)")
        print(f"  R_S1 = {_R_S1:.4f} mm")
        print(f"  Gouy M1->S1 = {_gouy_1:.6f} rad")
        print(f"  Gouy catseye = {_gouy_catseye:.6f} rad")
        print(f"  Gouy S1->M1 = {_gouy_4:.6f} rad")
        print(f"  Gouy RT (sum) = {_gouy_RT:.6f} rad")
        print(f"  arccos((A+D)/2) = {_gouy_phase_val:.6f} rad")
        if abs(_delta) > 1e-15:
            print(f"  Off-axis: delta_S1 = {_delta*1e3:.3f} um  "
                  f"(delta/w = {_delta/_w_S1:.4f})")

    # Build component matrices
    if verbose:
        print("  Building clip matrix at S1...")
    clip = build_clip_matrix(N_max, _w_S1, _R_S1, _ap, wl, delta=_delta)

    if verbose:
        print("  Building aberration screen at S1...")
    aberr = build_aberration_screen(N_max, _w_S1, wl, None,
                                     r_aberr=_r_ab, W_aberr=_W_ab,
                                     delta=_delta)

    # FrFTs (diagonal phase matrices)
    frft_M1_S1 = build_frft_matrix(N_max, _gouy_1)
    frft_catseye = build_frft_matrix(N_max, _gouy_catseye)
    frft_S1_M1 = build_frft_matrix(N_max, _gouy_4)

    # Combined clip + aberration at S1
    S1_op = aberr @ clip  # clip first, then aberration
    if form_error_matrix is not None:
        S1_op = form_error_matrix @ S1_op  # form error after aberration

    # Full round trip:
    # M1 -[FrFT]-> S1 -[clip+aberr]-> S1 -[FrFT catseye]-> S1
    # S1 -[clip+aberr]-> S1 -[FrFT]-> M1
    M_RT = frft_S1_M1 @ S1_op @ frft_catseye @ S1_op @ frft_M1_S1

    # Eigendecompose
    evals, evecs = np.linalg.eig(M_RT)

    # Sort by |eigenvalue| descending
    order = np.argsort(-np.abs(evals))
    evals = evals[order]
    evecs = evecs[:, order]

    if verbose:
        print(f"\n  Top eigenvalues:")
        for i in range(min(10, N_max)):
            lam = evals[i]
            print(f"    mode {i:3d}: |λ|={abs(lam):.8f}  "
                  f"arg={np.angle(lam):+.6f} rad  "
                  f"loss={1 - abs(lam)**2:.2e}")
        print(f"\n  Mode spacing should match: darg = Gouy RT = {_gouy_RT:.6f} rad")

    info = {
        'q_M1': _q_M1, 'w_S1': _w_S1, 'R_S1': _R_S1,
        'gouy_RT': _gouy_RT,
        'clip': clip, 'aberr': aberr,
        'M_RT': M_RT,
    }
    return evals, evecs, info


def modal_round_trip_seidel(N_max, wl, seidel_result, verbose=True):
    """Build round-trip matrix with Seidel cross-term screens at physical planes.

    Extends modal_round_trip() by adding angle-dependent Seidel corrections
    via quartic phase screens at the physical air-gap planes (S2 -> M2).

    In the HG basis, propagation through ANY ABCD is diagonal (no chirp
    aliasing!), so we can use the physical planes directly:

      M1 -[Gouy]-> S1 -[clip + aberr_pos]-> S1
        -[Gouy through lens]-> S2 -[Gouy]-> plane1 -[screen1]->
        -[Gouy]-> plane2 -[screen2]-> ... -[Gouy]-> M2
      M2 -[reverse path]-> S1 -[clip + aberr_pos]-> S1 -[Gouy]-> M1

    The Gouy phases between planes are computed from the physical ABCDs.
    The beam width at each plane determines the x^4 screen matrix.

    Parameters:
        N_max: number of HG modes
        wl: wavelength (mm)
        seidel_result: dict from compute_seidel_screens()
        verbose: print diagnostics
    """
    from scipy.linalg import expm

    k0_val = 2 * np.pi / wl
    q_M1 = 1.0 / (inv_q_real + 1j * inv_q_imag)
    M_M1_to_S1 = mat_free(d1)

    # Forward: M1 -> S1
    q_S1 = _beam_at_plane(q_M1, M_M1_to_S1)
    w_S1 = _w_from_q(q_S1, wl)
    R_S1 = 1.0 / np.real(1.0 / q_S1)
    gouy_M1_S1 = _gouy_from_abcd(q_M1, M_M1_to_S1)

    # Physical planes and segments from seidel_result
    planes = seidel_result['planes']
    segments = seidel_result['segments']
    a_quartic = seidel_result['a_quartic']
    cond = seidel_result['cond_number']
    n_screens = len(planes)

    # Compute Gouy phases and beam widths at each physical plane
    # by propagating q through each segment
    q_prev = q_S1
    gouy_segments = []
    w_at_planes = []
    q_at_planes = []

    for k, seg in enumerate(segments):
        gouy_k = _gouy_from_abcd(q_prev, seg)
        gouy_segments.append(gouy_k)
        q_next = _beam_at_plane(q_prev, seg)
        if k > 0:  # segments[0] is S1->S2 (no screen), screens start at k=1
            w_k = _w_from_q(q_next, wl)
            w_at_planes.append(w_k)
            q_at_planes.append(q_next)
        q_prev = q_next

    # q_prev is now at M2
    q_M2 = q_prev
    gouy_fwd_total = sum(gouy_segments)

    # Backward: M2 -> S1 (reverse through same planes)
    # Reciprocal ABCDs: swap A <-> D for each segment, reverse order
    gouy_bwd_segments = []
    q_prev = q_M2
    for seg in reversed(segments):
        seg_bwd = np.array([[seg[1, 1], seg[0, 1]], [seg[1, 0], seg[0, 0]]])
        gouy_k = _gouy_from_abcd(q_prev, seg_bwd)
        gouy_bwd_segments.append(gouy_k)
        q_prev = _beam_at_plane(q_prev, seg_bwd)

    q_S1_bwd = q_prev
    gouy_bwd_total = sum(gouy_bwd_segments)
    gouy_S1_M1 = _gouy_from_abcd(q_S1_bwd, M_M1_to_S1)

    if verbose:
        print(f"\n--- HG Modal with Physical Seidel Screens ---")
        print(f"  N_max = {N_max}, {n_screens} screens")
        print(f"  Decomposition cond: {cond:.2e}")
        for k in range(n_screens):
            print(f"    Screen {k} ({planes[k]['label']:>10s}): "
                  f"w={w_at_planes[k]:.4f} mm  a={a_quartic[k]:.4e}")
        print(f"  Gouy fwd segments: {[f'{g:.4f}' for g in gouy_segments]}")
        print(f"  Gouy fwd total: {gouy_fwd_total:.6f} rad")

    # Build matrices
    clip = build_clip_matrix(N_max, w_S1, R_S1, aperture_radius, wl)
    aberr_pos = build_aberration_screen(N_max, w_S1, wl, None)

    # Forward half-trip operator: S1 -> lens -> screens -> M2
    fwd_op = np.eye(N_max, dtype=complex)

    # First segment: S1 -> S2 (through lens, no screen here)
    fwd_op = build_frft_matrix(N_max, gouy_segments[0]) @ fwd_op

    # Remaining segments with screens
    for k in range(n_screens):
        seg_idx = k + 1  # segments[0] is S1->S2, segments[1] is first air segment
        frft_k = build_frft_matrix(N_max, gouy_segments[seg_idx])
        x4_k = build_x4_matrix(N_max, w_at_planes[k])
        screen_k = expm(1j * k0_val * a_quartic[k] * x4_k)
        fwd_op = screen_k @ frft_k @ fwd_op

    # Backward half-trip: M2 -> screens(reverse) -> lens -> S1
    bwd_op = np.eye(N_max, dtype=complex)
    bwd_idx = 0

    # Reverse through screens
    for k in range(n_screens - 1, -1, -1):
        frft_k = build_frft_matrix(N_max, gouy_bwd_segments[bwd_idx])
        x4_k = build_x4_matrix(N_max, w_at_planes[k])
        screen_k = expm(1j * k0_val * a_quartic[k] * x4_k)
        bwd_op = screen_k @ frft_k @ bwd_op
        bwd_idx += 1

    # Last segment: S2 -> S1 (through lens, reverse)
    bwd_op = build_frft_matrix(N_max, gouy_bwd_segments[bwd_idx]) @ bwd_op

    # S1 operator: clip + position aberration
    S1_op = aberr_pos @ clip

    # Full round trip:
    # M1 -[Gouy]-> S1 -[S1_op]-> fwd_half -> M2 -> bwd_half -> S1 -[S1_op]-> M1
    frft_M1_S1 = build_frft_matrix(N_max, gouy_M1_S1)
    frft_S1_M1 = build_frft_matrix(N_max, gouy_S1_M1)

    M_RT = frft_S1_M1 @ S1_op @ bwd_op @ fwd_op @ S1_op @ frft_M1_S1

    # Eigendecompose
    evals, evecs = np.linalg.eig(M_RT)
    order = np.argsort(-np.abs(evals))
    evals = evals[order]
    evecs = evecs[:, order]

    if verbose:
        print(f"\n  Top eigenvalues:")
        for i in range(min(10, N_max)):
            lam = evals[i]
            print(f"    mode {i:3d}: |λ|={abs(lam):.8f}  "
                  f"arg={np.angle(lam):+.6f} rad  "
                  f"loss={1 - abs(lam)**2:.2e}")

    return evals, evecs, {'cond': cond, 'a_quartic': a_quartic,
                          'M_RT': M_RT}


def modal_eigenmode_profile(evec, w_M1, x_arr):
    """Reconstruct eigenmode field profile from HG coefficients.

    Parameters:
        evec: (N_max,) HG coefficient vector
        w_M1: beam radius at M1 (mm)
        x_arr: positions to evaluate at (mm)

    Returns:
        U: complex field at x_arr
    """
    psi = _build_hg_modes(len(evec), w_M1, x_arr)
    return evec @ psi


# ================================================================
# Multi-plane round trip with Seidel phase screens
# ================================================================

def _apply_cross_term_correction(U, dx, wl, cross_coeffs):
    """Apply angle-dependent Seidel correction at S1.

    Pure-theta terms (m=0, e.g. c04*theta^4) are applied as exact unitary
    spectral phases.  Mixed position-angle terms (m>=1, n>=1, e.g. coma,
    astigmatism) are NOT applied because:

      1. They are typically negligible (< 10^-5 waves at the eigenmode beam)
      2. Single-plane application of y^m * theta^n is inherently non-unitary
         (the operators don't commute), causing numerical instability over
         iterated round trips
      3. Correct application requires multi-plane phase screens at
         intermediate Collins planes, which needs N > ~100000 to avoid
         chirp aliasing through the thick lens ABCD (A_lens ~ 0.56)

    For systems where mixed terms are significant, use round_trip_seidel
    with the multi-plane Collins approach at sufficiently large N.

    Parameters:
        U: field at S1 (1D complex array)
        dx: grid spacing at S1 (mm)
        wl: wavelength (mm)
        cross_coeffs: dict (m,n) -> coefficient
    """
    N = len(U)
    k0_val = 2 * np.pi / wl

    # Check if any pure-theta terms need applying
    has_spectral = any(
        m == 0 and n >= 1 and m + n == 4 and abs(c) > 1e-30
        for (m, n), c in cross_coeffs.items()
    )
    if not has_spectral:
        return U

    # Spatial frequencies -> angles
    f = np.fft.fftshift(np.fft.fftfreq(N, dx))
    theta = wl * f  # paraxial angle = lambda * spatial_frequency

    # Apply pure-theta terms as exact unitary spectral phase
    U_fft = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(U)))

    for (m, n), c_mn in cross_coeffs.items():
        if m != 0 or n < 1 or m + n != 4 or abs(c_mn) < 1e-30:
            continue
        U_fft *= np.exp(1j * k0_val * c_mn * theta**n)

    return np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(U_fft)))


def round_trip_seidel(U, dx_M1, wl, ng, ct_val, c1, kappa1, coeffs1,
                      aperture, d1_val, d2_val, seidel_result,
                      verbose=False):
    """Full round trip M1 -> ... -> M1 with Seidel cross-term corrections.

    Adds angle-dependent (field-dependent) Seidel aberration corrections
    on top of the existing position-dependent aberration screen at S1.

    Uses the operator approach: theta -> (i*lambda/(2pi)) * d/dy to apply
    mixed (y, theta) phase corrections without splitting the Collins
    integral. This avoids chirp aliasing that occurs when the thick lens
    ABCD is used as a separate Collins step (A_lens=0.56 >> A_limit~0.02).

    The structure is identical to round_trip() with one addition per
    half-trip: the cross-term correction at S1/S1'.

    Parameters:
        seidel_result: dict from compute_seidel_screens, containing
            'cross_coeffs': dict (m,n) -> coefficient for angle-dependent terms
    """
    N = len(U)
    j = np.arange(N) - N // 2
    cross_coeffs = seidel_result['cross_coeffs']

    # 1. Collins free space: M1 -> S1
    U, dx_S = collins_propagate_1d(U, dx_M1, d1_val, wl)
    if verbose:
        print(f"  M1->S1: dx_S = {dx_S*1e3:.3f} um")

    # 2. Aperture clip + position-dependent aberration + cross-term correction
    x_S = j * dx_S
    U[np.abs(x_S) > aperture] = 0
    U *= aberration_phase(x_S, wl)
    U = _apply_cross_term_correction(U, dx_S, wl, cross_coeffs)

    # 3. Collins ABCD: S1 -> M2 (thick lens + air gap, single step)
    U, dx_M2 = collins_abcd_1d(U, dx_S, A_fwd, B_fwd, D_fwd, wl, opl_half)
    if verbose:
        print(f"  S1->M2: dx_M2 = {dx_M2*1e6:.1f} nm")

    # 4. Flat mirror reflection (no phase change)

    # 5. Collins ABCD: M2 -> S1' (reciprocal path)
    U, dx_S2 = collins_abcd_1d(U, dx_M2, A_bwd, B_bwd, D_bwd, wl, opl_half)

    # 6. Aperture clip + position-dependent aberration + cross-term correction
    x_S2 = j * dx_S2
    U[np.abs(x_S2) > aperture] = 0
    U *= aberration_phase(x_S2, wl)
    U = _apply_cross_term_correction(U, dx_S2, wl, cross_coeffs)

    # 7. Collins free space: S1' -> M1
    U, dx_final = collins_propagate_1d(U, dx_S2, d1_val, wl)
    if verbose:
        print(f"  S1->M1: dx = {dx_final*1e3:.4f} mm (expect {dx_M1*1e3:.4f})")

    return U


# ================================================================
# Fox-Li iteration
# ================================================================

def fox_li(N, dx_M1, wl, ng, ct_val, c1, kappa1, coeffs1,
           aperture, d1_val, d2_val, w_init,
           n_iter=200):
    """Fox-Li eigenmode computation. Returns (U_final, eigenvalue_history)."""
    j = np.arange(N) - N // 2
    x = j * dx_M1
    U = np.exp(-x**2 / w_init**2).astype(complex)
    norm = np.sqrt(np.sum(np.abs(U)**2) * dx_M1)
    U /= norm

    eigenvalues = []
    print(f"\nFox-Li: N={N}, dx={dx_M1*1e3:.1f}um, {n_iter} iters")
    t0 = time.time()

    for it in range(n_iter):
        U_prev = U.copy()
        U = round_trip(U_prev, dx_M1, wl, ng, ct_val, c1, kappa1, coeffs1,
                       aperture, d1_val, d2_val,
                       verbose=(it == 0))

        lam = np.sum(U * np.conj(U_prev)) * dx_M1
        eigenvalues.append(lam)

        norm = np.sqrt(np.sum(np.abs(U)**2) * dx_M1)
        U /= norm

        if (it + 1) % 10 == 0 or it == 0:
            dt = (time.time() - t0) / (it + 1)
            print(f"  iter {it+1:4d}: |lam|={abs(lam):.6f}  "
                  f"arg={np.angle(lam):+.4f}  norm_pre={norm:.6f}  "
                  f"[{dt:.2f}s/it]")

    print(f"Done in {time.time()-t0:.1f}s")
    return U, eigenvalues


def fox_li_seidel(N, dx_M1, wl, ng, ct_val, c1, kappa1, coeffs1,
                  aperture, d1_val, d2_val, w_init, seidel_result,
                  n_iter=200):
    """Fox-Li eigenmode computation using multi-plane Seidel screens.

    Same as fox_li() but uses round_trip_seidel() instead of round_trip().

    Parameters:
        seidel_result: dict from compute_seidel_screens(), containing
            'screen_fns', 'segments', 'segment_opls'
    """
    j = np.arange(N) - N // 2
    x = j * dx_M1
    U = np.exp(-x**2 / w_init**2).astype(complex)
    norm = np.sqrt(np.sum(np.abs(U)**2) * dx_M1)
    U /= norm

    eigenvalues = []
    print(f"\nFox-Li (Seidel): N={N}, dx={dx_M1*1e3:.1f}um, {n_iter} iters")
    t0 = time.time()

    for it in range(n_iter):
        U_prev = U.copy()
        U = round_trip_seidel(U_prev, dx_M1, wl, ng, ct_val, c1, kappa1, coeffs1,
                              aperture, d1_val, d2_val, seidel_result,
                              verbose=(it == 0))

        lam = np.sum(U * np.conj(U_prev)) * dx_M1
        eigenvalues.append(lam)

        norm = np.sqrt(np.sum(np.abs(U)**2) * dx_M1)
        U /= norm

        if (it + 1) % 10 == 0 or it == 0:
            dt = (time.time() - t0) / (it + 1)
            print(f"  iter {it+1:4d}: |lam|={abs(lam):.6f}  "
                  f"arg={np.angle(lam):+.4f}  norm_pre={norm:.6f}  "
                  f"[{dt:.2f}s/it]")

    print(f"Done in {time.time()-t0:.1f}s")
    return U, eigenvalues


# ================================================================
# Main
# ================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Cat's Eye Cavity -- Fox-Li + BPM Eigenmode Solver")
    print("=" * 60)
    print(f"  wavelength = {wavelength*1e6:.0f} nm")
    print(f"  n_glass = {n_glass:.6f}")
    print(f"  R1 = {R1:.6f} mm, k = {k1}")
    print(f"  ct = {ct:.6f} mm")
    print(f"  EFL = {f_eff:.4f} mm, BFD = {BFD:.4f} mm")
    print(f"  L = {L} mm, epsilon = {epsilon} mm")
    print(f"  d1 (M1->S1) = {d1:.4f} mm")
    print(f"  d2 (S2->M2) = {d2:.6f} mm")
    print(f"  ABCD_fwd (S1->M2): A={A_fwd:.6f}, B={B_fwd:.6f}, D={D_fwd:.6f}")
    print(f"  w_eigen = {w_eigen:.4f} mm")
    print(f"  Gouy phase = {gouy_phase:.4f} rad ({np.degrees(gouy_phase):.2f} deg)")

    # Grid
    N = 16384
    dx_M1 = 0.015  # mm
    dx_S = wavelength * d1 / (N * dx_M1)
    dx_M2 = wavelength * B_fwd / (N * dx_S)

    print(f"\n  Grid: N = {N}")
    print(f"  dx_M1 = {dx_M1*1e3:.1f} um  (extent +/-{N//2*dx_M1:.1f} mm)")
    print(f"  dx_S  = {dx_S*1e3:.3f} um  (extent +/-{N//2*dx_S:.2f} mm)")
    print(f"  dx_M2 = {dx_M2*1e6:.1f} nm  (extent +/-{N//2*dx_M2*1e3:.1f} um)")
    print(f"  Pts across eigenmode (M1): {2*w_eigen/dx_M1:.0f}")
    print(f"  Pts across aperture (S):   {2*aperture_radius/dx_S:.0f}")

    # Aberration info
    w_S1 = wavelength * d1 / (np.pi * w_eigen)  # beam waist at S1
    W_1sig = float(np.interp(w_S1, _r_aberr, _W_aberr))
    print(f"\n  Aberration (ray-traced):")
    print(f"  w at S1 = {w_S1:.4f} mm")
    print(f"  W at 1σ = {W_1sig/wavelength:.3f} waves")
    print(f"  W at 2σ = {float(np.interp(2*w_S1, _r_aberr, _W_aberr))/wavelength:.3f} waves")

    # Run
    n_iter = 200

    U_final, evals = fox_li(
        N, dx_M1, wavelength, n_glass, ct, curv1, k1, asph1,
        aperture_radius, d1, d2, w_eigen,
        n_iter=n_iter
    )

    # ============================================================
    # Plot results
    # ============================================================
    j = np.arange(N) - N // 2
    x_M1 = j * dx_M1
    lam_arr = np.array(evals)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # |lambda| convergence
    ax = axes[0, 0]
    ax.plot(range(1, n_iter+1), np.abs(lam_arr), 'b-', lw=0.8)
    ax.axhline(1.0, color='r', ls='--', alpha=0.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('|lambda|')
    ax.set_title('Eigenvalue magnitude')
    ax.grid(True, alpha=0.3)

    # arg(lambda) convergence
    ax = axes[0, 1]
    ax.plot(range(1, n_iter+1), np.angle(lam_arr), 'b-', lw=0.8)
    ax.axhline(gouy_phase, color='r', ls='--', alpha=0.5,
               label=f'Gouy={gouy_phase:.3f}')
    ax.axhline(-gouy_phase, color='r', ls=':', alpha=0.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('arg(lambda) (rad)')
    ax.set_title('Eigenvalue phase')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Eigenmode intensity
    ax = axes[1, 0]
    intensity = np.abs(U_final)**2
    intensity /= np.max(intensity)
    gauss = np.exp(-2 * x_M1**2 / w_eigen**2)
    ax.plot(x_M1, intensity, 'b-', lw=1.5, label='Fox-Li')
    ax.plot(x_M1, gauss, 'r--', lw=1, label=f'Gaussian w={w_eigen:.3f}mm')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('Intensity')
    ax.set_title('Eigenmode at M1')
    ax.set_xlim(-3*w_eigen, 3*w_eigen)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Eigenmode phase
    ax = axes[1, 1]
    phase = np.angle(U_final)
    mask = intensity > 0.01
    ax.plot(x_M1[mask], phase[mask], 'b-', lw=1)
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('Phase (rad)')
    ax.set_title('Eigenmode phase at M1')
    ax.set_xlim(-3*w_eigen, 3*w_eigen)
    ax.grid(True, alpha=0.3)

    plt.suptitle(f'Fox-Li: |lam|={abs(lam_arr[-1]):.6f}, '
                 f'arg={np.angle(lam_arr[-1]):.4f} rad\n'
                 f'N={N}, {n_iter} iters')
    plt.tight_layout()
    plt.savefig('fox_li_eigenmode.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\nSaved fox_li_eigenmode.png")

    lam_f = lam_arr[-1]
    print(f"\n{'='*60}")
    print(f"Final:  |lam| = {abs(lam_f):.6f}")
    print(f"  arg(lam) = {np.angle(lam_f):.4f} rad")
    print(f"  Gouy     = {gouy_phase:.4f} rad")
    print(f"  Loss/RT  = {1 - abs(lam_f)**2:.2e}")
    print(f"{'='*60}")


# ================================================================
# Full 3D catseye round-trip trace at carrier tilt (2D tables)
# ================================================================
# Promoted from the validated brute-force auditor (Aug 2026): the theta=0
# radial tables + separable Weyl polynomials miss a displacement-dependent
# loss channel (grid-converged brute-force result); tracing the round
# trip AT the mode's carrier tilt captures it.

def _snell_3d(dv, nrm, n1, n2):
    """Vector Snell.  nrm must oppose dv.  Returns (refracted, tir)."""
    cos_i = -np.einsum('...i,...i', dv, nrm)
    sin2_t = (n1 / n2)**2 * (1.0 - cos_i**2)
    cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, None))
    r = n1 / n2
    t = r * dv + (r * cos_i - cos_t)[..., None] * nrm
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    return t, sin2_t > 1.0


def _sag_intersect_3d(p, dv, z_vertex, curv, kappa, coeffs):
    """Newton intersection of rays with a rotationally symmetric surface."""
    t = (z_vertex - p[..., 2]) / dv[..., 2]
    for _ in range(14):
        q = p + t[..., None] * dv
        r = np.sqrt(q[..., 0]**2 + q[..., 1]**2)
        f = q[..., 2] - z_vertex - asphere_sag_vec(r, curv, kappa, coeffs)
        sp = _sag_deriv_vec(r, curv, kappa, coeffs)
        r_safe = np.where(r > 1e-12, r, 1.0)
        drdt = (q[..., 0] * dv[..., 0] + q[..., 1] * dv[..., 1]) / r_safe
        df = dv[..., 2] - sp * np.where(r > 1e-12, drdt, 0.0)
        t = t - f / df
    return p + t[..., None] * dv, t


def _sag_normal_3d(q, curv, kappa, coeffs):
    """Unit surface normal (+z component) at points q (..., 3)."""
    r = np.sqrt(q[..., 0]**2 + q[..., 1]**2)
    sp = _sag_deriv_vec(r, curv, kappa, coeffs)
    r_safe = np.where(r > 1e-12, r, 1.0)
    n = np.stack([np.where(r > 1e-12, -sp * q[..., 0] / r_safe, 0.0),
                  np.where(r > 1e-12, -sp * q[..., 1] / r_safe, 0.0),
                  np.ones_like(r)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def trace_catseye_half_2d(X_t, Y_t, theta_c, d_short, c2_val,
                           ng, ct_val, c1, kappa1, coeffs1):
    """One-way 3D trace S1 -> lens -> mirror plane (d_short after S2) at
    carrier tilt theta_c (along Y_t).  Rays labeled by entry position on
    the S1 surface; OPL origin is the tilted-plane-wave phase.

    Returns (opl, x_m, y_m, ok): OPL to the mirror plane, landing
    coordinates there, validity mask.
    """
    d_in = np.broadcast_to(
        np.array([0.0, np.sin(theta_c), np.cos(theta_c)]),
        X_t.shape + (3,)).copy()
    z1 = asphere_sag_vec(np.sqrt(X_t**2 + Y_t**2), c1, kappa1, coeffs1)
    P1 = np.stack([X_t, Y_t, z1], axis=-1)
    opl = np.einsum('...i,...i', P1, d_in)
    n1v = _sag_normal_3d(P1, c1, kappa1, coeffs1)
    d_g, t1 = _snell_3d(d_in, -n1v, 1.0, ng)
    P2, _ = _sag_intersect_3d(P1, d_g, ct_val, c2_val, 0.0, {})
    opl = opl + ng * np.linalg.norm(P2 - P1, axis=-1)
    n2v = _sag_normal_3d(P2, c2_val, 0.0, {})
    d_a, t2 = _snell_3d(d_g, -n2v, ng, 1.0)
    t3 = (ct_val + d_short - P2[..., 2]) / d_a[..., 2]
    P3 = P2 + t3[..., None] * d_a
    opl = opl + np.abs(t3)
    ok = (~(t1 | t2) & (t3 > 0) & np.isfinite(opl)
          & np.all(np.isfinite(P3), axis=-1))
    return (np.where(ok, opl, 0.0),
            np.where(ok, P3[..., 0], 0.0),
            np.where(ok, P3[..., 1], 0.0), ok)


def trace_catseye_round_trip_2d(X_t, Y_t, theta_c, d_short, c2_val,
                                 ng, ct_val, c1, kappa1, coeffs1):
    """Full 3D catseye round trip at carrier tilt theta_c (2D, no
    rotational-symmetry reduction).

    Geometry: S1 (aspheric c1/kappa1/coeffs1, vertex z=0) -> glass ct_val
    -> S2 (curvature c2_val) -> air d_short -> flat mirror -> back
    through the lens -> exit reference plane z=0.  The carrier tilt is
    along the Y_t axis; rays are labeled by entry position (X_t, Y_t) ON
    the S1 surface with the tilted-plane-wave phase as OPL origin.

    Returns:
        opl:   round-trip OPL to the z=0 exit plane
        x_out, y_out: exit ray position at z=0 (retro: ~ -input)
        ok:    validity mask (TIR / geometric miss / non-finite)
    """
    d_in = np.broadcast_to(
        np.array([0.0, np.sin(theta_c), np.cos(theta_c)]),
        X_t.shape + (3,)).copy()
    z1 = asphere_sag_vec(np.sqrt(X_t**2 + Y_t**2), c1, kappa1, coeffs1)
    P1 = np.stack([X_t, Y_t, z1], axis=-1)
    opl = np.einsum('...i,...i', P1, d_in)
    n1v = _sag_normal_3d(P1, c1, kappa1, coeffs1)
    d_g, t1 = _snell_3d(d_in, -n1v, 1.0, ng)
    P2, _ = _sag_intersect_3d(P1, d_g, ct_val, c2_val, 0.0, {})
    opl = opl + ng * np.linalg.norm(P2 - P1, axis=-1)
    n2v = _sag_normal_3d(P2, c2_val, 0.0, {})
    d_a, t2 = _snell_3d(d_g, -n2v, ng, 1.0)
    z_mir = ct_val + d_short
    t3 = (z_mir - P2[..., 2]) / d_a[..., 2]
    P3 = P2 + t3[..., None] * d_a
    opl = opl + np.abs(t3)
    # flat mirror: dz -> -dz
    d_b = d_a.copy()
    d_b[..., 2] = -d_b[..., 2]
    P4, _ = _sag_intersect_3d(P3, d_b, ct_val, c2_val, 0.0, {})
    opl = opl + np.linalg.norm(P4 - P3, axis=-1)
    n4v = _sag_normal_3d(P4, c2_val, 0.0, {})
    d_g2, t4 = _snell_3d(d_b, n4v, 1.0, ng)
    P5, _ = _sag_intersect_3d(P4, d_g2, 0.0, c1, kappa1, coeffs1)
    opl = opl + ng * np.linalg.norm(P5 - P4, axis=-1)
    n5v = _sag_normal_3d(P5, c1, kappa1, coeffs1)
    d_out, t5 = _snell_3d(d_g2, n5v, ng, 1.0)
    t6 = (0.0 - P5[..., 2]) / d_out[..., 2]
    P6 = P5 + t6[..., None] * d_out
    opl = opl + np.abs(t6)
    ok = (~(t1 | t2 | t4 | t5) & (t3 > 0) & np.isfinite(opl)
          & np.all(np.isfinite(P6), axis=-1))
    return (np.where(ok, opl, 0.0),
            np.where(ok, P6[..., 0], 0.0),
            np.where(ok, P6[..., 1], 0.0), ok)
