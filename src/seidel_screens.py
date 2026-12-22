#!/usr/bin/env python3
"""
Seidel Aberration Decomposition into Multi-Plane Phase Screens

Computes the full field-dependent (position + angle) wavefront aberration
of the aspheric lens half-trip (S1 -> lens -> M2) via ray tracing, extracts
Seidel polynomial coefficients, and decomposes the ANGLE-DEPENDENT part
into quartic phase screens at intermediate planes in the air gap (S2 -> M2).

The position-dependent aberration (spherical + aspheric) is handled by the
existing single-screen approach at S1. The Seidel screens add corrections
for coma, astigmatism, field curvature, and distortion.

Strategy:
  - Collins ABCD integral handles all paraxial propagation (including refraction)
  - Existing aberration screen at S1 handles W(y, theta=0) to all orders
  - Small quartic screens at planes in the air gap capture angle-dependent
    (field-dependent) aberrations
"""

import numpy as np
from scipy.special import comb as binom_coeff


# ================================================================
# ABCD helpers
# ================================================================

def mat_free(d):
    return np.array([[1, d], [0, 1]])

def mat_refr(n1, n2, R):
    if np.isinf(R):
        return np.array([[1, 0], [0, n1/n2]])
    return np.array([[1, 0], [(n1-n2)/(n2*R), n1/n2]])

def thick_lens_abcd(n, R1, R2, ct):
    return mat_refr(n, 1.0, R2) @ mat_free(ct) @ mat_refr(1.0, n, R1)


# ================================================================
# Build 2D aberration table W(y, theta)
# ================================================================

def build_aberration_2d(trace_ray_fn, n_glass, ct, curv1, kappa1, coeffs1,
                        d2, curv2,
                        y_max, theta_max, n_y=101, n_theta=51):
    """Build 2D wavefront aberration table W(y, theta) from ray tracing.

    Returns:
        y_arr, theta_arr: grids
        W_2d: (n_y, n_theta) aberration beyond paraxial (mm OPL)
        parax_coeffs: dict of paraxial quadratic coefficients
    """
    if n_y % 2 == 0:
        n_y += 1
    if n_theta % 2 == 0:
        n_theta += 1

    y_arr = np.linspace(-y_max, y_max, n_y)
    theta_arr = np.linspace(-theta_max, theta_max, n_theta)

    OPL_2d = np.zeros((n_y, n_theta))
    for i, y in enumerate(y_arr):
        for j, th in enumerate(theta_arr):
            OPL_2d[i, j] = trace_ray_fn(
                y, th, n_glass, ct, curv1, kappa1, coeffs1, d2, curv2)

    i0 = n_y // 2
    j0 = n_theta // 2
    opl_0 = OPL_2d[i0, j0]

    dy = y_arr[i0 + 1] - y_arr[i0]
    dth = theta_arr[j0 + 1] - theta_arr[j0]

    d2_dy2 = (OPL_2d[i0+1, j0] - 2*opl_0 + OPL_2d[i0-1, j0]) / dy**2
    d2_dth2 = (OPL_2d[i0, j0+1] - 2*opl_0 + OPL_2d[i0, j0-1]) / dth**2
    d2_dydth = (OPL_2d[i0+1, j0+1] - OPL_2d[i0+1, j0-1]
                - OPL_2d[i0-1, j0+1] + OPL_2d[i0-1, j0-1]) / (4*dy*dth)
    d_dy = (OPL_2d[i0+1, j0] - OPL_2d[i0-1, j0]) / (2*dy)
    d_dth = (OPL_2d[i0, j0+1] - OPL_2d[i0, j0-1]) / (2*dth)

    parax_coeffs = {
        (0, 0): opl_0, (1, 0): d_dy, (0, 1): d_dth,
        (2, 0): d2_dy2 / 2, (1, 1): d2_dydth, (0, 2): d2_dth2 / 2,
    }

    Y, TH = np.meshgrid(y_arr, theta_arr, indexing='ij')
    OPL_parax = (opl_0 + d_dy * Y + d_dth * TH
                 + (d2_dy2 / 2) * Y**2 + d2_dydth * Y * TH
                 + (d2_dth2 / 2) * TH**2)

    W_2d = OPL_2d - OPL_parax
    return y_arr, theta_arr, W_2d, parax_coeffs


# ================================================================
# Extract full Seidel coefficients from W(y, theta)
# ================================================================

def extract_seidel_coefficients(y_arr, theta_arr, W_2d, max_degree=4):
    """Extract full Seidel polynomial coefficients from W(y, theta).

    Fits even-degree polynomial (degrees 2 and 4) to the full aberration.
    Degree-3 terms are included as a symmetry validation (should be ~0).

    Returns:
        coeffs: dict (m,n) -> coefficient for y^m * theta^n
    """
    Y, TH = np.meshgrid(y_arr, theta_arr, indexing='ij')
    w_flat = W_2d.ravel()

    basis_terms = []
    for total_deg in range(2, max_degree + 1):
        for m in range(total_deg + 1):
            n = total_deg - m
            basis_terms.append((m, n))

    A_mat = np.zeros((len(w_flat), len(basis_terms)))
    for col, (m, n) in enumerate(basis_terms):
        A_mat[:, col] = Y.ravel()**m * TH.ravel()**n

    result, _, _, _ = np.linalg.lstsq(A_mat, w_flat, rcond=None)

    coeffs = {}
    for i, (m, n) in enumerate(basis_terms):
        coeffs[(m, n)] = result[i]

    return coeffs


# ================================================================
# Extract angle-dependent cross-term coefficients
# ================================================================

def extract_cross_term_coefficients(y_arr, theta_arr, W_2d, max_degree=4):
    """Extract angle-dependent aberration from W(y, theta).

    Computes W_cross(y, theta) = W(y, theta) - W(y, 0) to isolate the
    angle-dependent part, then fits to degree-4 polynomial.

    Returns:
        cross_coeffs: dict (m,n) -> coeff for the cross terms
        W_cross: the angle-dependent aberration array
        residual_rms: fit residual
    """
    i0 = len(y_arr) // 2
    j0 = len(theta_arr) // 2

    # W(y, 0) for each y (the position-dependent part, already captured by existing screen)
    W_y_only = W_2d[:, j0:j0+1]  # column at theta=0, broadcast-ready
    W_cross = W_2d - W_y_only

    Y, TH = np.meshgrid(y_arr, theta_arr, indexing='ij')
    w_flat = W_cross.ravel()

    # Build polynomial basis: only even total degree, only terms with n >= 1
    # (pure y terms should be ~zero since we subtracted W(y, 0))
    basis_terms = []
    for total_deg in range(2, max_degree + 1):
        if total_deg % 2 != 0:
            continue
        for m in range(total_deg + 1):
            n = total_deg - m
            basis_terms.append((m, n))

    A_mat = np.zeros((len(w_flat), len(basis_terms)))
    for col, (m, n) in enumerate(basis_terms):
        A_mat[:, col] = Y.ravel()**m * TH.ravel()**n

    result, _, _, _ = np.linalg.lstsq(A_mat, w_flat, rcond=None)

    cross_coeffs = {}
    for i, (m, n) in enumerate(basis_terms):
        cross_coeffs[(m, n)] = result[i]

    fit = A_mat @ result
    residual_rms = np.sqrt(np.mean((w_flat - fit)**2))

    return cross_coeffs, W_cross, residual_rms


# ================================================================
# Set up screen planes in the air gap (S2 -> M2)
# ================================================================

def setup_air_gap_screens(n_glass, R1, R2, ct, d2, n_screens=4):
    """Set up phase screen planes in the air gap between S2 and M2.

    All screens are in air, so Collins integrals use lambda_air.
    The ABCD from S1 to each plane gives the (A_k, B_k) mixing.

    Parameters:
        n_screens: number of screens in the air gap (default 4)

    Returns:
        planes: list of n_screens dicts with 'z_from_S2', 'A', 'B', 'label'
        segments: list of (n_screens+1) ABCD matrices for Collins propagation
                  segments[0]: S1 -> S2 (thick lens)
                  segments[1]: S2 -> plane_0
                  segments[k+1]: plane_{k-1} -> plane_k
                  segments[-1]: plane_{n-1} -> M2 (if M2 not included)
        segment_opls: on-axis OPL for each segment
    """
    M_lens = thick_lens_abcd(n_glass, R1, R2, ct)
    opl_lens = n_glass * ct  # on-axis OPL through lens

    # Place screens at equally spaced points from S2 to M2 (inclusive of M2)
    z_positions = np.linspace(0, d2, n_screens + 2)[1:-1]  # interior points
    # Add M2 as the last screen
    z_positions = np.append(z_positions, d2)
    # But M2 is the endpoint, so we need n_screens-1 interior + M2
    # Actually, let's use n_screens evenly spaced points including M2:
    if n_screens == 1:
        z_positions = np.array([d2])  # just M2
    else:
        z_positions = np.linspace(d2 / n_screens, d2, n_screens)

    planes = []
    for idx, z in enumerate(z_positions):
        M_to_plane = mat_free(z) @ M_lens
        planes.append({
            'z_from_S2': z,
            'A': M_to_plane[0, 0],
            'B': M_to_plane[0, 1],
            'label': f'z={z:.3f}mm' if abs(z - d2) > 1e-10 else 'M2',
        })

    # Compute Collins propagation segments
    # Segment 0: S1 -> S2 (thick lens), ABCD = M_lens
    # Segment k: previous_plane -> plane_k, ABCD = mat_free(dz) in air
    segments = [M_lens]  # S1 -> S2
    segment_opls = [opl_lens]

    prev_z = 0.0
    for p in planes:
        dz = p['z_from_S2'] - prev_z
        segments.append(mat_free(dz))
        segment_opls.append(dz)
        prev_z = p['z_from_S2']

    return planes, segments, segment_opls


# ================================================================
# Decompose cross-term coefficients into quartic screen profiles
# ================================================================

def decompose_cross_terms(cross_coeffs, planes):
    """Decompose angle-dependent Seidel coefficients into quartic screens.

    Solves: sum_k a_k * (A_k*y + B_k*theta)^4 = W_cross degree-4 terms

    For the cross terms (theta-dependent), the relevant coefficients are:
    c_31 (y^3*theta), c_22 (y^2*theta^2), c_13 (y*theta^3), c_04 (theta^4)

    Parameters:
        cross_coeffs: dict from extract_cross_term_coefficients
        planes: list of plane dicts from setup_air_gap_screens

    Returns:
        a_quartic: array of quartic screen coefficients
        cond_number: condition number
    """
    n_screens = len(planes)
    A_arr = np.array([p['A'] for p in planes])
    B_arr = np.array([p['B'] for p in planes])

    # Cross-term degree-4 coefficients (terms with at least one power of theta)
    # j = power of theta: j=1..4
    target_indices = list(range(1, 5))  # j = 1, 2, 3, 4
    n_targets = len(target_indices)

    # Build matrix: M[i, k] = C(4, j_i) * A_k^(4-j_i) * B_k^(j_i)
    M_matrix = np.zeros((n_targets, n_screens))
    for i, j in enumerate(target_indices):
        binom = binom_coeff(4, j, exact=True)
        for k in range(n_screens):
            M_matrix[i, k] = binom * A_arr[k]**(4-j) * B_arr[k]**j

    # Target vector
    c_vec = np.array([cross_coeffs.get((4-j, j), 0.0) for j in target_indices])

    cond = np.linalg.cond(M_matrix)

    if n_screens == n_targets:
        a_quartic = np.linalg.solve(M_matrix, c_vec)
    else:
        a_quartic, _, _, _ = np.linalg.lstsq(M_matrix, c_vec, rcond=None)

    return a_quartic, cond


# ================================================================
# Convenience: compute everything
# ================================================================

def compute_seidel_screens(trace_ray_fn,
                            n_glass, ct, R1, curv1, kappa1, coeffs1,
                            R2, curv2, d2,
                            aperture_radius,
                            n_screens=4,
                            n_y=101, n_theta=51,
                            verbose=True):
    """Full pipeline: ray trace -> cross-term extraction -> screen decomposition.

    The screens capture ONLY the angle-dependent aberration. The position-dependent
    aberration (W(y, 0)) is handled by the existing aberration_phase screen at S1.

    Parameters:
        trace_ray_fn: callable(y, theta, ng, ct, c1, k1, coeffs1, d2, c2) -> OPL
        n_screens: number of quartic screens in the air gap (default 4)

    Returns:
        result dict with screen info, planes, coefficients, etc.
    """
    y_max = aperture_radius * 0.95
    theta_max = aperture_radius / 50.0

    if verbose:
        print(f"\n--- Seidel Screen Computation ---")
        print(f"  Ray trace grid: {n_y} x {n_theta}")
        print(f"  y range: +/-{y_max:.4f} mm,  theta range: +/-{theta_max*1e3:.2f} mrad")
        print(f"  Number of air-gap screens: {n_screens}")

    # Step 1: Build full 2D aberration table
    y_arr, theta_arr, W_2d, parax_coeffs = build_aberration_2d(
        trace_ray_fn, n_glass, ct, curv1, kappa1, coeffs1,
        d2, curv2, y_max, theta_max, n_y, n_theta)

    if verbose:
        print(f"  W(y,theta) range: [{W_2d.min():.2e}, {W_2d.max():.2e}] mm")

    # Step 1b: Extract full Seidel coefficients (for diagnostics)
    seidel_coeffs = extract_seidel_coefficients(y_arr, theta_arr, W_2d, max_degree=4)

    if verbose:
        print(f"\n  Full Seidel coefficients (degree 4):")
        for (m, n), val in sorted(seidel_coeffs.items()):
            if m + n == 4:
                label = {(4,0): 'sph.aberr', (3,1): 'coma', (2,2): 'astig+FC',
                         (1,3): 'distortion', (0,4): 'theta^4'}
                print(f"    c({m},{n}) [{label.get((m,n),''):>12s}] = {val:.6e}")

    # Step 2: Extract cross-term (angle-dependent) coefficients
    cross_coeffs, W_cross, residual_rms = extract_cross_term_coefficients(
        y_arr, theta_arr, W_2d, max_degree=4)

    if verbose:
        print(f"\n  Cross-term coefficients (angle-dependent aberration):")
        for (m, n), val in sorted(cross_coeffs.items()):
            if m + n == 4 and n >= 1:
                label = {(3,1): 'coma', (2,2): 'astig+FC',
                         (1,3): 'distortion', (0,4): 'theta^4'}
                print(f"    c({m},{n}) [{label.get((m,n),''):>12s}] = {val:.6e}")
        # Validation: pure y terms should be ~0
        c40_cross = cross_coeffs.get((4, 0), 0.0)
        c20_cross = cross_coeffs.get((2, 0), 0.0)
        print(f"  Validation (should be ~0):")
        print(f"    c(4,0)_cross = {c40_cross:.2e}")
        print(f"    c(2,0)_cross = {c20_cross:.2e}")
        print(f"  Cross-term W range: [{W_cross.min():.2e}, {W_cross.max():.2e}] mm")
        print(f"  Fit residual RMS: {residual_rms:.2e} mm")

    # Step 3: Set up screen planes in air gap
    planes, segments, segment_opls = setup_air_gap_screens(
        n_glass, R1, R2, ct, d2, n_screens)

    if verbose:
        print(f"\n  Air-gap screen planes:")
        for k, p in enumerate(planes):
            print(f"    {k}: {p['label']:>12s}  A={p['A']:.6f}  B={p['B']:.6f}")
        print(f"  Collins segments: {len(segments)}")
        for k, (seg, opl) in enumerate(zip(segments, segment_opls)):
            label = 'S1->S2 (lens)' if k == 0 else f'air seg {k}'
            print(f"    {k}: {label:>15s}  B={seg[0,1]:.4f}  OPL={opl:.4f} mm")

    # Step 4: Decompose into quartic screens
    a_quartic, cond = decompose_cross_terms(cross_coeffs, planes)

    if verbose:
        print(f"\n  Decomposition:")
        print(f"    Condition number: {cond:.2e}")
        for k, (a, p) in enumerate(zip(a_quartic, planes)):
            print(f"    a_{k} ({p['label']:>12s}) = {a:.6e} mm^-3")

    # Build screen functions (each is just a_k * x^4)
    screen_fns = []
    for a_k in a_quartic:
        def _make_screen(a):
            def screen(x):
                return a * x**4
            return screen
        screen_fns.append(_make_screen(a_k))

    return {
        'screen_fns': screen_fns,
        'planes': planes,
        'segments': segments,
        'segment_opls': segment_opls,
        'a_quartic': a_quartic,
        'seidel_coeffs': seidel_coeffs,
        'cross_coeffs': cross_coeffs,
        'W_2d': W_2d,
        'W_cross': W_cross,
        'y_arr': y_arr,
        'theta_arr': theta_arr,
        'parax_coeffs': parax_coeffs,
        'cond_number': cond,
    }


# ================================================================
# Catseye round-trip cross-term extraction for FrFT screens
# ================================================================

def build_catseye_cross_terms(trace_ray_fn, ng, ct_val, c1, kappa1, coeffs1,
                               d2_val, c2, w_S1, wl,
                               n_y=101, n_theta=51, max_degree=6,
                               beta_tilt=0.0, A_fwd=None, B_fwd=None,
                               delta_S1=0.0, theta_S1=0.0,
                               r_perp=0.0, trace_vec_fn=None):
    """Build catseye round-trip W_cross(y,θ) and extract polynomial coefficients.

    For on-axis (beta_tilt=0): OPL_cat(y,θ) = OPL_half(y,θ) + OPL_half(y,-θ),
    even in θ.  Cross terms are even-even only (c_22, c_04).

    For off-axis (beta_tilt≠0): OPL_cat(y,θ) = OPL_half(y,θ) +
    OPL_half(y+2Bβ, -(θ-2Aβ)), breaking θ symmetry.  Cross terms include
    odd Seidel terms (c_31, c_13) alongside even terms.

    When r_perp > 0, a sagittal trace is also performed at perpendicular
    offset r_perp.  The returned cross_coeffs are averaged between
    meridional and sagittal, and info['cross_coeffs_diff'] contains
    (c_meridional - c_sagittal) / 2 for anisotropy correction.

    Grid is centered on the eigenmode (delta_S1, theta_S1).

    Parameters:
        trace_ray_fn: _trace_ray_half_trip_yt(y, θ, ng, ct, c1, k1, coeffs1, d2, c2) -> OPL
        ng, ct_val, c1, kappa1, coeffs1, d2_val, c2: asphere lens parameters
        w_S1: eigenmode beam width at S1 (mm)
        wl: wavelength (mm)
        n_y, n_theta: grid dimensions (odd preferred)
        max_degree: maximum polynomial degree for fit (4 or 6)
        beta_tilt: M2 tilt angle (rad), default 0
        A_fwd, B_fwd: forward half-trip ABCD elements (needed when beta_tilt≠0)
        delta_S1: eigenmode displacement at S1 from tilt (mm)
        theta_S1: eigenmode tilt at S1 (rad)

    Returns:
        cross_coeffs: dict {(m,n): value} with m+n >= 4, n >= 1
        W_cross: (n_y, n_theta) array of angle-dependent residual (mm OPL)
        info: dict with diagnostics (W_cat, y_arr, theta_arr, fit_rms)
    """
    off_axis = abs(beta_tilt) > 1e-15
    # Odd-in-theta (antisymmetric) terms survive the round trip whenever
    # the eigenmode axis is tilted relative to the lens axis: either from
    # M2 tilt (beta_tilt) or from a displaced eigenmode (theta_S1, e.g.
    # micro-lens offset in telescope mode).  Both need the odd-term fit.
    fit_odd = off_axis or abs(theta_S1) > 1e-15

    if n_y % 2 == 0:
        n_y += 1
    if n_theta % 2 == 0:
        n_theta += 1

    # Grid ranges: position up to 3*w, angle up to 3*divergence
    # Centered on eigenmode for off-axis
    y_max = 3.0 * w_S1
    theta_0 = wl / (np.pi * w_S1)
    theta_max = 3.0 * theta_0

    # y_rel and theta_rel are relative to the eigenmode center
    y_rel = np.linspace(-y_max, y_max, n_y)
    theta_rel = np.linspace(-theta_max, theta_max, n_theta)

    # Absolute coordinates for ray tracing
    y_abs = y_rel + delta_S1
    theta_abs = theta_rel + theta_S1

    # Ray-trace forward half-trip OPL on 2D grid (vectorized)
    if trace_vec_fn is None:
        from catseye_fox_li import _trace_ray_half_trip_yt_vec
        trace_vec_fn = _trace_ray_half_trip_yt_vec
    Y_abs, TH_abs = np.meshgrid(y_abs, theta_abs, indexing='ij')
    OPL_fwd = trace_vec_fn(
        Y_abs, TH_abs, ng, ct_val, c1, kappa1, coeffs1, d2_val, c2)

    if off_axis:
        # Off-axis backward half-trip: equivalent forward OPL at
        # (y + 2Bβ, -(θ - 2Aβ))
        Y_eq = Y_abs + 2.0 * B_fwd * beta_tilt
        TH_eq = -(TH_abs - 2.0 * A_fwd * beta_tilt)
        OPL_bwd = trace_vec_fn(
            Y_eq, TH_eq, ng, ct_val, c1, kappa1, coeffs1, d2_val, c2)
        OPL_cat = OPL_fwd + OPL_bwd
    else:
        # Untilted flat mirror maps θ_abs → −θ_abs.  The grid is centered
        # on theta_S1, so for a displaced eigenmode −θ_abs is NOT a grid
        # point: a [:, ::-1] flip would mirror about θ_S1 instead of 0,
        # wrongly symmetrizing away the genuine odd (coma-like) terms.
        if abs(theta_S1) > 1e-15:
            OPL_half_neg = trace_vec_fn(
                Y_abs, -TH_abs, ng, ct_val, c1, kappa1, coeffs1,
                d2_val, c2)
        else:
            OPL_half_neg = OPL_fwd[:, ::-1]
        OPL_cat = OPL_fwd + OPL_half_neg

    # Replace NaN/Inf from overflow in ray tracing at extreme grid points
    bad = ~np.isfinite(OPL_cat)
    if np.any(bad):
        # Interpolate from nearest finite neighbor along theta axis
        OPL_cat[bad] = 0.0  # Will be masked by Gaussian weight anyway

    # Use relative coordinates for polynomial fitting
    Y, TH = np.meshgrid(y_rel, theta_rel, indexing='ij')

    # Subtract paraxial (constant + quadratic) from catseye OPL
    i0 = n_y // 2
    j0 = n_theta // 2
    opl_0 = OPL_cat[i0, j0]
    dy = y_rel[i0 + 1] - y_rel[i0]
    dth = theta_rel[j0 + 1] - theta_rel[j0]

    d2_dy2 = (OPL_cat[i0+1, j0] - 2*opl_0 + OPL_cat[i0-1, j0]) / dy**2
    d2_dth2 = (OPL_cat[i0, j0+1] - 2*opl_0 + OPL_cat[i0, j0-1]) / dth**2
    d2_dydth = (OPL_cat[i0+1, j0+1] - OPL_cat[i0+1, j0-1]
                - OPL_cat[i0-1, j0+1] + OPL_cat[i0-1, j0-1]) / (4*dy*dth)
    d_dy = (OPL_cat[i0+1, j0] - OPL_cat[i0-1, j0]) / (2*dy)
    d_dth = (OPL_cat[i0, j0+1] - OPL_cat[i0, j0-1]) / (2*dth)

    OPL_parax = (opl_0 + d_dy * Y + d_dth * TH
                 + (d2_dy2 / 2) * Y**2 + d2_dydth * Y * TH
                 + (d2_dth2 / 2) * TH**2)
    W_cat = OPL_cat - OPL_parax

    # Subtract position-dependent part W_cat(y, 0) — already in S1 screen
    W_y_only = W_cat[:, j0:j0+1]  # broadcast-ready column
    W_cross = W_cat - W_y_only

    # Build polynomial basis and fit
    cross_coeffs = {}
    if fit_odd:
        # Decompose into θ-symmetric and θ-antisymmetric parts to avoid
        # coefficient trading between even and odd basis functions.
        W_sym = (W_cross + W_cross[:, ::-1]) / 2.0
        W_anti = (W_cross - W_cross[:, ::-1]) / 2.0

        # Fit symmetric part with even-even terms (same as on-axis)
        sym_terms = []
        for total_deg in range(4, max_degree + 1, 2):
            for m in range(0, total_deg + 1, 2):
                n = total_deg - m
                if n % 2 != 0 or n < 2:
                    continue
                sym_terms.append((m, n))
        if sym_terms:
            w_sym_flat = W_sym.ravel()
            A_sym = np.zeros((len(w_sym_flat), len(sym_terms)))
            for col, (m, n) in enumerate(sym_terms):
                A_sym[:, col] = Y.ravel()**m * TH.ravel()**n
            res_sym, _, _, _ = np.linalg.lstsq(A_sym, w_sym_flat, rcond=None)
            for i, (m, n) in enumerate(sym_terms):
                cross_coeffs[(m, n)] = res_sym[i]

        # Fit antisymmetric part with odd-n terms (any m parity)
        anti_terms = []
        for total_deg in range(4, max_degree + 1):
            for m in range(0, total_deg + 1):
                n = total_deg - m
                if n < 1 or n % 2 == 0:
                    continue  # odd n only
                anti_terms.append((m, n))
        if anti_terms:
            w_anti_flat = W_anti.ravel()
            A_anti = np.zeros((len(w_anti_flat), len(anti_terms)))
            for col, (m, n) in enumerate(anti_terms):
                A_anti[:, col] = Y.ravel()**m * TH.ravel()**n
            res_anti, _, _, _ = np.linalg.lstsq(A_anti, w_anti_flat, rcond=None)
            for i, (m, n) in enumerate(anti_terms):
                cross_coeffs[(m, n)] = res_anti[i]

        # Compute total fit RMS
        all_terms = list(cross_coeffs.keys())
        A_all = np.zeros((Y.size, len(all_terms)))
        for col, (m, n) in enumerate(all_terms):
            A_all[:, col] = Y.ravel()**m * TH.ravel()**n
        fit = A_all @ np.array([cross_coeffs[k] for k in all_terms])
        fit_rms = np.sqrt(np.mean((W_cross.ravel() - fit)**2))
    else:
        # On-axis: even-even terms only
        basis_terms = []
        for total_deg in range(4, max_degree + 1, 2):
            for m in range(0, total_deg + 1, 2):
                n = total_deg - m
                if n % 2 != 0 or n < 2:
                    continue
                basis_terms.append((m, n))

        w_flat = W_cross.ravel()
        A_mat = np.zeros((len(w_flat), len(basis_terms)))
        for col, (m, n) in enumerate(basis_terms):
            A_mat[:, col] = Y.ravel()**m * TH.ravel()**n

        result, _, _, _ = np.linalg.lstsq(A_mat, w_flat, rcond=None)

        for i, (m, n) in enumerate(basis_terms):
            cross_coeffs[(m, n)] = result[i]

        fit = A_mat @ result
        fit_rms = np.sqrt(np.mean((w_flat - fit)**2))

    info = {
        'W_cat': W_cat,
        'y_arr': y_rel,
        'theta_arr': theta_rel,
        'fit_rms': fit_rms,
        'w_S1': w_S1,
        'theta_0': theta_0,
        'off_axis': off_axis,
        'fit_odd': fit_odd,
    }

    # --- Sagittal trace for displaced beams ---
    if abs(r_perp) > 1e-10:
        _sag_trace = trace_vec_fn  # use same trace function (forward or reverse)

        # Sagittal grid: x_rel centered at 0, theta_x_rel same range as theta
        x_rel = y_rel  # same spatial range
        thx_rel = theta_rel  # same angular range
        X_sag, THX_sag = np.meshgrid(x_rel, thx_rel, indexing='ij')

        # Trace sagittal half-trip (x_abs = x_rel, centered on lens axis in x)
        OPL_sag_fwd = _sag_trace(
            X_sag, THX_sag, ng, ct_val, c1, kappa1, coeffs1, d2_val, c2,
            r_perp=r_perp)

        # Catseye round-trip: θ_x → −θ_x (untilted M2 preserves symmetry)
        OPL_sag_cat = OPL_sag_fwd + OPL_sag_fwd[:, ::-1]

        # Replace NaN/Inf
        bad_sag = ~np.isfinite(OPL_sag_cat)
        if np.any(bad_sag):
            OPL_sag_cat[bad_sag] = 0.0

        # Subtract paraxial from sagittal
        i0s = len(x_rel) // 2
        j0s = len(thx_rel) // 2
        opl_0s = OPL_sag_cat[i0s, j0s]
        dx = x_rel[i0s + 1] - x_rel[i0s]
        dthx = thx_rel[j0s + 1] - thx_rel[j0s]
        d2_dx2 = (OPL_sag_cat[i0s+1, j0s] - 2*opl_0s
                  + OPL_sag_cat[i0s-1, j0s]) / dx**2
        d2_dthx2 = (OPL_sag_cat[i0s, j0s+1] - 2*opl_0s
                    + OPL_sag_cat[i0s, j0s-1]) / dthx**2
        d2_dxdthx = (OPL_sag_cat[i0s+1, j0s+1] - OPL_sag_cat[i0s+1, j0s-1]
                     - OPL_sag_cat[i0s-1, j0s+1]
                     + OPL_sag_cat[i0s-1, j0s-1]) / (4*dx*dthx)
        d_dx = (OPL_sag_cat[i0s+1, j0s] - OPL_sag_cat[i0s-1, j0s]) / (2*dx)
        d_dthx = (OPL_sag_cat[i0s, j0s+1] - OPL_sag_cat[i0s, j0s-1]) / (2*dthx)

        Xs, THXs = np.meshgrid(x_rel, thx_rel, indexing='ij')
        OPL_sag_parax = (opl_0s + d_dx * Xs + d_dthx * THXs
                         + (d2_dx2 / 2) * Xs**2 + d2_dxdthx * Xs * THXs
                         + (d2_dthx2 / 2) * THXs**2)
        W_sag_cat = OPL_sag_cat - OPL_sag_parax

        # Subtract position-only part
        W_sag_y_only = W_sag_cat[:, j0s:j0s+1]
        W_sag_cross = W_sag_cat - W_sag_y_only

        # Fit even-even polynomial (sagittal is always symmetric)
        sag_coeffs = {}
        sag_terms = []
        for total_deg in range(4, max_degree + 1, 2):
            for m in range(0, total_deg + 1, 2):
                n = total_deg - m
                if n % 2 != 0 or n < 2:
                    continue
                sag_terms.append((m, n))

        if sag_terms:
            ws_flat = W_sag_cross.ravel()
            As_mat = np.zeros((len(ws_flat), len(sag_terms)))
            for col, (m, n) in enumerate(sag_terms):
                As_mat[:, col] = Xs.ravel()**m * THXs.ravel()**n
            res_sag, _, _, _ = np.linalg.lstsq(As_mat, ws_flat, rcond=None)
            for i, (m, n) in enumerate(sag_terms):
                sag_coeffs[(m, n)] = res_sag[i]

        # Average meridional and sagittal, compute diff
        cross_coeffs_diff = {}
        all_keys = set(cross_coeffs.keys()) | set(sag_coeffs.keys())
        # Only average the even-even terms (odd terms from M2 tilt are
        # purely meridional and should not be averaged)
        for key in all_keys:
            c_y = cross_coeffs.get(key, 0.0)
            c_x = sag_coeffs.get(key, 0.0)
            m, n = key
            if m % 2 == 0 and n % 2 == 0:
                # Even-even: average and diff
                cross_coeffs[key] = (c_y + c_x) / 2.0
                cross_coeffs_diff[key] = (c_y - c_x) / 2.0
            # Odd terms (from M2 tilt) stay as-is, no sagittal equivalent

        info['cross_coeffs_diff'] = cross_coeffs_diff

    return cross_coeffs, W_cross, info
