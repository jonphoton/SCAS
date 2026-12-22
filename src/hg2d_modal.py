#!/usr/bin/env python3
"""
2D Hermite-Gaussian Modal Solver

Builds round-trip operators in the 2D HG basis {ψ_nx(x)·ψ_ny(y)}
with circular aperture clipping, radial aberration, and 2D form errors.

Mode indexing: flat index k = nx * N_max + ny, where nx, ny ∈ [0, N_max).
Total mode count N_2d = N_max².

For a round beam, the FrFT is diagonal with phase exp(-i(nx+ny+1)α),
using the same Gouy angle for both axes.

Non-separable operators (circular clip, radial aberration, 2D form error)
require full 2D overlap integrals via Kronecker-product basis construction.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import catseye_fox_li as cfl


# ================================================================
# 2D HG mode basis and operator construction
# ================================================================

def _build_hg_modes_1d(N_max, w, x):
    """Build 1D HG modes via recurrence (same as cfl._build_hg_modes).

    Returns:
        psi: (N_max, len(x)) array, orthonormal in x.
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


def build_2d_operator(N_max, w, func_2d, x_grid, y_grid):
    """Build N_2d × N_2d matrix for a 2D operator f(x,y).

    M[k1, k2] = ∫∫ ψ_{nx1}(x) ψ_{ny1}(y) f(x,y) ψ_{nx2}(x) ψ_{ny2}(y) dx dy

    where k = nx * N_max + ny.

    Uses Kronecker-product basis: B[k, i*n_y+j] = ψ_nx(x_i) · ψ_ny(y_j)
    Then M = B @ diag(f · w_2d) @ B.T for a real f,
    or M = (B · sqrt(w_2d · conj(f))) @ (B · sqrt(w_2d · f)).T for complex f.

    Parameters:
        N_max: modes per axis (total N_2d = N_max²)
        w: beam waist at this plane (mm), same for x and y
        func_2d: (n_x, n_y) complex array, operator evaluated on grid.
                 func_2d[i, j] = f(x_grid[i], y_grid[j])
        x_grid, y_grid: 1D coordinate arrays

    Returns:
        (N_2d, N_2d) complex matrix
    """
    N_2d = N_max * N_max
    n_x = len(x_grid)
    n_y = len(y_grid)

    # 1D HG modes
    psi_x = _build_hg_modes_1d(N_max, w, x_grid)  # (N_max, n_x)
    psi_y = _build_hg_modes_1d(N_max, w, y_grid)  # (N_max, n_y)

    # 2D trapezoidal quadrature weights
    dx = x_grid[1] - x_grid[0]
    dy = y_grid[1] - y_grid[0]
    wx = np.ones(n_x) * dx
    wx[0] = wx[-1] = 0.5 * dx
    wy = np.ones(n_y) * dy
    wy[0] = wy[-1] = 0.5 * dy
    w_2d = np.outer(wx, wy).ravel()  # (n_x * n_y,)

    # Flatten f
    f_flat = func_2d.ravel()  # (n_x * n_y,)

    # Build basis: B[k, i*n_y+j] = psi_x[nx, i] * psi_y[ny, j]
    # Use Kronecker product: B = kron(psi_x, psi_y) for each (nx, ny)
    # psi_x is (N_max, n_x), psi_y is (N_max, n_y)
    # B[nx*N+ny, i*n_y+j] = psi_x[nx, i] * psi_y[ny, j]
    # This is np.kron(psi_x, psi_y) with shape (N_2d, n_x*n_y)

    # Efficient: compute B = kron(psi_x, psi_y)
    # For each nx: row block [nx*N : (nx+1)*N, :] = psi_y * psi_x[nx, :]
    # psi_x[nx, :] is (n_x,), broadcast with psi_y (N_max, n_y)
    # Result row: psi_x[nx, i] * psi_y[ny, j] for all (i, j)

    # Most memory-efficient: B @ diag(w_2d * f) @ B.T
    # = (B * sqrt(w_2d)) @ diag(f) @ (B * sqrt(w_2d)).T
    # For complex f: (B * sqrt(w_2d) * f) @ (B * sqrt(w_2d)).T

    sqrt_w = np.sqrt(w_2d)  # (n_x * n_y,)

    # Build B * sqrt(w_2d) row by row to avoid full B allocation
    # BW[k, :] = psi_x[nx, :⊗1] * psi_y[ny, 1⊗:] * sqrt(w_2d)
    BW = np.zeros((N_2d, n_x * n_y))
    for nx in range(N_max):
        # psi_x[nx] is (n_x,) -> outer with psi_y gives (N_max, n_x, n_y)
        # -> reshape to (N_max, n_x*n_y) and multiply by sqrt_w
        block = (psi_x[nx, :, None] * psi_y[:, None, :]).reshape(N_max, n_x * n_y)
        BW[nx * N_max:(nx + 1) * N_max, :] = block * sqrt_w

    # M = BW @ diag(f) @ BW.T = (BW * f) @ BW.T
    BWf = BW * f_flat  # broadcast f along rows
    M = BWf @ BW.T

    return M


def precompute_basis_2d(N_max, w, n_quad=None):
    """Precompute the weighted HG basis matrix BW for reuse across operators.

    Returns BW (N_2d, n_quad²) and the quadrature grid x_grid (n_quad,).
    The grid covers [-x_max, x_max] where x_max = w * sqrt(2*(N_max+1)).

    Usage: pass BW to build_operator_from_basis() for fast operator builds.
    """
    if n_quad is None:
        n_quad = max(200, 8 * N_max)

    x_max = w * np.sqrt(2 * (N_max + 1))
    x_grid = np.linspace(-x_max, x_max, n_quad)

    N_2d = N_max * N_max
    psi_x = _build_hg_modes_1d(N_max, w, x_grid)
    psi_y = _build_hg_modes_1d(N_max, w, x_grid)

    dx = x_grid[1] - x_grid[0]
    wx = np.ones(n_quad) * dx
    wx[0] = wx[-1] = 0.5 * dx
    w_2d = np.outer(wx, wx).ravel()
    sqrt_w = np.sqrt(w_2d)

    BW = np.zeros((N_2d, n_quad * n_quad))
    for nx in range(N_max):
        block = (psi_x[nx, :, None] * psi_y[:, None, :]).reshape(N_max, n_quad * n_quad)
        BW[nx * N_max:(nx + 1) * N_max, :] = block * sqrt_w

    return BW, x_grid


def build_operator_from_basis(BW, func_2d_flat):
    """Build N_2d × N_2d operator from precomputed BW and flattened function.

    M = (BW * f_flat) @ BW.T

    Parameters:
        BW: (N_2d, n_quad²) from precompute_basis_2d()
        func_2d_flat: (n_quad²,) flattened operator values on the quad grid

    Returns:
        (N_2d, N_2d) complex matrix
    """
    BWf = BW * func_2d_flat
    return BWf @ BW.T


def build_form_error_from_basis(BW, x_grid, h_screen_2d, x_screen,
                                 delta_x=0.0, delta_y=0.0,
                                 h_screen_S2=None, x_screen_S2=None):
    """Build form error matrix using precomputed BW basis (fast path).

    Avoids rebuilding HG modes and quadrature weights for each realization.

    If h_screen_S2 is provided, the S2 form error is mapped back to S1
    coordinates via ray tracing through the thick lens, and added to
    the S1 screen before building the operator.
    """
    X, Y = np.meshgrid(x_grid, x_grid, indexing='ij')
    pts_S1 = np.column_stack([(X + delta_x).ravel(), (Y + delta_y).ravel()])

    # S1 phase screen
    if h_screen_2d is not None:
        interp_S1 = RegularGridInterpolator(
            (x_screen, x_screen), h_screen_2d,
            method='linear', bounds_error=False, fill_value=0.0)
        h_vals = interp_S1(pts_S1).reshape(X.shape)
    else:
        h_vals = np.zeros_like(X)

    # S2 phase screen mapped to S1 coordinates
    if h_screen_S2 is not None:
        import catseye_fox_li as cf
        x_S2 = x_screen_S2 if x_screen_S2 is not None else x_screen

        interp_S2 = RegularGridInterpolator(
            (x_S2, x_S2), h_screen_S2,
            method='linear', bounds_error=False, fill_value=0.0)

        # Map S1 positions to S2 positions via ray trace
        R_S1 = np.sqrt(pts_S1[:, 0]**2 + pts_S1[:, 1]**2)
        phi_S1 = np.arctan2(pts_S1[:, 1], pts_S1[:, 0])
        R_S2 = cf.trace_S1_to_S2_vec(R_S1)

        # Convert back to (x, y) at S2 (same azimuthal angle)
        valid = np.isfinite(R_S2)
        x_S2_pts = np.where(valid, R_S2 * np.cos(phi_S1), 0.0)
        y_S2_pts = np.where(valid, R_S2 * np.sin(phi_S1), 0.0)
        pts_S2 = np.column_stack([x_S2_pts, y_S2_pts])

        h_S2_at_S1 = np.zeros(len(R_S1))
        if np.any(valid):
            h_S2_at_S1[valid] = interp_S2(pts_S2[valid])
        h_vals += h_S2_at_S1.reshape(X.shape)

    phase = np.exp(1j * h_vals)
    return build_operator_from_basis(BW, phase.ravel())


def build_clip_matrix_2d(N_max, w, aperture_radius, delta_x=0.0, delta_y=0.0,
                          n_quad=None):
    """Build circular aperture clipping matrix in 2D HG basis.

    C[k1, k2] = ∫∫_{circ} ψ_{nx1}(x) ψ_{ny1}(y) ψ_{nx2}(x) ψ_{ny2}(y) dx dy

    where the integral is over sqrt((x+dx)² + (y+dy)²) ≤ aperture_radius.

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)
        aperture_radius: radius of circular aperture (mm)
        delta_x, delta_y: beam displacement from aperture center (mm)
        n_quad: quadrature points per axis (default: auto)

    Returns:
        (N_2d, N_2d) real matrix
    """
    if n_quad is None:
        n_quad = max(150, 5 * N_max)

    # Grid extent: use the smaller of aperture and mode extent.
    # Modes have negligible amplitude beyond x_max = w * sqrt(2*(N_max+1)).
    a = aperture_radius
    x_mode = w * np.sqrt(2 * (N_max + 1))
    x_extent = min(a + abs(delta_x), x_mode)
    y_extent = min(a + abs(delta_y), x_mode)
    x_grid = np.linspace(-x_extent, x_extent, n_quad)
    y_grid = np.linspace(-y_extent, y_extent, n_quad)

    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    R = np.sqrt((X + delta_x)**2 + (Y + delta_y)**2)
    mask = (R <= a).astype(float)

    return np.real(build_2d_operator(N_max, w, mask, x_grid, y_grid))


def build_aberration_screen_2d(N_max, w, wl, r_aberr, W_aberr,
                                delta_x=0.0, delta_y=0.0, n_quad=None):
    """Build radial aberration phase screen in 2D HG basis.

    A[k1, k2] = ∫∫ ψ_{nx1}(x)ψ_{ny1}(y) exp(ikW(r)) ψ_{nx2}(x)ψ_{ny2}(y) dx dy

    where r = sqrt((x+dx)² + (y+dy)²) and W(r) is the ray-traced aberration.

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)
        wl: wavelength (mm)
        r_aberr: radial positions of aberration table (mm)
        W_aberr: wavefront aberration values (mm OPL)
        delta_x, delta_y: beam displacement from lens axis (mm)
        n_quad: quadrature points per axis

    Returns:
        (N_2d, N_2d) complex matrix
    """
    if n_quad is None:
        n_quad = max(150, 5 * N_max)

    k0 = 2 * np.pi / wl
    x_max = w * np.sqrt(2 * (N_max + 1))
    x_grid = np.linspace(-x_max, x_max, n_quad)
    y_grid = np.linspace(-x_max, x_max, n_quad)

    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    R = np.sqrt((X + delta_x)**2 + (Y + delta_y)**2)

    W = np.interp(R.ravel(), r_aberr, W_aberr, right=0.0).reshape(R.shape)
    phase = np.exp(1j * k0 * W)

    return build_2d_operator(N_max, w, phase, x_grid, y_grid)


def build_form_error_matrix_2d(N_max, w, h_screen_2d, x_screen,
                                delta_x=0.0, delta_y=0.0, n_quad=None):
    """Build 2D form error phase screen matrix in HG basis.

    F[k1, k2] = ∫∫ ψ_{nx1}(x)ψ_{ny1}(y) exp(i·h(x+dx,y+dy)) ψ_{nx2}(x)ψ_{ny2}(y) dx dy

    where h(x,y) is a 2D random phase screen in radians.

    Parameters:
        N_max: modes per axis
        w: beam waist at S1 (mm)
        h_screen_2d: (n_scr, n_scr) phase screen in radians.
                     h_screen_2d[i, j] at (x_screen[i], x_screen[j]).
        x_screen: 1D coordinate array for the screen (mm), same for both axes
        delta_x, delta_y: beam displacement from lens axis (mm)
        n_quad: quadrature points per axis

    Returns:
        (N_2d, N_2d) complex matrix
    """
    if n_quad is None:
        n_quad = max(150, 5 * N_max)

    x_max = w * np.sqrt(2 * (N_max + 1))
    x_grid = np.linspace(-x_max, x_max, n_quad)
    y_grid = np.linspace(-x_max, x_max, n_quad)

    # Interpolate 2D screen onto quadrature grid with displacement
    interp = RegularGridInterpolator(
        (x_screen, x_screen), h_screen_2d,
        method='linear', bounds_error=False, fill_value=0.0)

    X, Y = np.meshgrid(x_grid, y_grid, indexing='ij')
    pts = np.column_stack([(X + delta_x).ravel(), (Y + delta_y).ravel()])
    h_vals = interp(pts).reshape(X.shape)
    phase = np.exp(1j * h_vals)

    return build_2d_operator(N_max, w, phase, x_grid, y_grid)


def build_frft_matrix_2d(N_max, gouy_angle):
    """Build 2D FrFT matrix (diagonal) in 2D HG basis.

    Phase for mode (nx, ny) = exp(-i(nx + ny + 1) * alpha)

    Parameters:
        N_max: modes per axis
        gouy_angle: Gouy phase (rad)

    Returns:
        (N_2d, N_2d) diagonal complex matrix
    """
    N_2d = N_max * N_max
    phases = np.zeros(N_2d, dtype=complex)
    for nx in range(N_max):
        for ny in range(N_max):
            k = nx * N_max + ny
            phases[k] = np.exp(-1j * (nx + ny + 1) * gouy_angle)
    return np.diag(phases)


# ================================================================
# 2D round-trip solver
# ================================================================

def build_S1_operator(N_max, wl, geometry, r0_quartic=None,
                       apod_coeff=None, r0_apod=None, delta_c40=None,
                       delta_c60=None,
                       precomputed_BW=None, precomputed_x_grid=None):
    """Build the base S1 surface operator (phase_screen * clip) for reuse.

    Combines aperture mask and phase screen on the quadrature grid BEFORE
    projecting into the HG basis, avoiding truncation error from
    screen @ clip in the finite basis.

    The phase screen includes ray-traced aberration and optionally:
    - quartic phase: exp(i·2π·(r/r0_quartic)^4)
    - apodization: sqrt(max(0, 1 - apod_coeff·(r/r0_apod)^4))
    - delta_c40 correction: exp(-ik·delta_c40·r⁴) to compensate for the
      position-dependent side-effect of FrFT catseye screens
    - delta_c60 correction: exp(-ik·delta_c60·r⁶) for degree-6 screens

    Parameters:
        N_max: modes per axis
        wl: wavelength (mm)
        geometry: dict from hg2d_telescope_geometry()
        r0_quartic: quartic phase reference radius (mm), or None to skip
        apod_coeff: apodization coefficient, or None to skip
        r0_apod: apodization scale radius (mm)
        delta_c40: quartic correction from FrFT screens (mm⁻³), or None
        delta_c60: sextic correction from FrFT screens (mm⁻⁵), or None
        precomputed_BW: (N_2d, n_quad²) basis from precompute_basis_2d()
        precomputed_x_grid: (n_quad,) grid from precompute_basis_2d()

    Returns:
        S1_op: (N_2d, N_2d) complex matrix
    """
    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    delta_x = geometry.get('delta_S1', 0.0)
    r_ab = geometry['r_aberr']
    W_ab = geometry['W_aberr']

    if precomputed_BW is not None and precomputed_x_grid is not None:
        x_grid = precomputed_x_grid
        BW = precomputed_BW
    else:
        BW, x_grid = precompute_basis_2d(N_max, w_S1)

    k0 = 2 * np.pi / wl

    X, Y = np.meshgrid(x_grid, x_grid, indexing='ij')
    R = np.sqrt((X + delta_x)**2 + Y**2)

    # Circular aperture mask
    mask = (R <= ap).astype(float)

    # Aberration phase
    W = np.interp(R.ravel(), r_ab, W_ab, right=0.0).reshape(R.shape)
    phase = np.exp(1j * k0 * W)

    if r0_quartic is not None:
        phase = phase * np.exp(1j * 2.0 * np.pi * (R / r0_quartic)**4)

    if apod_coeff is not None and r0_apod is not None:
        P_apod = np.maximum(0.0, 1.0 - apod_coeff * (R / r0_apod)**4)
        phase = phase * np.sqrt(P_apod)

    if delta_c40 is not None and abs(delta_c40) > 1e-30:
        phase = phase * np.exp(-1j * k0 * delta_c40 * R**4)

    if delta_c60 is not None and abs(delta_c60) > 1e-30:
        phase = phase * np.exp(-1j * k0 * delta_c60 * R**6)

    # Combined: phase * mask, projected via BW
    combined_flat = (phase * mask).ravel()
    return build_operator_from_basis(BW, combined_flat)


def _frft_phases(N_max, gouy_angle):
    """Return 1D array of FrFT diagonal phases for 2D HG basis."""
    N_2d = N_max * N_max
    phases = np.empty(N_2d, dtype=complex)
    for nx in range(N_max):
        for ny in range(N_max):
            phases[nx * N_max + ny] = np.exp(-1j * (nx + ny + 1) * gouy_angle)
    return phases


def build_r4_operator_2d(N_max, w):
    """Build r⁴ = (x²+y²)² operator in 2D HG basis analytically.

    r⁴ = x⁴⊗I + 2·x²⊗y² + I⊗y⁴

    Uses 1D operators from catseye_fox_li. The result is a real symmetric
    banded matrix (bandwidth ±4 per axis, ±8 in flat indexing).

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)

    Returns:
        (N_2d, N_2d) real symmetric matrix
    """
    x4 = cfl.build_x4_matrix(N_max, w)
    x_op = cfl.build_x_operator(N_max, w)
    x2 = x_op @ x_op
    I = np.eye(N_max)
    return np.kron(x4, I) + 2.0 * np.kron(x2, x2) + np.kron(I, x4)


def build_y4_operator_2d(N_max, w):
    """Build y⁴ operator in 2D HG basis (acts only along ny axis).

    y⁴ = I ⊗ y⁴₁d  (Kronecker product with identity on nx axis).

    Used for off-axis (M2 tilt) screens where the odd Seidel terms
    act only in the meridional (tilt) direction.

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)

    Returns:
        (N_2d, N_2d) real symmetric matrix
    """
    x4 = cfl.build_x4_matrix(N_max, w)
    I = np.eye(N_max)
    return np.kron(I, x4)


def build_x4_operator_2d(N_max, w):
    """Build x⁴ operator in 2D HG basis (acts only along nx axis).

    x⁴ = x⁴₁d ⊗ I  (Kronecker product with identity on ny axis).

    Used for sagittal anisotropy correction when a displaced beam
    sees different aberration in x vs y.

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)

    Returns:
        (N_2d, N_2d) real symmetric matrix
    """
    x4 = cfl.build_x4_matrix(N_max, w)
    I = np.eye(N_max)
    return np.kron(x4, I)


def build_x6_operator_2d(N_max, w):
    """Build x⁶ operator in 2D HG basis (acts only along nx axis).

    x⁶ = x⁶₁d ⊗ I

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)

    Returns:
        (N_2d, N_2d) real symmetric matrix
    """
    x6 = cfl.build_x6_matrix(N_max, w)
    I = np.eye(N_max)
    return np.kron(x6, I)


def build_y6_operator_2d(N_max, w):
    """Build y⁶ operator in 2D HG basis (acts only along ny axis).

    y⁶ = I ⊗ y⁶₁d

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)

    Returns:
        (N_2d, N_2d) real symmetric matrix
    """
    x6 = cfl.build_x6_matrix(N_max, w)
    I = np.eye(N_max)
    return np.kron(I, x6)


def build_r6_operator_2d(N_max, w):
    """Build r⁶ = (x²+y²)³ operator in 2D HG basis analytically.

    r⁶ = x⁶⊗I + 3·x⁴⊗y² + 3·x²⊗y⁴ + I⊗y⁶

    Parameters:
        N_max: modes per axis
        w: beam waist (mm)

    Returns:
        (N_2d, N_2d) real symmetric matrix
    """
    x_op = cfl.build_x_operator(N_max, w)
    x2 = x_op @ x_op
    x4 = x2 @ x2
    x6 = cfl.build_x6_matrix(N_max, w)
    I = np.eye(N_max)
    return (np.kron(x6, I) + 3.0 * np.kron(x4, x2)
            + 3.0 * np.kron(x2, x4) + np.kron(I, x6))


def _r6_eigenvalue_max(N_max, w):
    """Max eigenvalue of the r⁶ operator in 2D HG basis.

    Used to check whether r⁶ screen phases stay within bounds before
    committing to the eigendecomposition.  Scales as w⁶ · poly(N_max).
    """
    r6 = build_r6_operator_2d(N_max, w)
    return np.linalg.eigvalsh(r6)[-1]


def _x6_eigenvalue_max(N_max, w):
    """Max eigenvalue of the 1D x⁶ operator (= max eigenvalue of y⁶ or x⁶ in 2D)."""
    x6 = cfl.build_x6_matrix(N_max, w)
    return np.linalg.eigvalsh(x6)[-1]


# ================================================================
# Weyl quantization: angle operator and cross-term operators
# ================================================================

def build_theta_operator_1d(N_max, w, wl):
    """Build 1D angle operator θ̂ in HG basis.

    θ̂ = i·λ/(2π·w) · (a† - a)

    where (a† - a)_{nm} = √(m+1)·δ_{n,m+1} - √m·δ_{n,m-1}.

    This is the momentum-like operator conjugate to x̂ = (-i/k)·d/dx,
    verified against direct quadrature of the mode functions (ground
    state ⟨θ²⟩ = 1/(k·w)² = θ₀²/4 with θ₀ = λ/(π·w)).
    Anti-Hermitian: θ̂† = -θ̂ (pure imaginary, antisymmetric).

    Note: paired with build_x_operator (w/2 scale), the commutator is
    [x̂, θ̂] = iλ/2π — a commutator test alone cannot distinguish the
    physical pair from a squeezed pair; the scales here are fixed by
    quadrature against the actual HG mode functions.

    Parameters:
        N_max: number of HG modes per axis
        w: beam radius at S1 (mm)
        wl: wavelength (mm)

    Returns:
        (N_max, N_max) pure-imaginary antisymmetric matrix
    """
    s = wl / (2.0 * np.pi * w)
    # (a† - a) matrix: upper diagonal +√(n+1), lower diagonal -√n
    adag_minus_a = np.zeros((N_max, N_max))
    for n in range(N_max - 1):
        adag_minus_a[n + 1, n] = np.sqrt(n + 1)   # a† part
        adag_minus_a[n, n + 1] = -np.sqrt(n + 1)  # -a part
    return 1j * s * adag_minus_a


def build_weyl_cross_operator_1d(N_max, w, wl, cross_coeffs):
    """Build 1D Weyl cross-term operator Ŵ_cross in HG basis.

    Ŵ_cross = Σ_{m,n} c_{mn} · x̂^m · θ̂^n

    where c_{mn} are the polynomial coefficients of W_cross(x, θ)
    from seidel_screens.build_catseye_cross_terms().

    For the on-axis catseye, the dominant terms are:
      c_{22}·x²·θ²  (field curvature + astigmatism)
      c_{04}·θ⁴     (angle-dependent spherical aberration)

    Parameters:
        N_max: number of HG modes per axis
        w: beam radius at S1 (mm)
        wl: wavelength (mm)
        cross_coeffs: dict {(m, n): value_mm} from build_catseye_cross_terms

    Returns:
        W_op: (N_max, N_max) complex matrix (units: mm OPL)
    """
    x_op = cfl.build_x_operator(N_max, w)
    theta_op = build_theta_operator_1d(N_max, w, wl)

    W_op = np.zeros((N_max, N_max), dtype=complex)

    for (m, n), coeff in cross_coeffs.items():
        if n < 1:
            continue  # skip position-only terms
        if abs(coeff) < 1e-30:
            continue
        # Build x̂^m · θ̂^n via matrix powers, then Weyl-symmetrize
        xm = np.linalg.matrix_power(x_op, m) if m > 0 else np.eye(N_max)
        tn = np.linalg.matrix_power(theta_op, n) if n > 0 else np.eye(N_max)
        # Weyl (symmetric) ordering: {x^m, θ^n}_W = (x^m·θ^n + θ^n·x^m)/2
        W_op += coeff * 0.5 * (xm @ tn + tn @ xm)

    return W_op


def build_weyl_cross_operator_2d(N_max, w, wl, cross_coeffs):
    """Build 2D Weyl cross-term operator Ŵ_cross in HG basis.

    For rotationally symmetric systems (on-axis), the cross terms are:
      c_{22}·r²·θ_r²  and  c_{04}·θ_r⁴

    Expanded in Cartesian:
      r²·θ² = (x²+y²)(θ_x²+θ_y²)
             = x²θ_x² + x²θ_y² + y²θ_x² + y²θ_y²

      θ⁴ = (θ_x²+θ_y²)²
          = θ_x⁴ + 2θ_x²θ_y² + θ_y⁴

    Uses Kronecker products: operator_x ⊗ operator_y.
    Flat index k = nx * N_max + ny.

    Parameters:
        N_max: modes per axis
        w: beam radius at S1 (mm)
        wl: wavelength (mm)
        cross_coeffs: dict {(m, n): value_mm}

    Returns:
        W_2d: (N_2d, N_2d) complex matrix (units: mm OPL)
    """
    N_2d = N_max * N_max
    I1d = np.eye(N_max)

    # 1D operators
    x_1d = cfl.build_x_operator(N_max, w)
    x2_1d = x_1d @ x_1d
    theta_1d = build_theta_operator_1d(N_max, w, wl)
    theta2_1d = theta_1d @ theta_1d

    W_2d = np.zeros((N_2d, N_2d), dtype=complex)

    for (m, n), coeff in cross_coeffs.items():
        if n < 1 or abs(coeff) < 1e-30:
            continue

        if (m, n) == (2, 2):
            # r²·θ² = x²θ_x² ⊗ I + x² ⊗ θ_y² + θ_x² ⊗ y² + I ⊗ y²θ_y²
            # With Kronecker: f(nx)⊗g(ny)
            x2_th2 = x2_1d @ theta2_1d  # x²θ² in 1D
            W_2d += coeff * (
                np.kron(x2_th2, I1d) +      # x²θ_x² ⊗ I_y
                np.kron(x2_1d, theta2_1d) +  # x² ⊗ θ_y²
                np.kron(theta2_1d, x2_1d) +  # θ_x² ⊗ y²
                np.kron(I1d, x2_th2)         # I_x ⊗ y²θ_y²
            )

        elif (m, n) == (0, 4):
            # θ⁴ = θ_x⁴ ⊗ I + 2·θ_x² ⊗ θ_y² + I ⊗ θ_y⁴
            theta4_1d = theta2_1d @ theta2_1d
            W_2d += coeff * (
                np.kron(theta4_1d, I1d) +
                2.0 * np.kron(theta2_1d, theta2_1d) +
                np.kron(I1d, theta4_1d)
            )

        elif (m, n) == (4, 2):
            # r⁴·θ² = (x²+y²)²·(θ_x²+θ_y²), 6th order
            x4_1d = x2_1d @ x2_1d
            # (x²+y²)² = x⁴⊗I + 2·x²⊗y² + I⊗y⁴
            # multiply by (θ_x²+θ_y²) = θ_x²⊗I + I⊗θ_y²
            # Full expansion: 6 Kronecker terms
            x4th2 = x4_1d @ theta2_1d
            x2th2 = x2_1d @ theta2_1d
            W_2d += coeff * (
                np.kron(x4th2, I1d) +       # x⁴θ_x² ⊗ I
                np.kron(x4_1d, theta2_1d) +  # x⁴ ⊗ θ_y²
                2.0 * np.kron(x2th2, x2_1d) +  # 2·x²θ_x² ⊗ y²
                2.0 * np.kron(x2_1d, x2_1d @ theta2_1d) +  # 2·x² ⊗ y²θ_y²
                np.kron(theta2_1d, x4_1d) +  # θ_x² ⊗ y⁴
                np.kron(I1d, x4_1d @ theta2_1d)  # I ⊗ y⁴θ_y²
            )

        elif (m, n) == (2, 4):
            # r²·θ⁴ = (x²+y²)·(θ_x²+θ_y²)², 6th order
            theta4_1d = theta2_1d @ theta2_1d
            x2th4 = x2_1d @ theta4_1d
            x2th2 = x2_1d @ theta2_1d
            th2x2 = theta2_1d @ x2_1d  # = x2th2.T for real matrices
            W_2d += coeff * (
                np.kron(x2th4, I1d) +             # x²θ_x⁴ ⊗ I
                2.0 * np.kron(x2th2, theta2_1d) +  # 2·x²θ_x² ⊗ θ_y²
                np.kron(x2_1d, theta4_1d) +        # x² ⊗ θ_y⁴
                np.kron(theta4_1d, x2_1d) +        # θ_x⁴ ⊗ y²
                2.0 * np.kron(theta2_1d, x2_1d @ theta2_1d) +  # 2·θ_x² ⊗ y²θ_y²
                np.kron(I1d, x2th4)                # I ⊗ y²θ_y⁴
            )

        elif (m, n) == (0, 6):
            # θ⁶ = (θ_x²+θ_y²)³ — binomial expansion
            theta4_1d = theta2_1d @ theta2_1d
            theta6_1d = theta4_1d @ theta2_1d
            W_2d += coeff * (
                np.kron(theta6_1d, I1d) +
                3.0 * np.kron(theta4_1d, theta2_1d) +
                3.0 * np.kron(theta2_1d, theta4_1d) +
                np.kron(I1d, theta6_1d)
            )

        else:
            # Generic fallback: build x^m·θ^n in each axis, expand
            # For now, skip terms we haven't explicitly handled
            import warnings
            warnings.warn(f"Weyl cross term ({m},{n}) not yet implemented "
                          f"in 2D — skipped (coeff={coeff:.4e})")

    # Weyl symmetrize: ensure Hermiticity for unitary expm(ik·W)
    W_2d = 0.5 * (W_2d + W_2d.conj().T)
    return W_2d


def build_weyl_cross_operator_2d_aniso(N_max, w, wl, cross_x, cross_y):
    """Build 2D Weyl cross-term operator with anisotropic (meridional/sagittal) coefficients.

    For a displaced beam, the meridional and sagittal directions see
    different aberrations.  The beam displacement delta_S1 is applied to
    the HG *x* axis in every position-space operator, so the meridional
    direction is x and the sagittal direction is y.  Position-dependent
    terms use cross_x for x² and cross_y for y²; pure-angle terms use
    the average; odd-theta terms are meridional-only (x axis, cross_x).

    The expansion of c_{22}·r²·θ² becomes:
      c_x·x²·(θ_x²+θ_y²)  +  c_y·y²·(θ_x²+θ_y²)

    Parameters:
        N_max: modes per axis
        w: beam radius at S1 (mm)
        wl: wavelength (mm)
        cross_x: dict {(m,n): value_mm} — meridional coefficients
        cross_y: dict {(m,n): value_mm} — sagittal coefficients

    Returns:
        W_2d: (N_2d, N_2d) complex matrix (units: mm OPL)
    """
    N_2d = N_max * N_max
    I1d = np.eye(N_max)

    x_1d = cfl.build_x_operator(N_max, w)
    x2_1d = x_1d @ x_1d
    theta_1d = build_theta_operator_1d(N_max, w, wl)
    theta2_1d = theta_1d @ theta_1d

    W_2d = np.zeros((N_2d, N_2d), dtype=complex)

    all_keys = set(cross_x.keys()) | set(cross_y.keys())
    for (m, n) in all_keys:
        cx = cross_x.get((m, n), 0.0)
        cy = cross_y.get((m, n), 0.0)
        if n < 1 or (abs(cx) < 1e-30 and abs(cy) < 1e-30):
            continue
        c_avg = 0.5 * (cx + cy)

        if (m, n) == (2, 2):
            # Anisotropic r²·θ²:
            #   cx · x²·(θ_x²+θ_y²)  +  cy · y²·(θ_x²+θ_y²)
            x2_th2 = x2_1d @ theta2_1d
            W_2d += cx * (
                np.kron(x2_th2, I1d) +      # x²θ_x² ⊗ I
                np.kron(x2_1d, theta2_1d)    # x² ⊗ θ_y²
            )
            W_2d += cy * (
                np.kron(theta2_1d, x2_1d) +  # θ_x² ⊗ y²
                np.kron(I1d, x2_th2)          # I ⊗ y²θ_y²
            )

        elif (m, n) == (0, 4):
            # Pure angle: use average (angle part is isotropic)
            theta4_1d = theta2_1d @ theta2_1d
            W_2d += c_avg * (
                np.kron(theta4_1d, I1d) +
                2.0 * np.kron(theta2_1d, theta2_1d) +
                np.kron(I1d, theta4_1d)
            )

        elif (m, n) == (4, 2):
            # Anisotropic r⁴·θ²:
            #   cx · x⁴·θ² + cy · y⁴·θ² + mixed terms
            x4_1d = x2_1d @ x2_1d
            x4th2 = x4_1d @ theta2_1d
            # x⁴·θ² terms (sagittal)
            W_2d += cx * (
                np.kron(x4th2, I1d) +
                np.kron(x4_1d, theta2_1d)
            )
            # y⁴·θ² terms (meridional)
            W_2d += cy * (
                np.kron(theta2_1d, x4_1d) +
                np.kron(I1d, x4_1d @ theta2_1d)
            )
            # 2·x²y²·θ² cross terms (use average)
            x2th2 = x2_1d @ theta2_1d
            W_2d += c_avg * 2.0 * (
                np.kron(x2th2, x2_1d) +
                np.kron(x2_1d, x2_1d @ theta2_1d)
            )

        elif (m, n) == (2, 4):
            # Anisotropic r²·θ⁴:
            #   cx · x²·θ⁴ + cy · y²·θ⁴
            theta4_1d = theta2_1d @ theta2_1d
            x2th4 = x2_1d @ theta4_1d
            x2th2 = x2_1d @ theta2_1d
            # x² terms (sagittal)
            W_2d += cx * (
                np.kron(x2th4, I1d) +
                2.0 * np.kron(x2th2, theta2_1d) +
                np.kron(x2_1d, theta4_1d)
            )
            # y² terms (meridional)
            W_2d += cy * (
                np.kron(theta4_1d, x2_1d) +
                2.0 * np.kron(theta2_1d, x2_1d @ theta2_1d) +
                np.kron(I1d, x2th4)
            )

        elif (m, n) == (0, 6):
            # Pure angle: use average
            theta4_1d = theta2_1d @ theta2_1d
            theta6_1d = theta4_1d @ theta2_1d
            W_2d += c_avg * (
                np.kron(theta6_1d, I1d) +
                3.0 * np.kron(theta4_1d, theta2_1d) +
                3.0 * np.kron(theta2_1d, theta4_1d) +
                np.kron(I1d, theta6_1d)
            )

        elif n % 2 == 1:
            # Odd-theta terms (from off-axis): c_{mn} with odd n
            # These break θ→-θ symmetry.  Apply using 1D operators
            # in the meridional direction only.  The meridional direction
            # is the HG *x* axis (the displacement delta_S1 is applied as
            # X + delta_x in all position-space operators), so the odd
            # terms act on the first kron factor with the meridional
            # coefficient cx.
            # W += cx · x^m · θ_x^n  (1D in x, kron with I_y)
            xm_1d = np.linalg.matrix_power(x_1d, m) if m > 0 else I1d
            thn_1d = np.linalg.matrix_power(theta_1d, n)
            xm_thn = xm_1d @ thn_1d
            # Weyl symmetrize the 1D term
            xm_thn = 0.5 * (xm_thn + thn_1d @ xm_1d)
            W_2d += cx * np.kron(xm_thn, I1d)

        else:
            import warnings
            warnings.warn(f"Aniso Weyl cross term ({m},{n}) not yet "
                          f"implemented — skipped")

    W_2d = 0.5 * (W_2d + W_2d.conj().T)
    return W_2d


def build_weyl_catseye_operator(N_max, wl, geometry,
                                r0_quartic=None, apod_coeff=None,
                                r0_apod=None,
                                precomputed_BW=None,
                                precomputed_x_grid=None,
                                tables_2d=False,
                                verbose=True):
    """Build catseye operator with Weyl-quantized angle-dependent aberrations.

    Combines:
    1. C_exact: ray-traced position-dependent aberrations, coordinate
       remapping, Jacobian, and clipping (from build_exact_catseye_operator)
    2. expm(ik·Ŵ_cross): angle-dependent Seidel aberrations (coma,
       astigmatism, field curvature, distortion) via Weyl quantization

    The total operator is: C_weyl = C_exact @ expm(ik·Ŵ_cross)

    This captures ALL Seidel aberrations to the fitted polynomial order,
    using ladder operators in the HG basis rather than spatial grids.

    Parameters:
        N_max, wl, geometry: same as build_exact_catseye_operator
        r0_quartic, apod_coeff, r0_apod: surface effects
        precomputed_BW, precomputed_x_grid: quadrature cache
        verbose: print diagnostics

    Returns:
        C_weyl: (N_2d, N_2d) complex matrix
    """
    from scipy.linalg import expm
    from seidel_screens import build_catseye_cross_terms
    from catseye_fox_li import _trace_ray_half_trip_yt_vec

    k0 = 2.0 * np.pi / wl
    w_S1 = geometry['w_S1']
    N_2d = N_max * N_max

    # --- Step 1: Build exact catseye operator (position-dependent) ---
    if tables_2d:
        # Full 2D round-trip trace at the carrier tilt (captures the
        # displaced-mode loss channel missed by theta=0 radial tables;
        # see build_exact_catseye_operator_2d).  Surface-effect options
        # (quartic/apod) are not supported on this path.
        C_exact = build_exact_catseye_operator_2d(
            N_max, wl, geometry,
            precomputed_BW=precomputed_BW,
            precomputed_x_grid=precomputed_x_grid,
            verbose=verbose)
    else:
        C_exact = build_exact_catseye_operator(
            N_max, wl, geometry,
            r0_quartic=r0_quartic, apod_coeff=apod_coeff, r0_apod=r0_apod,
            precomputed_BW=precomputed_BW,
            precomputed_x_grid=precomputed_x_grid,
            verbose=verbose)

    # --- Step 2: Compute angle-dependent cross-term coefficients ---
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    d2_val = geometry['d_short']
    c2 = geometry.get('c2_catseye', 0.0)

    delta_S1 = geometry.get('delta_S1', 0.0)
    theta_S1 = geometry.get('theta_S1', 0.0)
    beta_tilt = geometry.get('beta_tilt', 0.0)
    M_fwd_half = geometry.get('M_fwd_half')
    A_fwd = M_fwd_half[0, 0] if M_fwd_half is not None else None
    B_fwd = M_fwd_half[0, 1] if M_fwd_half is not None else None

    cross_coeffs, W_cross_grid, cross_info = build_catseye_cross_terms(
        _trace_ray_half_trip_yt_vec,
        ng, ct_val, c1, kappa1, coeffs1, d2_val, c2,
        w_S1, wl, n_y=101, n_theta=51, max_degree=6,
        beta_tilt=beta_tilt, A_fwd=A_fwd, B_fwd=B_fwd,
        delta_S1=delta_S1, theta_S1=theta_S1,
        r_perp=abs(delta_S1),
        trace_vec_fn=_trace_ray_half_trip_yt_vec)
    cross_coeffs_diff = cross_info.get('cross_coeffs_diff')

    if verbose:
        print(f"\n  Weyl cross-term coefficients (mm OPL):")
        if abs(delta_S1) > 1e-10:
            print(f"    (displaced beam: delta_S1={delta_S1:.4f}mm)")
        for (m, n), val in sorted(cross_coeffs.items()):
            phase_scale = k0 * abs(val) * w_S1**m * (wl / (np.pi * w_S1))**n
            diff_str = ''
            if cross_coeffs_diff and (m, n) in cross_coeffs_diff:
                diff_str = f'  Δ={cross_coeffs_diff[(m,n)]:+.4e}'
            print(f"    c_{m}{n} = {val:+.4e}  "
                  f"(k·c·w^m·θ₀^n = {phase_scale:.4f} rad){diff_str}")
        print(f"    fit RMS = {cross_info['fit_rms']:.4e} mm")

    # --- Step 3: Build 2D Weyl operator and matrix exponential ---
    if cross_coeffs_diff and abs(delta_S1) > 1e-10:
        # Anisotropic split.  The beam displacement delta_S1 is applied to
        # the HG *x* axis in every position-space operator (X + delta_x in
        # build_S1_operator / build_exact_catseye_operator), so the
        # meridional direction is x and the sagittal direction is y.
        cross_x = {k: cross_coeffs[k] + cross_coeffs_diff.get(k, 0.0)
                   for k in cross_coeffs}
        cross_y = {k: cross_coeffs[k] - cross_coeffs_diff.get(k, 0.0)
                   for k in cross_coeffs}
        W_op = build_weyl_cross_operator_2d_aniso(
            N_max, w_S1, wl, cross_x, cross_y)
        if verbose:
            print(f"  Using anisotropic Weyl (meridional/sagittal split)")
    else:
        W_op = build_weyl_cross_operator_2d(N_max, w_S1, wl, cross_coeffs)

    # Phase operator: ik · W_op (W_op has units of mm OPL)
    phase_op = 1j * k0 * W_op

    if verbose:
        # Check magnitude of phase operator
        sv_phase = np.linalg.svd(phase_op, compute_uv=False)
        print(f"  Weyl phase operator: max |sv| = {sv_phase[0]:.6f}")
        print(f"  Weyl phase operator: trace = {np.trace(phase_op):.4e}")

    # Matrix exponential: expm(ik·Ŵ)
    U_cross = expm(phase_op)

    if verbose:
        sv_U = np.linalg.svd(U_cross, compute_uv=False)
        print(f"  Weyl U_cross: max sv = {sv_U[0]:.6f}, "
              f"min sv = {sv_U[-1]:.6f}")

    # --- Step 4: Combine ---
    C_weyl = C_exact @ U_cross

    if verbose:
        sv = np.linalg.svd(C_weyl, compute_uv=False)
        print(f"  Weyl total: max sv = {sv[0]:.6f}, min sv = {sv[-1]:.6f}")

    return C_weyl


def load_coating_stack(filepath):
    """Load dielectric coating stack from a JSON file.

    File format::

        {
          "lambda_design_nm": 780.0,
          "substrate_n": 1.45367,
          "layers": [
            {"n": 1.48286, "d_nm": 137.75},
            ...
          ]
        }

    Layers are ordered air-adjacent-first: layer[0] is the outermost layer
    (first encountered by light from air).  This matches CoatingDesign.py's
    coatingNList/coatingDList convention.
    The deposition method (ALD/IBS) is set in the GUI, not in this file.

    Returns:
        dict with 'n_layers', 'd_layers_nm', 'substrate_n', 'method',
        'lambda_design_nm'.
    """
    import json
    with open(filepath, 'r') as f:
        data = json.load(f)
    n_layers = np.array([layer['n'] for layer in data['layers']])
    d_layers = np.array([layer['d_nm'] for layer in data['layers']])
    return {
        'n_layers': n_layers,
        'd_layers_nm': d_layers,
        # Default: fused silica at 780 nm (Sellmeier), matching the ray
        # tracer's n_glass — NOT the 589 nm catalog value 1.4585.
        'substrate_n': data.get('substrate_n', 1.45367),
        'method': data.get('method', 'ALD'),
        'lambda_design_nm': data.get('lambda_design_nm', 780.0),
    }


# Keep backward-compatible alias
load_coating_table = load_coating_stack


def transfer_matrix_vec(n_layers, d_layers_nm, n_input, n_output,
                        wavelength_nm, theta0_rad):
    """Vectorized thin-film transfer matrix for TE and TM polarizations.

    Computes complex reflection and transmission amplitudes for a multilayer
    dielectric stack at an array of incidence angles simultaneously.

    Adapted from CoatingDesign.py Section 7 (transfer_matrix).

    Args:
        n_layers: (N_lay,) refractive indices of layers, traversal order
        d_layers_nm: (N_lay,) thicknesses in nm, same order
        n_input: scalar refractive index of input medium
        n_output: scalar refractive index of output medium
        wavelength_nm: operating wavelength in nm
        theta0_rad: (M,) array of incidence angles in radians

    Returns:
        dict with keys (each shape (M,) complex):
            'tTE', 'tTM': complex transmission amplitudes (s, p)
            'rTE', 'rTM': complex reflection amplitudes
            'TTE', 'TTM': power transmission (real)
            'RTE', 'RTM': power reflectance (real)
    """
    theta0 = np.asarray(theta0_rad, dtype=complex)
    M = theta0.shape[0] if theta0.ndim > 0 else 1
    theta0 = theta0.reshape(M)

    n_lay = len(n_layers)
    k0 = 2.0 * np.pi / wavelength_nm

    # All refractive indices: [n_input, layer1, ..., layerN, n_output]
    all_n = np.concatenate(([n_input], n_layers, [n_output]))

    # Snell's law: angles in each region, shape (n_lay+2, M)
    angles = np.zeros((n_lay + 2, M), dtype=complex)
    angles[0] = theta0
    for i in range(1, n_lay + 2):
        sin_val = (n_input * np.sin(theta0) / all_n[i]).astype(complex)
        angles[i] = np.arcsin(sin_val)

    results = {}

    for pol in ('TE', 'TM'):
        # Effective admittances
        if pol == 'TE':
            eta = all_n[:, None] * np.cos(angles)  # (n_lay+2, M)
        else:
            eta = all_n[:, None] / np.cos(angles)

        # Build transfer matrix: product over interfaces and propagation
        # M_total shape: (2, 2, M) — a 2x2 matrix per AOI point
        # Start with identity
        M_mat = np.zeros((2, 2, M), dtype=complex)
        M_mat[0, 0] = 1.0
        M_mat[1, 1] = 1.0

        # First interface: input → layer 0
        M_mat = _mat_mul_2x2(M_mat,
                             _interface_matrix(eta[0], eta[1]))

        for i in range(n_lay):
            # Propagation through layer i
            beta = k0 * all_n[i + 1] * d_layers_nm[i] * np.cos(angles[i + 1])
            M_mat = _mat_mul_2x2(M_mat, _prop_matrix(beta))
            # Interface: layer i → layer i+1 (or output)
            M_mat = _mat_mul_2x2(M_mat,
                                 _interface_matrix(eta[i + 1], eta[i + 2]))

        # Extract r and t from transfer matrix
        r = -M_mat[1, 0] / M_mat[1, 1]
        t = M_mat[0, 0] - M_mat[0, 1] * M_mat[1, 0] / M_mat[1, 1]

        R_power = np.abs(r) ** 2
        T_power = np.real(eta[-1] / eta[0]) * np.abs(t) ** 2

        results['r' + pol] = r
        results['t' + pol] = t
        results['R' + pol] = R_power
        results['T' + pol] = T_power

    return results


def _interface_matrix(eta_j, eta_jp1):
    """Interface transfer matrix, vectorized over AOI.

    Args:
        eta_j, eta_jp1: shape (M,) effective admittances

    Returns:
        shape (2, 2, M) complex
    """
    inv_2eta = 1.0 / (2.0 * eta_jp1)
    M = np.empty((2, 2, len(eta_j)), dtype=complex)
    M[0, 0] = inv_2eta * (eta_jp1 + eta_j)
    M[0, 1] = inv_2eta * (eta_jp1 - eta_j)
    M[1, 0] = inv_2eta * (eta_jp1 - eta_j)
    M[1, 1] = inv_2eta * (eta_jp1 + eta_j)
    return M


def _prop_matrix(beta):
    """Propagation transfer matrix, vectorized over AOI.

    Args:
        beta: shape (M,) phase thickness

    Returns:
        shape (2, 2, M) complex
    """
    M_pts = len(beta)
    P = np.zeros((2, 2, M_pts), dtype=complex)
    P[0, 0] = np.exp(1j * beta)
    P[1, 1] = np.exp(-1j * beta)
    return P


def _mat_mul_2x2(A, B):
    """Multiply two batched 2x2 matrices, each shape (2, 2, M)."""
    C = np.empty_like(A)
    C[0, 0] = A[0, 0] * B[0, 0] + A[0, 1] * B[1, 0]
    C[0, 1] = A[0, 0] * B[0, 1] + A[0, 1] * B[1, 1]
    C[1, 0] = A[1, 0] * B[0, 0] + A[1, 1] * B[1, 0]
    C[1, 1] = A[1, 0] * B[0, 1] + A[1, 1] * B[1, 1]
    return C


def coating_stack_transmission(stack, aoi_rad, surface_tilt_rad=None,
                                wavelength_nm=None, direction='air_to_glass'):
    """Compute complex t_s, t_p for a dielectric stack at given AOI.

    Uses the transfer matrix method.  Handles ALD (conformal) and IBS
    (z-uniform) deposition via effective thickness correction.

    Args:
        stack: dict from load_coating_stack()
        aoi_rad: (M,) AOI in radians (air-side for air_to_glass,
                 glass-side for glass_to_air)
        surface_tilt_rad: (M,) surface tilt angles for IBS correction.
                          Ignored for ALD.
        wavelength_nm: operating wavelength (default: stack design wavelength)
        direction: 'air_to_glass' or 'glass_to_air'

    Returns:
        ts, tp: (M,) complex transmission amplitudes for s-pol and p-pol
    """
    aoi_rad = np.asarray(aoi_rad, dtype=float)
    scalar_input = (aoi_rad.ndim == 0)
    aoi_rad = aoi_rad.ravel()

    if wavelength_nm is None:
        wavelength_nm = stack['lambda_design_nm']

    n_layers = stack['n_layers']
    d_layers = stack['d_layers_nm'].copy()
    n_glass = stack['substrate_n']
    method = stack['method']

    # IBS effective thickness: d_eff(r) = d_nominal * cos(surface_tilt(r))
    # Each point on the optic has its own effective thickness.
    # d_layers becomes shape (n_layers, n_points) for per-point computation.
    if method.upper() == 'IBS' and surface_tilt_rad is not None:
        tilt = np.asarray(surface_tilt_rad, dtype=float).ravel()
        cos_tilt = np.cos(tilt)  # shape (n_points,)
        d_layers = d_layers[:, None] * cos_tilt[None, :]  # (n_layers, n_points)

    if direction == 'air_to_glass':
        # Light enters from air side.  Layers stored air-adjacent-first
        # (matching CoatingDesign.py compute_stack_left convention).
        n_lay = n_layers
        d_lay = d_layers
        n_in, n_out = 1.0, n_glass
    elif direction == 'glass_to_air':
        # Light enters from glass side: reverse layer order
        # (matching CoatingDesign.py compute_stack_right convention).
        n_lay = n_layers[::-1]
        d_lay = d_layers[::-1]
        n_in, n_out = n_glass, 1.0
    else:
        raise ValueError(f"Unknown direction: {direction}")

    res = transfer_matrix_vec(n_lay, d_lay, n_in, n_out,
                              wavelength_nm, aoi_rad)

    ts = res['tTE']
    tp = res['tTM']

    if scalar_input:
        ts = ts[0]
        tp = tp[0]
    return ts, tp


def coating_stack_reflectance(stack, aoi_deg_array=None, wavelength_nm=None,
                               direction='air_to_glass', surface_tilt_rad=None):
    """Compute reflectance vs AOI for plotting.

    Returns:
        aoi_deg: (N,) array of AOI in degrees
        R_s, R_p: (N,) power reflectance for s-pol and p-pol
    """
    if aoi_deg_array is None:
        aoi_deg_array = np.linspace(0, 60, 200)
    aoi_rad = np.radians(aoi_deg_array)

    if wavelength_nm is None:
        wavelength_nm = stack['lambda_design_nm']

    n_layers = stack['n_layers']
    d_layers = stack['d_layers_nm'].copy()
    n_glass = stack['substrate_n']
    method = stack['method']

    if method.upper() == 'IBS' and surface_tilt_rad is not None:
        # For the reflectance plot, use mean tilt as a representative value.
        # The actual operator uses per-point tilt via coating_stack_transmission.
        mean_cos_tilt = np.mean(np.cos(np.asarray(surface_tilt_rad)))
        d_layers = d_layers * mean_cos_tilt

    if direction == 'air_to_glass':
        n_lay = n_layers
        d_lay = d_layers
        n_in, n_out = 1.0, n_glass
    else:
        n_lay = n_layers[::-1]
        d_lay = d_layers[::-1]
        n_in, n_out = n_glass, 1.0

    res = transfer_matrix_vec(n_lay, d_lay, n_in, n_out,
                              wavelength_nm, aoi_rad)
    return aoi_deg_array, res['RTE'], res['RTM']


def build_vector_weyl_catseye_operator(N_max, wl, geometry,
                                        coating_tables,
                                        precomputed_BW=None,
                                        precomputed_x_grid=None,
                                        verbose=True):
    """Build 2N²×2N² vector catseye operator with polarization-dependent coatings.

    Combines:
    1. Scalar exact catseye (ray-traced OPL, coordinate remapping, Jacobian,
       clipping) — WITHOUT quartic phase or apodization
    2. Jones-matrix coating effects at S1 and S2 (4 surface interactions)
    3. Weyl-quantized angle-dependent Seidel aberrations (block-diagonal)

    The coating interaction at each spatial point (r, φ) on the lens surfaces
    produces a 2×2 Jones matrix in the (x, y) lab frame:
        J_xy = R(-φ) · diag(t_p(AOI), t_s(AOI)) · R(φ)
    where t_s, t_p are complex transmission coefficients interpolated from
    coating tables as a function of the air-side AOI at that surface.

    The total Jones matrix per point is the ordered product of all 4 surface
    interactions (S1_fwd, S2_fwd, S2_bwd, S1_bwd).  Each (α, β) component
    of this total Jones matrix multiplies the scalar combined function to
    give one block of the 2N²×2N² operator.

    Parameters:
        N_max: modes per axis (total N_2d = N_max²)
        wl: wavelength (mm)
        geometry: dict from hg2d_telescope_geometry()
        coating_tables: dict with keys 'S1' and 'S2', each a dict returned
            by load_coating_stack() with 'n_layers', 'd_layers_nm', etc.
        precomputed_BW, precomputed_x_grid: quadrature cache
        verbose: print diagnostics

    Returns:
        C_vector: (2*N_2d, 2*N_2d) complex matrix
    """
    from scipy.linalg import expm
    from seidel_screens import build_catseye_cross_terms
    from catseye_fox_li import _trace_ray_half_trip_yt_vec

    k0 = 2.0 * np.pi / wl
    w_S1 = geometry['w_S1']
    N_2d = N_max * N_max

    # --- Step 1: Build scalar exact catseye and get grid intermediates ---
    # Skip surface effects (quartic/apodization) — coatings replace them.
    C_scalar, grid = build_exact_catseye_operator(
        N_max, wl, geometry,
        r0_quartic=None, apod_coeff=None, r0_apod=None,
        precomputed_BW=precomputed_BW,
        precomputed_x_grid=precomputed_x_grid,
        verbose=verbose, _return_grid=True)

    BW = grid['BW']
    BW_remap = grid['BW_remap']
    combined_scalar = grid['combined_no_surface']  # clip * phase * sqrt_J
    R_abs = grid['R_abs']
    X_abs = grid['X_abs']
    Y = grid['Y']
    R_out_mag = grid['R_out_mag']
    tables = grid['tables']

    # --- Step 2: Compute AOI and surface tilt at each grid point ---
    interp_aoi_S1 = tables['interp_aoi_S1']
    interp_aoi_S2 = tables['interp_aoi_S2']
    interp_tilt_S1 = tables['interp_tilt_S1']
    interp_tilt_S2 = tables['interp_tilt_S2']

    R_flat = R_abs.ravel()
    aoi_S1_flat = interp_aoi_S1(R_flat)
    aoi_S2_flat = interp_aoi_S2(R_flat)
    tilt_S1_flat = interp_tilt_S1(R_flat)
    tilt_S2_flat = interp_tilt_S2(R_flat)

    # Azimuthal angle for s/p → x/y rotation
    phi = np.arctan2(Y, X_abs)
    phi_flat = phi.ravel()
    n_pts = len(R_flat)

    wl_nm = wl * 1e6  # mm → nm

    if verbose:
        # AOI statistics within aperture
        ap = grid['ap']
        in_ap = R_flat <= ap
        if np.any(in_ap):
            aoi_S1_deg = np.degrees(aoi_S1_flat[in_ap])
            aoi_S2_deg = np.degrees(aoi_S2_flat[in_ap])
            print(f"  Vector: AOI range in aperture: "
                  f"S1=[{aoi_S1_deg.min():.1f}, {aoi_S1_deg.max():.1f}] deg, "
                  f"S2=[{aoi_S2_deg.min():.1f}, {aoi_S2_deg.max():.1f}] deg")

    # --- Step 3: Compute per-point 2×2 Jones matrix ---
    # For each of the 4 surface interactions, compute coating transmission
    # via transfer matrix method.
    # Surface order: S1_fwd → S2_fwd → S2_bwd → S1_bwd
    #
    # The ray tracer returns AIR-SIDE AOI at both S1 and S2.
    # For air_to_glass, we pass the air-side AOI directly.
    # For glass_to_air, we need the glass-side AOI: θ_glass = arcsin(sin(θ_air)/n_glass).

    stack_S1 = coating_tables['S1']
    stack_S2 = coating_tables['S2']
    n_glass_S1 = stack_S1['substrate_n']
    n_glass_S2 = stack_S2['substrate_n']

    # Convert air-side AOI to glass-side for glass_to_air direction
    aoi_S1_glass = np.arcsin(np.clip(np.sin(aoi_S1_flat) / n_glass_S1, -1, 1))
    aoi_S2_glass = np.arcsin(np.clip(np.sin(aoi_S2_flat) / n_glass_S2, -1, 1))

    # S1 forward: air → glass (air-side AOI)
    ts_S1_fwd, tp_S1_fwd = coating_stack_transmission(
        stack_S1, aoi_S1_flat, surface_tilt_rad=tilt_S1_flat,
        wavelength_nm=wl_nm, direction='air_to_glass')
    # S2 forward: glass → air (glass-side AOI)
    ts_S2_fwd, tp_S2_fwd = coating_stack_transmission(
        stack_S2, aoi_S2_glass, surface_tilt_rad=tilt_S2_flat,
        wavelength_nm=wl_nm, direction='glass_to_air')
    # S2 backward: air → glass (air-side AOI)
    ts_S2_bwd, tp_S2_bwd = coating_stack_transmission(
        stack_S2, aoi_S2_flat, surface_tilt_rad=tilt_S2_flat,
        wavelength_nm=wl_nm, direction='air_to_glass')
    # S1 backward: glass → air (glass-side AOI)
    ts_S1_bwd, tp_S1_bwd = coating_stack_transmission(
        stack_S1, aoi_S1_glass, surface_tilt_rad=tilt_S1_flat,
        wavelength_nm=wl_nm, direction='glass_to_air')

    # Build 2×2 Jones matrices at each point.
    # J_xy(r, φ) = R(-φ) · diag(t_p, t_s) · R(φ)
    cos_phi = np.cos(phi_flat)
    sin_phi = np.sin(phi_flat)
    cos2 = cos_phi * cos_phi
    sin2 = sin_phi * sin_phi
    cs = cos_phi * sin_phi

    def _jones_xy(tp, ts):
        """Compute 4 components of J_xy = R(-φ)·diag(tp, ts)·R(φ)."""
        jxx = tp * cos2 + ts * sin2
        jxy = (tp - ts) * cs
        jyx = (tp - ts) * cs
        jyy = tp * sin2 + ts * cos2
        return jxx, jxy, jyx, jyy

    # S1 forward (air → glass)
    j1_xx, j1_xy, j1_yx, j1_yy = _jones_xy(tp_S1_fwd, ts_S1_fwd)
    # S2 forward (glass → air)
    j2_xx, j2_xy, j2_yx, j2_yy = _jones_xy(tp_S2_fwd, ts_S2_fwd)
    # S2 backward (air → glass)
    j3_xx, j3_xy, j3_yx, j3_yy = _jones_xy(tp_S2_bwd, ts_S2_bwd)
    # S1 backward (glass → air)
    j4_xx, j4_xy, j4_yx, j4_yy = _jones_xy(tp_S1_bwd, ts_S1_bwd)

    # Multiply: J_total = J4 · J3 · J2 · J1  (matrix multiply at each point)
    def _mat2x2_mul(axx, axy, ayx, ayy, bxx, bxy, byx, byy):
        """Multiply two 2×2 matrices stored as 4 arrays."""
        rxx = axx * bxx + axy * byx
        rxy = axx * bxy + axy * byy
        ryx = ayx * bxx + ayy * byx
        ryy = ayx * bxy + ayy * byy
        return rxx, rxy, ryx, ryy

    # J21 = J2 · J1
    m_xx, m_xy, m_yx, m_yy = _mat2x2_mul(
        j2_xx, j2_xy, j2_yx, j2_yy,
        j1_xx, j1_xy, j1_yx, j1_yy)
    # J321 = J3 · J21
    m_xx, m_xy, m_yx, m_yy = _mat2x2_mul(
        j3_xx, j3_xy, j3_yx, j3_yy,
        m_xx, m_xy, m_yx, m_yy)
    # J_total = J4 · J321
    Jt_xx, Jt_xy, Jt_yx, Jt_yy = _mat2x2_mul(
        j4_xx, j4_xy, j4_yx, j4_yy,
        m_xx, m_xy, m_yx, m_yy)

    if verbose:
        # Check Jones matrix properties
        # For ideal coatings: J_total should be identity at each point
        off_diag_max = max(np.max(np.abs(Jt_xy)), np.max(np.abs(Jt_yx)))
        diag_spread = np.max(np.abs(Jt_xx - Jt_yy))
        print(f"  Vector: Jones max |off-diag| = {off_diag_max:.6e}")
        print(f"  Vector: Jones max |Jxx - Jyy| = {diag_spread:.6e}")

    # --- Step 4: Assemble 4 operator blocks ---
    combined_flat = combined_scalar.ravel()

    C_xx = (BW_remap * (combined_flat * Jt_xx)) @ BW.T
    C_xy = (BW_remap * (combined_flat * Jt_xy)) @ BW.T
    C_yx = (BW_remap * (combined_flat * Jt_yx)) @ BW.T
    C_yy = (BW_remap * (combined_flat * Jt_yy)) @ BW.T

    # Assemble 2N² × 2N² block matrix
    C_exact_vec = np.block([[C_xx, C_xy],
                             [C_yx, C_yy]])

    if verbose:
        sv = np.linalg.svd(C_exact_vec, compute_uv=False)
        print(f"  Vector exact: max sv = {sv[0]:.6f}, min sv = {sv[-1]:.6f}")

    # --- Step 5: Weyl cross-terms (block-diagonal) ---
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    d2_val = geometry['d_short']
    c2 = geometry.get('c2_catseye', 0.0)

    delta_S1 = geometry.get('delta_S1', 0.0)
    theta_S1 = geometry.get('theta_S1', 0.0)
    beta_tilt = geometry.get('beta_tilt', 0.0)
    M_fwd_half = geometry.get('M_fwd_half')
    A_fwd = M_fwd_half[0, 0] if M_fwd_half is not None else None
    B_fwd = M_fwd_half[0, 1] if M_fwd_half is not None else None

    cross_coeffs, W_cross_grid, cross_info = build_catseye_cross_terms(
        _trace_ray_half_trip_yt_vec,
        ng, ct_val, c1, kappa1, coeffs1, d2_val, c2,
        w_S1, wl, n_y=101, n_theta=51, max_degree=6,
        beta_tilt=beta_tilt, A_fwd=A_fwd, B_fwd=B_fwd,
        delta_S1=delta_S1, theta_S1=theta_S1,
        r_perp=abs(delta_S1),
        trace_vec_fn=_trace_ray_half_trip_yt_vec)
    cross_coeffs_diff = cross_info.get('cross_coeffs_diff')

    if verbose:
        print(f"\n  Weyl cross-term coefficients (mm OPL):")
        for (m, n), val in sorted(cross_coeffs.items()):
            phase_scale = k0 * abs(val) * w_S1**m * (wl / (np.pi * w_S1))**n
            print(f"    c_{m}{n} = {val:+.4e}  "
                  f"(k·c·w^m·θ₀^n = {phase_scale:.4f} rad)")

    if cross_coeffs_diff and abs(delta_S1) > 1e-10:
        # Meridional = HG x axis (matches delta_x in position-space ops);
        # see build_weyl_catseye_operator for the full rationale.
        cross_x = {k: cross_coeffs[k] + cross_coeffs_diff.get(k, 0.0)
                   for k in cross_coeffs}
        cross_y = {k: cross_coeffs[k] - cross_coeffs_diff.get(k, 0.0)
                   for k in cross_coeffs}
        W_op = build_weyl_cross_operator_2d_aniso(
            N_max, w_S1, wl, cross_x, cross_y)
    else:
        W_op = build_weyl_cross_operator_2d(N_max, w_S1, wl, cross_coeffs)
    phase_op = 1j * k0 * W_op
    U_cross = expm(phase_op)

    if verbose:
        sv_U = np.linalg.svd(U_cross, compute_uv=False)
        print(f"  Weyl U_cross: max sv = {sv_U[0]:.6f}, "
              f"min sv = {sv_U[-1]:.6f}")

    # Apply Weyl as block-diagonal: kron(I_2, U_cross)
    I2 = np.eye(2)
    U_cross_vec = np.kron(I2, U_cross)

    C_vector = C_exact_vec @ U_cross_vec

    if verbose:
        sv = np.linalg.svd(C_vector, compute_uv=False)
        print(f"  Vector Weyl total: max sv = {sv[0]:.6f}, "
              f"min sv = {sv[-1]:.6f}")

    return C_vector


def build_coherent_state_catseye_operator(N_max, wl, geometry,
                                           n_quad=12, verbose=True):
    """Build 2D coherent-state catseye operator via Gauss-Hermite quadrature.

    Uses the semiclassical coherent-state resolution of identity:

        C_nm = (1/π) ∫ ⟨n|α'(α)⟩ exp(ik·δOPL(α)) ⟨α|m⟩ d²α

    where for each input coherent state |α⟩ centered at (y, θ), a full
    phase-space ray trace gives the output (y', θ', OPL).

    **IMPORTANT LIMITATION**: The semiclassical approximation C|α⟩ ≈ f|α'⟩
    fails for this catseye geometry because the round-trip ABCD has
    significant Bogoliubov squeezing (|ν| ≈ 0.31 at eps=0.005).  This
    maps coherent states to squeezed states, causing:
    - ~4% singular value loss (max_sv ≈ 0.96 instead of 1.0)
    - Catastrophically wrong eigenvalue phases (F ≈ 30 vs exact F ≈ 33000)
    - ~116% relative norm error vs the exact operator

    For accurate catseye physics, use ``build_exact_catseye_operator``
    (position-only, θ=0) or ``build_weyl_catseye_operator`` (with
    angle-dependent Seidel corrections, 0.2% norm error).

    Parameters:
        N_max: modes per axis (total N_2d = N_max²)
        wl: wavelength (mm)
        geometry: dict from hg_cavity_geometry() or hg2d_telescope_geometry()
        n_quad: Gauss-Hermite quadrature order per phase-space dimension.
            Total ray traces = n_quad⁴ (e.g. 12⁴ = 20736).
        verbose: print diagnostics

    Returns:
        C_ps: (N_2d, N_2d) complex catseye operator matrix
    """
    k0 = 2.0 * np.pi / wl
    w = geometry['w_S1']
    ap = geometry['aperture_radius']
    N_2d = N_max * N_max

    # --- Lens parameters ---
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    d_short = geometry['d_short']
    c2 = geometry.get('c2_catseye', 0.0)

    # --- Quadratic OPL coefficients from numerical fit ---
    # The round-trip OPL has the form:
    #   OPL(r, θ_r) ≈ OPL₀ + c₂·r² + c_yt·r·θ_r + c_t2·θ_r² + higher
    # For the coherent-state formula to converge, we must subtract the
    # quadratic (which is captured by the Gouy rotation of α → α') so
    # that the residual phase varies slowly over a coherent state width.
    # NOTE: the ABCD-derived formula (AC·r², 2BC·r·θ, BD·θ²) does NOT
    # match the actual thick-lens OPL.  We fit numerically instead.
    _eps_r = 1e-4   # small r for fitting
    _eps_t = 1e-7   # small θ for fitting
    _trace = cfl._trace_catseye_round_trip_phase_space_vec

    # On-axis round-trip OPL
    _args = (ng, ct_val, c1, kappa1, coeffs1, d_short, c2)
    opl_0 = _trace(np.array([0.0]), np.array([0.0]), *_args)[2][0]

    # Fit c₂ from small-r, θ=0 trace
    _opl_r = _trace(np.array([_eps_r]), np.array([0.0]), *_args)[2][0]
    c2_paraxial = (_opl_r - opl_0) / _eps_r**2

    # Fit c_t2 from r=0, small-θ trace
    _opl_t = _trace(np.array([0.0]), np.array([_eps_t]), *_args)[2][0]
    c_t2_paraxial = (_opl_t - opl_0) / _eps_t**2

    # Fit c_yt cross-term: OPL(r,θ) - OPL(r,0) - OPL(0,θ) + OPL(0,0)
    _opl_rt = _trace(np.array([_eps_r]), np.array([_eps_t]), *_args)[2][0]
    c_yt_paraxial = (_opl_rt - _opl_r - _opl_t + opl_0) / (_eps_r * _eps_t)

    # --- Gauss-Hermite quadrature ---
    x_gh, w_gh = np.polynomial.hermite.hermgauss(n_quad)
    # Substitution: ξ = √2·x, η = √2·x'  ⇒  dξ dη = 2 dx dx'
    # Physical coords: y = w√2·ξ = 2w·x,  θ = √2/(kw)·η = 2/(kw)·x
    y_scale = 2.0 * w
    theta_scale = 2.0 / (k0 * w)

    if verbose:
        y_max = y_scale * np.max(np.abs(x_gh))
        th_max = theta_scale * np.max(np.abs(x_gh))
        n_total = n_quad**4
        print(f"\n  Coherent-state catseye: n_quad={n_quad} per dim, "
              f"{n_total} total ray traces")
        print(f"  y range: ±{y_max:.2f} mm (ap={ap:.2f} mm)")
        print(f"  θ range: ±{th_max:.4e} rad")

    # --- 4D grid (ξ_x, η_x, ξ_y, η_y) flattened ---
    idx = np.arange(n_quad)
    ix, ihx, iy, ihy = np.meshgrid(idx, idx, idx, idx, indexing='ij')
    ix = ix.ravel(); ihx = ihx.ravel()
    iy = iy.ravel(); ihy = ihy.ravel()

    yx = y_scale * x_gh[ix]          # y_x
    thx = theta_scale * x_gh[ihx]    # θ_x
    yy = y_scale * x_gh[iy]          # y_y
    thy = theta_scale * x_gh[ihy]    # θ_y

    # 4D GH weights:  (√2)^4 / π² × product of weights
    wt = 4.0 / (np.pi * np.pi) * (w_gh[ix] * w_gh[ihx]
                                   * w_gh[iy] * w_gh[ihy])

    # --- Convert to polar for 1D ray trace ---
    r_in = np.sqrt(yx * yx + yy * yy)
    r_safe = np.where(r_in < 1e-15, 1.0, r_in)
    theta_r_in = np.where(r_in < 1e-15, 0.0,
                          (yx * thx + yy * thy) / r_safe)
    theta_phi = np.where(r_in < 1e-15, 0.0,
                         (yx * thy - yy * thx) / r_safe)

    # --- 1D meridional round-trip ray trace ---
    r_out, theta_r_out, OPL = cfl._trace_catseye_round_trip_phase_space_vec(
        r_in, theta_r_in, ng, ct_val, c1, kappa1, coeffs1, d_short, c2)

    # --- Sanitise ray-trace output: NaN/Inf from TIR or overflow ---
    bad = (~np.isfinite(r_out) | ~np.isfinite(theta_r_out)
           | ~np.isfinite(OPL))
    r_out = np.where(bad, 0.0, r_out)
    theta_r_out = np.where(bad, 0.0, theta_r_out)
    OPL = np.where(bad, opl_0, OPL)

    # --- 2D output coordinates (retroreflected) ---
    mag = np.where(r_in < 1e-15, -1.0, r_out / r_safe)
    yx_out = mag * yx
    yy_out = mag * yy

    # Output angles: meridional from trace, azimuthal preserved,
    # in the retroreflected frame (φ' = φ + π).
    cos_phi = np.where(r_in < 1e-15, 1.0, yx / r_safe)
    sin_phi = np.where(r_in < 1e-15, 0.0, yy / r_safe)
    # Retroreflected azimuth: cos(φ+π) = -cos φ, sin(φ+π) = -sin φ
    thx_out = theta_r_out * (-cos_phi) - theta_phi * (-sin_phi)
    thy_out = theta_r_out * (-sin_phi) + theta_phi * (-cos_phi)

    # --- Aberration OPL (subtract numerically-fit quadratic + on-axis) ---
    # The 1D trace gives OPL(r, θ_r).  Subtract the quadratic part
    # c₂·r² + c_yt·r·θ_r + c_t2·θ_r²  to leave only aberration terms.
    # This ensures the residual phase varies slowly over a coherent state.
    delta_OPL = (OPL - opl_0
                 - c2_paraxial * r_in * r_in
                 - c_yt_paraxial * r_in * theta_r_in
                 - c_t2_paraxial * theta_r_in * theta_r_in)

    # --- Aperture clipping (also exclude bad rays) ---
    clip = ((r_in <= ap) & (np.abs(r_out) <= ap) & ~bad).astype(float)

    # --- Phase factor ---
    phase = np.exp(1j * k0 * delta_OPL) * clip

    if verbose:
        n_clipped = np.sum(clip == 0)
        max_dOPL = np.max(np.abs(delta_OPL[clip > 0])) if np.any(clip > 0) else 0
        print(f"  Paraxial OPL:  c2={c2_paraxial:.4e}  "
              f"c_yt={c_yt_paraxial:.4e}  c_t2={c_t2_paraxial:.4e}")
        print(f"  max |k·δOPL| in aperture = {k0 * max_dOPL:.4f} rad")
        print(f"  clipped: {n_clipped}/{len(clip)} "
              f"({100*n_clipped/len(clip):.1f}%)")

    # --- Coherent state overlap vectors ---
    # α = (y + ikw²θ)/(w√2) = ξ + iη  where ξ = y/(w√2), η = kwθ/√2
    #
    # Flat-wavefront coherent states: α matches the GH quadrature grid
    # so that exp(-|α|²) is absorbed by the GH weights.  Curvature
    # correction would change |α|² → mismatched weights → divergent SVs.
    n_pts = len(yx)

    # Input coherent state parameters (flat-wavefront)
    alpha_x_in = (yx / (w * np.sqrt(2))
                  + 1j * k0 * w * thx / np.sqrt(2))
    alpha_y_in = (yy / (w * np.sqrt(2))
                  + 1j * k0 * w * thy / np.sqrt(2))

    # Output coherent state parameters (flat-wavefront)
    alpha_x_out = (yx_out / (w * np.sqrt(2))
                   + 1j * k0 * w * thx_out / np.sqrt(2))
    alpha_y_out = (yy_out / (w * np.sqrt(2))
                   + 1j * k0 * w * thy_out / np.sqrt(2))

    # ⟨n|α'⟩ = (α')^n / √(n!) · exp(-|α'|²/2)  — OUTPUT includes Gaussian
    # ⟨α|m⟩_reduced = (α*)^m / √(m!)  — INPUT Gaussian absorbed by GH weight
    # Build using stable recurrence: v[n+1] = (α/√(n+1)) · v[n]

    V_out_x = np.empty((N_max, n_pts), dtype=complex)
    V_out_x[0] = np.exp(-0.5 * np.abs(alpha_x_out)**2)
    for n in range(1, N_max):
        V_out_x[n] = (alpha_x_out / np.sqrt(n)) * V_out_x[n - 1]

    V_out_y = np.empty((N_max, n_pts), dtype=complex)
    V_out_y[0] = np.exp(-0.5 * np.abs(alpha_y_out)**2)
    for n in range(1, N_max):
        V_out_y[n] = (alpha_y_out / np.sqrt(n)) * V_out_y[n - 1]

    V_in_x = np.empty((N_max, n_pts), dtype=complex)
    V_in_x[0] = 1.0
    for m in range(1, N_max):
        V_in_x[m] = (np.conj(alpha_x_in) / np.sqrt(m)) * V_in_x[m - 1]

    V_in_y = np.empty((N_max, n_pts), dtype=complex)
    V_in_y[0] = 1.0
    for m in range(1, N_max):
        V_in_y[m] = (np.conj(alpha_y_in) / np.sqrt(m)) * V_in_y[m - 1]

    # --- Assemble 2D operator via Kronecker structure ---
    # C_{(nx*N+ny),(mx*N+my)} = Σ_q D_q · V_out_x[nx,q] · V_out_y[ny,q]
    #                                     · V_in_x[mx,q]  · V_in_y[my,q]
    # where D_q = wt_q · phase_q
    D = wt * phase  # shape (n_pts,)

    # Build full 2D overlap matrices using einsum for efficiency
    # V_out_2d[nx*N+ny, q] = V_out_x[nx,q] · V_out_y[ny,q]
    V_out_2d = np.einsum('nq,mq->nmq', V_out_x, V_out_y).reshape(N_2d, n_pts)

    # V_in_2d[q, mx*N+my] = V_in_x[mx,q] · V_in_y[my,q]
    V_in_2d = np.einsum('nq,mq->qnm', V_in_x, V_in_y).reshape(n_pts, N_2d)

    # C = (V_out_2d * D) @ V_in_2d
    C_ps = (V_out_2d * D[None, :]) @ V_in_2d

    if verbose:
        if np.any(~np.isfinite(C_ps)):
            print(f"  WARNING: C_ps contains NaN/Inf!")
        else:
            sv = np.linalg.svd(C_ps, compute_uv=False)
            print(f"  Phase-space catseye: max sv = {sv[0]:.6f}, "
                  f"min sv = {sv[-1]:.2e}")
            if sv[0] > 1.0 + 1e-6:
                print(f"  WARNING: NOT PASSIVE (max sv = {sv[0]:.6f})")

    return C_ps


def build_split_vanvleck_catseye_operator(N_max, wl, geometry, n_M2=None,
                                           verbose=True):
    """Build catseye operator by composing two half-trip propagators at M2.

    **EXPERIMENTAL / NOT VALIDATED**: This function splits the catseye round
    trip at M2 into forward and backward half-trip kernels, composed via
    an intermediate HG basis.  The quadrature weight handling for the
    conversion between S1 and M2 integration measures is not yet correct
    (the S1→M2 Jacobian ratio ~1000:1 makes this numerically delicate).

    At θ=0 this can only reproduce ``build_exact_catseye_operator``
    (with M2 basis truncation error).  For angle-dependent effects,
    the ``build_weyl_catseye_operator`` is more accurate (0.2% error).

    Parameters:
        N_max: modes per axis at S1 (total N_2d = N_max²)
        wl: wavelength (mm)
        geometry: dict from hg_cavity_geometry() or hg2d_telescope_geometry()
        n_M2: number of HG modes per axis at M2 (default: 10).
        verbose: print diagnostics

    Returns:
        C_split: (N_2d, N_2d) complex catseye operator matrix
    """
    from scipy.interpolate import interp1d

    k0 = 2.0 * np.pi / wl
    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    N_2d = N_max * N_max

    # M2 beam parameter
    q_M2 = geometry.get('q_M2', None)
    if q_M2 is not None:
        w_M2 = np.sqrt(abs(-wl / (np.pi * np.imag(1.0 / q_M2))))
    else:
        # Fall back to paraxial estimate
        A_fwd = geometry['A_fwd']
        B_fwd = geometry['B_fwd']
        w_M2 = abs(A_fwd) * w_S1 + abs(B_fwd) * wl / (np.pi * w_S1)

    if n_M2 is None:
        # y_M2 range is ~1-2 w_M2, so a modest number of modes suffices.
        n_M2 = 10

    N_M2_2d = n_M2 * n_M2

    if verbose:
        print(f"\n  Split Van Vleck catseye:")
        print(f"    w_S1 = {w_S1:.4f} mm, w_M2 = {w_M2:.6f} mm")
        print(f"    N_max(S1) = {N_max}, n_M2 = {n_M2}")
        print(f"    aperture = {ap:.2f} mm")

    # --- Lens parameters ---
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    d_short = geometry['d_short']
    c2 = geometry.get('c2_catseye', 0.0)

    # --- Build S1 quadrature basis ---
    BW_S1, x_S1 = precompute_basis_2d(N_max, w_S1)
    n_quad_S1 = len(x_S1)
    dx_S1 = x_S1[1] - x_S1[0]

    # --- Forward half-trip: S1 → M2 (radial, θ=0) ---
    # Trace on a fine 1D radial grid
    n_trace = 500
    r_trace = np.linspace(0, ap * 1.05, n_trace)
    theta_zero = np.zeros(n_trace)

    OPL_fwd_1d, y_M2_1d, theta_M2_1d = cfl._trace_ray_half_trip_yt_vec(
        r_trace, theta_zero, ng, ct_val, c1, kappa1, coeffs1,
        d_short, c2, return_state=True)

    opl_fwd_on_axis = OPL_fwd_1d[0]

    # Paraxial OPL subtraction (half-trip, same as exact operator)
    M_cat_half = cfl.mat_free(d_short) @ cfl.M_fwd_lens
    c2_fwd_parax = M_cat_half[0, 0] * M_cat_half[1, 0] / 2.0

    # Jacobian |dy_M2/dr_S1|
    jac_fwd = np.gradient(y_M2_1d, r_trace)

    # Interpolation functions
    interp_yM2 = interp1d(r_trace, y_M2_1d, kind='cubic',
                           fill_value='extrapolate')
    interp_opl_fwd = interp1d(r_trace, OPL_fwd_1d, kind='cubic',
                                fill_value='extrapolate')
    interp_jac_fwd = interp1d(r_trace, jac_fwd, kind='cubic',
                                fill_value='extrapolate')

    # --- Backward half-trip: M2 → S1 (radial, θ from mirror reflection) ---
    # After flat mirror: (y_M2, -theta_M2) → backward trace
    y_bwd_out, theta_bwd_out, OPL_bwd_1d = cfl._trace_catseye_backward_yt_vec(
        y_M2_1d, -theta_M2_1d, ng, ct_val, c1, kappa1, coeffs1,
        d_short, c2)

    opl_bwd_on_axis = OPL_bwd_1d[0]

    # Jacobian for backward half-trip: |dy_S1_out/dr_in|
    # where r_in is the M2 input coordinate
    jac_bwd = np.gradient(y_bwd_out, r_trace)

    interp_y_bwd = interp1d(r_trace, y_bwd_out, kind='cubic',
                              fill_value='extrapolate')
    interp_opl_bwd = interp1d(r_trace, OPL_bwd_1d, kind='cubic',
                                fill_value='extrapolate')
    interp_jac_bwd = interp1d(r_trace, jac_bwd, kind='cubic',
                                fill_value='extrapolate')

    if verbose:
        max_yM2 = np.max(np.abs(y_M2_1d[r_trace <= ap]))
        print(f"    max |y_M2| in aperture = {max_yM2:.6f} mm")
        print(f"    OPL_fwd on-axis = {opl_fwd_on_axis:.6f} mm")
        print(f"    OPL_bwd on-axis = {opl_bwd_on_axis:.6f} mm")

    # --- Build forward kernel in 2D ---
    # K_fwd[p, q] = Σ_{ij} w_ij · ψ_p^{M2}(y_M2(x_i, y_j)) · √J_fwd
    #               · exp(ik·ΔW_fwd) · ψ_q^{S1}(x_i, y_j)
    X_S1, Y_S1 = np.meshgrid(x_S1, x_S1, indexing='ij')
    R_S1_2d = np.sqrt(X_S1**2 + Y_S1**2).ravel()

    # Clamp radii to interpolation range to avoid extrapolation NaN
    R_max_trace = r_trace[-1]
    R_S1_safe = np.clip(R_S1_2d, 0, R_max_trace)

    # Input aperture clip
    clip_fwd_in = (R_S1_2d <= ap).astype(float)

    # Forward mapping: position at M2 (signed, retroreflection)
    Y_M2_signed = interp_yM2(R_S1_safe)  # negative for retro
    R_M2_abs = np.abs(Y_M2_signed)
    phi_S1 = np.arctan2(Y_S1.ravel(), X_S1.ravel())

    # 2D output at M2 (signed mapping preserves rotational structure)
    X_M2 = Y_M2_signed * np.cos(phi_S1)
    Y_M2_2d = Y_M2_signed * np.sin(phi_S1)

    # OPL and Jacobian
    OPL_fwd_2d = interp_opl_fwd(R_S1_safe)
    dOPL_fwd = OPL_fwd_2d - opl_fwd_on_axis - c2_fwd_parax * R_S1_2d**2
    J_fwd_2d = np.abs(interp_jac_fwd(R_S1_safe))

    # Azimuthal Jacobian: |y_M2/r| for 2D rotationally symmetric map
    r_ratio_fwd = np.ones_like(R_S1_2d)
    nonzero_fwd = R_S1_2d > 1e-12
    r_ratio_fwd[nonzero_fwd] = R_M2_abs[nonzero_fwd] / R_S1_2d[nonzero_fwd]
    sqrt_J_fwd = np.sqrt(np.abs(r_ratio_fwd * J_fwd_2d))

    # Phase + clip
    fwd_combined = clip_fwd_in * sqrt_J_fwd * np.exp(1j * k0 * dOPL_fwd)

    # Build M2 HG modes at mapped coordinates
    psi_x_M2 = _build_hg_modes_1d(n_M2, w_M2, X_M2)  # (n_M2, N_quad²)
    psi_y_M2 = _build_hg_modes_1d(n_M2, w_M2, Y_M2_2d)

    # S1 basis (already have BW_S1)
    # K_fwd = BW_M2_mapped.T @ diag(fwd_combined) @ BW_S1.T
    # Build BW_M2_mapped: (N_M2_2d, n_quad_S1²)
    n_sq = n_quad_S1 * n_quad_S1
    wx_S1 = np.ones(n_quad_S1) * dx_S1
    wx_S1[0] = wx_S1[-1] = 0.5 * dx_S1
    w_2d_S1 = np.outer(wx_S1, wx_S1).ravel()
    sqrt_w_S1 = np.sqrt(w_2d_S1)

    # --- M2 basis with correct quadrature weights ---
    # The S1 grid maps to M2 via y_M2 = G(r_S1).  To use S1 quadrature
    # for M2 integrals, we need the Jacobian |dy_M2/dr|:
    #   dy_M2 = |J_2d_fwd| · dy_S1
    # The M2 basis with corrected weights gives orthonormality:
    #   BW_M2_c @ BW_M2_c.T ≈ I
    J_2d_fwd_full = np.abs(r_ratio_fwd * J_fwd_2d)
    sqrt_w_M2_eff = np.sqrt(w_2d_S1 * J_2d_fwd_full)

    BW_M2 = np.zeros((N_M2_2d, n_sq))
    for px in range(n_M2):
        for py in range(n_M2):
            BW_M2[px * n_M2 + py, :] = (
                psi_x_M2[px] * psi_y_M2[py] * sqrt_w_M2_eff)

    # --- Forward kernel K_fwd[p_M2, q_S1] ---
    # Integral over S1: K_fwd = ∫ ψ_p^M2(G(y)) · clip · exp(ikW_fwd) · ψ_q(y) dy
    # No sqrt_J in fwd_combined — the Jacobian is in BW_M2 via the M2 weights.
    fwd_phase = clip_fwd_in * np.exp(1j * k0 * dOPL_fwd)
    K_fwd = (BW_M2 * fwd_phase[None, :]) @ BW_S1.T

    # --- Backward half-trip mapping ---
    OPL_bwd_2d = interp_opl_bwd(R_S1_safe)
    dOPL_bwd = OPL_bwd_2d - opl_bwd_on_axis

    Y_bwd_signed = interp_y_bwd(R_S1_safe)
    R_bwd_abs = np.abs(Y_bwd_signed)

    # Backward output position in 2D (retroreflected)
    X_bwd_out = Y_bwd_signed * np.cos(phi_S1)
    Y_bwd_out = Y_bwd_signed * np.sin(phi_S1)

    # Output aperture clip
    clip_bwd_out = (R_bwd_abs <= ap).astype(float)

    # --- Backward kernel K_bwd[n_S1, p_M2] ---
    # Integral over M2: K_bwd = ∫ ψ_n(H(y_M2)) · clip · exp(ikW_bwd) · ψ_p^M2(y_M2) dy_M2
    # Using S1 grid with M2-corrected weights (built into BW_M2).
    bwd_phase = clip_bwd_out * np.exp(1j * k0 * dOPL_bwd)

    # S1 output basis at remapped coordinates
    psi_x_bwd = _build_hg_modes_1d(N_max, w_S1, X_bwd_out)
    psi_y_bwd = _build_hg_modes_1d(N_max, w_S1, Y_bwd_out)

    BW_S1_bwd = np.zeros((N_2d, n_sq))
    for nx in range(N_max):
        for ny in range(N_max):
            BW_S1_bwd[nx * N_max + ny, :] = (
                psi_x_bwd[nx] * psi_y_bwd[ny] * sqrt_w_M2_eff)

    K_bwd = (BW_S1_bwd * bwd_phase[None, :]) @ BW_M2.T

    # --- Compose: C_split = K_bwd @ K_fwd ---
    C_split = K_bwd @ K_fwd

    if verbose:
        sv = np.linalg.svd(C_split, compute_uv=False)
        print(f"    Split Van Vleck: max sv = {sv[0]:.6f}, "
              f"min sv = {sv[-1]:.2e}")
        # Also check individual half-trip condition
        sv_fwd = np.linalg.svd(K_fwd, compute_uv=False)
        sv_bwd = np.linalg.svd(K_bwd, compute_uv=False)
        print(f"    K_fwd: max sv = {sv_fwd[0]:.4f}, "
              f"K_bwd: max sv = {sv_bwd[0]:.4f}")

    return C_split


def build_catseye_frft_operator(N_max, wl, gouy_catseye, w_S1,
                                 cross_coeffs, r4_2d=None,
                                 seidel_order=4,
                                 cross_coeffs_diff=None):
    """Build multi-screen catseye operator replacing the simple diagonal FrFT.

    On-axis (only even cross terms):
      order=4: 2 r⁴ screens matching c_22, c_04
      order=6: 2 r⁴ screens + 3 r⁶ screens matching c_42, c_24, c_06

    Off-axis (odd cross terms present):
      order=4: 2 r⁴ screens (even) + 2 y⁴ screens (odd, meridional only)
      order=6: + 3 r⁶ screens (even deg-6) + 3 y⁶ screens (odd deg-6)

    Displaced beam (cross_coeffs_diff provided):
      Adds x⁴/y⁴ anisotropy screens for the difference between meridional
      and sagittal aberrations.  r⁴ screens use the average coefficients.
      For Seidel 6: also adds x⁶/y⁶ anisotropy screens.

    Exact (unitary) screens via eigendecomposition of r⁴, y⁴, x⁴, r⁶, etc.

    Parameters:
        N_max: modes per axis
        wl: wavelength (mm)
        gouy_catseye: total catseye Gouy phase (rad)
        w_S1: beam waist at S1 (mm)
        cross_coeffs: {(m,n): c_mn} from build_catseye_cross_terms()
        r4_2d: precomputed r⁴ matrix (optional, built if None)
        seidel_order: 4 or 6 (degree of polynomial cross terms to match)
        cross_coeffs_diff: {(m,n): Δc_mn} anisotropy (c_meridional - c_sagittal)/2

    Returns:
        catseye_op: (N_2d, N_2d) complex matrix
        delta_c40: quartic correction to subtract from S1 screen (mm⁻³)
        delta_c60: sextic correction to subtract from S1 screen (mm⁻⁵),
                   0.0 if seidel_order=4
        deg6_skipped: bool — True if seidel_order>=6 was requested but degree-6
                      screens were skipped due to phase threshold
    """
    N_2d = N_max * N_max
    diag_fallback = np.diag(_frft_phases(N_max, gouy_catseye))

    # --- Extract coefficients ---
    c_31 = cross_coeffs.get((3, 1), 0.0)
    c_22 = cross_coeffs.get((2, 2), 0.0)
    c_13 = cross_coeffs.get((1, 3), 0.0)
    c_04 = cross_coeffs.get((0, 4), 0.0)

    # Guard against NaN/Inf from degenerate fits
    coeffs_all = [c_31, c_22, c_13, c_04]
    if any(not np.isfinite(c) for c in coeffs_all):
        return diag_fallback, 0.0, 0.0, False

    has_odd = abs(c_31) > 1e-20 or abs(c_13) > 1e-20

    # If all degree-4 coefficients are negligible, check degree-6
    all_negligible = (abs(c_22) < 1e-20 and abs(c_04) < 1e-20
                      and not has_odd)
    if seidel_order >= 6:
        c_42 = cross_coeffs.get((4, 2), 0.0)
        c_24 = cross_coeffs.get((2, 4), 0.0)
        if any(not np.isfinite(c) for c in [c_42, c_24]):
            c_42 = c_24 = 0.0
        has_deg6 = abs(c_42) > 1e-20 or abs(c_24) > 1e-20
        if all_negligible and not has_deg6:
            return diag_fallback, 0.0, 0.0, False
    else:
        c_42 = c_24 = c_06 = 0.0
        has_deg6 = False
        if all_negligible:
            return diag_fallback, 0.0, 0.0, False

    # Scale factor: s = π w² / λ
    s = np.pi * w_S1**2 / wl
    k0 = 2.0 * np.pi / wl

    # --- Collect screens as (alpha, strength, operator_type) tuples ---
    # operator_type: 'r4', 'y4', 'r6'
    screens = []
    delta_c40 = 0.0
    delta_c60 = 0.0
    deg6_skipped = False

    if has_odd:
        # ---- Off-axis: full 4×4 joint system for y⁴ + r⁴ screens ----
        #
        # Previous approach solved odd (y⁴) and even (r⁴) sequentially,
        # subtracting y⁴ side-effects from even terms.  When s is large
        # the side-effects scale as s^4 and dominate the even coefficients,
        # making the r⁴ strengths catastrophically large.
        #
        # Fix: solve all 4 cross-term equations jointly for 4 screen
        # strengths (2 y⁴ + 2 r⁴).  On meridional rays r⁴ = y⁴, so every
        # screen contributes to every cross term with the same binomial
        # formula.  Row-scale by 1/(C(4,n)·s^n) so all matrix entries
        # are O(1) (products of cos/sin at the Gouy angles).

        alphas_odd = [gouy_catseye / 3.0, 2.0 * gouy_catseye / 3.0]
        alpha1 = gouy_catseye / 4.0
        alpha2 = gouy_catseye / 2.0
        alphas_all = alphas_odd + [alpha1, alpha2]

        # Row order: c_31 (n=1), c_13 (n=3), c_22 (n=2), c_04 (n=4)
        cross_mn = [(3, 1), (1, 3), (2, 2), (0, 4)]
        binom_4n = {1: 4.0, 2: 6.0, 3: 4.0, 4: 1.0}

        M_full = np.zeros((4, 4))
        rhs_full = np.zeros(4)
        for row, (m, n) in enumerate(cross_mn):
            scale = binom_4n[n] * s**n
            rhs_full[row] = [c_31, c_13, c_22, c_04][row] / scale
            for col, alpha_k in enumerate(alphas_all):
                ca = np.cos(alpha_k)
                sa = np.sin(alpha_k)
                M_full[row, col] = ca**m * sa**n

        cond_full = np.linalg.cond(M_full)
        if cond_full > 1e12:
            return diag_fallback, 0.0, 0.0, False
        strengths = np.linalg.solve(M_full, rhs_full)

        # Screens 0,1 (odd Gouy angles) → y⁴ (directional, meridional)
        # Screens 2,3 (even Gouy angles) → r⁴ (isotropic)
        for i, (alpha_k, s_k) in enumerate(zip(alphas_all, strengths)):
            op_type = 'y4' if i < 2 else 'r4'
            screens.append((alpha_k, s_k, op_type))

        # Parasitic c_40: all screens contribute cos⁴α·strength
        delta_c40 = sum(s_k * np.cos(a)**4
                        for a, s_k in zip(alphas_all, strengths))

    else:
        # ---- On-axis: r⁴ screens only (2D rotationally symmetric) ----
        alpha1 = gouy_catseye / 4.0
        alpha2 = gouy_catseye / 2.0
        ca1, sa1 = np.cos(alpha1), np.sin(alpha1)
        ca2, sa2 = np.cos(alpha2), np.sin(alpha2)

        M_sys = np.array([
            [6 * ca1**2 * sa1**2 * s**2, 6 * ca2**2 * sa2**2 * s**2],
            [sa1**4 * s**4,              sa2**4 * s**4],
        ])
        rhs = np.array([c_22, c_04])

        cond = np.linalg.cond(M_sys)
        if cond > 1e12:
            return diag_fallback, 0.0, 0.0, False

        a_vec = np.linalg.solve(M_sys, rhs)
        screens.append((alpha1, a_vec[0], 'r4'))
        screens.append((alpha2, a_vec[1], 'r4'))

        delta_c40 = a_vec[0] * ca1**4 + a_vec[1] * ca2**4

    # --- Degree-6 screens (if seidel_order >= 6 and coefficients exist) ---
    if seidel_order >= 6 and has_deg6:
        # 2 r⁶ screens matching c_42 and c_24 (drop c_06 which is
        # negligible: c_06·θ₀⁶ is always < 10⁻²⁰ rad of phase).
        #
        # With gouy ≈ π, the original 3-screen system at gouy·k/4
        # (k=1,2,3) has screens 1 and 3 at nearly identical cos²/sin²
        # values, making the 3×3 matrix near-singular (cond ≈ 1600).
        # The solver produces two canceling strengths ~±3e-9 that each
        # require 150 rad of phase — completely unphysical.
        #
        # Fix: 2 screens at gouy/6 and gouy/3 give a 2×2 system with
        # cond ≈ 2 and screen strengths ~300× smaller.  Max phase drops
        # from 150 rad to ~0.5 rad at N_max=14.
        alpha_r6_1 = gouy_catseye / 6.0
        alpha_r6_2 = gouy_catseye / 3.0
        alphas_r6 = [alpha_r6_1, alpha_r6_2]

        M_r6 = np.zeros((2, 2))
        for row, (factor, n2) in enumerate([
            (3.0, 1),   # c_42: 3·cos⁴α·sin²α·s²
            (3.0, 2),   # c_24: 3·cos²α·sin⁴α·s⁴
        ]):
            for col, alpha_k in enumerate(alphas_r6):
                ca2 = np.cos(alpha_k)**2
                sa2 = np.sin(alpha_k)**2
                M_r6[row, col] = factor * ca2**(3 - n2) * sa2**n2

        rhs_r6 = np.array([c_42 / s**2, c_24 / s**4])
        cond_r6 = np.linalg.cond(M_r6)
        if cond_r6 < 1e12:
            b_vec = np.linalg.solve(M_r6, rhs_r6)
            # Phase check: skip if max phase exceeds 1 rad
            r6_ev_max = _r6_eigenvalue_max(N_max, w_S1)
            max_r6_phase = max(abs(k0 * b_k * r6_ev_max) for b_k in b_vec)
            if max_r6_phase <= 1.0:
                for alpha_k, b_k in zip(alphas_r6, b_vec):
                    screens.append((alpha_k, b_k, 'r6'))
                # Parasitic c_60 from r⁶ screens
                delta_c60 = sum(b_k * np.cos(a)**6
                                for a, b_k in zip(alphas_r6, b_vec))
            else:
                deg6_skipped = True
        else:
            deg6_skipped = True

    # --- Anisotropy screens for displaced beams ---
    if cross_coeffs_diff is not None:
        Dc_22 = cross_coeffs_diff.get((2, 2), 0.0)
        Dc_04 = cross_coeffs_diff.get((0, 4), 0.0)
        has_aniso_4 = abs(Dc_22) > 1e-20 or abs(Dc_04) > 1e-20

        if has_aniso_4:
            # Solve for y⁴ anisotropy screen strengths (same Gouy angles
            # as isotropic r⁴ screens); x⁴ strengths are the negatives.
            # y⁴ binomial: C(4,2)=6 for the c_22 row (no x²y² cross term)
            alpha1_a = gouy_catseye / 4.0
            alpha2_a = gouy_catseye / 2.0
            ca1a, sa1a = np.cos(alpha1_a), np.sin(alpha1_a)
            ca2a, sa2a = np.cos(alpha2_a), np.sin(alpha2_a)
            M_aniso = np.array([
                [6 * ca1a**2 * sa1a**2 * s**2,
                 6 * ca2a**2 * sa2a**2 * s**2],
                [sa1a**4 * s**4, sa2a**4 * s**4],
            ])
            rhs_aniso = np.array([Dc_22, Dc_04])
            cond_aniso = np.linalg.cond(M_aniso)
            if cond_aniso < 1e12:
                Dc_vec = np.linalg.solve(M_aniso, rhs_aniso)
                for alpha_k, Dc_k in zip([alpha1_a, alpha2_a], Dc_vec):
                    screens.append((alpha_k, +Dc_k, 'y4'))
                    screens.append((alpha_k, -Dc_k, 'x4'))
                # Parasitic δc_40 from anisotropy cancels:
                # y⁴ contributes +Dc_k·cos⁴α, x⁴ contributes -Dc_k·cos⁴α

        # Degree-6 anisotropy
        if seidel_order >= 6 and cross_coeffs_diff is not None:
            Dc_42 = cross_coeffs_diff.get((4, 2), 0.0)
            Dc_24 = cross_coeffs_diff.get((2, 4), 0.0)
            Dc_06 = cross_coeffs_diff.get((0, 6), 0.0)
            has_aniso_6 = (abs(Dc_42) > 1e-20 or abs(Dc_24) > 1e-20)
            if has_aniso_6:
                # Same 2-screen approach as isotropic r⁶
                alphas_a6 = [gouy_catseye / 6.0, gouy_catseye / 3.0]
                M_a6 = np.zeros((2, 2))
                for row, (factor, n2) in enumerate([
                    (3.0, 1), (3.0, 2)]):
                    for col, alpha_k in enumerate(alphas_a6):
                        ca2 = np.cos(alpha_k)**2
                        sa2 = np.sin(alpha_k)**2
                        M_a6[row, col] = factor * ca2**(3 - n2) * sa2**n2
                rhs_a6 = np.array([Dc_42 / s**2, Dc_24 / s**4])
                cond_a6 = np.linalg.cond(M_a6)
                if cond_a6 < 1e12:
                    Dc6_vec = np.linalg.solve(M_a6, rhs_a6)
                    x6_ev_max = _x6_eigenvalue_max(N_max, w_S1)
                    max_a6_phase = max(abs(k0 * Dc6_k * x6_ev_max)
                                       for Dc6_k in Dc6_vec)
                    if max_a6_phase <= 1.0:
                        for alpha_k, Dc6_k in zip(alphas_a6, Dc6_vec):
                            screens.append((alpha_k, +Dc6_k, 'y6'))
                            screens.append((alpha_k, -Dc6_k, 'x6'))

    # --- Build operator matrices for each screen type ---
    if r4_2d is None:
        r4_2d = build_r4_operator_2d(N_max, w_S1)

    # Eigendecompose each operator type used (once each)
    eig_cache = {}
    op_types_used = set(t for _, _, t in screens)

    if 'r4' in op_types_used:
        eigvals_r4, U_r4 = np.linalg.eigh(r4_2d)
        eig_cache['r4'] = (eigvals_r4, U_r4)

    if 'y4' in op_types_used:
        y4_2d = build_y4_operator_2d(N_max, w_S1)
        eigvals_y4, U_y4 = np.linalg.eigh(y4_2d)
        eig_cache['y4'] = (eigvals_y4, U_y4)

    if 'x4' in op_types_used:
        x4_2d = build_x4_operator_2d(N_max, w_S1)
        eigvals_x4, U_x4 = np.linalg.eigh(x4_2d)
        eig_cache['x4'] = (eigvals_x4, U_x4)

    if 'r6' in op_types_used:
        r6_2d = build_r6_operator_2d(N_max, w_S1)
        eigvals_r6, U_r6 = np.linalg.eigh(r6_2d)
        eig_cache['r6'] = (eigvals_r6, U_r6)

    if 'y6' in op_types_used:
        y6_2d = build_y6_operator_2d(N_max, w_S1)
        eigvals_y6, U_y6 = np.linalg.eigh(y6_2d)
        eig_cache['y6'] = (eigvals_y6, U_y6)

    if 'x6' in op_types_used:
        x6_2d = build_x6_operator_2d(N_max, w_S1)
        eigvals_x6, U_x6 = np.linalg.eigh(x6_2d)
        eig_cache['x6'] = (eigvals_x6, U_x6)

    def _screen_matrix(a_k, op_type):
        ev, U = eig_cache[op_type]
        phase = k0 * a_k * ev
        # Clamp phase to [-π, π] per eigenvalue.  Polynomial screens
        # (r^6 especially) have eigenvalues that grow faster than the
        # physical aberration beyond the ~3w fitting region.  Clamping
        # prevents unphysical phase accumulation on high-order modes
        # while leaving physically relevant modes unaffected (r^4 max
        # phase is typically ~0.03 rad).  Unitarity is preserved.
        phase = np.clip(phase, -np.pi, np.pi)
        return U @ (np.exp(1j * phase)[:, None] * U.T)

    # --- Sort screens by Gouy angle and compose ---
    screens_sorted = sorted(screens, key=lambda x: x[0])

    prev_alpha = 0.0
    catseye_op = None
    for alpha_k, a_k, op_type in screens_sorted:
        ph = _frft_phases(N_max, alpha_k - prev_alpha)
        if catseye_op is None:
            catseye_op = _screen_matrix(a_k, op_type) * ph[None, :]
        else:
            catseye_op = (_screen_matrix(a_k, op_type)
                          @ (ph[:, None] * catseye_op))
        prev_alpha = alpha_k

    # Final FrFT from last screen to end
    ph_final = _frft_phases(N_max, gouy_catseye - prev_alpha)
    catseye_op = ph_final[:, None] * catseye_op

    return catseye_op, delta_c40, delta_c60, deg6_skipped


def build_exact_catseye_operator(N_max, wl, geometry,
                                  r0_quartic=None, apod_coeff=None,
                                  r0_apod=None,
                                  precomputed_BW=None,
                                  precomputed_x_grid=None,
                                  verbose=True,
                                  _return_grid=False):
    """Build exact catseye operator with thick-lens coordinate remapping.

    Replaces ``S1_op @ S1_op`` (the clip+aberration at both S1 passes)
    with a single matrix that includes:
    - coordinate remapping from thick-lens lateral displacement
    - aperture clipping at both S1 passes
    - the **aberration** phase (quartic + higher) from the ray-traced OPL

    The paraxial quadratic OPL (catseye defocus) is subtracted because it
    corresponds to the Gouy phase rotation, which is a mode-space diagonal
    and NOT a position-space phase screen.  The catseye Gouy phase (ph_cat)
    must be applied separately in the round trip.

    The matrix element is:

        C_nm = Σ_j w_j · ψ_n(x'_j, y'_j) · clip_out · √J
               · exp(ik·ΔOPL_aberr) · f_surface · ψ_m(x_j, y_j)

    where ΔOPL_aberr = ΔOPL_full - c₂·r² is the aberration-only OPL.

    Parameters:
        N_max: modes per axis (total N_2d = N_max²)
        wl: wavelength (mm)
        geometry: dict from hg2d_telescope_geometry() with keys:
            'catseye_lens_params', 'd_short', 'c2_catseye',
            'aperture_radius', 'w_S1', 'delta_S1'
        r0_quartic: quartic phase reference radius (mm), or None
        apod_coeff: apodization coefficient, or None
        r0_apod: apodization scale radius (mm)
        precomputed_BW: (N_2d, n_quad²) basis from precompute_basis_2d()
        precomputed_x_grid: (n_quad,) grid from precompute_basis_2d()
        verbose: print diagnostics

    Returns:
        C_exact: (N_2d, N_2d) complex matrix
    """
    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    delta_x = geometry.get('delta_S1', 0.0)
    k0 = 2.0 * np.pi / wl
    N_2d = N_max * N_max

    # --- Quadrature grid ---
    if precomputed_BW is not None and precomputed_x_grid is not None:
        x_grid = precomputed_x_grid
        BW = precomputed_BW
    else:
        BW, x_grid = precompute_basis_2d(N_max, w_S1)
    n_quad = len(x_grid)
    dx = x_grid[1] - x_grid[0]

    # --- Ray-trace catseye round-trip tables (1D radial) ---
    tables = cfl.catseye_round_trip_tables(geometry)
    interp_r_out = tables['interp_r_out']
    interp_opl = tables['interp_opl']
    interp_jac = tables['interp_jacobian']
    opl_on_axis = tables['opl_on_axis']

    # --- Clamp effective aperture from 1D tables (before 2D interp) ---
    # Near TIR, cubic interpolation of r_out and OPL produces garbage.
    # Compute the safe radius from the 1D tables: min of TIR onset and
    # aberration-phase limit.  The paraxial quadratic c2 must be known
    # first (same formula used later for the 2D dOPL subtraction).
    d_short = geometry['d_short']
    M_cat_half = cfl.mat_free(d_short) @ cfl.M_fwd_lens
    c2_paraxial = M_cat_half[0, 0] * M_cat_half[1, 0]

    r_tir = tables.get('r_tir', np.inf)
    r_tab = tables['r_in']
    opl_tab = tables['opl']
    aberr_limit = 2.0 * np.pi * N_max  # basis Nyquist phase limit
    dOPL_1d = (opl_tab - opl_on_axis) - c2_paraxial * r_tab**2
    aberr_phase_1d = np.abs(k0 * dOPL_1d)
    aberr_exceed = np.where(aberr_phase_1d > aberr_limit)[0]
    r_aberr = float(r_tab[aberr_exceed[0]]) if len(aberr_exceed) > 0 else np.inf

    ap_safe = min(ap, r_tir, r_aberr)
    if ap_safe < ap:
        if verbose:
            reasons = []
            if r_tir < ap:
                reasons.append(f"TIR at {r_tir:.3f}")
            if r_aberr < ap:
                reasons.append(f"aberr > {aberr_limit:.0f} rad at {r_aberr:.3f}")
            print(f"  Exact catseye: aperture clamped {ap:.3f} → "
                  f"{ap_safe:.3f} mm ({', '.join(reasons)})")
        ap = ap_safe

    if verbose:
        r_in_tab = tables['r_in']
        r_out_tab = tables['r_out']
        jac_tab = tables['jacobian']
        delta_r = r_out_tab + r_in_tab  # for retro, r_out ≈ -r_in
        mask = r_in_tab <= ap
        # Paraxial magnification from small-r ray trace
        A_cat = r_out_tab[2] / r_in_tab[2] if r_in_tab[2] > 0 else -1.0
        # TIR onset: first radius where Jacobian drops to zero
        tir_idx = np.where(jac_tab == 0.0)[0]
        r_tir = r_in_tab[tir_idx[0]] if len(tir_idx) > 0 else np.inf
        if np.any(mask):
            max_remap = np.max(np.abs(delta_r[mask]))
            at_w = np.abs(delta_r[np.argmin(np.abs(r_in_tab - w_S1))])
            print(f"  Exact catseye: A_cat = {A_cat:.6f}  "
                  f"(paraxial magnification)")
            print(f"  Exact catseye: max |δr| within aperture = "
                  f"{max_remap:.6f} mm")
            print(f"  Exact catseye: |δr| at w_S1 = {at_w:.6f} mm "
                  f"(δr/w = {at_w/w_S1:.4f})")
            if np.isfinite(r_tir):
                print(f"  Exact catseye: TIR onset at r = {r_tir:.3f} mm "
                      f"(r/w = {r_tir/w_S1:.2f})")
            else:
                print(f"  Exact catseye: no TIR within aperture")

    # --- 2D grid: absolute coordinates (lens-centered) ---
    X, Y = np.meshgrid(x_grid, x_grid, indexing='ij')
    X_abs = X + delta_x  # shift to lens-centered
    R_abs = np.sqrt(X_abs**2 + Y**2)

    # Input aperture clip
    clip_in = (R_abs <= ap).astype(float)

    # --- Interpolate 1D tables to 2D grid ---
    # R_out_signed keeps the sign: for a retroreflector r_out ≈ -r_in,
    # so the negative sign flips coordinates across the optical axis.
    R_abs_flat = R_abs.ravel()
    R_out_signed = interp_r_out(R_abs_flat).reshape(R_abs.shape)
    OPL_2d = interp_opl(R_abs_flat).reshape(R_abs.shape)
    J_2d = interp_jac(R_abs_flat).reshape(R_abs.shape)

    # Guard against ray-trace overflow AND TIR: treat as clipped.
    # Beyond TIR onset, the ray tracer sets J=0 but cubic interpolation
    # produces huge r_out and OPL values that corrupt the operator.
    bad = (~np.isfinite(R_out_signed) | ~np.isfinite(OPL_2d)
           | ~np.isfinite(J_2d) | (np.abs(J_2d) < 1e-6))
    if np.any(bad):
        R_out_signed = np.where(bad, 0.0, R_out_signed)
        OPL_2d = np.where(bad, opl_on_axis, OPL_2d)
        J_2d = np.where(bad, 0.0, J_2d)
        clip_in = clip_in * (~bad).astype(float)
        if verbose:
            n_bad = np.count_nonzero(bad)
            n_tir = np.count_nonzero(bad & np.isfinite(J_2d))
            print(f"  Exact catseye: {n_bad} points clipped "
                  f"({n_tir} TIR, {n_bad - n_tir} overflow)")

    R_out_mag = np.abs(R_out_signed)

    # Output aperture clip (uses magnitude of actual output radius)
    clip_out = (R_out_mag <= ap).astype(float)

    # --- Remapped coordinates (lens-centered, signed) ---
    # Signed R_out: negative sign inverts cos(phi), sin(phi), giving the
    # axis-crossing that defines retroreflection.
    phi = np.arctan2(Y, X_abs)
    X_out_abs = R_out_signed * np.cos(phi)
    Y_out_abs = R_out_signed * np.sin(phi)

    # Convert back to beam-centered coordinates
    X_out = X_out_abs - delta_x
    Y_out = Y_out_abs

    # --- Phase from round-trip OPL (paraxial quadratic subtracted) ---
    # The full dOPL = OPL(r) - OPL(0) has a quadratic component c₂·r²
    # from the catseye defocus (eps ≠ 0).  This paraxial quadratic is a
    # Gouy rotation (mode-space diagonal), NOT a position-space phase
    # screen — it's already captured by ph_cat in the round trip.
    #
    # Higher-order terms (c₄·r⁴, ...) are eps-dependent aberrations:
    # position-dependent defocus from spherical aberration changing with
    # eps.  These ARE real position-space phase corrections and must be
    # kept.  We compute c₂ from the catseye half-trip ABCD (exact in
    # the paraxial limit) and subtract only that.
    dOPL_full = OPL_2d - opl_on_axis

    # Subtract paraxial quadratic in BEAM-centered coordinates.
    # The FrFT Gouy rotation acts as c2*(x^2+y^2) in beam coords.
    # Using R_abs^2 (lens-centered) would introduce a spurious tilt
    # 2*c2*delta_x*X when the beam is displaced.
    R_beam_sq = X**2 + Y**2  # beam-centered
    dOPL = dOPL_full - c2_paraxial * R_beam_sq
    phase = np.exp(1j * k0 * dOPL)

    if verbose:
        print(f"  Exact catseye: paraxial c₂ = {c2_paraxial:.4e} mm/mm² "
              f"(k·c₂·w² = {k0*c2_paraxial*w_S1**2:.4f} rad, subtracted)")
        dOPL_at_w = dOPL.ravel()[np.argmin(np.abs(R_abs.ravel() - w_S1))]
        print(f"  Exact catseye: |k·dOPL_aberr| at w_S1 = "
              f"{abs(k0 * dOPL_at_w):.4f} rad")
        max_dOPL_val = np.max(np.abs(dOPL[clip_in > 0])) if np.any(clip_in > 0) else 0
        print(f"  Exact catseye: max |k·dOPL_aberr| in aperture = "
              f"{k0 * max_dOPL_val:.4f} rad")

    # --- Surface effects (quartic phase, apodization) at both S1 passes ---
    f_surface_in = np.ones_like(R_abs)
    f_surface_out = np.ones_like(R_out_mag)

    if r0_quartic is not None:
        f_surface_in *= np.exp(1j * 2.0 * np.pi * (R_abs / r0_quartic)**4)
        f_surface_out *= np.exp(1j * 2.0 * np.pi * (R_out_mag / r0_quartic)**4)

    if apod_coeff is not None and r0_apod is not None:
        P_in = np.maximum(0.0, 1.0 - apod_coeff * (R_abs / r0_apod)**4)
        P_out = np.maximum(0.0, 1.0 - apod_coeff * (R_out_mag / r0_apod)**4)
        f_surface_in *= np.sqrt(P_in)
        f_surface_out *= np.sqrt(P_out)

    # --- Jacobian: sqrt(|r_out/r * dr_out/dr|) for 2D ---
    # For 2D rotationally symmetric mapping: J_2D = (r_out/r) * (dr_out/dr)
    # At r=0: both factors → some limit. Use 1D Jacobian directly as dr_out/dr,
    # and r_out/r as the azimuthal stretch factor.  Use magnitudes for both.
    r_ratio = np.ones_like(R_abs)
    nonzero = R_abs > 1e-12
    r_ratio[nonzero] = R_out_mag[nonzero] / R_abs[nonzero]
    sqrt_J = np.sqrt(np.abs(r_ratio * J_2d))

    # --- Combined function on quad grid ---
    combined = (clip_in * clip_out * phase * sqrt_J
                * f_surface_in * f_surface_out)
    combined_flat = combined.ravel()

    # --- Build remapped basis BW_remap ---
    X_out_flat = X_out.ravel()
    Y_out_flat = Y_out.ravel()

    psi_x_remap = _build_hg_modes_1d(N_max, w_S1, X_out_flat)
    psi_y_remap = _build_hg_modes_1d(N_max, w_S1, Y_out_flat)

    # Quadrature weights (same as in precompute_basis_2d)
    wx = np.ones(n_quad) * dx
    wx[0] = wx[-1] = 0.5 * dx
    w_2d = np.outer(wx, wx).ravel()
    sqrt_w = np.sqrt(w_2d)

    BW_remap = np.zeros((N_2d, n_quad * n_quad))
    for nx in range(N_max):
        for ny in range(N_max):
            BW_remap[nx * N_max + ny, :] = (
                psi_x_remap[nx] * psi_y_remap[ny] * sqrt_w)

    # --- Assemble exact catseye operator ---
    # C_exact = (BW_remap * combined_flat) @ BW.T
    C_exact = (BW_remap * combined_flat) @ BW.T

    if verbose:
        sv = np.linalg.svd(C_exact, compute_uv=False)
        print(f"  Exact catseye: max singular value = {sv[0]:.6f}")
        print(f"  Exact catseye: min singular value = {sv[-1]:.6f}")

    if _return_grid:
        # Return intermediate grid products for reuse by vector operator
        combined_no_surface = clip_in * clip_out * phase * sqrt_J
        grid_data = {
            'BW': BW, 'BW_remap': BW_remap,
            'combined_no_surface': combined_no_surface,
            'R_abs': R_abs, 'X_abs': X_abs, 'Y': Y,
            'R_out_mag': R_out_mag,
            'tables': tables, 'ap': ap,
        }
        return C_exact, grid_data

    return C_exact


def build_exact_catseye_operator_2d(N_max, wl, geometry,
                                     precomputed_BW=None,
                                     precomputed_x_grid=None,
                                     verbose=False):
    """Exact catseye operator from a FULL 2D round-trip ray trace at the
    mode's carrier tilt (theta_S1), replacing the theta=0 radial tables.

    Motivation (Aug 2026 brute-force audit): for displaced modes the
    tilted round trip carries even-aberration residuals beyond the
    theta=0 tables + separable degree-<=6 Weyl polynomials; the missing
    loss is ~3x at delta_micro=2mm and ~8x at 3mm (grid-converged
    position-space eigensolve).  This builder traces every quadrature
    point through the true tilted round trip (3D skew rays, both passes,
    no mirror-symmetry shortcut), so the carrier-tilt physics enters the
    operator directly.  The Weyl cross terms remain complementary: they
    encode the dependence on ray angle AROUND the carrier.

    Conventions match build_exact_catseye_operator: beam-centered
    quadrature; displacement delta_S1 and tilt theta_S1 on the modal x
    axis; output coordinates referenced to the traced axis ray; piston +
    linear terms and the isotropic paraxial quadratic c2*(x^2+y^2)
    (beam-centered) subtracted — paraxial defocus stays a Gouy rotation.
    The paraxial c2 is computed from geometry['catseye_lens_params']
    (no module-global reads).
    """
    from scipy.ndimage import binary_dilation

    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    delta_x = geometry.get('delta_S1', 0.0)
    theta_c = geometry.get('theta_S1', 0.0)
    d_short = geometry['d_short']
    c2_cat = geometry.get('c2_catseye', 0.0)
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    k0 = 2.0 * np.pi / wl
    N_2d = N_max * N_max

    if precomputed_BW is not None and precomputed_x_grid is not None:
        x_grid = precomputed_x_grid
        BW = precomputed_BW
    else:
        BW, x_grid = precompute_basis_2d(N_max, w_S1)
    n_quad = len(x_grid)
    dx = x_grid[1] - x_grid[0]

    # Beam-frame grid; modal x (displacement/tilt axis) maps to the
    # tracer's Y axis (tilt direction), modal y to tracer X.
    Xb, Yb = np.meshgrid(x_grid, x_grid, indexing='ij')
    tr_Y = Xb + delta_x          # lens frame, tilt axis
    tr_X = Yb
    opl, xo_t, yo_t, ok = cfl.trace_catseye_round_trip_2d(
        tr_X, tr_Y, theta_c, d_short, c2_cat, ng, ct_val, c1, kappa1,
        coeffs1)

    # axis-ray reference (output axis position and OPL piston)
    opl_ax, xo_ax, yo_ax, ok_ax = cfl.trace_catseye_round_trip_2d(
        np.array([[0.0]]), np.array([[delta_x]]), theta_c, d_short,
        c2_cat, ng, ct_val, c1, kappa1, coeffs1)
    if not ok_ax[0, 0]:
        raise RuntimeError("catseye 2D trace: axis ray failed")
    X_out = yo_t - yo_ax[0, 0]   # beam frame, modal x
    Y_out = xo_t - xo_ax[0, 0]   # modal y

    # apertures (input and output, lens frame)
    R_in_abs = np.sqrt(tr_X**2 + tr_Y**2)
    R_out_abs = np.sqrt(xo_t**2 + yo_t**2)
    clip = ok & (R_in_abs <= ap) & (R_out_abs <= ap)

    # paraxial c2 from geometry lens params (round-trip = A_h*C_h)
    M_half = (cfl.mat_free(d_short)
              @ cfl.thick_lens_abcd(ng, 1.0 / c1,
                                    (1.0 / c2_cat) if abs(c2_cat) > 1e-15
                                    else 1e30, ct_val))
    c2_paraxial = M_half[0, 0] * M_half[1, 0]

    # dOPL: subtract piston + Gaussian-weighted linear + the FITTED
    # isotropic quadratic.  In a fixed modal basis a residual quadratic
    # cannot be absorbed by mode reshaping (unlike the physical cavity /
    # position-space solver, where it renormalizes q with negligible
    # ladder shift), so the traced quadratic must be removed exactly;
    # the difference (chi_fit - c2_paraxial) is reported for Gouy
    # bookkeeping diagnostics.
    dOPL = opl - opl_ax[0, 0]
    wgt = np.exp(-2.0 * (Xb**2 + Yb**2) / w_S1**2) * clip
    sw = np.sqrt(wgt.ravel())
    Bm = np.stack([np.ones_like(Xb).ravel(), Xb.ravel(), Yb.ravel(),
                   (Xb**2 + Yb**2).ravel()], axis=1)
    cc_lin, *_ = np.linalg.lstsq(Bm * sw[:, None], dOPL.ravel() * sw,
                                 rcond=None)
    dOPL = dOPL - (Bm @ cc_lin).reshape(dOPL.shape)
    chi_res = cc_lin[3] - c2_paraxial

    # phase-limit clamp (basis Nyquist), replaces the 1D r_aberr clamp
    over = np.abs(k0 * dOPL) > 2.0 * np.pi * N_max
    clip = clip & ~over

    # 2D Jacobian via grid gradients, guarded one cell away from any
    # invalid point (interpolation across TIR poisons gradients — the
    # F1 lesson from the ray-trace review)
    bad = ~clip
    bad_dil = binary_dilation(bad, iterations=1)
    dXo_dx = np.gradient(X_out, dx, axis=0)
    dXo_dy = np.gradient(X_out, dx, axis=1)
    dYo_dx = np.gradient(Y_out, dx, axis=0)
    dYo_dy = np.gradient(Y_out, dx, axis=1)
    J2 = np.abs(dXo_dx * dYo_dy - dXo_dy * dYo_dx)
    J2 = np.where(bad_dil, 0.0, J2)
    sqrt_J = np.sqrt(J2)

    combined = (clip.astype(float) * np.exp(1j * k0 * dOPL) * sqrt_J)
    combined_flat = combined.ravel()

    if verbose:
        n_clip = int(np.count_nonzero(~clip))
        tilt_res = np.sqrt(cc_lin[1]**2 + cc_lin[2]**2)
        print(f"  Exact catseye 2D: theta_c = {theta_c*1e3:+.3f} mrad, "
              f"delta = {delta_x*1e3:+.1f} um")
        print(f"  Exact catseye 2D: residual axis tilt = "
              f"{tilt_res:.2e} mm/mm (subtracted); {n_clip} pts clipped")
        print(f"  Exact catseye 2D: fitted quad = {cc_lin[3]:.3e} "
              f"(ABCD c2 = {c2_paraxial:.3e}, residual chi = "
              f"{chi_res:.3e} /mm)")
        in_ap = wgt > 1e-6
        if np.any(in_ap):
            print(f"  Exact catseye 2D: max |k dOPL| (weighted region) = "
                  f"{np.max(np.abs(k0*dOPL[in_ap])):.3f} rad")

    psi_x_remap = _build_hg_modes_1d(N_max, w_S1, X_out.ravel())
    psi_y_remap = _build_hg_modes_1d(N_max, w_S1, Y_out.ravel())
    wx = np.ones(n_quad) * dx
    wx[0] = wx[-1] = 0.5 * dx
    w_2d = np.outer(wx, wx).ravel()
    sqrt_w = np.sqrt(w_2d)
    BW_remap = np.zeros((N_2d, n_quad * n_quad))
    for nx in range(N_max):
        for ny in range(N_max):
            BW_remap[nx * N_max + ny, :] = (
                psi_x_remap[nx] * psi_y_remap[ny] * sqrt_w)

    C_exact = (BW_remap * combined_flat) @ BW.T

    if verbose:
        sv = np.linalg.svd(C_exact, compute_uv=False)
        print(f"  Exact catseye 2D: max singular value = {sv[0]:.6f}")

    return C_exact


def build_wave_catseye_operator(N_max, wl, geometry, N_M1=48,
                                 n_quad_S1=480, n_u=512, half_u=0.060,
                                 return_B=False,
                                 verbose=False):
    """Wave-composed catseye operator C = B^T B through the M1 plane.

    The brute-force auditor's structure (one-way eikonal at the carrier
    tilt + Debye focal transform + reciprocity transpose) projected into
    modal bases.  B maps the S1 HG basis (N_max, w_S1) to an M1 HG basis
    chosen WIDE (waist w_b ~ sqrt(extent x w_M1)) so that N_M1 modes
    span both the aberrated-spot far tails (extent ~ half_u) and the
    diffraction-limited speckle (~ w_M1).  The backward pass is B^T
    exactly (reciprocity: same paths and OPLs), so the screen and
    aperture apply on both passes automatically.

    Captures the wave-optical displaced-mode loss channel that
    delta-kernel catseye operators (1D tables or 2D tilted trace) cannot
    represent: the one-way aberration blurs the M1 focus and smears the
    retro mapping (Aug 2026 brute-force finding).
    """
    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    delta_x = geometry.get('delta_S1', 0.0)
    theta_c = geometry.get('theta_S1', 0.0)
    d_short = geometry['d_short']
    c2_cat = geometry.get('c2_catseye', 0.0)
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    k0 = 2.0 * np.pi / wl
    N_2d = N_max * N_max

    M_half = (cfl.mat_free(d_short)
              @ cfl.thick_lens_abcd(ng, 1.0 / c1,
                                    (1.0 / c2_cat) if abs(c2_cat) > 1e-15
                                    else 1e30, ct_val))
    f_eff = -1.0 / M_half[1, 0]
    w_M1 = wl * f_eff / (np.pi * w_S1)
    # wide intermediate basis: extent pinned INSIDE the u-window so the
    # high modes stay orthonormal under the grid quadrature
    w_b = 0.9 * half_u / np.sqrt(2.0 * (N_M1 + 1))

    hw = w_S1 * np.sqrt(2.0 * (N_max + 1))
    x1 = np.linspace(-hw, hw, n_quad_S1)
    dx1 = x1[1] - x1[0]
    # Debye sampling guard: phase step of the kernel at |u|=half_u
    if (k0 / f_eff) * half_u * dx1 > np.pi:
        raise ValueError("wave catseye: S1 grid too coarse for half_u")
    Xb, Yb = np.meshgrid(x1, x1, indexing='ij')
    psi_S1 = _build_hg_modes_1d(N_max, w_S1, x1)

    opl, xm, ym, ok = cfl.trace_catseye_half_2d(
        Yb, Xb + delta_x, theta_c, d_short, c2_cat, ng, ct_val, c1,
        kappa1, coeffs1)
    opl_ax, xm_ax, ym_ax, ok_ax = cfl.trace_catseye_half_2d(
        np.array([[0.0]]), np.array([[delta_x]]), theta_c, d_short,
        c2_cat, ng, ct_val, c1, kappa1, coeffs1)
    if not ok_ax[0, 0]:
        raise RuntimeError("wave catseye: axis ray failed")

    R_in_abs = np.sqrt((Xb + delta_x)**2 + Yb**2)
    clip = ok & (R_in_abs <= ap)
    W_all = opl - opl_ax[0, 0]
    phi_corr = 0.0
    S = clip * np.exp(1j * k0 * (W_all + phi_corr))

    u = np.linspace(-half_u, half_u, n_u)
    du = u[1] - u[0]
    phi_M1 = _build_hg_modes_1d(N_M1, w_b, u)
    wu = np.ones(n_u) * du
    wu[0] = wu[-1] = 0.5 * du
    PhiW = phi_M1 * wu[None, :]                     # (N_M1, n_u)
    norm = dx1 * np.sqrt(k0 / (2.0 * np.pi * f_eff))
    Dx = norm * np.exp(-1j * (k0 / f_eff) * np.outer(u, x1))
    PD = PhiW @ Dx                                  # (N_M1, n_quad)

    # B[(px,py),(qx,qy)] = [PD @ (S*psi_qx(x)) along x]  paired with
    #                      [PD @ psi_qy(y) along y]
    # E(px,py) = A_qx[px,:] . C_qy[py,:]^T with
    #   A_qx = PD @ (S * psi_qx[:,None])   (N_M1, n_quad_y)
    #   C_qy row uses (PD * psi_qy[None,:])
    def _assemble(S_fn):
        B = np.zeros((N_M1 * N_M1, N_2d), dtype=complex)
        Cq = [PD * psi_S1[qy][None, :] for qy in range(N_max)]
        for qx in range(N_max):
            A_qx = PD @ (S_fn * psi_S1[qx][:, None])
            for qy in range(N_max):
                B[:, qx * N_max + qy] = (A_qx @ Cq[qy].T).ravel()
        return B

    B = _assemble(S)
    C_raw = B.T @ B

    # Control normalization (operator form of the brute-force floor
    # correction): an aberration-free control with IDENTICAL grids and
    # kernels carries the same numerical quadrature error; C0^{-1}
    # removes it common-mode, and the ideal content it replaces is the
    # pure parity Pi (paraxial defocus lives in the ABCD/Gouy
    # bookkeeping, matching the exact-operator convention).
    dO = opl - opl_ax[0, 0]
    wgt = (np.exp(-2.0 * (Xb**2 + Yb**2) / w_S1**2) * ok)
    sw = np.sqrt(wgt.ravel())
    Bm = np.stack([np.ones_like(Xb).ravel(), Xb.ravel(), Yb.ravel(),
                   (Xb**2 + Yb**2).ravel()], axis=1)
    cc, *_ = np.linalg.lstsq(Bm * sw[:, None], dO.ravel() * sw,
                             rcond=None)
    OPL_ctrl = (Bm @ cc).reshape(dO.shape)
    S_ctrl = ok * np.exp(1j * k0 * (OPL_ctrl + phi_corr))
    B0 = _assemble(S_ctrl)
    C0 = B0.T @ B0

    if return_B:
        # one-way transit operators (S1 basis -> M1-plane basis) for
        # composing non-catseye topologies; B0 is the matched
        # aberration-free control transit.
        return B, B0, dict(w_b=w_b, N_M1=N_M1, u_half=half_u, n_u=n_u,
                           w_M1=w_M1, f_eff=f_eff)

    if verbose:
        print(f"  Wave catseye: theta_c={theta_c*1e3:+.3f} mrad, "
              f"N_M1={N_M1}, w_b={w_b*1e3:.2f} um, half_u="
              f"{half_u*1e3:.0f} um")

    # Floor correction is done at the EIGENVALUE level (brute-force
    # recipe): solve the round trip with C_raw and with the matched
    # aberration-free control C0, and take |lam_phys|/|lam_ctrl|.
    # Operator-level inversion of C0 is ill-conditioned (high modes
    # leak past the M1 representation).
    return C_raw, C0


def build_parity_catseye_operator(N_max, wl, geometry,
                                   r0_quartic=None, apod_coeff=None,
                                   r0_apod=None,
                                   precomputed_BW=None,
                                   precomputed_x_grid=None,
                                     include_correction=False,
                                     verbose=True):
    """Build catseye operator via parity expansion (approximate).

    The catseye retroreflector maps x → x' ≈ -x (parity flip) with a small
    coordinate deviation δr(r).  Instead of evaluating HG modes at remapped
    coordinates (expensive BW_remap), we Taylor-expand around x' = -x:

        ψ_n(x') ≈ (-1)^n [ψ_n(x) + x·δM·ψ_n'(x) + ...]

    The leading term uses the standard basis with a parity sign.  The first
    correction uses the derivative basis D@BW (tridiagonal, nearly free).

    Parameters:
        N_max: modes per axis
        wl: wavelength (mm)
        geometry: dict with keys from hg_cavity_geometry() including
            'catseye_lens_params', 'd_short', 'c2_catseye',
            'aperture_radius', 'w_S1', 'delta_S1', 'eps'
        r0_quartic: quartic surface phase radius (mm), or None
        apod_coeff: apodization coefficient, or None
        r0_apod: apodization scale radius (mm)
        precomputed_BW: (N_2d, n_quad²) basis from precompute_basis_2d()
        precomputed_x_grid: (n_quad,) grid
        include_correction: if True, include first-order remapping correction
        verbose: print diagnostics

    Returns:
        C_vv: (N_2d, N_2d) complex catseye coupling matrix
    """
    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    delta_x = geometry.get('delta_S1', 0.0)
    k0 = 2.0 * np.pi / wl
    N_2d = N_max * N_max

    # --- Quadrature grid (standard, reusable) ---
    if precomputed_BW is not None and precomputed_x_grid is not None:
        x_grid = precomputed_x_grid
        BW = precomputed_BW
    else:
        BW, x_grid = precompute_basis_2d(N_max, w_S1)
    n_quad = len(x_grid)

    # --- Ray-trace catseye round-trip tables (1D radial) ---
    tables = cfl.catseye_round_trip_tables(geometry)
    interp_r_out = tables['interp_r_out']
    interp_opl = tables['interp_opl']
    interp_jac = tables['interp_jacobian']
    opl_on_axis = tables['opl_on_axis']

    # --- 2D grid: absolute coordinates ---
    X, Y = np.meshgrid(x_grid, x_grid, indexing='ij')
    X_abs = X + delta_x
    R_abs = np.sqrt(X_abs**2 + Y**2)
    R_abs_flat = R_abs.ravel()

    # --- Interpolate 1D tables to 2D grid ---
    R_out_signed = interp_r_out(R_abs_flat).reshape(R_abs.shape)
    R_out_mag = np.abs(R_out_signed)
    OPL_2d = interp_opl(R_abs_flat).reshape(R_abs.shape)
    J_1d = interp_jac(R_abs_flat).reshape(R_abs.shape)  # dr_out/dr_in

    # --- Aperture clipping ---
    clip_in = (R_abs <= ap).astype(float)
    clip_out = (R_out_mag <= ap).astype(float)

    # --- Aberration phase (paraxial quadratic subtracted) ---
    dOPL_full = OPL_2d - opl_on_axis

    # Paraxial quadratic c₂ from catseye half-trip ABCD
    d_short = geometry['d_short']
    M_cat_half = cfl.mat_free(d_short) @ cfl.M_fwd_lens
    c2_paraxial = M_cat_half[0, 0] * M_cat_half[1, 0]

    R_beam_sq = X**2 + Y**2  # beam-centered
    dOPL = dOPL_full - c2_paraxial * R_beam_sq
    phase = np.exp(1j * k0 * dOPL)

    # --- 2D Jacobian: (r_out/r) × (dr_out/dr) ---
    r_ratio = np.ones_like(R_abs)
    nonzero = R_abs > 1e-12
    r_ratio[nonzero] = R_out_mag[nonzero] / R_abs[nonzero]
    sqrt_J = np.sqrt(np.abs(r_ratio * J_1d))

    # --- Surface effects (quartic phase, apodization) ---
    f_surface = np.ones_like(R_abs)
    if r0_quartic is not None:
        f_surface *= np.exp(1j * 2.0 * np.pi * (R_abs / r0_quartic)**4)
        f_surface *= np.exp(1j * 2.0 * np.pi * (R_out_mag / r0_quartic)**4)
    if apod_coeff is not None and r0_apod is not None:
        P_in = np.maximum(0.0, 1.0 - apod_coeff * (R_abs / r0_apod)**4)
        P_out = np.maximum(0.0, 1.0 - apod_coeff * (R_out_mag / r0_apod)**4)
        f_surface *= np.sqrt(P_in * P_out)

    # --- Amplitude function A(x) on standard grid (NO sqrt_J) ---
    # The parity expansion is of Φ_m(x) = ψ_m(x'(x)) · √J(x).
    # At leading order (perfect retroreflection M=1, J=1): Φ_m = (-1)^m ψ_m.
    # The sqrt_J enters only in the first-order correction as (√J - 1).
    # Including sqrt_J in the leading term breaks passivity because
    # |A·√J| can exceed 1 where the mapping magnifies.
    A = clip_in * clip_out * phase * f_surface
    A_flat = A.ravel()

    # --- Parity sign matrix P = diag((-1)^(nx+ny)) ---
    parity = np.empty(N_2d)
    for nx in range(N_max):
        for ny in range(N_max):
            parity[nx * N_max + ny] = (-1.0) ** (nx + ny)

    # --- Leading term: C₀ = P × (BW * A) @ BW.T ---
    C0 = build_operator_from_basis(BW, A_flat)
    C_vv = parity[:, None] * C0  # row-wise multiply by parity

    if verbose:
        sv0 = np.linalg.svd(C_vv, compute_uv=False)
        print(f"  Parity C₀: max sv = {sv0[0]:.6f}, min sv = {sv0[-1]:.6f}")

    # --- First-order correction: coordinate deviation + Jacobian ---
    # Expanding Φ_m(x) = ψ_m(-x·M)·√J around M=1, J=1:
    #   δΦ_m = (-1)^m [x·δM·ψ'_m(x) + ψ_m(x)·(√J - 1)]
    # Both terms are O(δM) where δM = |r_out/r| - 1.
    if include_correction:
        delta_M = np.zeros_like(R_abs)
        delta_M[nonzero] = R_out_mag[nonzero] / R_abs[nonzero] - 1.0

        # --- Part 1: Jacobian correction (√J - 1) · A ---
        h = (sqrt_J - 1.0) * A
        C_jac = build_operator_from_basis(BW, h.ravel())

        # --- Part 2: Coordinate deviation  x·δM · A ---
        g_x = X_abs * delta_M * A
        g_y = Y * delta_M * A
        G_x = build_operator_from_basis(BW, g_x.ravel())
        G_y = build_operator_from_basis(BW, g_y.ravel())

        # Derivative operator D: ψ_n'(x) = (1/w)[√n ψ_{n-1} - √(n+1) ψ_{n+1}]
        C_coord = np.zeros((N_2d, N_2d), dtype=complex)
        inv_w = 1.0 / w_S1

        # D_x @ G_x contribution
        for nx in range(N_max):
            for ny in range(N_max):
                idx = nx * N_max + ny
                row = np.zeros(N_2d, dtype=complex)
                if nx > 0:
                    row += np.sqrt(nx) * G_x[(nx - 1) * N_max + ny, :]
                if nx < N_max - 1:
                    row -= np.sqrt(nx + 1.0) * G_x[(nx + 1) * N_max + ny, :]
                C_coord[idx, :] += inv_w * row

        # D_y @ G_y contribution
        for nx in range(N_max):
            for ny in range(N_max):
                idx = nx * N_max + ny
                row = np.zeros(N_2d, dtype=complex)
                if ny > 0:
                    row += np.sqrt(ny) * G_y[nx * N_max + (ny - 1), :]
                if ny < N_max - 1:
                    row -= np.sqrt(ny + 1.0) * G_y[nx * N_max + (ny + 1), :]
                C_coord[idx, :] += inv_w * row

        # Total first-order correction: coordinate + Jacobian
        # Sign: ψ_m(-x·M)·√J ≈ (-1)^m[ψ_m + x·δM·ψ'_m + (√J-1)·ψ_m]
        C1 = C_coord + C_jac
        C_vv += parity[:, None] * C1

        if verbose:
            max_coord = np.max(np.abs(C_coord))
            max_jac = np.max(np.abs(C_jac))
            max_lead = np.max(np.abs(C0))
            print(f"  Parity C₁ coord: max|C₁_coord|/max|C₀| = {max_coord/max_lead:.6f}")
            print(f"  Parity C₁ Jacobian: max|C₁_jac|/max|C₀| = {max_jac/max_lead:.6f}")

    if verbose:
        sv = np.linalg.svd(C_vv, compute_uv=False)
        print(f"  Parity total: max sv = {sv[0]:.6f}, min sv = {sv[-1]:.6f}")

    return C_vv


def build_vanvleck_catseye_operator(N_max, wl, geometry,
                                     n_theta=32, n_theta_fwd=48,
                                     mode_basis=False, verbose=True):
    """Build catseye operator via full Van Vleck (point eikonal) kernel.

    Composes forward and backward half-trip Van Vleck propagators at the
    M2 mirror plane.  The half-trip eikonal is the OPL along the classical
    ray connecting each S1 position to each M2 position, and the VV kernel
    composition naturally includes all angle-dependent aberrations.

    The composition integral over M2 is performed via a change of variables
    from input angle θ to M2 position y_M2, with the Jacobian |∂y_M2/∂θ|
    providing the correct Van Vleck amplitude weight.  In the paraxial
    limit |∂y_M2/∂θ| = B_h (constant), recovering the simplified VV.

    The scalar phase correction arg(Z₀) is applied per radius, capturing
    the angle-averaged eikonal correction.  Mode-mixing from angle-dependent
    aberrations should be computed via the Weyl operator (explicit Seidel
    corrections in mode space).

    Note on mode_basis option (kept for testing but NOT recommended):
    The θ-averaging approach fails because the VV kernel chirp
    (exp(ik·B_cat·θ²/2)) and mode shift (δr = B_cat·θ) are linked
    by the ABCD matrix.  HG modes self-reproduce under this Fresnel
    propagation (it IS the Gouy rotation).  Any θ-average introduces
    artificial mode-dependent losses (~1%/mode) that overwhelm the
    physical angle-dependent corrections (~0.01%/mode).

    Parameters:
        N_max: modes per axis (total N_2d = N_max²)
        wl: wavelength (mm)
        geometry: dict from hg_cavity_geometry() or hg2d_telescope_geometry()
        n_theta: backward-compat alias for n_theta_fwd
        n_theta_fwd: angle samples for VV M2 composition per r point
        mode_basis: if True, keep HG modes inside θ-integral (NOT recommended)
        verbose: print diagnostics

    Returns:
        C_vv: (N_2d, N_2d) complex catseye operator matrix
    """
    k0 = 2.0 * np.pi / wl
    w_S1 = geometry['w_S1']
    ap = geometry['aperture_radius']
    N_2d = N_max * N_max

    # Lens parameters
    ng, ct_val, c1, kappa1, coeffs1 = geometry['catseye_lens_params']
    d_short = geometry['d_short']
    c2 = geometry.get('c2_catseye', 0.0)

    # Half-trip ABCD for paraxial estimates
    M_cat_half = cfl.mat_free(d_short) @ cfl.M_fwd_lens
    A_h, B_h = M_cat_half[0, 0], M_cat_half[0, 1]

    # Beam size at M2
    q_M2 = geometry.get('q_M2', None)
    if q_M2 is not None:
        w_M2 = np.sqrt(abs(-wl / (np.pi * np.imag(1.0 / q_M2))))
    else:
        w_M2 = abs(A_h) * w_S1 + abs(B_h) * wl / (np.pi * w_S1)

    # Paraxial quadratic for subtraction (same as exact operator)
    c2_paraxial = M_cat_half[0, 0] * M_cat_half[1, 0]

    # Angular integration range
    delta_theta = 6.0 * w_M2 / abs(B_h)
    n_th = max(n_theta, n_theta_fwd)
    n_th |= 1  # odd → θ=0 on grid

    if verbose:
        print(f"\n  Van Vleck catseye (eikonal phase correction):")
        print(f"    w_S1 = {w_S1:.4f} mm, w_M2 = {w_M2*1e3:.4f} um")
        print(f"    A_half = {A_h:.6f}, B_half = {B_h:.4f} mm")
        print(f"    Δθ range: ±{delta_theta:.4e} rad, n_theta = {n_th}")

    # --- Step 1: Get θ=0 round-trip tables (base mapping) ---
    tables = cfl.catseye_round_trip_tables(geometry)
    interp_r_out = tables['interp_r_out']
    interp_opl_theta0 = tables['interp_opl']
    interp_jac = tables['interp_jacobian']
    opl_on_axis = tables['opl_on_axis']

    r_tab = tables['r_in']
    n_r_tab = len(r_tab)

    if verbose:
        r_out_tab = tables['r_out']
        A_cat = r_out_tab[2] / r_tab[2] if r_tab[2] > 0 else -1.0
        print(f"    A_cat = {A_cat:.6f} (paraxial magnification)")

    # --- Step 2: Forward half-trip trace at multiple angles ---
    theta_arr = np.linspace(-delta_theta, delta_theta, n_th)
    dth = theta_arr[1] - theta_arr[0] if n_th > 1 else 1.0

    R_grid, TH_grid = np.meshgrid(r_tab, theta_arr, indexing='ij')
    OPL_fwd, Y_M2, TH_M2 = cfl._trace_ray_half_trip_yt_vec(
        R_grid.ravel(), TH_grid.ravel(),
        ng, ct_val, c1, kappa1, coeffs1, d_short, c2,
        return_state=True)
    OPL_fwd = OPL_fwd.reshape(n_r_tab, n_th)
    Y_M2 = Y_M2.reshape(n_r_tab, n_th)
    TH_M2 = TH_M2.reshape(n_r_tab, n_th)

    # --- Step 3: Mirror reflection + backward half-trip ---
    Y_out_trace, _, OPL_bwd = cfl._trace_catseye_backward_yt_vec(
        Y_M2.ravel(), -TH_M2.ravel(),
        ng, ct_val, c1, kappa1, coeffs1, d_short, c2)
    Y_out_trace = Y_out_trace.reshape(n_r_tab, n_th)
    OPL_bwd = OPL_bwd.reshape(n_r_tab, n_th)

    # Total round-trip OPL
    OPL_RT = OPL_fwd + OPL_bwd

    # --- Step 4: VV amplitude weights (Jacobian of forward map) ---
    dy_M2_dtheta = np.gradient(Y_M2, theta_arr, axis=1)
    vv_weight = np.abs(dy_M2_dtheta)

    # --- Step 5: Coherent M2 composition → phase correction ---
    mid = n_th // 2
    dOPL_theta = OPL_RT - OPL_RT[:, mid:mid+1]
    kernel = np.exp(1j * k0 * dOPL_theta) * vv_weight

    Z0 = np.sum(kernel, axis=1) * dth
    phase_correction = np.angle(Z0) / k0  # mm OPL

    from scipy.interpolate import interp1d
    interp_phase_corr = interp1d(r_tab, phase_correction, kind='cubic',
                                   fill_value=0.0, bounds_error=False)

    if verbose:
        mask_ap = r_tab <= ap
        max_phase = np.max(np.abs(phase_correction[mask_ap]))
        print(f"    VV phase correction: max |ΔOPL| = "
              f"{max_phase:.2e} mm ({max_phase * k0:.4f} rad)")

    # --- Step 6: Build 2D HG operator (exact framework + VV phase) ---
    BW, x_grid = precompute_basis_2d(N_max, w_S1)
    n_quad = len(x_grid)
    dx = x_grid[1] - x_grid[0]

    X, Y = np.meshgrid(x_grid, x_grid, indexing='ij')
    delta_x = geometry.get('delta_S1', 0.0)
    X_abs = X + delta_x
    R_abs = np.sqrt(X_abs**2 + Y**2)

    clip_in = (R_abs <= ap).astype(float)

    R_abs_flat = R_abs.ravel()
    R_out_signed = interp_r_out(R_abs_flat).reshape(R_abs.shape)
    R_out_mag = np.abs(R_out_signed)
    OPL_2d_exact = interp_opl_theta0(R_abs_flat).reshape(R_abs.shape)
    J_2d = interp_jac(R_abs_flat).reshape(R_abs.shape)

    clip_out = (R_out_mag <= ap).astype(float)

    # Remapped coordinates (signed retroreflection)
    phi = np.arctan2(Y, X_abs)
    X_out = R_out_signed * np.cos(phi) - delta_x
    Y_out = R_out_signed * np.sin(phi)

    # Phase: θ=0 OPL + VV phase correction, minus paraxial quadratic
    dOPL_exact = OPL_2d_exact - opl_on_axis
    vv_phase_2d = interp_phase_corr(R_abs_flat).reshape(R_abs.shape)
    R_beam_sq = X**2 + Y**2  # beam-centered
    dOPL_total = dOPL_exact + vv_phase_2d - c2_paraxial * R_beam_sq
    phase = np.exp(1j * k0 * dOPL_total)

    # Jacobian
    r_ratio = np.ones_like(R_abs)
    nonzero = R_abs > 1e-12
    r_ratio[nonzero] = R_out_mag[nonzero] / R_abs[nonzero]
    sqrt_J = np.sqrt(np.abs(r_ratio * J_2d))

    combined = clip_in * clip_out * phase * sqrt_J
    combined_flat = combined.ravel()

    # Build remapped basis at θ=0 output positions
    psi_x_remap = _build_hg_modes_1d(N_max, w_S1, X_out.ravel())
    psi_y_remap = _build_hg_modes_1d(N_max, w_S1, Y_out.ravel())

    wx = np.ones(n_quad) * dx
    wx[0] = wx[-1] = 0.5 * dx
    sqrt_w = np.sqrt(np.outer(wx, wx).ravel())

    n_pts = n_quad * n_quad
    BW_remap = np.zeros((N_2d, n_pts))
    for nx in range(N_max):
        for ny in range(N_max):
            BW_remap[nx * N_max + ny, :] = (
                psi_x_remap[nx] * psi_y_remap[ny] * sqrt_w)

    # --- Step 7: Mode-basis θ-averaging (optional) ---
    if mode_basis:
        # Build 1D interpolators for r_out(r, θ_k), dOPL(r, θ_k),
        # vv_weight(r, θ_k) — one per θ slice, interpolating along r.
        interp_rout_list = [
            interp1d(r_tab, Y_out_trace[:, k], kind='cubic',
                     fill_value='extrapolate')
            for k in range(n_th)]
        interp_dOPL_list = [
            interp1d(r_tab, dOPL_theta[:, k], kind='cubic',
                     fill_value=0.0, bounds_error=False)
            for k in range(n_th)]
        interp_vvw_list = [
            interp1d(r_tab, vv_weight[:, k], kind='cubic',
                     fill_value=0.0, bounds_error=False)
            for k in range(n_th)]

        # Evaluate at GH quadrature radii: shape (n_pts, n_th)
        R_out_all = np.column_stack(
            [f(R_abs_flat) for f in interp_rout_list])
        dOPL_all = np.column_stack(
            [f(R_abs_flat) for f in interp_dOPL_list])
        vvw_all = np.column_stack(
            [f(R_abs_flat) for f in interp_vvw_list])

        # VV kernel at GH points: (n_pts, n_th)
        kernel_gh = np.exp(1j * k0 * dOPL_all) * vvw_all
        Z0_gh = np.sum(kernel_gh, axis=1) * dth  # (n_pts,)

        # Output positions at each θ: (n_pts, n_th)
        phi_flat = phi.ravel()
        cos_phi_flat = np.cos(phi_flat)
        sin_phi_flat = np.sin(phi_flat)
        X_out_all = R_out_all * cos_phi_flat[:, None] - delta_x
        Y_out_all = R_out_all * sin_phi_flat[:, None]

        # Clip at output for each θ
        clip_out_all = (np.abs(R_out_all) <= ap).astype(float)

        # Evaluate HG modes at all θ-dependent output positions
        # Flatten to (n_pts * n_th,), evaluate, reshape to (N_max, n_pts, n_th)
        psi_x_th = _build_hg_modes_1d(
            N_max, w_S1, X_out_all.ravel()).reshape(N_max, n_pts, n_th)
        psi_y_th = _build_hg_modes_1d(
            N_max, w_S1, Y_out_all.ravel()).reshape(N_max, n_pts, n_th)

        # Weighted kernel: clip_out × kernel × dθ, shape (n_pts, n_th)
        Kw = clip_out_all * kernel_gh * dth

        # θ-averaged output modes: BW_theta = Re(F_nm / Z₀) × sqrt_w
        # The real part captures the physical mode-mixing correction.
        # The imaginary part is a chirp artifact (Fresnel phase ∝ θ²
        # creates complex-valued kernel weights that contaminate the
        # θ-average).  The VV phase correction arg(Z₀) is applied
        # separately through `combined`.
        BW_theta = np.zeros((N_2d, n_pts))
        Z0_abs = np.abs(Z0_gh)
        safe_z = Z0_abs > 1e-30
        Z0_inv = np.zeros_like(Z0_gh)
        Z0_inv[safe_z] = 1.0 / Z0_gh[safe_z]
        for nx in range(N_max):
            psi_x_nx = psi_x_th[nx]  # (n_pts, n_th)
            for ny in range(N_max):
                nm = nx * N_max + ny
                # F = Σ_k ψ_nx(x'_k) · ψ_ny(y'_k) · Kw_k
                F_nm = np.sum(psi_x_nx * psi_y_th[ny] * Kw, axis=1)
                # θ-averaged output mode: Re(F/Z₀) replaces ψ(x'_0)·ψ(y'_0)
                BW_theta[nm, :] = np.real(F_nm * Z0_inv) * sqrt_w

        if verbose:
            max_dev = 0.0
            max_mode = 0
            for nm in range(N_2d):
                diff = np.abs(BW_theta[nm, :] - BW_remap[nm, :])
                ref = np.max(np.abs(BW_remap[nm, :]))
                if ref > 1e-30:
                    rel = np.max(diff) / ref
                    if rel > max_dev:
                        max_dev = rel
                        max_mode = nm
            print(f"    Mode-basis: max |ΔBW/BW| = {max_dev:.2e} "
                  f"(mode {max_mode})")

        C_vv = (BW_theta * combined_flat) @ BW.T
    else:
        C_vv = (BW_remap * combined_flat) @ BW.T

    if verbose:
        sv = np.linalg.svd(C_vv, compute_uv=False)
        print(f"    Van Vleck: max sv = {sv[0]:.6f}, min sv = {sv[-1]:.6f}")

    return C_vv


def _dominant_eigenvalue(M, max_iter=60, tol=1e-12):
    """Find the dominant eigenvalue of M via power iteration.

    Returns (eigenvalue, eigenvector).  Convergence is checked on the
    Rayleigh quotient.  Falls back to full eig if power iteration doesn't
    converge (e.g. degenerate dominant eigenvalues).
    """
    N = M.shape[0]
    # Initialise with a vector that has support on all modes so we don't
    # accidentally start in a subspace orthogonal to the dominant mode.
    rng = np.random.RandomState(42)
    v = rng.randn(N) + 1j * rng.randn(N)
    v /= np.linalg.norm(v)

    lam_prev = 0.0
    for _ in range(max_iter):
        w = M @ v
        lam = np.vdot(v, w)          # Rayleigh quotient
        norm_w = np.linalg.norm(w)
        if norm_w < 1e-30:
            break
        v = w / norm_w
        if abs(lam - lam_prev) < tol * max(abs(lam), 1e-30):
            return lam, v
        lam_prev = lam

    # If we didn't converge (degenerate top eigenvalues), fall back
    evals, evecs = np.linalg.eig(M)
    order = np.argsort(-np.abs(evals))
    return evals[order[0]], evecs[:, order[0]]


def _build_round_trip(S1_op, ph1, ph_cat, ph4, catseye_op=None,
                      exact_catseye_op=None):
    """Build round-trip matrix from S1 operator and FrFT phases.

    M_RT = frft4 @ S1_op @ frft_cat @ S1_op @ frft1
    Uses diagonal FrFT for O(N²) instead of O(N³) per FrFT application.

    If catseye_op is provided, it replaces the diagonal frft_cat with the
    full multi-screen catseye operator.

    If exact_catseye_op is provided (C_exact from
    ``build_exact_catseye_operator``), it replaces
    ``S1_op @ frft_cat @ S1_op`` with a single operator that includes
    the ray-traced aberration OPL, coordinate remapping, and clipping.
    The retroreflection coordinate flip (r → -r) embeds the dominant
    Gouy phase (π), and the defocus quadratic has been subtracted from
    the OPL (handled by the mode basis via q_S1):
        M_RT = frft4 @ C_exact @ frft1
    """
    if exact_catseye_op is not None:
        # C_exact captures the catseye round trip: clipping, coordinate
        # remapping (r → -r, which provides the Gouy π sign flip),
        # Jacobian, and ABERRATION phase (quartic + higher).
        # The paraxial quadratic has been subtracted from the OPL.
        # Do NOT apply ph_cat: the retroreflection coordinate flip already
        # provides the dominant Gouy phase (π), and the residual
        # (gouy_cat - π ≈ 0.0002 rad) is negligible.
        step = exact_catseye_op * ph1[None, :]   # C_exact @ frft_M1_S1
        return ph4[:, None] * step               # frft_S1_M1 @ (...)

    step = S1_op * ph1[None, :]         # S1_op @ frft_M1_S1
    if catseye_op is not None:
        step = catseye_op @ step        # multi-screen catseye @ (...)
    else:
        step = (ph_cat[:, None] * step) # frft_cat @ (...)
    step = S1_op @ step                 # S1_op @ catseye @ S1_op @ frft_M1_S1
    return ph4[:, None] * step          # frft_S1_M1 @ (...)


def modal_round_trip_2d(N_max, wl, geometry, form_error_matrix=None,
                         precomputed_S1_op=None, frft_phases=None,
                         precomputed_catseye_op=None,
                         exact_catseye=False,
                         catseye_mode=None,
                         coating_tables=None,
                         verbose=True):
    """Build 2D round-trip matrix in HG basis and eigendecompose.

    Round trip at M1:
      M1 -[FrFT]-> S1 -[clip+aberr+form]-> S1 -[FrFT catseye]-> S1
      S1 -[clip+aberr+form]-> S1 -[FrFT]-> M1

    When ``exact_catseye=True``, the S1_op @ catseye @ S1_op portion is
    replaced by a single exact operator built from ray-traced thick-lens
    round-trip trajectories including coordinate remapping.

    Parameters:
        N_max: modes per axis (total N_2d = N_max²)
        wl: wavelength (mm)
        geometry: dict from hg2d_telescope_geometry() or hg_cavity_geometry()
        form_error_matrix: (N_2d, N_2d) complex matrix, or None
        precomputed_S1_op: (N_2d, N_2d) precomputed aberr @ clip, or None.
            If provided, skip building clip and aberr (much faster).
        frft_phases: tuple (ph1, ph_cat, ph4) of precomputed FrFT phase
            vectors, or None to compute from geometry.
        precomputed_catseye_op: (N_2d, N_2d) multi-screen catseye operator
            from build_catseye_frft_operator(), or None to use simple
            diagonal FrFT.
        exact_catseye: if True, build and use the exact catseye operator
            with thick-lens coordinate remapping instead of FrFT + S1_op.
        catseye_mode: 'exact', 'weyl', 'vanvleck', 'parity', 'phasespace',
            'frft', 'diagonal', or 'vector'.  When provided, overrides
            exact_catseye for builder selection.
        coating_tables: dict with 'S1' and 'S2' keys, each from
            load_coating_table().  Required when catseye_mode='vector'.
        verbose: print diagnostics

    Returns:
        eigenvalues: (N_2d,) or (2*N_2d,) complex, sorted by |λ| descending
        eigenvectors: matching shape
        info: dict with intermediate matrices
    """
    w_S1 = geometry['w_S1']
    gouy_RT = geometry['gouy_RT']
    N_2d = N_max * N_max

    if verbose:
        print(f"\n--- HG 2D Modal Round Trip ---")
        print(f"  N_max = {N_max} per axis, {N_2d} total modes")
        print(f"  w_S1 = {w_S1:.4f} mm")
        print(f"  aperture = {geometry['aperture_radius']:.4f} mm")
        print(f"  Gouy RT (sum) = {gouy_RT:.6f} rad")
        delta_x = geometry.get('delta_S1', 0.0)
        if abs(delta_x) > 1e-15:
            print(f"  Off-axis: delta_S1 = {delta_x*1e3:.3f} um  "
                  f"(delta/w = {delta_x/w_S1:.4f})")

    # --- Vector mode (2N² × 2N² Jones-matrix operator) ---
    _use_vector = (catseye_mode == 'vector')
    if _use_vector:
        if coating_tables is None:
            raise ValueError("coating_tables required for catseye_mode='vector'")
        if verbose:
            print(f"  Using VECTOR catseye operator (polarization + Weyl)")

        C_vector = build_vector_weyl_catseye_operator(
            N_max, wl, geometry, coating_tables, verbose=verbose)

        # Form error: block-diagonal kron(I_2, F_err)
        if form_error_matrix is not None:
            F_vec = np.kron(np.eye(2), form_error_matrix)
            C_vector = F_vec @ C_vector @ F_vec

        # FrFT phases: block-diagonal kron(I_2, diag(ph))
        if frft_phases is not None:
            ph1, ph_cat, ph4 = frft_phases
        else:
            ph1 = _frft_phases(N_max, geometry['gouy_M1_S1'])
            ph_cat = _frft_phases(N_max, geometry['gouy_catseye'])
            ph4 = _frft_phases(N_max, geometry['gouy_S1_M1'])

        # Build 2N²×2N² round trip: F4_vec @ C_vector @ F1_vec
        ph1_vec = np.tile(ph1, 2)   # [ph1, ph1] for both polarizations
        ph4_vec = np.tile(ph4, 2)
        M_RT = (ph4_vec[:, None] * C_vector) * ph1_vec[None, :]

        # Eigendecompose 2N² × 2N²
        dim = 2 * N_2d
        if not np.all(np.isfinite(M_RT)):
            n_bad = np.count_nonzero(~np.isfinite(M_RT))
            if verbose:
                print(f"  WARNING: M_RT contains {n_bad} non-finite entries")
            evals = np.zeros(dim, dtype=complex)
            evecs = np.eye(dim, dtype=complex)
        else:
            evals, evecs = np.linalg.eig(M_RT)
            order = np.argsort(-np.abs(evals))
            evals = evals[order]
            evecs = evecs[:, order]

        if verbose:
            print(f"\n  Top eigenvalues (vector, {dim} total):")
            for i in range(min(10, dim)):
                lam = evals[i]
                # Determine polarization fraction
                evec = evecs[:, i]
                norm_x = np.linalg.norm(evec[:N_2d])
                norm_y = np.linalg.norm(evec[N_2d:])
                pol_frac = norm_x / (norm_x + norm_y) if (norm_x + norm_y) > 0 else 0.5
                print(f"    [{i}]: |λ|={abs(lam):.8f}  "
                      f"arg={np.angle(lam):+.6f} rad  "
                      f"loss={1 - abs(lam)**2:.2e}  "
                      f"pol_x={pol_frac:.3f}")
            print(f"\n  Gouy RT = {gouy_RT:.6f} rad")

        info = {
            'w_S1': w_S1, 'gouy_RT': gouy_RT,
            'M_RT': M_RT, 'N_max': N_max,
            'vector': True,
        }
        return evals, evecs, info

    # --- Exact catseye / Parity / Weyl / Van Vleck / Phase-space / Split VV ---
    _use_parity = (catseye_mode == 'parity')
    _use_vanvleck = (catseye_mode == 'vanvleck')
    _use_weyl = (catseye_mode == 'weyl')
    _use_phasespace = (catseye_mode == 'phasespace')
    _use_split_vv = (catseye_mode == 'split_vv')
    _use_exact2d = (catseye_mode == 'exact2d')
    _use_weyl2d = (catseye_mode == 'weyl2d')
    _use_wave = (catseye_mode == 'wave')
    if exact_catseye:
        if _use_wave:
            if verbose:
                print(f"  Using WAVE catseye operator (B^T B through M1)")
            if precomputed_catseye_op is not None:
                C_exact = precomputed_catseye_op
            else:
                C_exact, _ = build_wave_catseye_operator(
                    N_max, wl, geometry, verbose=verbose)
        elif _use_weyl2d:
            if verbose:
                print(f"  Using WEYL-2D catseye operator "
                      f"(tilted 2D trace + angle Seidel)")
            C_exact = build_weyl_catseye_operator(
                N_max, wl, geometry, tables_2d=True, verbose=verbose)
        elif _use_exact2d:
            if verbose:
                print(f"  Using EXACT-2D catseye operator (tilted trace)")
            C_exact = build_exact_catseye_operator_2d(
                N_max, wl, geometry, verbose=verbose)
        elif _use_split_vv:
            if verbose:
                print(f"  Using SPLIT VAN VLECK catseye operator (M2 composition)")
            C_exact = build_split_vanvleck_catseye_operator(
                N_max, wl, geometry, verbose=verbose)
        elif _use_phasespace:
            if verbose:
                print(f"  Using PHASE-SPACE catseye operator (coherent-state)")
            C_exact = build_coherent_state_catseye_operator(
                N_max, wl, geometry, verbose=verbose)
        elif _use_weyl:
            if verbose:
                print(f"  Using WEYL catseye operator (exact + angle Seidel)")
            C_exact = build_weyl_catseye_operator(N_max, wl, geometry,
                                                    verbose=verbose)
        elif _use_vanvleck:
            if verbose:
                print(f"  Using VAN VLECK catseye operator (eikonal)")
            C_exact = build_vanvleck_catseye_operator(N_max, wl, geometry,
                                                       verbose=verbose)
        elif _use_parity:
            if verbose:
                print(f"  Using PARITY catseye operator (expansion)")
            C_exact = build_parity_catseye_operator(N_max, wl, geometry,
                                                     verbose=verbose)
        else:
            if verbose:
                print(f"  Using EXACT catseye operator (ray-traced remapping)")
            C_exact = build_exact_catseye_operator(N_max, wl, geometry,
                                                    verbose=verbose)

        # Apply form error at both S1 passes if provided
        if form_error_matrix is not None:
            C_exact = form_error_matrix @ C_exact @ form_error_matrix

        # FrFT phases (catseye Gouy is embedded in C_exact; ph_cat unused)
        if frft_phases is not None:
            ph1, ph_cat, ph4 = frft_phases
        else:
            ph1 = _frft_phases(N_max, geometry['gouy_M1_S1'])
            ph_cat = _frft_phases(N_max, geometry['gouy_catseye'])
            ph4 = _frft_phases(N_max, geometry['gouy_S1_M1'])

        M_RT = _build_round_trip(None, ph1, ph_cat, ph4,
                                  exact_catseye_op=C_exact)

    else:
        # --- Standard FrFT path ---
        # S1 surface operator
        if precomputed_S1_op is not None:
            S1_op = precomputed_S1_op
        else:
            S1_op = build_S1_operator(N_max, wl, geometry)

        if form_error_matrix is not None:
            S1_op = form_error_matrix @ S1_op

        # FrFT phases
        if frft_phases is not None:
            ph1, ph_cat, ph4 = frft_phases
        else:
            ph1 = _frft_phases(N_max, geometry['gouy_M1_S1'])
            ph_cat = _frft_phases(N_max, geometry['gouy_catseye'])
            ph4 = _frft_phases(N_max, geometry['gouy_S1_M1'])

        # Round trip matrix
        M_RT = _build_round_trip(S1_op, ph1, ph_cat, ph4,
                                  catseye_op=precomputed_catseye_op)

    # Eigendecompose — use eig (not eigvals) because eig releases the GIL
    # on macOS Accelerate, enabling ThreadPool parallelism.
    # Note: power iteration doesn't work here because the eigenvalue gap
    # is tiny (~0.3%) in high-finesse cavities, requiring ~8000 iterations.
    if not np.all(np.isfinite(M_RT)):
        n_bad = np.count_nonzero(~np.isfinite(M_RT))
        if verbose:
            print(f"  WARNING: M_RT contains {n_bad} non-finite entries — "
                  f"returning zero eigenvalues")
        evals = np.zeros(N_2d, dtype=complex)
        evecs = np.eye(N_2d, dtype=complex)
    else:
        evals, evecs = np.linalg.eig(M_RT)
        order = np.argsort(-np.abs(evals))
        evals = evals[order]
        evecs = evecs[:, order]

    if verbose:
        print(f"\n  Top eigenvalues:")
        for i in range(min(10, N_2d)):
            lam = evals[i]
            print(f"    mode ({i // N_max},{i % N_max}): "
                  f"|λ|={abs(lam):.8f}  "
                  f"arg={np.angle(lam):+.6f} rad  "
                  f"loss={1 - abs(lam)**2:.2e}")
        print(f"\n  Gouy RT = {gouy_RT:.6f} rad")

    info = {
        'w_S1': w_S1, 'gouy_RT': gouy_RT,
        'M_RT': M_RT, 'N_max': N_max,
    }
    return evals, evecs, info
