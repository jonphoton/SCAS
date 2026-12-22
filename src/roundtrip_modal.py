#!/usr/bin/env python3
"""
Shared round-trip T-matrix builder for eigenmode analysis.

Computes the full round-trip transfer matrix T in the LG radial basis
for arbitrary azimuthal order l, cavity length L, mirror displacement epsilon,
and optional multiplicative phase screens at the asphere.

The round-trip at S1 (air side) consists of:
  1. Curvature modulate (LG basis -> physical field)
  2. Aperture at S1
  3. Forward aberration at S1 + optional phase screen
  4. Demod S1 curvature
  5. Remod S1' curvature
  6. Backward aberration at S1' + optional phase screen
  7. Aperture at S1'
  8. Huygens propagation S1' -> S1 (long air arm)
  9. Curvature demodulate for projection
 10. Project onto LG basis -> T matrix

Batched: all p-modes propagated simultaneously via GEMM.
"""

import numpy as np

from catseye_fox_li import (
    wavelength, n_glass, k0, curv1, R1, k1, asph1, ct,
    aperture_radius, curv2,
    mat_free,
    M_fwd_lens, f_eff, BFD,
    _trace_ray_half_trip,
)
from lg_basis import lg_radial, q_at_surface, beam_width_from_q
from huygens_radial import huygens_kernel_l, make_radial_grid

M_bwd_lens = np.array([[M_fwd_lens[1, 1], M_fwd_lens[0, 1]],
                        [M_fwd_lens[1, 0], M_fwd_lens[0, 0]]])


def reload_lens_params():
    """Re-read lens parameters from catseye_fox_li after set_lens() was called.

    The 'from X import Y' style creates local bindings that become stale
    when catseye_fox_li globals are updated. This function refreshes them.
    """
    global wavelength, n_glass, k0, curv1, R1, k1, asph1, ct
    global aperture_radius, curv2, M_fwd_lens, f_eff, BFD, M_bwd_lens
    import catseye_fox_li as _cf
    wavelength = _cf.wavelength
    n_glass = _cf.n_glass
    k0 = _cf.k0
    curv1 = _cf.curv1
    R1 = _cf.R1
    k1 = _cf.k1
    asph1 = _cf.asph1
    ct = _cf.ct
    aperture_radius = _cf.aperture_radius
    curv2 = _cf.curv2
    M_fwd_lens = _cf.M_fwd_lens
    f_eff = _cf.f_eff
    BFD = _cf.BFD
    M_bwd_lens = np.array([[M_fwd_lens[1, 1], M_fwd_lens[0, 1]],
                            [M_fwd_lens[1, 0], M_fwd_lens[0, 0]]])


def cavity_params(eps, L_cavity):
    """Compute all cavity parameters for given epsilon and cavity length.

    Parameters:
        eps: mirror displacement from back focal plane (mm)
        L_cavity: cavity length M1-to-lens-center (mm)

    Returns:
        dict with cavity parameters, or None if unstable/unphysical.
    """
    z_s1 = L_cavity - ct / 2
    z_s2 = L_cavity + ct / 2
    z_bfp = z_s2 + BFD
    z_m2 = z_bfp + eps
    d2 = z_m2 - z_s2
    d1 = z_s1

    if d2 < 0.001:
        return None

    M_fwd_half = mat_free(d2) @ M_fwd_lens
    A_f = M_fwd_half[0, 0]
    C_f = M_fwd_half[1, 0]

    M_short = M_bwd_lens @ mat_free(2 * d2) @ M_fwd_lens

    d1_unfold = 2 * d1
    M_rt = mat_free(d1_unfold) @ M_short
    A_rt, B_rt = M_rt[0, 0], M_rt[0, 1]
    D_rt = M_rt[1, 1]
    half_trace = (A_rt + D_rt) / 2.0

    if abs(half_trace) >= 1.0:
        return None

    gouy_rt = np.arccos(np.clip(half_trace, -1, 1))

    inv_q_real = (D_rt - A_rt) / (2 * B_rt)
    inv_q_imag = -np.sqrt(max(1 - half_trace**2, 0)) / abs(B_rt)
    q_S1 = 1.0 / (inv_q_real + 1j * inv_q_imag)

    q_S1p = q_at_surface(q_S1, M_short)
    w_S1 = beam_width_from_q(q_S1, k0)
    R_S1 = np.abs(q_S1)**2 / q_S1.real
    R_S1p = np.abs(q_S1p)**2 / q_S1p.real

    return {
        'eps': eps,
        'd1': d1, 'd2': d2, 'd1_unfold': d1_unfold,
        'A_f': A_f, 'C_f': C_f,
        'M_short': M_short,
        'half_trace': half_trace, 'gouy_rt': gouy_rt,
        'q_S1': q_S1, 'q_S1p': q_S1p,
        'w_S1': w_S1, 'R_S1': R_S1, 'R_S1p': R_S1p,
    }


def compute_aberration(r_max, d2_val, n_pts=500):
    """Half-trip aberration W(r) for given d2.

    W(r) = OPL_half(r) - OPL_half(0) - A*C/2 * r^2
    """
    M_fwd_half = mat_free(d2_val) @ M_fwd_lens
    A_f = M_fwd_half[0, 0]
    C_f = M_fwd_half[1, 0]
    r_tab = np.linspace(0, r_max, n_pts)
    opl_tab = np.array([_trace_ray_half_trip(r, n_glass, ct, curv1, k1, asph1, d2_val, curv2)
                        for r in r_tab])
    opl_on_axis = opl_tab[0]
    W_tab = (opl_tab - opl_on_axis) - A_f * C_f / 2 * r_tab**2
    return r_tab, W_tab


def compute_modal_matrix(eps, L_cavity, l=0, n_modes_p=5, n_radial=2400,
                         phase_screen_fn=None):
    """Compute full round-trip T matrix in LG basis for azimuthal order l.

    Parameters:
        eps: mirror displacement from BFP (mm)
        L_cavity: cavity length (mm)
        l: azimuthal order (integer >= 0)
        n_modes_p: number of radial LG modes in basis
        n_radial: number of radial grid points
        phase_screen_fn: callable(r_grid) -> complex array, or None.
            Applied at S1 (step 3b) and S1' (step 6b) as a multiplicative
            factor. Should return exp(i*phi(r)), NOT phi(r).

    Returns:
        T: (n_modes_p, n_modes_p) complex transfer matrix, or None if unstable
        params: cavity parameters dict
        r_grid: radial grid array
        weights: quadrature weights
        basis: (n_modes_p, n_radial) LG basis functions
    """
    p = cavity_params(eps, L_cavity)
    if p is None:
        return None, None, None, None, None

    r_max = max(5.0 * p['w_S1'], 1.2 * aperture_radius)
    r_grid, weights = make_radial_grid(r_max, n_radial)

    # Half-trip aberration
    r_aberr, W_aberr = compute_aberration(r_max, p['d2'])

    # LG basis for order l
    basis = np.zeros((n_modes_p, len(r_grid)))
    for pp in range(n_modes_p):
        basis[pp] = lg_radial(r_grid, pp, l, p['w_S1'])

    # Precompute element-wise phases
    curv_mod_S1 = np.exp(1j * k0 * r_grid**2 / (2.0 * p['R_S1']))
    curv_demod_S1 = np.exp(-1j * k0 * r_grid**2 / (2.0 * p['R_S1']))
    curv_mod_S1p = np.exp(1j * k0 * r_grid**2 / (2.0 * p['R_S1p']))
    W = np.interp(r_grid, r_aberr, W_aberr, right=0.0)
    aberr_phase = np.exp(1j * k0 * W)
    aperture_mask = r_grid <= aperture_radius

    # Precompute phase screen (evaluated once, reused for all modes)
    if phase_screen_fn is not None:
        screen = phase_screen_fn(r_grid)  # complex array

    # --- Batched round trip for all modes simultaneously ---
    U = basis.astype(complex)  # (n_modes, n_radial)

    # Step 1: curvature modulate
    U *= curv_mod_S1[np.newaxis, :]

    # Step 2: aperture at S1
    U[:, ~aperture_mask] = 0.0

    # Step 3: forward aberration at S1
    U *= aberr_phase[np.newaxis, :]

    # Step 3b: phase screen at S1 (forward pass)
    if phase_screen_fn is not None:
        U *= screen[np.newaxis, :]

    # Step 4: demod S1 curvature
    U *= curv_demod_S1[np.newaxis, :]

    # Step 5: remod S1' curvature
    U *= curv_mod_S1p[np.newaxis, :]

    # Step 6: backward aberration at S1'
    U *= aberr_phase[np.newaxis, :]

    # Step 6b: phase screen at S1' (backward pass)
    if phase_screen_fn is not None:
        U *= screen[np.newaxis, :]

    # Step 7: aperture at S1'
    U[:, ~aperture_mask] = 0.0

    # Step 8: Huygens propagation S1' -> S1
    z_flat = np.zeros(len(r_grid))
    K_demod, phase_in, phase_out = huygens_kernel_l(
        r_grid, r_grid, z_flat, z_flat, l, k0, p['d1_unfold'],
        q_in=p['q_S1p'], q_out=p['q_S1'])

    rw = r_grid * weights
    U_demod = U * phase_in[np.newaxis, :]
    weighted = U_demod * rw[np.newaxis, :]
    U_out_demod = (K_demod @ weighted.T).T
    U_out = U_out_demod * np.conj(phase_out)[np.newaxis, :]

    # Step 9: curvature demodulate for basis projection
    U_out *= curv_demod_S1[np.newaxis, :]

    # Step 10: project onto basis
    T = basis @ (U_out * rw[np.newaxis, :]).T  # (n_modes, n_modes)

    return T, p, r_grid, weights, basis
