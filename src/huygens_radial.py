#!/usr/bin/env python3
"""
Surface-to-surface Huygens-Fresnel propagation kernel for azimuthal order l.

The key integral for azimuthal order l:
    U_l(r_B) = integral_0^inf K_l(r_B, r_A) * U_l(r_A) * r_A dr_A

where the kernel for cylindrically symmetric propagation is:
    K_l(r_B, r_A) = (-ik/dz) * J_l(k*r_A*r_B/dz)
                    * exp(ik*dz + ik*(r_A^2 + r_B^2)/(2*dz))

with dz = z_B - z_A (axial distance, can be r-dependent for curved surfaces).

Phase demodulation: factor out the paraxial Gaussian envelope using the known
q-parameter at each surface, leaving a slowly varying residual kernel.
"""

import numpy as np
from scipy.special import jv, wofz
import ctypes
import os
import subprocess

# ================================================================
# Auto-compile and load C extension for fast l=0 kernel build
# ================================================================
_c_lib = None
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_C_SRC = os.path.join(_THIS_DIR, '_huygens_kernel.c')
_C_LIB = os.path.join(_THIS_DIR, '_huygens_kernel.dylib')

def _compile_c_extension():
    """Compile C extension if source is newer than library."""
    if not os.path.exists(_C_SRC):
        return None
    if os.path.exists(_C_LIB) and os.path.getmtime(_C_LIB) >= os.path.getmtime(_C_SRC):
        pass  # already up to date
    else:
        try:
            subprocess.check_call([
                'clang', '-O3', '-march=native', '-shared', '-fPIC',
                _C_SRC, '-o', _C_LIB, '-lm'
            ], stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    try:
        lib = ctypes.CDLL(_C_LIB)
        # Set up function signatures
        for fn_name in ['build_kernel_l0_flat', 'build_kernel_l0_flat_weighted']:
            fn = getattr(lib, fn_name)
            fn.restype = None
        lib.build_kernel_l0_flat.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p,
        ]
        lib.build_kernel_l0_flat_weighted.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p,  # rw
            ctypes.c_void_p,
        ]
        lib.build_kernel_l0.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p,
        ]
        lib.build_kernel_l0.restype = None
        return lib
    except OSError:
        return None

_c_lib = _compile_c_extension()
if _c_lib is not None:
    print(f"[huygens_radial] C extension loaded ({_C_LIB})")


def _inv_2R_from_q(q):
    """Compute 1/(2*R) from complex q-parameter. Returns 0 if R is infinite."""
    if q is None:
        return 0.0
    if abs(q.real) < 1e-15:
        return 0.0
    R = np.abs(q)**2 / q.real
    if not np.isfinite(R) or abs(R) < 1e-30:
        return 0.0
    return 1.0 / (2.0 * R)


def huygens_kernel_l(r_out, r_in, z_sag_out, z_sag_in, l, k, d_nominal,
                     q_in=None, q_out=None):
    """Compute the demodulated Huygens-Fresnel kernel matrix for azimuthal order l.

    The full kernel is:
        K_full[i,j] = (-ik/dz_ij) * J_l(k*r_out[i]*r_in[j]/dz_ij)
                      * exp(ik*dz_ij + ik*(r_in[j]^2 + r_out[i]^2)/(2*dz_ij))

    where dz_ij = d_nominal + z_sag_out[i] - z_sag_in[j].

    Phase demodulation factors out:
        exp(-ik*r_in^2/(2*R_in)) from input  (wavefront curvature)
        exp(-ik*r_out^2/(2*R_out)) from output
    leaving a slowly varying kernel.

    Parameters:
        r_out: output radial grid (N_out,)
        r_in: input radial grid (N_in,)
        z_sag_out: sag of output surface at r_out (N_out,)
        z_sag_in: sag of input surface at r_in (N_in,)
        l: azimuthal order (integer >= 0)
        k: wavenumber
        d_nominal: paraxial on-axis distance between surfaces
        q_in: complex beam parameter at input surface (for demodulation)
        q_out: complex beam parameter at output surface (for demodulation)

    Returns:
        K_demod: demodulated kernel matrix (N_out, N_in)
        phase_in: input demodulation phase factors (N_in,)
        phase_out: output demodulation phase factors (N_out,)
    """
    N_out = len(r_out)
    N_in = len(r_in)

    # Demodulation phases (always computed, used by callers)
    if q_in is not None:
        R_in = np.abs(q_in)**2 / q_in.real if abs(q_in.real) > 1e-15 else np.inf
        if np.isfinite(R_in):
            phase_in = np.exp(-1j * k * r_in**2 / (2.0 * R_in))
        else:
            phase_in = np.ones(N_in)
    else:
        phase_in = np.ones(N_in)

    if q_out is not None:
        R_out = np.abs(q_out)**2 / q_out.real if abs(q_out.real) > 1e-15 else np.inf
        if np.isfinite(R_out):
            phase_out = np.exp(-1j * k * r_out**2 / (2.0 * R_out))
        else:
            phase_out = np.ones(N_out)
    else:
        phase_out = np.ones(N_out)

    # --- Fast C path for l=0 ---
    if _c_lib is not None and l == 0:
        inv_2R_in = _inv_2R_from_q(q_in)
        inv_2R_out = _inv_2R_from_q(q_out)
        K_demod = np.empty((N_out, N_in), dtype=np.complex128)
        r_out_c = np.ascontiguousarray(r_out, dtype=np.float64)
        r_in_c = np.ascontiguousarray(r_in, dtype=np.float64)

        flat = (np.max(np.abs(z_sag_out)) < 1e-30 and
                np.max(np.abs(z_sag_in)) < 1e-30)
        if flat:
            _c_lib.build_kernel_l0_flat(
                r_out_c.ctypes.data, r_in_c.ctypes.data,
                N_out, N_in, k, d_nominal,
                inv_2R_in, inv_2R_out,
                K_demod.ctypes.data)
        else:
            z_out_c = np.ascontiguousarray(z_sag_out, dtype=np.float64)
            z_in_c = np.ascontiguousarray(z_sag_in, dtype=np.float64)
            _c_lib.build_kernel_l0(
                r_out_c.ctypes.data, r_in_c.ctypes.data,
                z_out_c.ctypes.data, z_in_c.ctypes.data,
                N_out, N_in, k, d_nominal,
                inv_2R_in, inv_2R_out,
                K_demod.ctypes.data)
        return K_demod, phase_in, phase_out

    # --- Numpy/scipy path (l > 0 or no C extension) ---
    # Broadcast: r_out[i], r_in[j]
    ro = r_out[:, np.newaxis]  # (N_out, 1)
    ri = r_in[np.newaxis, :]   # (1, N_in)
    zo = z_sag_out[:, np.newaxis]
    zi = z_sag_in[np.newaxis, :]

    # Axial distance (r-dependent for curved surfaces)
    dz = d_nominal + zo - zi  # (N_out, N_in)

    # Full Huygens-Fresnel kernel for azimuthal order l
    arg_bessel = k * ro * ri / dz
    prefactor = (-1j)**(l + 1) * k / dz
    K_full = prefactor * jv(l, arg_bessel) * \
             np.exp(1j * k * dz + 1j * k * (ri**2 + ro**2) / (2.0 * dz))

    # On-axis phase (remove to keep residual small)
    K_full *= np.exp(-1j * k * d_nominal)

    # Demodulated kernel
    K_demod = phase_out[:, np.newaxis] * K_full * np.conj(phase_in[np.newaxis, :])

    return K_demod, phase_in, phase_out


def huygens_kernel_l0_weighted(r_out, r_in, z_sag_out, z_sag_in, k, d_nominal,
                                rw, q_in=None, q_out=None):
    """Build demodulated kernel with integration weights baked in (l=0 only).

    Returns K_rw such that K_rw[i,j] = K_demod[i,j] * rw[j],
    plus the demodulation phase vectors.

    Uses C extension if available; falls back to huygens_kernel_l + multiply.
    """
    if _c_lib is not None:
        N_out = len(r_out)
        N_in = len(r_in)
        inv_2R_in = _inv_2R_from_q(q_in)
        inv_2R_out = _inv_2R_from_q(q_out)

        # Phase vectors (for caller demod/remod)
        if q_in is not None and abs(q_in.real) > 1e-15:
            R_in = np.abs(q_in)**2 / q_in.real
            phase_in = np.exp(-1j * k * r_in**2 / (2.0 * R_in))
        else:
            phase_in = np.ones(N_in)
        if q_out is not None and abs(q_out.real) > 1e-15:
            R_out = np.abs(q_out)**2 / q_out.real
            phase_out = np.exp(-1j * k * r_out**2 / (2.0 * R_out))
        else:
            phase_out = np.ones(N_out)

        K_rw = np.empty((N_out, N_in), dtype=np.complex128)
        r_out_c = np.ascontiguousarray(r_out, dtype=np.float64)
        r_in_c = np.ascontiguousarray(r_in, dtype=np.float64)
        rw_c = np.ascontiguousarray(rw, dtype=np.float64)

        flat = (np.max(np.abs(z_sag_out)) < 1e-30 and
                np.max(np.abs(z_sag_in)) < 1e-30)
        if flat:
            _c_lib.build_kernel_l0_flat_weighted(
                r_out_c.ctypes.data, r_in_c.ctypes.data,
                N_out, N_in, k, d_nominal,
                inv_2R_in, inv_2R_out,
                rw_c.ctypes.data, K_rw.ctypes.data)
        else:
            # General case: fall back to kernel + multiply
            K_demod, phase_in, phase_out = huygens_kernel_l(
                r_out, r_in, z_sag_out, z_sag_in, 0, k, d_nominal,
                q_in=q_in, q_out=q_out)
            K_rw = K_demod * rw[np.newaxis, :]
        return K_rw, phase_in, phase_out

    # Fallback: numpy path
    K_demod, phase_in, phase_out = huygens_kernel_l(
        r_out, r_in, z_sag_out, z_sag_in, 0, k, d_nominal,
        q_in=q_in, q_out=q_out)
    K_rw = K_demod * rw[np.newaxis, :]
    return K_rw, phase_in, phase_out


def propagate_surface_to_surface(U_in, r_in, z_sag_in, z_sag_out,
                                 r_out, l, k, d_nominal,
                                 q_in=None, q_out=None, weights_in=None,
                                 extra_phase_in=None):
    """Propagate radial field from surface A to surface B via Huygens-Fresnel.

    Parameters:
        U_in: complex radial field values at r_in (on surface A)
        r_in: radial grid on input surface
        z_sag_in: sag of input surface at r_in
        z_sag_out: sag of output surface at r_out
        r_out: radial grid on output surface
        l: azimuthal order
        k: wavenumber
        d_nominal: paraxial on-axis distance between surfaces
        q_in: q-parameter at input surface (for demodulation)
        q_out: q-parameter at output surface (for demodulation)
        weights_in: quadrature weights for integration (if None, uses trapezoidal)
        extra_phase_in: optional additional phase (array, same shape as r_in)
            to apply to the input field before propagation. Applied AFTER
            demodulation, so it multiplies exp(i*extra_phase_in) into the
            integrand. Used to absorb refraction phase screens into the
            propagation step.

    Returns:
        U_out: complex field at r_out
    """
    K_demod, phase_in, phase_out = huygens_kernel_l(
        r_out, r_in, z_sag_out, z_sag_in, l, k, d_nominal,
        q_in=q_in, q_out=q_out
    )

    # Demodulate input field: remove curvature phase exp(ik*r^2/(2*R_in))
    U_demod = U_in * phase_in  # phase_in = exp(-ik*r^2/(2*R_in))

    # Apply extra phase (e.g. refraction) to the demodulated field
    if extra_phase_in is not None:
        U_demod = U_demod * np.exp(1j * extra_phase_in)

    # Integration weights: integral f(r) r dr
    if weights_in is None:
        # Trapezoidal rule
        dr = np.diff(r_in)
        weights_in = np.zeros(len(r_in))
        weights_in[0] = dr[0] / 2.0
        weights_in[-1] = dr[-1] / 2.0
        weights_in[1:-1] = (dr[:-1] + dr[1:]) / 2.0

    # Integrand: K_demod[i,j] * U_demod[j] * r_in[j] * w[j]
    integrand = K_demod * (U_demod * r_in * weights_in)[np.newaxis, :]

    # Sum over input grid
    U_out_demod = np.sum(integrand, axis=1)

    # Remodulate output: restore curvature phase exp(ik*r^2/(2*R_out))
    U_out = np.conj(phase_out) * U_out_demod

    return U_out


def make_radial_grid(r_max, n_points):
    """Create a radial grid from 0 to r_max with trapezoidal weights.

    Uses a grid that avoids r=0 (where J_l has a singularity for l>0)
    by starting at a small offset, but includes r=0 for l=0.

    Returns:
        r: radial grid points
        w: quadrature weights for integral f(r) r dr
    """
    # Uniform grid from 0 to r_max
    r = np.linspace(0, r_max, n_points)
    dr = r[1] - r[0]

    # Trapezoidal weights
    w = np.full(n_points, dr)
    w[0] = dr / 2.0
    w[-1] = dr / 2.0

    return r, w


# ================================================================
# Patched Fresnel propagation for high-Fresnel-number legs
# ================================================================
#
# Physics: For glass legs with Fresnel number N_F ~ 300, the Bessel
# function J_l(k*r_A*r_B/dz) has ~300 oscillations. The asymptotic
# expansion J_l(x) ~ sqrt(2/(pi*x)) * cos(x - alpha_l) converts the
# cylindrical kernel into two branches. The "Fresnel branch"
# (exp(-ix)) combines with exp(ik*(r_A^2+r_B^2)/(2*dz)) to give
# exp(ik*(r_A-r_B)^2/(2*dz)) — a local 1D Fresnel kernel.
#
# The integral over each patch evaluates analytically via the
# Faddeeva function (complex error function).

def _complex_erf(z):
    """Complex error function erf(z) using Faddeeva function.

    Uses the identity: erfc(z) = exp(-z^2) * w(iz)
    where w(z) is the Faddeeva function.
    """
    return 1.0 - np.exp(-z**2) * wofz(1j * z)


def _fit_patch(V_samples, r_samples, center=None):
    """Fit complex polynomial to field within a patch.

    V(r) ~ c0 + c1*dr + c2*dr^2
    where dr = r - r_center and c0, c1, c2 are complex.

    Parameters:
        V_samples: complex field values (n_samples,)
        r_samples: radial positions (n_samples,)
        center: optional patch center (if None, use midpoint of r_samples)

    Returns:
        r_center, c0, c1, c2
    """
    r_c = center if center is not None else 0.5 * (r_samples[0] + r_samples[-1])
    dr = r_samples - r_c

    if len(dr) >= 3:
        c = np.polyfit(dr, V_samples, 2)
        c2, c1, c0 = c
    else:
        c0 = V_samples[len(V_samples)//2] if len(V_samples) > 0 else 0.0+0j
        c1, c2 = 0.0+0j, 0.0+0j

    return r_c, c0, c1, c2


def _fresnel_integral_analytical(A0, A1, A2, P0, P1, P2, hw):
    """Evaluate integral_{-hw}^{hw} [A0+A1*d+A2*d^2]*exp(i*(P0+P1*d+P2*d^2)) dd.

    Uses Faddeeva function for the complex Gaussian integral.
    All parameters can be arrays (vectorized over output points).

    Returns: complex result (same shape as P0).
    """
    alpha = -1j * P2  # exp(i*P2*d^2) = exp(-alpha*d^2)

    # Handle near-zero curvature: fall back to linear phase integral
    scalar = np.ndim(alpha) == 0
    if scalar:
        if abs(alpha) < 1e-30:
            return np.exp(1j * P0) * _linear_phase_integral(A0, A1, A2, P1, hw)
    else:
        result = np.zeros_like(P0, dtype=complex)
        small = np.abs(alpha) < 1e-30
        if np.any(small):
            result[small] = np.exp(1j * P0[small]) * \
                _linear_phase_integral(A0, A1, A2, P1[small], hw)
        if not np.any(~small):
            return result
        # Process non-small entries
        alpha = alpha[~small]
        P0_ns = P0[~small]
        P1_ns = P1[~small]

    if scalar:
        P0_ns = P0
        P1_ns = P1

    # Complete the square: -alpha*d^2 + i*P1*d = -alpha*(d-d_s)^2 + phase_s
    sq_alpha = np.sqrt(alpha)
    d_shift = 1j * P1_ns / (2.0 * alpha)
    phase_shift = -P1_ns**2 / (4.0 * alpha)

    u_lo = -hw - d_shift
    u_hi = hw - d_shift

    # I_n = integral u^n * exp(-alpha*u^2) du from u_lo to u_hi
    erf_lo = _complex_erf(sq_alpha * u_lo)
    erf_hi = _complex_erf(sq_alpha * u_hi)
    I0 = np.sqrt(np.pi) / (2.0 * sq_alpha) * (erf_hi - erf_lo)

    exp_lo = np.exp(-alpha * u_lo**2)
    exp_hi = np.exp(-alpha * u_hi**2)
    I1_raw = -1.0 / (2.0 * alpha) * (exp_hi - exp_lo)
    I2_raw = (-1.0 / (2.0 * alpha)) * (u_hi * exp_hi - u_lo * exp_lo) \
             + I0 / (2.0 * alpha)

    # Shift back: integral (u+d_shift)^n exp(-alpha*u^2) du
    J0 = I0
    J1 = I1_raw + d_shift * I0
    J2 = I2_raw + 2.0 * d_shift * I1_raw + d_shift**2 * I0

    vals = (A0 * J0 + A1 * J1 + A2 * J2) * np.exp(phase_shift)
    vals *= np.exp(1j * P0_ns)

    if scalar:
        return vals
    else:
        result[~small] = vals
        return result


def _linear_phase_integral(A0, A1, A2, P1, hw):
    """Integral of [A0+A1*d+A2*d^2]*exp(i*P1*d) from -hw to hw.

    For the case where the quadratic phase coefficient is negligible.
    """
    scalar = np.ndim(P1) == 0
    if scalar:
        P1 = np.atleast_1d(P1)
        squeeze = True
    else:
        squeeze = False

    result = np.zeros_like(P1, dtype=complex)
    tiny = np.abs(P1) < 1e-30

    # Zero linear phase: simple polynomial integral
    if np.any(tiny):
        result[tiny] = A0 * 2.0 * hw + A2 * 2.0 * hw**3 / 3.0

    if np.any(~tiny):
        p = P1[~tiny]
        s = np.sin(p * hw)
        c = np.cos(p * hw)
        # I_0 = 2*sin(p*hw)/p
        I0 = 2.0 * s / p
        # I_1 = integral d*exp(ipd) from -hw to hw
        I1 = (2.0 * hw * c - 2.0 * s / p) / (1j * p)
        # I_2 = integral d^2*exp(ipd) from -hw to hw
        I2 = 2.0 * hw**2 * s / p - 2.0 / (1j * p) * I1
        result[~tiny] = A0 * I0 + A1 * I1 + A2 * I2

    if squeeze:
        return result[0]
    return result


def propagate_patched_fresnel(U_in, r_in, z_sag_in, z_sag_out, r_out,
                               l, k, d_nominal, q_in=None, q_out=None,
                               weights_in=None, n_patches=80,
                               extra_phase_in=None):
    """Propagate radial field using patched Fresnel method.

    For high-Fresnel-number legs (glass propagation) where the standard
    Huygens kernel J_l(k*r_A*r_B/dz) has too many oscillations.

    Uses asymptotic J_l to convert to local 1D Fresnel integrals:
        U_out(r_B) = pf(r_B) * sum_j integral V(r_A)*exp(ik*(r_A-r_B)^2/(2*dz)) dr_A

    where V(r_A) = sqrt(r_A) * U_in(r_A), and
        pf(r_B) = (-i)^(l+1) * sqrt(k/(2*pi*dz)) * exp(i*alpha_l) / sqrt(r_B)

    Hybrid approach:
    - For r_B > r_threshold: patched Fresnel (analytical patch integrals)
    - For r_B <= r_threshold: direct Huygens on a temporary fine grid

    Parameters:
        U_in: complex radial field at r_in
        r_in: input radial grid
        z_sag_in: sag of input surface at r_in
        z_sag_out: sag of output surface at r_out
        r_out: output radial grid
        l: azimuthal order
        k: wavenumber
        d_nominal: on-axis propagation distance
        q_in, q_out: q-parameters (used for fine-grid Huygens demodulation)
        weights_in: quadrature weights
        n_patches: number of patches to divide input grid into
        extra_phase_in: optional additional phase (array, same shape as r_in)
            to include analytically via Taylor expansion within each patch.
            NOT applied to the field; instead added to the P coefficients.
            Useful for absorbing refraction phase screens into the analytical
            model to avoid numerical fitting of fast-varying phase.

    Returns:
        U_out: complex field at r_out
    """
    N_in = len(r_in)
    N_out = len(r_out)

    if weights_in is None:
        dr = np.diff(r_in)
        weights_in = np.zeros(N_in)
        weights_in[0] = dr[0] / 2.0
        weights_in[-1] = dr[-1] / 2.0
        weights_in[1:-1] = (dr[:-1] + dr[1:]) / 2.0

    # V = sqrt(r_A) * U_in(r_A) — the function integrated against the Fresnel kernel
    V = np.sqrt(np.maximum(r_in, 0.0)) * U_in

    alpha_l = (2 * l + 1) * np.pi / 4.0

    # --- Determine near-axis threshold ---
    # The patched Fresnel has trouble for small r_B where the asymptotic J_l
    # is inaccurate for near-axis patches. Fall back to direct Huygens for
    # these output points, using a fine temporary grid that resolves both
    # J_l and exp(ik*r^2/(2*dz)) oscillations.
    # Threshold: all significant patches should have x_arg > 20 for good asymptotics.
    # Significant patches: r_c where |V| is non-negligible, roughly r_c < 3*w_beam.
    # Use the beam width from the input field's second moment as a proxy.
    E_in = np.sum(np.abs(U_in)**2 * r_in * weights_in)
    if E_in > 0:
        r2_mean = np.sum(np.abs(U_in)**2 * r_in**3 * weights_in) / E_in
        w_beam = np.sqrt(2 * r2_mean)
    else:
        w_beam = r_in[-1] / 5.0
    # Minimum r_c of a significant patch: ~ first patch center
    patch_width = r_in[-1] / n_patches
    r_c_min = max(patch_width / 2.0, 1e-10)
    # x_arg = k * r_c_min * r_B / d_nominal > 20 => r_B > 20*d_nominal/(k*r_c_min)
    r_B_threshold = 20.0 * d_nominal / (k * r_c_min)
    # Also ensure threshold isn't too large (cap at ~0.1 * beam width)
    r_B_threshold = min(r_B_threshold, 0.1 * w_beam)

    U_out = np.zeros(N_out, dtype=complex)

    # --- Near-axis output: direct Huygens on fine grid ---
    near_axis = r_out <= r_B_threshold
    if np.any(near_axis):
        idx_near = np.where(near_axis)[0]
        r_B_near = r_out[idx_near]

        # Determine fine grid resolution: need to resolve both
        # J_l(k*r_A*r_B/dz) and exp(ik*r_A^2/(2*dz)).
        # Max oscillation rate: k*(r_A + r_B_max)/dz at r_A = r_max
        r_max_eff = min(r_in[-1], 4.0 * w_beam)  # truncate where field is negligible
        r_B_max_near = np.max(r_B_near) if len(r_B_near) > 0 else 0
        max_phase_rate = k * (r_max_eff + r_B_max_near) / d_nominal
        # Need ~10 points per oscillation: dr < 2*pi/(10*max_rate)
        dr_fine = min(2.0 * np.pi / (10.0 * max_phase_rate), r_in[-1] / N_in)
        n_fine = max(int(np.ceil(r_max_eff / dr_fine)), N_in)
        n_fine = min(n_fine, 200000)  # cap for memory

        r_fine = np.linspace(0, r_max_eff, n_fine)

        # Interpolate input field to fine grid.
        # If q_in is provided, demodulate before interpolation (remove rapid
        # curvature phase so the field is smooth), then remodulate on fine grid.
        if q_in is not None and abs(q_in.real) > 1e-15:
            R_in_near = np.abs(q_in)**2 / q_in.real
            U_demod_coarse = U_in * np.exp(-1j * k * r_in**2 / (2.0 * R_in_near))
            U_demod_fine = np.interp(r_fine, r_in, np.real(U_demod_coarse)) + \
                           1j * np.interp(r_fine, r_in, np.imag(U_demod_coarse))
            U_fine = U_demod_fine * np.exp(1j * k * r_fine**2 / (2.0 * R_in_near))
        else:
            U_fine = np.interp(r_fine, r_in, np.real(U_in)) + \
                     1j * np.interp(r_fine, r_in, np.imag(U_in))

        z_sag_in_fine = np.interp(r_fine, r_in, z_sag_in)
        z_sag_out_near = z_sag_out[idx_near] if len(z_sag_out) == N_out else \
                         np.interp(r_B_near, r_out, z_sag_out)

        # Apply extra_phase to U_fine (the phase that was NOT applied to the input field)
        if extra_phase_in is not None:
            extra_phase_fine = np.interp(r_fine, r_in, extra_phase_in)
            U_fine = U_fine * np.exp(1j * extra_phase_fine)

        # Fine grid weights (trapezoidal)
        dr_f = r_fine[1] - r_fine[0] if n_fine > 1 else 1.0
        w_fine = np.full(n_fine, dr_f)
        w_fine[0] = dr_f / 2.0
        w_fine[-1] = dr_f / 2.0

        # Direct Huygens: K_l(r_B, r_A) * U_in(r_A) * r_A * dr_A
        # K_l = (-i)^(l+1) * (k/dz) * J_l(k*r_A*r_B/dz)
        #       * exp(ik*dz + ik*(r_A^2+r_B^2)/(2*dz)) * exp(-ik*d_nominal)
        for i_n, i_out in enumerate(idx_near):
            r_B = r_B_near[i_n]
            dz_near = d_nominal + z_sag_out_near[i_n] - z_sag_in_fine
            arg_J = k * r_fine * r_B / dz_near
            jl_vals = jv(l, arg_J)
            kernel = (-1j)**(l + 1) * (k / dz_near) * jl_vals * \
                     np.exp(1j * k * (dz_near - d_nominal) +
                            1j * k * (r_fine**2 + r_B**2) / (2.0 * dz_near))
            U_out[i_out] = np.sum(kernel * U_fine * r_fine * w_fine)

    # --- Patched Fresnel for r_B > r_B_threshold ---
    far_axis = ~near_axis
    if not np.any(far_axis):
        return U_out

    r_out_far = r_out[far_axis]
    idx_far = np.where(far_axis)[0]
    N_far = len(r_out_far)
    U_far = np.zeros(N_far, dtype=complex)

    patch_edges = np.linspace(0, r_in[-1], n_patches + 1)

    # Precompute input sag gradient and hessian for curved surface correction
    if N_in > 2:
        z_sag_in_grad = np.gradient(z_sag_in, r_in)
        z_sag_in_hess = np.gradient(z_sag_in_grad, r_in)
    else:
        z_sag_in_grad = np.zeros(N_in)
        z_sag_in_hess = np.zeros(N_in)

    # Precompute extra_phase derivatives if provided
    if extra_phase_in is not None:
        if N_in > 2:
            extra_phase_grad = np.gradient(extra_phase_in, r_in)
            extra_phase_hess = np.gradient(extra_phase_grad, r_in)
        else:
            extra_phase_grad = np.zeros(N_in)
            extra_phase_hess = np.zeros(N_in)

    # Demodulation: if q_in is provided, remove input curvature from V
    # so the polynomial fit captures a slowly varying function.
    # The curvature is then incorporated into the P values analytically.
    R_in = None
    if q_in is not None and abs(q_in.real) > 1e-15:
        R_in = np.abs(q_in)**2 / q_in.real
        V_demod = V * np.exp(-1j * k * r_in**2 / (2.0 * R_in))
    else:
        V_demod = V

    # Detect focus crossing: beam passes through waist during propagation.
    # When Re(q_in) < 0 and |Re(q_in)| < d_nominal, the stationary phase
    # shifts from the standard Fresnel branch exp(ik(r_A-r_B)^2/(2*dz))
    # to the anti-Fresnel branch exp(ik(r_A+r_B)^2/(2*dz)).
    anti_fresnel = False
    if q_in is not None and q_in.real < 0 and abs(q_in.real) < d_nominal:
        anti_fresnel = True

    for jp in range(n_patches):
        r_lo, r_hi = patch_edges[jp], patch_edges[jp + 1]
        if jp == n_patches - 1:
            mask = (r_in >= r_lo) & (r_in <= r_hi)
        else:
            mask = (r_in >= r_lo) & (r_in < r_hi)
        idx = np.where(mask)[0]
        if len(idx) < 2:
            continue

        r_p = r_in[idx]
        r_c = 0.5 * (r_lo + r_hi)
        hw = 0.5 * (r_hi - r_lo)
        z_sag_c = np.interp(r_c, r_in, z_sag_in)
        z_sag_in_prime = np.interp(r_c, r_in, z_sag_in_grad)

        # Fit demodulated V as complex polynomial
        V_p = V_demod[idx]
        _, c0_v, c1_v, c2_v = _fit_patch(V_p, r_p, center=r_c)

        # Skip patches with negligible field (avoids NaN from negative dz)
        if abs(c0_v) + abs(c1_v) * hw + abs(c2_v) * hw**2 < 1e-30:
            continue

        dz_patch = d_nominal + z_sag_out[idx_far] - z_sag_c  # (N_far,)

        # Skip output points with non-positive propagation distance
        valid = dz_patch > 0
        if not np.any(valid):
            continue

        kappa = np.where(valid, k / (2.0 * dz_patch), 0.0)

        # Branch selection: standard Fresnel uses (r_c - r_B),
        # anti-Fresnel (focus crossing) uses (r_c + r_B).
        if anti_fresnel:
            dr_eff = r_c + r_out_far
        else:
            dr_eff = r_c - r_out_far

        # Phase coefficients for Fresnel integral.
        # Standard: kernel phase = k*(r_A-r_B)^2/(2*dz)
        # Anti-Fresnel: kernel phase = k*(r_A+r_B)^2/(2*dz)
        # Expanded around patch center r_c (delta_r = r_A - r_c):
        #   dr_eff = (r_c ∓ r_B), so (r_A ∓ r_B)^2 = (dr_eff + δ)^2
        z_sag_in_hess_c = np.interp(r_c, r_in, z_sag_in_hess)
        if R_in is not None:
            kappa_R = k / (2.0 * R_in)
            P0 = kappa * dr_eff**2 + kappa_R * r_c**2
            P1 = 2.0 * kappa * dr_eff + 2.0 * kappa_R * r_c - k * z_sag_in_prime
            P2 = kappa + kappa_R - k * z_sag_in_hess_c / 2.0
        else:
            P0 = kappa * dr_eff**2
            P1 = 2.0 * kappa * dr_eff - k * z_sag_in_prime
            P2 = kappa - k * z_sag_in_hess_c / 2.0

        # Add extra_phase contributions (Taylor expansion within patch)
        if extra_phase_in is not None:
            phi_c = np.interp(r_c, r_in, extra_phase_in)
            phi_prime_c = np.interp(r_c, r_in, extra_phase_grad)
            phi_hess_c = np.interp(r_c, r_in, extra_phase_hess)
            P0 = P0 + phi_c
            P1 = P1 + phi_prime_c
            P2 = P2 + phi_hess_c / 2.0

        I_patch = _fresnel_integral_analytical(c0_v, c1_v, c2_v, P0, P1, P2, hw)

        dz_safe = np.where(valid, dz_patch, 1.0)  # avoid sqrt of negative
        pf = (-1j)**(l + 1) * np.sqrt(k / (2.0 * np.pi * dz_safe))
        pf = pf / np.sqrt(np.maximum(r_out_far, 1e-15))
        # Branch 2 (standard): exp(+i*alpha_l); Branch 1 (anti): exp(-i*alpha_l)
        if anti_fresnel:
            pf = pf * np.exp(-1j * alpha_l)
        else:
            pf = pf * np.exp(1j * alpha_l)
        pf = pf * np.exp(1j * k * (dz_safe - d_nominal))
        pf = np.where(valid, pf, 0.0)

        U_far += pf * I_patch

    U_out[far_axis] = U_far
    return U_out
