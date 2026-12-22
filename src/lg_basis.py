#!/usr/bin/env python3
"""
Laguerre-Gaussian mode definitions for radial Huygens-Fresnel solver.

LG_{p,l}(r, phi) = R_{p,l}(r) * exp(i*l*phi)

where R_{p,l}(r) is the radial part with normalization:
    integral_0^inf |R_{p,l}(r)|^2 r dr = 1

This is the 1D radial normalization, suitable for the azimuthally
decomposed Huygens-Fresnel integral where each azimuthal order l
is an independent 1D problem.
"""

import numpy as np
from scipy.special import genlaguerre


def lg_radial(r, p, l, w):
    """Radial part of LG_{p,l} at waist w.

    Returns real amplitude R_{p,l}(r) (no azimuthal factor).
    Normalization: integral |R_{p,l}|^2 r dr = 1.

    Parameters:
        r: radial coordinates (array)
        p: radial mode index (>= 0)
        l: azimuthal mode index (integer, uses |l|)
        w: beam waist radius
    """
    al = abs(l)
    u = np.sqrt(2.0) * r / w
    u2 = u * u

    # Generalized Laguerre polynomial L_p^|l|(u^2)
    Lpl = genlaguerre(p, al)(u2)

    # Normalization: integral |R|^2 r dr = 1
    # Factor of sqrt(2*pi) larger than the 2D convention
    from math import factorial
    norm = np.sqrt(4.0 * factorial(p) / factorial(p + al)) / w

    return norm * (u ** al) * Lpl * np.exp(-u2 / 2.0)


def lg_field_on_surface(r, z_sag, p, l, q, k):
    """LG_{p,l} evaluated on a surface with sag z_sag(r).

    The mode is defined by its q-parameter at the surface.
    Includes wavefront curvature and Gouy phase from q.
    The surface height z_sag(r) contributes additional phase k*z_sag(r).

    Parameters:
        r: radial coordinates (array)
        z_sag: surface sag values at r (array, same shape as r)
        p, l: mode indices
        q: complex beam parameter at this surface
        k: wavenumber (2*pi/lambda)

    Returns:
        Complex field values at (r, z_sag(r)).
    """
    al = abs(l)
    w_q = np.sqrt(-q.imag * 2.0 / k)  # w from q: 1/q = 1/R - i*lambda/(pi*w^2)
    # Actually: q = z + i*z_R, so w^2 = (lambda/pi) * (z_R + z^2/z_R)
    # More precisely: w(z) from |q|^2/Im(q) = pi*w^2/lambda
    # w^2 = lambda * |q|^2 / (pi * Im(q))  [only valid when Im(q) > 0]
    w_q = np.sqrt(np.abs(q.imag) * 2.0 / k)  # z_R = Im(q), w0^2 = lambda*z_R/pi
    # w(z)^2 = w0^2 * (1 + (z/z_R)^2) = w0^2 * |q|^2 / z_R^2
    z_R = q.imag
    w0 = np.sqrt(2.0 * z_R / k)  # w0^2 = 2*z_R/k = lambda*z_R/pi
    w_z = w0 * np.abs(q) / z_R

    # Wavefront radius of curvature
    if abs(q.real) < 1e-15:
        R_wf = np.inf
    else:
        R_wf = np.abs(q)**2 / q.real  # R = |q|^2 / Re(q)

    # Gouy phase
    gouy = (2 * p + al + 1) * np.arctan2(q.real, q.imag)

    # Radial amplitude at beam width w_z
    amplitude = lg_radial(r, p, l, w_z)

    # Wavefront curvature phase
    if np.isfinite(R_wf):
        phase_curv = k * r**2 / (2.0 * R_wf)
    else:
        phase_curv = 0.0

    # Surface sag phase
    phase_sag = k * z_sag

    # Total field (Gouy phase is negative by convention: exp(-i*gouy))
    return amplitude * np.exp(1j * (phase_curv - gouy + phase_sag))


def q_at_surface(q_ref, abcd):
    """Propagate q-parameter through an ABCD matrix.

    q_out = (A*q_in + B) / (C*q_in + D)

    Parameters:
        q_ref: complex beam parameter at input
        abcd: 2x2 ABCD matrix

    Returns:
        q at output
    """
    A, B = abcd[0, 0], abcd[0, 1]
    C, D = abcd[1, 0], abcd[1, 1]
    return (A * q_ref + B) / (C * q_ref + D)


def beam_width_from_q(q, k):
    """Extract beam width w(z) from q-parameter.

    q = z + i*z_R, w(z)^2 = (2/k) * |q|^2 / Im(q)
    """
    return np.sqrt(2.0 * np.abs(q)**2 / (k * q.imag))


def waist_from_q(q, k):
    """Extract beam waist w0 from q-parameter.

    w0^2 = 2*Im(q)/k
    """
    return np.sqrt(2.0 * q.imag / k)
