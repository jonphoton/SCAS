#!/usr/bin/env python3
"""
Random 2D phase screen generation and azimuthal Fourier decomposition.

Generates band-limited random form errors with spatial frequencies between
k_min = 2*pi/w_max and k_max = 2*pi/w_min, and specified RMS in radians
per pass.

The screen is decomposed into azimuthal Fourier components:
    h(r, theta) = sum_{m=-m_max}^{m_max} h_m(r) * exp(i*m*theta)
which are used to compute coupling between different azimuthal orders.

Convention: h[i, j] is at position (x[i], y[j]), compatible with
RegularGridInterpolator((x, y), h).
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def generate_bandlimited_phase_screen(n_grid, dx, w_min, w_max, sigma_rms,
                                       seed=None):
    """Generate a 2D band-limited random phase screen.

    The screen h(x, y) has spatial frequency content only between
    k_min = 2*pi/w_max and k_max = 2*pi/w_min, with RMS of 2*pi*sigma_rms.

    Parameters:
        n_grid: number of grid points per axis (power of 2 preferred)
        dx: grid spacing (mm)
        w_min: minimum spatial wavelength (mm) -> k_max = 2*pi/w_min
        w_max: maximum spatial wavelength (mm) -> k_min = 2*pi/w_max
        sigma_rms: RMS form error in waves (phase per pass = 2*pi*sigma_rms rad)
        seed: random seed for reproducibility

    Returns:
        h: (n_grid, n_grid) real array, phase screen in radians per pass.
           h[i, j] is at position (x[i], x[j]).
        x: 1D coordinate array (mm), centered at 0
    """
    rng = np.random.default_rng(seed)

    # Coordinate grid centered at 0
    x = (np.arange(n_grid) - n_grid // 2) * dx

    # Frequency grid — use broadcasting (no meshgrid) for consistent indexing
    # k0[i] is the frequency along axis 0, k1[j] along axis 1
    k_arr = 2 * np.pi * np.fft.fftfreq(n_grid, dx)
    K_mag = np.sqrt(k_arr[:, None]**2 + k_arr[None, :]**2)

    # Bandpass filter: annular ring in k-space
    k_min = 2 * np.pi / w_max
    k_max = 2 * np.pi / w_min
    bandpass = ((K_mag >= k_min) & (K_mag <= k_max)).astype(float)

    # Complex Gaussian noise in Fourier domain
    noise_fft = (rng.standard_normal((n_grid, n_grid)) +
                 1j * rng.standard_normal((n_grid, n_grid)))
    noise_fft *= bandpass

    # Enforce Hermitian symmetry for real output: h_hat(-k) = h_hat(k)*
    for i0 in range(n_grid):
        for i1 in range(n_grid):
            i0_neg = (-i0) % n_grid
            i1_neg = (-i1) % n_grid
            if i0 * n_grid + i1 < i0_neg * n_grid + i1_neg:
                noise_fft[i0_neg, i1_neg] = np.conj(noise_fft[i0, i1])

    # DC and Nyquist must be real
    noise_fft[0, 0] = noise_fft[0, 0].real
    if n_grid % 2 == 0:
        nh = n_grid // 2
        noise_fft[nh, 0] = noise_fft[nh, 0].real
        noise_fft[0, nh] = noise_fft[0, nh].real
        noise_fft[nh, nh] = noise_fft[nh, nh].real

    # Transform to real space
    h_raw = np.real(np.fft.ifft2(noise_fft)) * n_grid

    # Scale to desired RMS
    current_rms = np.sqrt(np.mean(h_raw**2))
    target_rms = 2 * np.pi * sigma_rms  # radians
    if current_rms > 0:
        h = h_raw * (target_rms / current_rms)
    else:
        h = h_raw

    return h, x


def generate_bandlimited_phase_screen_1d(n_pts, dx, w_min, w_max, sigma_rms,
                                          seed=None):
    """Generate a 1D band-limited random phase screen.

    Same convention as the 2D version: h(x) has spatial frequency content
    between k_min = 2*pi/w_max and k_max = 2*pi/w_min, with
    RMS = 2*pi*sigma_rms radians per pass.

    Parameters:
        n_pts: number of grid points (power of 2 preferred)
        dx: grid spacing (mm)
        w_min: minimum spatial wavelength (mm) -> k_max = 2*pi/w_min
        w_max: maximum spatial wavelength (mm) -> k_min = 2*pi/w_max
        sigma_rms: RMS form error in waves (phase per pass = 2*pi*sigma_rms rad)
        seed: random seed for reproducibility

    Returns:
        h: 1D array, phase screen in radians per pass
        x: 1D coordinate array (mm), centered at 0
    """
    rng = np.random.default_rng(seed)

    x = (np.arange(n_pts) - n_pts // 2) * dx

    k_arr = 2 * np.pi * np.fft.fftfreq(n_pts, dx)
    k_min = 2 * np.pi / w_max
    k_max = 2 * np.pi / w_min
    bandpass = ((np.abs(k_arr) >= k_min) & (np.abs(k_arr) <= k_max)).astype(float)

    noise_fft = (rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts))
    noise_fft *= bandpass

    # Enforce Hermitian symmetry for real output: h_hat[-k] = h_hat[k]*
    for i in range(1, n_pts // 2):
        noise_fft[n_pts - i] = np.conj(noise_fft[i])
    noise_fft[0] = noise_fft[0].real
    if n_pts % 2 == 0:
        noise_fft[n_pts // 2] = noise_fft[n_pts // 2].real

    h_raw = np.real(np.fft.ifft(noise_fft)) * np.sqrt(n_pts)

    current_rms = np.sqrt(np.mean(h_raw**2))
    target_rms = 2 * np.pi * sigma_rms
    if current_rms > 0:
        h = h_raw * (target_rms / current_rms)
    else:
        h = h_raw

    return h, x


def azimuthal_decomposition(h, x, r_eval, m_max):
    """Decompose 2D phase screen into azimuthal Fourier components.

    h(r, theta) = sum_{m=-m_max}^{m_max} h_m(r) * exp(i*m*theta)

    h_m(r) = (1/2pi) * integral_0^{2pi} h(r, theta) * exp(-i*m*theta) d_theta

    Vectorized: interpolates h onto (r, theta) grid, then FFT along theta.

    Parameters:
        h: (n_grid, n_grid) 2D phase screen. h[i, j] is at (x[i], x[j]).
        x: 1D coordinate array (same for both axes)
        r_eval: 1D array of radial positions to evaluate h_m at
        m_max: maximum azimuthal order to decompose

    Returns:
        h_m: dict mapping m -> h_m(r_eval), complex array
             m ranges from -m_max to m_max
    """
    n_theta = max(256, 4 * (m_max + 1))
    n_theta = n_theta + (n_theta % 2)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)

    # Interpolator: h[i, j] at (x[i], x[j])
    # interp((a, b)) returns h at position (x-coord=a, y-coord=b)
    interp = RegularGridInterpolator((x, x), h, method='linear',
                                      bounds_error=False, fill_value=0.0)

    # Build (n_r, n_theta) grid of (x, y) = (r*cos(theta), r*sin(theta))
    R, TH = np.meshgrid(r_eval, theta, indexing='ij')
    X_eval = R * np.cos(TH)
    Y_eval = R * np.sin(TH)
    pts = np.column_stack([X_eval.ravel(), Y_eval.ravel()])

    # Evaluate h at all (r, theta) points
    h_rt = interp(pts).reshape(len(r_eval), n_theta)

    # FFT along theta: h_m(r) = (1/N) sum h(r, theta_j) exp(-i*m*theta_j)
    H_fft = np.fft.fft(h_rt, axis=1) / n_theta

    h_m = {}
    for m in range(-m_max, m_max + 1):
        idx = m % n_theta
        h_m[m] = H_fft[:, idx]

    return h_m
