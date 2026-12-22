#!/usr/bin/env python3
"""
GUI for finesse vs epsilon sweep with form errors, quartic phase, apodization,
and optional aperture diameter sweep.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from multiprocessing.pool import ThreadPool
import os
import time

import roundtrip_modal
from phase_screen_random import generate_bandlimited_phase_screen
import catseye_fox_li
from catseye_fox_li import k0, aperture_radius as default_aperture_radius
from zemax_parser import parse_zmx
import hg2d_modal
from matplotlib.colors import LinearSegmentedColormap

# Pastel color palette (reference: 'C0' blue used for mode phase)
_PASTEL_BLUE = 'C0'           # #1f77b4 — gentle blue
_PASTEL_GREEN = '#7dc98f'      # soft sage green (replaces red)
_PASTEL_BLUE_LIGHT = '#a3cce0' # light blue for fills / lens bodies
_PASTEL_GOLD = '#f0c87a'       # soft peach for micro lens
_MODE_CMAP = LinearSegmentedColormap.from_list(
    'pastel_blue', ['#ffffff', '#1f77b4'])

# Default lens parameters (AFL12-18) for reset
_DEFAULT_LENS = {
    'R1': 5.347, 'k1': -0.695,
    'asph1': {4: 2.57200e-05, 6: -1.40300e-06, 8: -7.46480e-08,
              10: 8.77600e-10, 12: -7.21200e-11, 14: 8.74800e-13},
    'R2': -18.0, 'k2': 0.0, 'asph2': {},
    'ct': 7.5, 'clear_ap': 11.25,
    'n_glass': catseye_fox_li.n_glass,
    'name': 'AFL12-18',
}

# Default AR coating stack (same for both surfaces)
_src_dir = os.path.dirname(os.path.abspath(__file__))
_repo_dir = os.path.dirname(_src_dir)

_default_coating_path = os.path.join(_src_dir, 'default_AR_coating.json')

# Default form error height maps (measured, in data/)
_default_fe_S1_path = os.path.join(_repo_dir, 'data',
                                   'asphere_S1_height_error.csv')
_default_fe_S2_path = os.path.join(_repo_dir, 'data',
                                   'asphere_S2_height_error.csv')

# Default relay lens (LA4579) loaded at startup
_relay_zmx_path = os.path.join(_src_dir, 'LA4579.zmx')
try:
    _DEFAULT_RELAY = parse_zmx(_relay_zmx_path,
                                wavelength_mm=catseye_fox_li.wavelength)
except Exception:
    _DEFAULT_RELAY = None


def reload_lens_params():
    """Re-read lens params from catseye_fox_li after set_lens()."""
    global k0, default_aperture_radius
    k0 = catseye_fox_li.k0
    default_aperture_radius = catseye_fox_li.aperture_radius


# ================================================================
# Beam profile helpers (ported from gui_telescope_sweep.py)
# ================================================================

from lg_basis import beam_width_from_q, q_at_surface


def beam_waist_profile(geometry, ct_asph, M_fwd_asph,
                        d_tele=None, ct_relay=None, M_fwd_relay=None,
                        d_relay=None, f_micro=None, d_micro=None,
                        use_telescope=False, n_pts=500):
    """Compute beam waist w(z) along the full cavity.

    Returns:
        z_arr, w_arr, elements (or None, None, None if geometry is None)
    """
    if geometry is None:
        return None, None, None

    q = geometry['q_S1']
    d1 = geometry['d1']
    _k0 = catseye_fox_li.k0

    z = 0.0
    segments = []

    if use_telescope:
        # Flipped asphere: M1 → free(d1) → S2[asph]S1 → d_tele → relay...
        M_bwd_asph = catseye_fox_li._abcd_bwd(M_fwd_asph)

        # M1 to S2 of asphere.  When a cell is configured, the physical
        # distance d1 contains a flat-flat fused-silica window: vacuum (v)
        # next to M1, glass (t), and air (a) next to S2.  The cell is paraxially
        # equivalent to free-space of length t/n, so we split the M1→S2 leg
        # into (vacuum) + (cell-equivalent free space) + (air).  Without this
        # split the plot uses d1 of pure air and the asphere mis-collimates
        # (creating a phantom focal spot in the telescope arm).
        cell_info = getattr(catseye_fox_li, 'cell', None)
        if cell_info:
            t_c = cell_info.get('thickness', 0.0)
            n_c = cell_info.get('n_glass', None)
            v_c = cell_info.get('vacuum_after', 0.0)
            a_c = cell_info.get('air_gap_before', 0.0)
        else:
            t_c = n_c = None
            v_c = a_c = 0.0
        if t_c and n_c and n_c > 1.0 and (v_c + t_c + a_c) > 0:
            # Light goes from M1 in the cavity into the cell vacuum first,
            # then through glass, then the small air gap, then S2.  If the
            # sum (v + t + a) doesn't exactly equal d1 (because the user's
            # cell dimensions weren't tuned to land M1 exactly on the cell-
            # shifted focal plane), absorb the residual into extra vacuum
            # between M1 and the cell so the asphere position matches the
            # modal solver's d1.
            phys_sum = v_c + t_c + a_c
            residual = d1 - phys_sum
            if residual > 0:
                segments.append(('air_residual_M1', z, z + residual, 'free', None))
                z += residual
            segments.append(('air_M1_cellback', z, z + v_c, 'free', None))
            z += v_c
            segments.append(('cell_glass', z, z + t_c, 'cell',
                             (t_c, n_c)))
            z += t_c
            segments.append(('air_cellfront_S2', z, z + a_c, 'free', None))
            z += a_c
        else:
            segments.append(('air_M1_S2', z, z + d1, 'free', None))
            z += d1
        z_asph_start = z

        # Through asphere backward (S2 → S1)
        segments.append(('asphere', z, z + ct_asph, 'lens', M_bwd_asph))
        z += ct_asph

        # S1 to relay
        segments.append(('air_tele', z, z + d_tele, 'free', None))
        z += d_tele
        z_S1_relay = z

        segments.append(('relay', z, z + ct_relay, 'lens', M_fwd_relay))
        z += ct_relay

        segments.append(('air_relay', z, z + d_relay, 'free', None))
        z += d_relay
        z_micro = z

        M_micro = catseye_fox_li._thin_lens_abcd(f_micro)
        segments.append(('micro', z, z, 'thin_lens', M_micro))

        segments.append(('air_micro', z, z + d_micro, 'free', None))
        z += d_micro

        q_M1 = geometry['q_M1']
    else:
        # Original layout: M1 → free(d1) → S1[asph]S2 → free(d2) → M2
        segments.append(('air_M1_S1', z, z + d1, 'free', None))
        z += d1
        z_asph_start = z

        segments.append(('asphere', z, z + ct_asph, 'lens', M_fwd_asph))
        z += ct_asph

        d2 = geometry.get('d2', catseye_fox_li.BFD + geometry['eps'])
        segments.append(('air_d2', z, z + d2, 'free', None))
        z += d2

        q_M1 = q - d1

    z_M2 = z
    z_samples = []
    w_samples = []

    q_current = q_M1
    for seg in segments:
        label, z0, z1, stype, abcd = seg
        if stype == 'free':
            length = z1 - z0
            if length > 0:
                n_seg = max(int(length / (z_M2 / n_pts)), 10)
                dz = np.linspace(0, length, n_seg, endpoint=False)
                for d in dz:
                    q_here = q_current + d
                    w = beam_width_from_q(q_here, _k0)
                    z_samples.append(z0 + d)
                    w_samples.append(w)
                q_current = q_current + length
        elif stype == 'cell':
            # Flat-flat glass cell: physical thickness t, index n.  Paraxially
            # equivalent to free space of length t/n.  We still plot the
            # physical z-extent (z1 − z0 = t) but the q-parameter advances by
            # only t/n.
            t_c, n_c = abcd  # repurposed slot
            length = z1 - z0
            dz_per_step = (length / n_c) / max(int(length / (z_M2 / n_pts)), 10)
            n_seg = max(int(length / (z_M2 / n_pts)), 10)
            for i in range(n_seg):
                z_here = z0 + (i / n_seg) * length      # physical z
                q_here = q_current + (i / n_seg) * (length / n_c)  # paraxial q
                w = beam_width_from_q(q_here, _k0)
                z_samples.append(z_here)
                w_samples.append(w)
            q_current = q_current + length / n_c
        elif stype == 'lens':
            q_exit = q_at_surface(q_current, abcd)
            n_seg = 5
            for i in range(n_seg):
                frac = i / n_seg
                inv_q_in = 1.0 / q_current
                inv_q_out = 1.0 / q_exit
                inv_q_mid = inv_q_in + frac * (inv_q_out - inv_q_in)
                q_mid = 1.0 / inv_q_mid
                w = beam_width_from_q(q_mid, _k0)
                z_samples.append(z0 + frac * (z1 - z0))
                w_samples.append(w)
            q_current = q_exit
        elif stype == 'thin_lens':
            q_current = q_at_surface(q_current, abcd)

    z_samples.append(z_M2)
    w_samples.append(beam_width_from_q(q_current, _k0))

    elements = [
        {'type': 'mirror', 'z': 0.0, 'label': 'M1'},
        {'type': 'asphere', 'z': z_asph_start, 'ct': ct_asph,
         'flipped': use_telescope},
    ]
    if use_telescope:
        elements.append({'type': 'relay', 'z': z_S1_relay, 'ct': ct_relay})
        elements.append({'type': 'micro', 'z': z_micro, 'f': f_micro})
    elements.append({'type': 'mirror', 'z': z_M2, 'label': 'M2'})

    return np.array(z_samples), np.array(w_samples), elements


def draw_lens_on_axis(ax, z_start, ct, R1, k1, asph1, R2, k2, asph2,
                       aperture_radius, color=_PASTEL_BLUE_LIGHT, alpha=0.3):
    """Draw a lens cross-section on the beam waist plot."""
    r = np.linspace(-aperture_radius, aperture_radius, 200)
    r_abs = np.abs(r)

    c1 = 1.0 / R1 if np.isfinite(R1) and abs(R1) > 1e-10 else 0.0
    if abs(c1) > 1e-15:
        sq = np.maximum(1.0 - (1.0 + k1) * c1**2 * r_abs**2, 0.0)
        sag1 = c1 * r_abs**2 / (1.0 + np.sqrt(sq))
    else:
        sag1 = np.zeros_like(r)
    for power, coeff in asph1.items():
        sag1 = sag1 + coeff * r_abs**power

    c2 = 1.0 / R2 if np.isfinite(R2) and abs(R2) > 1e-10 else 0.0
    if abs(c2) > 1e-15:
        sq = np.maximum(1.0 - (1.0 + k2) * c2**2 * r_abs**2, 0.0)
        sag2 = c2 * r_abs**2 / (1.0 + np.sqrt(sq))
    else:
        sag2 = np.zeros_like(r)
    for power, coeff in asph2.items():
        sag2 = sag2 + coeff * r_abs**power

    z1 = z_start + sag1
    z2 = z_start + ct + sag2
    ax.fill_betweenx(r, z1, z2, color=color, alpha=alpha, linewidth=0)
    ax.plot(z1, r, color=color, linewidth=1)
    ax.plot(z2, r, color=color, linewidth=1)


def draw_thin_lens_on_axis(ax, z_pos, f, half_height,
                             color=_PASTEL_GOLD, alpha=0.4):
    """Draw a thin lens as a biconvex shape."""
    r = np.linspace(-half_height, half_height, 100)
    max_width = min(0.5, half_height * 0.3)
    width = max_width * (1.0 - (r / half_height)**2)
    ax.fill_betweenx(r, z_pos - width, z_pos + width,
                      color=color, alpha=alpha, linewidth=0)


def draw_mirror_on_axis(ax, z_pos, half_height, color='gray'):
    """Draw a flat mirror as a thick vertical line."""
    ax.plot([z_pos, z_pos], [-half_height, half_height],
            color=color, linewidth=3, solid_capstyle='butt')


# ================================================================
# Worker globals (shared via threads)
# ================================================================
_sw_L = None
_sw_aperture_radii = None  # list of aperture radii to sweep over

# HG 2D solver worker globals
_sw_hg2d_N_max = None
_sw_hg2d_use_tele = False
_sw_hg2d_M_fwd_relay = None
_sw_hg2d_d_tele = None
_sw_hg2d_d_relay = None
_sw_hg2d_f_micro = None
_sw_hg2d_d_micro = None
_sw_hg2d_delta_micro = 0.0
_sw_hg2d_ap_relay = None
_sw_hg2d_ap_micro = 0.0
_sw_hg2d_eps_target = 'asphere'
_sw_hg2d_screens_2d = None  # list of (h_2d, x) tuples
_sw_hg2d_n_real = 1
_sw_hg2d_r0_quartic = None
_sw_hg2d_apod_coeff = None
_sw_hg2d_r0_apod = None
_sw_hg2d_catseye_mode = 'weyl'  # 'diagonal', 'frft', 'exact', 'weyl', 'parity', 'vanvleck', 'vector'
_sw_hg2d_seidel_order = 4
_sw_hg2d_beta_tilt = 0.0
_sw_hg2d_coating_tables = None  # dict {'S1': ..., 'S2': ...} for vector mode


def _finesse_from_lam(lam):
    a = abs(lam)
    loss = max(1.0 - a**2, 0.0)
    return np.pi * a / loss if loss > 0 else np.inf


def _reconstruct_mode_2d(eigvec, N_max, w, n_pts=128):
    """Reconstruct 2D intensity from HG eigenvector.

    Parameters:
        eigvec: (N_2d,) complex eigenvector from modal_round_trip_2d
        N_max: modes per axis
        w: beam width at reconstruction plane (mm)
        n_pts: grid resolution

    Returns:
        intensity: (n_pts, n_pts) array
        extent_um: spatial half-extent in micrometers (for imshow)
    """
    x_max = 4.0 * w
    x = np.linspace(-x_max, x_max, n_pts)
    psi_x = hg2d_modal._build_hg_modes_1d(N_max, w, x)
    psi_y = hg2d_modal._build_hg_modes_1d(N_max, w, x)
    C = eigvec.reshape(N_max, N_max)
    psi_2d = psi_x.T @ C @ psi_y
    intensity = np.abs(psi_2d)**2
    extent_um = x_max * 1e3
    return intensity, extent_um


def _compute_mode_shapes(info, results_by_real, n_real):
    """Compute ideal and best-realization mode shapes at eps_mid.

    Returns:
        (I_ideal, I_best, extent_um, best_si, w_plot_um)
        or None if computation fails.
    """
    geom = info.get('geom_mid')
    if geom is None:
        return None

    N_max = info.get('N_max', _sw_hg2d_N_max)
    mode = info.get('catseye_mode', _sw_hg2d_catseye_mode)
    if N_max is None or mode is None:
        return None
    wl = catseye_fox_li.wavelength
    use_exact = mode in ('exact', 'weyl', 'vanvleck', 'parity', 'vector')
    is_vector = (mode == 'vector')

    # Coating tables for vector mode
    ct_kw = {}
    if is_vector and _sw_hg2d_coating_tables is not None:
        ct_kw['coating_tables'] = _sw_hg2d_coating_tables

    geom = dict(geom)
    if _sw_aperture_radii is not None:
        geom['aperture_radius'] = _sw_aperture_radii[0]

    try:
        evals0, evecs0, _ = hg2d_modal.modal_round_trip_2d(
            N_max, wl, geom, exact_catseye=use_exact,
            catseye_mode=mode, verbose=False, **ct_kw)
    except Exception as exc:
        print(f"[mode shapes] ideal eigenvector failed: {exc}")
        return None

    eps_mid = info['eps_mid']
    best_si = 0
    best_fin = 0
    for si in range(n_real):
        data = results_by_real.get(si, [])
        if not data:
            continue
        idx = np.argmin([abs(r['eps'] - eps_mid) for r in data])
        fin = data[idx].get('finesse_exact', 0)
        if fin > best_fin:
            best_fin = fin
            best_si = si

    evecs_best = evecs0
    if (_sw_hg2d_screens_2d is not None
            and best_si < len(_sw_hg2d_screens_2d)):
        try:
            BW, x_quad = hg2d_modal.precompute_basis_2d(
                N_max, geom['w_S1'])
            scr = _sw_hg2d_screens_2d[best_si]
            if len(scr) == 4:
                h_2d, x_scr, h_S2, x_S2 = scr
                if x_scr is None and x_S2 is not None:
                    x_scr = x_S2
            else:
                h_2d, x_scr = scr
                h_S2, x_S2 = None, None
            delta_x = geom.get('delta_S1', 0.0)
            F = hg2d_modal.build_form_error_from_basis(
                BW, x_quad, h_2d, x_scr, delta_x=delta_x,
                h_screen_S2=h_S2, x_screen_S2=x_S2)
            _, evecs_best, _ = hg2d_modal.modal_round_trip_2d(
                N_max, wl, geom, form_error_matrix=F,
                exact_catseye=use_exact, catseye_mode=mode,
                verbose=False, **ct_kw)
        except Exception as exc:
            print(f"[mode shapes] perturbed eigenvector failed: {exc}")
            evecs_best = evecs0

    # For vector mode: extract dominant polarization component from 2N² eigenvec
    N_2d = N_max * N_max

    def _extract_scalar_evec(evec_full):
        """From a vector (2N²) eigvec, return the dominant N² component."""
        if len(evec_full) == 2 * N_2d:
            comp_x = evec_full[:N_2d]
            comp_y = evec_full[N_2d:]
            if np.linalg.norm(comp_x) >= np.linalg.norm(comp_y):
                return comp_x
            else:
                return comp_y
        return evec_full

    # Determine smallest-waist plane and propagate eigenvector there.
    # Eigenvectors are in the HG basis at M1 (round-trip reference plane).
    # - Telescope mode: M1 IS the smallest waist → no propagation needed.
    # - Simple catseye: smallest waist is at M2 (focal point) → propagate
    #   from M1 through S1 and half-catseye using FrFT Gouy phases.
    use_telescope = geom.get('use_telescope', False)
    if use_telescope:
        w_plot = geom.get('w_M1', geom['w_S1'])
        plane_label = 'M1'
    else:
        # Propagate to M2: total Gouy = M1→S1 + S1→M2 (through lens)
        gouy_M1_M2 = geom['gouy_M1_S1'] + geom['gouy_S1_M2']
        k0 = 2.0 * np.pi / wl
        q_S1 = geom['q_S1']
        M_half = catseye_fox_li.mat_free(
            geom['d_short']) @ catseye_fox_li.M_fwd_lens
        q_M2 = ((M_half[0, 0] * q_S1 + M_half[0, 1])
                / (M_half[1, 0] * q_S1 + M_half[1, 1]))
        w_plot = beam_width_from_q(q_M2, k0)

        # Apply FrFT phase to propagate eigenvectors from M1 to M2
        frft_M1_M2 = hg2d_modal._frft_phases(N_max, gouy_M1_M2)
        evecs0 = evecs0.copy()
        if is_vector:
            # Apply FrFT to both polarization blocks
            frft_vec = np.tile(frft_M1_M2, 2)
            evecs0[:, 0] *= frft_vec
        else:
            evecs0[:, 0] *= frft_M1_M2
        evecs_best = evecs_best.copy()
        if is_vector:
            evecs_best[:, 0] *= frft_vec
        else:
            evecs_best[:, 0] *= frft_M1_M2
        plane_label = 'M2'

    ev0 = _extract_scalar_evec(evecs0[:, 0])
    ev_best = _extract_scalar_evec(evecs_best[:, 0])

    I_ideal, extent_um = _reconstruct_mode_2d(ev0, N_max, w_plot)
    I_best, _ = _reconstruct_mode_2d(ev_best, N_max, w_plot)

    return I_ideal, I_best, extent_um, best_si, w_plot * 1e3, plane_label


def _compute_one_hg2d_eps(args):
    """Worker: compute finesse for ALL realizations at one (eps, ap_idx).

    Builds clip+aberr once per eps, precomputes BW basis for form errors,
    then loops over realizations.
    Returns a list of result dicts (one per realization).

    Accepts (eps, ap_idx) or (eps, ap_idx, delta_micro) for displacement scan.
    """
    if len(args) == 3:
        eps, ap_idx, delta_micro = args
    else:
        eps, ap_idx = args
        delta_micro = _sw_hg2d_delta_micro
    geometry = catseye_fox_li.hg2d_telescope_geometry(
        eps, _sw_L,
        M_fwd_relay=_sw_hg2d_M_fwd_relay,
        d_tele=_sw_hg2d_d_tele, d_relay=_sw_hg2d_d_relay,
        f_micro=_sw_hg2d_f_micro, d_micro=_sw_hg2d_d_micro,
        delta_micro=delta_micro,
        ap_relay=_sw_hg2d_ap_relay, ap_micro=_sw_hg2d_ap_micro,
        use_telescope=_sw_hg2d_use_tele,
        eps_target=_sw_hg2d_eps_target,
        compute_frft_screens=(_sw_hg2d_catseye_mode == 'frft'),
        beta_tilt=_sw_hg2d_beta_tilt)
    if geometry is None:
        return None

    geometry['aperture_radius'] = _sw_aperture_radii[ap_idx]
    N_max = _sw_hg2d_N_max
    wl = catseye_fox_li.wavelength
    n_real = _sw_hg2d_n_real
    delta_x = geometry.get('delta_S1', 0.0)

    # Precompute BW basis ONCE (reused for S1 operator + form error builds)
    BW, x_quad = hg2d_modal.precompute_basis_2d(N_max, geometry['w_S1'])

    mode = _sw_hg2d_catseye_mode
    use_exact = mode in ('exact', 'weyl', 'vanvleck', 'parity', 'phasespace',
                         'split_vv', 'vector')

    if use_exact:
        # Exact/Weyl/VV/Parity: single operator replaces S1_op @ cat @ S1_op
        catseye_op = None
        S1_base = None
        deg6_skipped = False
    else:
        # Diagonal FrFT or FrFT screens: build S1_op
        catseye_op = None
        delta_c40 = None
        delta_c60 = None
        deg6_skipped = False
        if mode == 'frft' and 'cross_coeffs' in geometry:
            catseye_op, delta_c40, delta_c60, deg6_skipped = hg2d_modal.build_catseye_frft_operator(
                N_max, wl, geometry['gouy_catseye'],
                geometry['w_S1'], geometry['cross_coeffs'],
                seidel_order=_sw_hg2d_seidel_order,
                cross_coeffs_diff=geometry.get('cross_coeffs_diff'))

        # Build base S1 operator ONCE (clip + aberr + quartic + apod)
        S1_base = hg2d_modal.build_S1_operator(
            N_max, wl, geometry,
            r0_quartic=_sw_hg2d_r0_quartic,
            apod_coeff=_sw_hg2d_apod_coeff,
            r0_apod=_sw_hg2d_r0_apod,
            delta_c40=delta_c40,
            delta_c60=delta_c60,
            precomputed_BW=BW, precomputed_x_grid=x_quad)

    # Precompute FrFT phases (reused for all realizations)
    ph1 = hg2d_modal._frft_phases(N_max, geometry['gouy_M1_S1'])
    ph_cat = hg2d_modal._frft_phases(N_max, geometry['gouy_catseye'])
    ph4 = hg2d_modal._frft_phases(N_max, geometry['gouy_S1_M1'])
    frft_ph = (ph1, ph_cat, ph4)

    # Coating tables for vector mode
    ct_kw = {}
    if mode == 'vector' and _sw_hg2d_coating_tables is not None:
        ct_kw['coating_tables'] = _sw_hg2d_coating_tables

    # Unperturbed eigenvalue (once per eps)
    evals0, _, _ = hg2d_modal.modal_round_trip_2d(
        N_max, wl, geometry, precomputed_S1_op=S1_base,
        frft_phases=frft_ph, precomputed_catseye_op=catseye_op,
        exact_catseye=use_exact, catseye_mode=mode, verbose=False,
        **ct_kw)
    lam0 = evals0[0]
    loss0 = max(1.0 - abs(lam0)**2, 0.0)

    results = []
    for si in range(n_real):
        if BW is not None and _sw_hg2d_screens_2d is not None and si < len(_sw_hg2d_screens_2d):
            scr = _sw_hg2d_screens_2d[si]
            if len(scr) == 4:
                # File-based: (h_S1, x_S1, h_S2, x_S2)
                h_2d, x_scr, h_S2, x_S2 = scr
                # x_scr may be None if only S2 loaded
                if x_scr is None and x_S2 is not None:
                    x_scr = x_S2
            else:
                h_2d, x_scr = scr
                h_S2, x_S2 = None, None
            F = hg2d_modal.build_form_error_from_basis(
                BW, x_quad, h_2d, x_scr, delta_x=delta_x,
                h_screen_S2=h_S2, x_screen_S2=x_S2)
            evals_ex, _, _ = hg2d_modal.modal_round_trip_2d(
                N_max, wl, geometry, form_error_matrix=F,
                precomputed_S1_op=S1_base, frft_phases=frft_ph,
                precomputed_catseye_op=catseye_op,
                exact_catseye=use_exact, catseye_mode=mode, verbose=False,
                **ct_kw)
            lam_exact = evals_ex[0]
        else:
            lam_exact = lam0

        loss_ex = max(1.0 - abs(lam_exact)**2, 0.0)
        results.append({
            'eps': eps, 'real_idx': si, 'ap_idx': ap_idx,
            'delta_micro': delta_micro,
            'lam0': lam0, 'lam_exact': lam_exact,
            'loss0': loss0, 'loss_exact': loss_ex,
            'finesse0': _finesse_from_lam(lam0),
            'finesse_exact': _finesse_from_lam(lam_exact),
            'w_S1': geometry['w_S1'], 'gouy_rt': geometry['gouy_RT'],
            'half_trace': geometry.get('half_trace', 0.0),
            'delta_S1': geometry.get('delta_S1', 0.0),
            'deg6_skipped': deg6_skipped,
        })
    return results



# ================================================================
# GUI
# ================================================================
class FinesseSweepGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Cavity Finesse Sweep")
        self.running = False
        self._loaded_asphere = dict(_DEFAULT_LENS)
        self._loaded_relay = dict(_DEFAULT_RELAY) if _DEFAULT_RELAY else None

        # --- Scrollable parameter panel (top) + fixed controls (bottom) ---
        left_frame = ttk.Frame(root)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=4)

        # Fixed bottom frame for buttons, progress, status, log
        self._bottom_frame = ttk.Frame(left_frame)
        self._bottom_frame.pack(side="bottom", fill="x")

        # Scrollable area fills remaining space above bottom_frame
        scroll_frame = ttk.Frame(left_frame)
        scroll_frame.pack(side="top", fill="both", expand=True)
        canvas = tk.Canvas(scroll_frame, width=340, highlightthickness=0)
        v_scroll = ttk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=v_scroll.set)
        v_scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        param_frame = ttk.Frame(canvas, padding=6)
        canvas.create_window((0, 0), window=param_frame, anchor="nw")
        param_frame.bind("<Configure>",
                         lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        # Mousewheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-event.delta), "units")
        canvas.bind("<MouseWheel>", _on_mousewheel)
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        self.params = {}
        hdr_font = ('TkDefaultFont', 10, 'bold')

        # --- Build parameter sections ---
        row = 0

        # Cavity Geometry
        ttk.Label(param_frame, text="Cavity Geometry", font=hdr_font).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(4, 1))
        row += 1
        for key, label, default in [
            ("L_cavity", "Long arm length (mm)", 10000.0),
            ("aperture_diam", "Aperture diameter (mm)", 11.25),
        ]:
            ttk.Label(param_frame, text=label).grid(row=row, column=0, sticky="w", padx=(12, 2))
            var = tk.StringVar(value=str(default))
            ttk.Entry(param_frame, textvariable=var, width=8).grid(row=row, column=1, sticky="w")
            self.params[key] = var
            row += 1

        # Lens load/reset buttons + flip checkbox
        lens_btn_frame = ttk.Frame(param_frame)
        lens_btn_frame.grid(row=row, column=0, columnspan=2, sticky="w", padx=(12, 0))
        ttk.Button(lens_btn_frame, text="Load Lens (.zmx)",
                   command=self._load_lens).pack(side="left", padx=(0, 4))
        ttk.Button(lens_btn_frame, text="Reset",
                   command=self._reset_lens).pack(side="left", padx=(0, 4))
        self.flip_asphere = tk.BooleanVar(value=False)
        ttk.Checkbutton(lens_btn_frame, text="Flip",
                        variable=self.flip_asphere,
                        command=self._apply_asphere_flip).pack(side="left")
        row += 1

        # Lens info label
        self.lens_info_var = tk.StringVar(
            value=f"AFL12-18: f={catseye_fox_li.f_eff:.2f}mm, "
                  f"BFD={catseye_fox_li.BFD:.2f}mm")
        ttk.Label(param_frame, textvariable=self.lens_info_var,
                  foreground="blue", wraplength=300).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=(12, 0), pady=(0, 2))
        row += 1

        # HG 2D Solver Parameters
        ttk.Label(param_frame, text="HG 2D Solver", font=hdr_font).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(6, 1))
        row += 1
        self._default_L_simple = 10000.0
        self._hg2d_widgets = []
        lbl = ttk.Label(param_frame, text="Wavelength (nm)")
        lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
        var = tk.StringVar(value=f"{catseye_fox_li.wavelength * 1e6:.0f}")
        ent = ttk.Entry(param_frame, textvariable=var, width=8)
        ent.grid(row=row, column=1, sticky="w")
        self.params["wavelength_nm"] = var
        self._hg2d_widgets.extend([lbl, ent])
        row += 1
        lbl = ttk.Label(param_frame, text="N_max (per axis)")
        lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
        var = tk.StringVar(value="14")
        ent = ttk.Entry(param_frame, textvariable=var, width=8)
        ent.grid(row=row, column=1, sticky="w")
        self.params["hg2d_N_max"] = var
        self._hg2d_widgets.extend([lbl, ent])
        row += 1

        # Catseye mode selector
        self.hg2d_catseye_mode = tk.StringVar(value='vector')
        cat_hdr = ttk.Frame(param_frame)
        cat_hdr.grid(row=row, column=0, columnspan=2, sticky="w",
                     padx=(12, 0), pady=(4, 0))
        ttk.Label(cat_hdr, text="High-NA Approach:").pack(side="left")
        desc_link = tk.Label(cat_hdr, text="descriptions",
                             fg="blue", cursor="hand2",
                             font=("TkDefaultFont", 10, "underline"))
        desc_link.pack(side="left", padx=(6, 0))
        desc_link.bind("<Button-1>", lambda e: self._show_catseye_descriptions())
        self._hg2d_widgets.append(cat_hdr)
        row += 1

        # Radio buttons (left) + lens diagram (right)
        cat_row_frame = ttk.Frame(param_frame)
        cat_row_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                           padx=(20, 0))
        cat_frame = ttk.Frame(cat_row_frame)
        cat_frame.pack(side="left", anchor="nw")
        for val, txt in [('diagonal', 'Diagonal FrFT'),
                         ('frft', 'FrFT screens'),
                         ('vanvleck', 'Van Vleck (eikonal)'),
                         ('parity', 'Parity (approx)'),
                         ('exact', 'Exact (ray-traced)'),
                         ('weyl', 'Weyl (exact + angle)'),
                         ('vector', 'Vector Weyl (coating)')]:
            ttk.Radiobutton(cat_frame, text=txt,
                            variable=self.hg2d_catseye_mode, value=val,
                            command=self._on_catseye_mode_change
                            ).pack(anchor="w")

        # Asphere cross-section diagram with S1/S2 labels
        lens_fig = plt.Figure(figsize=(1.8, 1.5), dpi=72)
        lens_ax = lens_fig.add_axes([0.05, 0.05, 0.9, 0.9])
        self._lens_diagram_ax = lens_ax
        self._lens_diagram_fig = lens_fig
        self._draw_lens_diagram()
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        lens_canvas = FigureCanvasTkAgg(lens_fig, master=cat_row_frame)
        lens_canvas.get_tk_widget().pack(side="left", padx=(8, 0))
        lens_canvas.draw()
        self._lens_diagram_canvas = lens_canvas

        self._hg2d_widgets.append(cat_row_frame)
        row += 1

        # Coating file inputs (only visible when vector mode selected)
        self._coating_frame = ttk.Frame(param_frame)
        self._coating_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                                  padx=(28, 0))
        _def_coat = _default_coating_path if os.path.exists(_default_coating_path) else ''
        self.coating_S1_path = tk.StringVar(value=_def_coat)
        self.coating_S2_path = tk.StringVar(value=_def_coat)
        self.coating_S1_method = tk.StringVar(value='IBS')
        self.coating_S2_method = tk.StringVar(value='IBS')
        for label_text, var, mvar in [
                ("S1", self.coating_S1_path, self.coating_S1_method),
                ("S2", self.coating_S2_path, self.coating_S2_method)]:
            sub = ttk.Frame(self._coating_frame)
            sub.pack(anchor="w", pady=1)
            ttk.Button(sub, text=f"Load {label_text} Stack",
                       command=lambda v=var: self._browse_coating(v)
                       ).pack(side="left")
            ttk.Radiobutton(sub, text="ALD", variable=mvar,
                            value='ALD').pack(side="left", padx=(8, 0))
            ttk.Radiobutton(sub, text="IBS", variable=mvar,
                            value='IBS').pack(side="left", padx=(2, 0))
            # Filename on its own row
            name_lbl = ttk.Label(self._coating_frame, textvariable=var,
                                 foreground="blue", wraplength=260)
            name_lbl.pack(anchor="w", padx=(4, 0))
        self._hg2d_widgets.append(self._coating_frame)
        self._coating_frame.grid_remove()  # will be shown by _on_catseye_mode_change below
        row += 1

        # Seidel order (only visible when FrFT screens selected)
        self.hg2d_seidel_order = tk.IntVar(value=4)
        self._seidel_frame = ttk.Frame(param_frame)
        self._seidel_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                                padx=(28, 0))
        ttk.Label(self._seidel_frame, text="Order:").pack(side="left")
        ttk.Radiobutton(self._seidel_frame, text="Seidel 4",
                        variable=self.hg2d_seidel_order,
                        value=4).pack(side="left", padx=(4, 0))
        ttk.Radiobutton(self._seidel_frame, text="Seidel 6",
                        variable=self.hg2d_seidel_order,
                        value=6).pack(side="left", padx=(4, 0))
        self._hg2d_widgets.append(self._seidel_frame)
        self._seidel_frame.grid_remove()  # hidden by default (exact mode)
        row += 1

        lbl = ttk.Label(param_frame, text="M2 tilt (urad)")
        lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
        var = tk.StringVar(value="0.0")
        ent = ttk.Entry(param_frame, textvariable=var, width=8)
        ent.grid(row=row, column=1, sticky="w")
        self.params["hg2d_beta_tilt"] = var
        self._hg2d_widgets.extend([lbl, ent])
        row += 1

        # Telescope checkbox
        self.hg2d_telescope_enabled = tk.BooleanVar(value=True)
        tele_chk_frame = ttk.Frame(param_frame)
        tele_chk_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                            padx=(12, 0), pady=(4, 0))
        ttk.Checkbutton(tele_chk_frame, variable=self.hg2d_telescope_enabled,
                        command=self._on_telescope_change).pack(side="left")
        ttk.Label(tele_chk_frame, text="Telescope").pack(side="left")
        self._hg2d_widgets.append(tele_chk_frame)
        row += 1

        # Telescope parameters (initially hidden)
        # Compute defaults from the relay lens (matching gui_telescope_sweep.py)
        default_f_micro = 4.8
        default_d_micro = default_f_micro / 2.0  # beta=0.5 for stability
        if _DEFAULT_RELAY is not None:
            R2_r = (_DEFAULT_RELAY['R2'] if np.isfinite(_DEFAULT_RELAY['R2'])
                    else 1e30)
            M_r = catseye_fox_li.thick_lens_abcd(
                _DEFAULT_RELAY['n_glass'], _DEFAULT_RELAY['R1'],
                R2_r, _DEFAULT_RELAY['ct'])
            default_FFD_relay = -M_r[1, 1] / M_r[1, 0]
            FFD_asph = (-catseye_fox_li.M_fwd_lens[1, 1]
                        / catseye_fox_li.M_fwd_lens[1, 0])
            default_d_tele = FFD_asph + default_FFD_relay
            default_d_relay = _DEFAULT_RELAY['BFD']
            # Auto-load the relay lens dict
            f_relay = -1.0 / M_r[1, 0]
            self._hg2d_relay = {
                'M_fwd': M_r,
                'n_glass': _DEFAULT_RELAY['n_glass'],
                'R1': _DEFAULT_RELAY['R1'],
                'R2': R2_r,
                'ct': _DEFAULT_RELAY['ct'],
                'clear_ap': _DEFAULT_RELAY['clear_ap'],
                'f_eff': f_relay,
                'name': _DEFAULT_RELAY['name'],
                'zmx_path': _relay_zmx_path,
            }
            relay_info_str = (f"{_DEFAULT_RELAY['name']}: f={f_relay:.2f}mm, "
                              f"ap={_DEFAULT_RELAY['clear_ap']:.1f}mm")
            # Compute centered L_cavity for telescope mode (flipped asphere)
            # Round trip = M_tele_RT @ M_catseye(d1)
            # M_catseye(d1) = M_bwd_a @ mat_free(2*d1) @ M_fwd_a = P + 2*d1*Q
            # trace(M_rt) = trace(M_tele_RT @ P) + 2*d1 * trace(M_tele_RT @ Q)
            M_fwd_a = catseye_fox_li.M_fwd_lens
            M_bwd_a = catseye_fox_li._abcd_bwd(M_fwd_a)
            M_micro = catseye_fox_li._thin_lens_abcd(default_f_micro)
            M_tele_half = (catseye_fox_li.mat_free(default_d_micro) @ M_micro
                           @ catseye_fox_li.mat_free(default_d_relay) @ M_r
                           @ catseye_fox_li.mat_free(default_d_tele))
            M_tele_RT = (catseye_fox_li._abcd_bwd(M_tele_half)
                         @ M_tele_half)
            P = M_bwd_a @ M_fwd_a
            Q = M_bwd_a @ np.array([[0, 1], [0, 0]]) @ M_fwd_a
            t0 = np.trace(M_tele_RT @ P)
            t1 = np.trace(M_tele_RT @ Q)
            if abs(t1) > 1e-6:
                d1_center = -t0 / (2.0 * t1)
                self._hg2d_default_L_tele = d1_center + catseye_fox_li.ct / 2.0
            else:
                self._hg2d_default_L_tele = catseye_fox_li.BFD + catseye_fox_li.ct / 2.0
        else:
            # No relay loaded — compute reasonable defaults from asphere alone
            FFD_asph = (-catseye_fox_li.M_fwd_lens[1, 1]
                        / catseye_fox_li.M_fwd_lens[1, 0])
            default_d_tele = 2.0 * FFD_asph  # placeholder: assume relay f ~ asphere f
            default_d_relay = FFD_asph
            relay_info_str = "(no relay loaded)"
            self._hg2d_default_L_tele = catseye_fox_li.BFD + catseye_fox_li.ct / 2.0
            self._hg2d_relay = None

        self._tele_widgets = []
        for key, label, default in [
            ("hg2d_d_tele", "d_tele (mm)", f"{default_d_tele:.2f}"),
            ("hg2d_d_relay", "d_relay (mm)", f"{default_d_relay:.2f}"),
            ("hg2d_f_micro", "f_micro (mm)", default_f_micro),
            ("hg2d_d_micro", "d_micro (mm)", default_d_micro),
            ("hg2d_delta_micro", "Micro offset (mm)", 0.0),
            ("hg2d_ap_micro", "Micro aperture (mm)", 0.0),
        ]:
            lbl = ttk.Label(param_frame, text=label)
            lbl.grid(row=row, column=0, sticky="w", padx=(24, 2))
            var = tk.StringVar(value=str(default))
            ent = ttk.Entry(param_frame, textvariable=var, width=8)
            ent.grid(row=row, column=1, sticky="w")
            self.params[key] = var
            self._tele_widgets.extend([lbl, ent])
            row += 1

        # Displacement scan checkbox
        self.disp_scan_enabled = tk.BooleanVar(value=False)
        self._disp_scan_widgets = []
        disp_scan_frame = ttk.Frame(param_frame)
        disp_scan_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                              padx=(24, 0))
        ttk.Checkbutton(disp_scan_frame,
                         variable=self.disp_scan_enabled,
                         command=self._on_disp_scan_toggle).pack(side="left")
        ttk.Label(disp_scan_frame, text="Scan displacement").pack(side="left")
        self._tele_widgets.append(disp_scan_frame)
        row += 1

        for key, label, default in [
            ("disp_min", "Min (mm)", 0.0),
            ("disp_max", "Max (mm)", 0.1),
            ("disp_n_steps", "Steps", 5),
        ]:
            lbl = ttk.Label(param_frame, text=label)
            lbl.grid(row=row, column=0, sticky="w", padx=(36, 2))
            var = tk.StringVar(value=str(default))
            ent = ttk.Entry(param_frame, textvariable=var, width=8)
            ent.grid(row=row, column=1, sticky="w")
            self.params[key] = var
            self._tele_widgets.extend([lbl, ent])
            self._disp_scan_widgets.extend([lbl, ent])
            row += 1

        # Relay lens load button + flip checkbox
        relay_btn_frame = ttk.Frame(param_frame)
        relay_btn_frame.grid(row=row, column=0, columnspan=2, sticky="w", padx=(24, 0))
        ttk.Button(relay_btn_frame, text="Load Relay (.zmx)",
                   command=self._load_relay_lens).pack(side="left", padx=(0, 4))
        self.flip_relay = tk.BooleanVar(value=False)
        flip_relay_cb = ttk.Checkbutton(relay_btn_frame, text="Flip",
                                         variable=self.flip_relay,
                                         command=self._apply_relay_flip)
        flip_relay_cb.pack(side="left")
        self._tele_widgets.append(relay_btn_frame)
        row += 1

        # Relay info label
        self._hg2d_relay_info_var = tk.StringVar(value=relay_info_str)
        relay_lbl = ttk.Label(param_frame, textvariable=self._hg2d_relay_info_var,
                              foreground="blue", wraplength=300)
        relay_lbl.grid(row=row, column=0, columnspan=2, sticky="w",
                       padx=(24, 0), pady=(0, 2))
        self._tele_widgets.append(relay_lbl)
        row += 1

        # self._hg2d_relay is set above from _DEFAULT_RELAY (or None)

        # Sync telescope widget visibility to match default state
        self._on_telescope_change()

        # Form Errors (with enable checkbox)
        self.disorder_enabled = tk.BooleanVar(value=True)
        self._form_error_widgets = []
        self._form_error_random_widgets = []
        self._form_error_file_widgets = []
        f = ttk.Frame(param_frame)
        f.grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 1))
        ttk.Checkbutton(f, variable=self.disorder_enabled,
                         command=self._on_form_error_toggle).pack(side="left")
        ttk.Label(f, text="Form Errors", font=hdr_font).pack(side="left")
        row += 1

        # Source selector: Random or File
        src_frame = ttk.Frame(param_frame)
        src_frame.grid(row=row, column=0, columnspan=2, sticky="w", padx=(12, 0))
        self.form_error_source = tk.StringVar(value='random')
        ttk.Radiobutton(src_frame, text="Random", variable=self.form_error_source,
                         value='random',
                         command=self._on_form_error_source_change).pack(side="left")
        ttk.Radiobutton(src_frame, text="From file", variable=self.form_error_source,
                         value='file',
                         command=self._on_form_error_source_change).pack(side="left", padx=(8, 0))
        self._form_error_widgets.append(src_frame)
        row += 1

        # Random-specific parameters
        for key, label, default in [
            ("sigma", "RMS (waves)", 0.01),
            ("w_min", "Min wavelength (mm)", 0.5),
            ("w_max", "Max wavelength (mm)", 5.0),
            ("n_real", "Realizations", 10),
        ]:
            lbl = ttk.Label(param_frame, text=label)
            lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
            var = tk.StringVar(value=str(default))
            ent = ttk.Entry(param_frame, textvariable=var, width=8)
            ent.grid(row=row, column=1, sticky="w")
            self.params[key] = var
            self._form_error_widgets.extend([lbl, ent])
            self._form_error_random_widgets.extend([lbl, ent])
            row += 1

        # File-specific widgets: S1 and S2 height maps
        _fe_defaults = {
            'S1': _default_fe_S1_path if os.path.exists(_default_fe_S1_path) else '',
            'S2': _default_fe_S2_path if os.path.exists(_default_fe_S2_path) else '',
        }
        for surf_label, attr_prefix in [("S1", "S1"), ("S2", "S2")]:
            # Load button + info on one row
            ff = ttk.Frame(param_frame)
            ff.grid(row=row, column=0, columnspan=2, sticky="w", padx=(12, 0))
            ttk.Button(ff, text=f"Load {surf_label} height (.csv)",
                       command=lambda p=attr_prefix: self._load_form_error_file(p)
                       ).pack(side="left")
            info_var = tk.StringVar(value="(none)")
            setattr(self, f'_fe_{attr_prefix}_info', info_var)
            setattr(self, f'_fe_{attr_prefix}_data', None)
            self._form_error_widgets.append(ff)
            self._form_error_file_widgets.append(ff)
            row += 1

            # Full file path + info on its own row (blue)
            path_var = tk.StringVar(value=_fe_defaults.get(attr_prefix, ''))
            path_lbl = ttk.Label(param_frame, textvariable=path_var,
                                 foreground="blue", wraplength=280)
            path_lbl.grid(row=row, column=0, columnspan=2, sticky="w",
                          padx=(16, 2))
            setattr(self, f'fe_{attr_prefix}_path_var', path_var)
            self._form_error_widgets.append(path_lbl)
            self._form_error_file_widgets.append(path_lbl)
            row += 1

        # Lens refractive index (for height-to-phase conversion via (n-1))
        lbl_n = ttk.Label(param_frame, text="Lens index n")
        lbl_n.grid(row=row, column=0, sticky="w", padx=(12, 2))
        self.form_error_lens_n = tk.StringVar(
            value=str(catseye_fox_li.n_glass))
        ent_n = ttk.Entry(param_frame, textvariable=self.form_error_lens_n,
                          width=8)
        ent_n.grid(row=row, column=1, sticky="w")
        self._form_error_widgets.extend([lbl_n, ent_n])
        self._form_error_file_widgets.extend([lbl_n, ent_n])
        row += 1

        # Form error density plots (side-by-side S1 and S2, minimal chrome)
        fe_plot_frame = ttk.Frame(param_frame)
        fe_plot_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                           padx=(12, 0))
        fe_fig = plt.Figure(figsize=(3.6, 1.6), dpi=72,
                            facecolor='white')
        # Manual axes placement: two squares side by side
        gap = 0.04
        title_h = 0.12
        w_ax = (1.0 - 3 * gap) / 2.0
        h_ax = 1.0 - title_h - gap
        self._fe_ax_S1 = fe_fig.add_axes(
            [gap, gap, w_ax, h_ax])
        self._fe_ax_S2 = fe_fig.add_axes(
            [2 * gap + w_ax, gap, w_ax, h_ax])
        for a, t in [(self._fe_ax_S1, 'S1'), (self._fe_ax_S2, 'S2')]:
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            a.set_title(t, fontsize=8, pad=2)
            a.text(0.5, 0.5, 'no data', transform=a.transAxes,
                   ha='center', va='center', fontsize=7, color='0.6')
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        fe_canvas = FigureCanvasTkAgg(fe_fig, master=fe_plot_frame)
        fe_canvas.get_tk_widget().pack()
        fe_canvas.draw()
        self._fe_fig = fe_fig
        self._fe_canvas = fe_canvas
        self._form_error_widgets.append(fe_plot_frame)
        self._form_error_file_widgets.append(fe_plot_frame)
        row += 1

        # Quartic Phase (with enable checkbox)
        self.quartic_enabled = tk.BooleanVar(value=True)
        self._quartic_widgets = []
        f = ttk.Frame(param_frame)
        f.grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 1))
        ttk.Checkbutton(f, variable=self.quartic_enabled).pack(side="left")
        ttk.Label(f, text="Quartic Phase Error @ Lens (models coating angle dep. phase)",
                  font=hdr_font).pack(side="left")
        self._quartic_widgets.append(f)
        row += 1
        for key, label, default in [
            ("r_quartic", "Ref radius (mm)", 5.3),
            ("phi_quartic", "Phase at ref (rad)", 1.0),
        ]:
            lbl = ttk.Label(param_frame, text=label)
            lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
            var = tk.StringVar(value=str(default))
            ent = ttk.Entry(param_frame, textvariable=var, width=8)
            ent.grid(row=row, column=1, sticky="w")
            self.params[key] = var
            self._quartic_widgets.extend([lbl, ent])
            row += 1

        # Apodizing Filter (with enable checkbox)
        self.apod_enabled = tk.BooleanVar(value=True)
        self._apod_widgets = []
        f = ttk.Frame(param_frame)
        f.grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 1))
        ttk.Checkbutton(f, variable=self.apod_enabled).pack(side="left")
        ttk.Label(f, text="Apodizing Filter @ Lens (models coating angle dep. loss)",
                  font=hdr_font).pack(side="left")
        self._apod_widgets.append(f)
        row += 1
        for key, label, default in [
            ("apod_coeff", "Absorption coeff", 0.01),
            ("r0_apod", "Scale radius (mm)", 5.3),
        ]:
            lbl = ttk.Label(param_frame, text=label)
            lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
            var = tk.StringVar(value=str(default))
            ent = ttk.Entry(param_frame, textvariable=var, width=8)
            ent.grid(row=row, column=1, sticky="w")
            self.params[key] = var
            self._apod_widgets.extend([lbl, ent])
            row += 1

        # Aperture Sweep (with enable checkbox)
        self.aperture_sweep_enabled = tk.BooleanVar(value=False)
        self._ap_sweep_widgets = []
        f = ttk.Frame(param_frame)
        f.grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 1))
        ttk.Checkbutton(f, variable=self.aperture_sweep_enabled,
                         command=self._on_ap_sweep_toggle).pack(side="left")
        ttk.Label(f, text="Aperture Sweep", font=hdr_font).pack(side="left")
        row += 1
        for key, label, default in [
            ("ap_min_diam", "Min diameter (mm)", 2.0),
            ("ap_max_diam", "Max diameter (mm)", 20.0),
            ("ap_n_steps", "Number of steps", 5),
        ]:
            lbl = ttk.Label(param_frame, text=label)
            lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
            var = tk.StringVar(value=str(default))
            ent = ttk.Entry(param_frame, textvariable=var, width=8)
            ent.grid(row=row, column=1, sticky="w")
            self.params[key] = var
            self._ap_sweep_widgets.extend([lbl, ent])
            row += 1
        lbl_sp = ttk.Label(param_frame, text="Spacing")
        lbl_sp.grid(row=row, column=0, sticky="w", padx=(12, 2))
        self.ap_spacing = ttk.Combobox(param_frame, values=["Linear", "Logarithmic"],
                                        state="readonly", width=8)
        self.ap_spacing.set("Logarithmic")
        self.ap_spacing.grid(row=row, column=1, sticky="w")
        self._ap_sweep_widgets.extend([lbl_sp, self.ap_spacing])
        row += 1

        # Sync initial visibility of all collapsible/toggled sections
        self._on_catseye_mode_change()
        self._on_form_error_toggle()
        self._on_ap_sweep_toggle()
        self._on_disp_scan_toggle()

        # Numerical Resolution
        ttk.Label(param_frame, text="Numerical Resolution", font=hdr_font).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(6, 1))
        row += 1
        for key, label, default in [
            ("eps_range_scale", "Eps range rescale", 1.0),
            ("n_eps", "Epsilon sweep points", 30),
        ]:
            ttk.Label(param_frame, text=label).grid(row=row, column=0, sticky="w", padx=(12, 2))
            var = tk.StringVar(value=str(default))
            ttk.Entry(param_frame, textvariable=var, width=8).grid(row=row, column=1, sticky="w")
            self.params[key] = var
            row += 1
        lbl = ttk.Label(param_frame, text="Eps target")
        lbl.grid(row=row, column=0, sticky="w", padx=(12, 2))
        self.hg2d_eps_target = ttk.Combobox(
            param_frame, values=["asphere", "relay"],
            state="readonly", width=8)
        self.hg2d_eps_target.set("asphere")
        self.hg2d_eps_target.grid(row=row, column=1, sticky="w")
        self._tele_widgets.extend([lbl, self.hg2d_eps_target])
        row += 1

        # --- Buttons (in fixed bottom frame) ---
        bf = self._bottom_frame
        ttk.Separator(bf, orient="horizontal").pack(fill="x", pady=(4, 0))
        btn_frame = ttk.Frame(bf)
        btn_frame.pack(fill="x", pady=(8, 0))
        self.run_btn = ttk.Button(btn_frame, text="Run Sweep", command=self.start_sweep)
        self.run_btn.pack(side="left", padx=4)
        self.save_btn = ttk.Button(btn_frame, text="Save Plot",
                                   command=self.save_plot, state="disabled")
        self.save_btn.pack(side="left", padx=4)

        # --- Progress bar (in fixed bottom frame) ---
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(bf, variable=self.progress_var,
                                             maximum=100, mode='determinate')
        self.progress_bar.pack(fill="x", padx=4, pady=(2, 0))
        self.progress_label = tk.StringVar(value="")
        ttk.Label(bf, textvariable=self.progress_label).pack(
            anchor="w", padx=4)

        # --- Status (in fixed bottom frame) ---
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(bf, textvariable=self.status_var, foreground="gray").pack(
            anchor="w", pady=2)

        # --- Log (in fixed bottom frame) ---
        log_frame = ttk.Frame(bf)
        log_frame.pack(fill="both", expand=True, pady=2)
        self.log_text = tk.Text(log_frame, height=5, width=42,
                                font=('Courier', 9), state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        log_scroll.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=log_scroll.set)
        self.log_text.tag_configure("warning", foreground="red")

        # --- Plot frame ---
        plot_frame = ttk.LabelFrame(root, text="Results", padding=4)
        plot_frame.grid(row=0, column=1, sticky="nsew", padx=8, pady=4)

        self.fig, self.axes = plt.subplots(2, 2, figsize=(9.5, 6.5))
        self.fig.subplots_adjust(hspace=0.35, wspace=0.3)
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_plot.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas_plot, plot_frame)
        toolbar.update()
        toolbar.pack(side="bottom")

        # Low-DPI resize: drop DPI while dragging, restore on release
        self._full_dpi = self.fig.dpi
        self._low_dpi = max(30, self._full_dpi // 2)
        self._dpi_restore_id = None

        _orig_resize = self.canvas_plot.resize

        def _lowdpi_resize(event):
            self.fig.dpi = self._low_dpi
            _orig_resize(event)
            if self._dpi_restore_id is not None:
                self.root.after_cancel(self._dpi_restore_id)
            self._dpi_restore_id = self.root.after(
                200, self._restore_full_dpi)

        self.canvas_plot.resize = _lowdpi_resize

        # Grid weights
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        for ax in self.axes.flat:
            ax.set_visible(False)
        self.canvas_plot.draw()

        # Restore saved state from previous run
        self._settings_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '.gui_state.json')
        self._load_state()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------
    _PERSIST_PARAMS = [
        'L_cavity', 'aperture_diam', 'wavelength_nm', 'hg2d_N_max',
        'hg2d_beta_tilt', 'hg2d_d_tele', 'hg2d_d_relay', 'hg2d_f_micro',
        'hg2d_d_micro', 'hg2d_delta_micro', 'hg2d_ap_micro',
        'sigma', 'w_min', 'w_max', 'n_real',
        'r_quartic', 'phi_quartic', 'apod_coeff', 'r0_apod',
        'ap_min_diam', 'ap_max_diam', 'ap_n_steps',
        'eps_range_scale', 'n_eps',
        'disp_min', 'disp_max', 'disp_n_steps',
    ]
    _PERSIST_BOOLS = [
        'hg2d_telescope_enabled', 'disorder_enabled', 'quartic_enabled',
        'apod_enabled', 'aperture_sweep_enabled', 'disp_scan_enabled',
        'flip_asphere', 'flip_relay',
    ]
    _PERSIST_STRINGS = [
        'hg2d_catseye_mode', 'form_error_source', 'form_error_lens_n',
        'coating_S1_method', 'coating_S2_method',
    ]
    # Path-type strings: saved relative to _repo_dir for portability
    _PERSIST_PATHS = [
        'coating_S1_path', 'coating_S2_path',
        'fe_S1_path_var', 'fe_S2_path_var',
    ]
    _PERSIST_COMBOS = [
        ('ap_spacing', str),
        ('hg2d_eps_target', str),
    ]

    @staticmethod
    def _to_relative_path(abspath):
        """Convert absolute path to relative (to repo dir) for portability."""
        raw = abspath.split('  (')[0].strip()  # strip appended summary
        if not raw:
            return ''
        try:
            return os.path.relpath(raw, _repo_dir)
        except ValueError:
            return raw  # different drive on Windows

    @staticmethod
    def _to_absolute_path(relpath):
        """Convert relative path (to repo dir) back to absolute."""
        if not relpath or os.path.isabs(relpath):
            return relpath
        return os.path.normpath(os.path.join(_repo_dir, relpath))

    def _save_state(self):
        """Save GUI state to JSON file."""
        import json
        state = {}
        for key in self._PERSIST_PARAMS:
            if key in self.params:
                state[f'param_{key}'] = self.params[key].get()
        for attr in self._PERSIST_BOOLS:
            var = getattr(self, attr, None)
            if var is not None:
                state[f'bool_{attr}'] = var.get()
        for attr in self._PERSIST_STRINGS:
            var = getattr(self, attr, None)
            if var is not None:
                state[f'str_{attr}'] = var.get()
        for attr in self._PERSIST_PATHS:
            var = getattr(self, attr, None)
            if var is not None:
                state[f'path_{attr}'] = self._to_relative_path(var.get())
        for attr, _ in self._PERSIST_COMBOS:
            widget = getattr(self, attr, None)
            if widget is not None:
                state[f'combo_{attr}'] = widget.get()
        # Seidel order (IntVar)
        state['int_hg2d_seidel_order'] = self.hg2d_seidel_order.get()
        try:
            with open(self._settings_path, 'w') as f:
                json.dump(state, f, indent=2)
        except Exception:
            pass  # silently ignore write failures

    def _load_state(self):
        """Restore GUI state from JSON file."""
        import json
        if not os.path.exists(self._settings_path):
            return
        try:
            with open(self._settings_path, 'r') as f:
                state = json.load(f)
        except Exception:
            return
        for key in self._PERSIST_PARAMS:
            val = state.get(f'param_{key}')
            if val is not None and key in self.params:
                self.params[key].set(val)
        for attr in self._PERSIST_BOOLS:
            val = state.get(f'bool_{attr}')
            if val is not None:
                var = getattr(self, attr, None)
                if var is not None:
                    var.set(val)
        for attr in self._PERSIST_STRINGS:
            val = state.get(f'str_{attr}')
            if val is not None:
                var = getattr(self, attr, None)
                if var is not None:
                    var.set(val)
        for attr in self._PERSIST_PATHS:
            val = state.get(f'path_{attr}')
            if val is None:
                # Backward compat: try old str_ prefix
                val = state.get(f'str_{attr}')
                if val:
                    val = val.split('  (')[0].strip()
            if val is not None:
                abspath = self._to_absolute_path(val)
                var = getattr(self, attr, None)
                if var is not None:
                    var.set(abspath)
        for attr, _ in self._PERSIST_COMBOS:
            val = state.get(f'combo_{attr}')
            if val is not None:
                widget = getattr(self, attr, None)
                if widget is not None:
                    widget.set(val)
        val = state.get('int_hg2d_seidel_order')
        if val is not None:
            self.hg2d_seidel_order.set(val)
        # Re-sync all visibility toggles after restoring state
        self._on_catseye_mode_change()
        self._on_telescope_change()
        self._on_form_error_toggle()
        self._on_ap_sweep_toggle()
        self._on_disp_scan_toggle()

        # Auto-load form error files from persisted paths
        for surf in ('S1', 'S2'):
            raw = getattr(self, f'fe_{surf}_path_var').get().strip()
            # Path may have summary appended after "  ("
            fp = raw.split('  (')[0].strip() if raw else ''
            if fp and os.path.isfile(fp):
                self._load_form_error_from_path(fp, surf)

    def _restore_full_dpi(self):
        """Restore full DPI and redraw after resize settles."""
        self._dpi_restore_id = None
        self.fig.dpi = self._full_dpi
        self.canvas_plot.draw_idle()

    def _on_close(self):
        """Save state and close."""
        self._save_state()
        self.root.destroy()

    def _draw_lens_diagram(self):
        """Draw asphere cross-section with S1/S2 labels."""
        ax = self._lens_diagram_ax
        ax.clear()
        ax.set_aspect('equal')
        ax.axis('off')

        # Get lens parameters
        ap = catseye_fox_li.aperture_radius
        ct_val = catseye_fox_li.ct

        # S1 and S2 surface profiles using the module's sag function
        r = np.linspace(-ap, ap, 200)
        r_abs = np.abs(r)
        c1 = catseye_fox_li.curv1
        kappa = catseye_fox_li.k1
        coeffs = catseye_fox_li.asph1
        sag_S1 = catseye_fox_li.asphere_sag_vec(r_abs, c1, kappa, coeffs)

        c2 = catseye_fox_li.curv2
        r2 = r * r
        inner2 = np.maximum(1.0 - c2**2 * r2, 1e-30)
        sag_S2 = ct_val + c2 * r2 / (1.0 + np.sqrt(inner2))

        # Draw filled lens cross-section
        # Combine S1 (left) and S2 (right) profiles
        z_S1 = sag_S1  # z positions of S1
        z_S2 = sag_S2  # z positions of S2

        # Fill between S1 and S2 surfaces
        ax.fill_betweenx(r, z_S1, z_S2, alpha=0.3, color='cornflowerblue')
        ax.plot(z_S1, r, 'b-', lw=1.5)
        ax.plot(z_S2, r, 'b-', lw=1.5)

        # Labels
        z_mid_S1 = sag_S1[len(r)//4]
        z_mid_S2 = sag_S2[len(r)//4]
        ax.text(z_mid_S1 - 0.8, ap * 0.75, 'S1',
                fontsize=8, fontweight='bold', color='darkred',
                ha='center', va='center')
        ax.text(z_mid_S2 + 0.8, ap * 0.75, 'S2',
                fontsize=8, fontweight='bold', color='darkred',
                ha='center', va='center')

        # Optical axis
        ax.axhline(0, color='0.7', ls='--', lw=0.5)

        # Aperture radius annotation
        ax.annotate('', xy=(ct_val/2, ap), xytext=(ct_val/2, 0),
                    arrowprops=dict(arrowstyle='<->', color='0.4', lw=0.8))
        ax.text(ct_val/2 + 0.5, ap/2, f'{ap:.1f}',
                fontsize=6, color='0.4', va='center')

        # Optional cell window (between lens S2 and focus, perfect AR — not
        # part of the coating analysis).
        cell = getattr(catseye_fox_li, 'cell', None)
        if cell:
            from matplotlib.patches import Rectangle
            air_gap = cell.get('air_gap_before', 0.0)
            t = cell['thickness']
            cell_ap = 0.5 * cell.get('clear_ap', 2 * ap) or 2 * ap
            cell_ap = max(cell_ap, ap)
            z_front = ct_val + air_gap
            ax.add_patch(Rectangle((z_front, -cell_ap), t, 2 * cell_ap,
                                   facecolor='#fff0c0',
                                   edgecolor='#a07000',
                                   linewidth=1.0, alpha=0.7))
            ax.text(z_front + t / 2, cell_ap + 0.5,
                    f'cell  t={t:.2f}',
                    fontsize=6, color='#604000',
                    ha='center', va='bottom')

    def log(self, msg, tag=None):
        self.log_text.config(state="normal")
        if tag:
            self.log_text.insert("end", msg + "\n", tag)
        else:
            self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _show_catseye_descriptions(self):
        """Show info window describing each High-NA approach mode."""
        win = tk.Toplevel(self.root)
        win.title("High-NA Approach Descriptions")
        win.geometry("820x520")
        win.resizable(True, True)

        text = tk.Text(win, wrap="word", font=("Menlo", 11),
                       padx=10, pady=10)
        scroll = ttk.Scrollbar(win, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)

        text.tag_configure("header", font=("Menlo", 11, "bold"))
        text.tag_configure("subheader", font=("Menlo", 11, "bold", "underline"))

        # Table data: (mode, build_cost, prefactor, captured, missed)
        modes = [
            ("Diagonal FrFT", "O(N^4)", "1x",
             "Clip + radial aberration at S1 (symmetric phase screen),\n"
             "    paraxial FrFT propagation",
             "Angle-dependent aberrations, coordinate remapping,\n"
             "    thick-lens refraction, TIR"),
            ("FrFT screens", "O(N^4)+O(kN^2)", "~1x",
             "Diagonal + quartic Seidel screens at fractional Gouy\n"
             "    planes (position-only r^4 terms, exact unitary)",
             "Angle-dependent cross-terms (r^2*theta^2, ...),\n"
             "    coordinate remapping, TIR"),
            ("Parity (approx)", "O(N^4)", "~1-2x",
             "Leading-order parity (retroreflector symmetry) +\n"
             "    first-order Jacobian correction",
             "Higher-order remapping, full thick-lens OPL,\n"
             "    angle terms, TIR"),
            ("Van Vleck (eikonal)", "O(N^4)", "~1.1x",
             "Exact thick-lens OPL + eikonal (WKB) amplitude\n"
             "    from d^2S/dr*dr'",
             "Mode-mixing from angle-dependent aberrations\n"
             "    (treats M2 reflection semiclassically)"),
            ("Exact (ray-traced)", "O(N^4)", "~2-5x",
             "Full ray-traced thick-lens round-trip: OPL(r->r'),\n"
             "    coordinate remapping r->r', Jacobian, TIR clipping",
             "Angle-dependent Seidel cross-terms (r^2*theta^2,\n"
             "    etc.) -- treats each r as normal incidence"),
            ("Weyl (exact + angle)", "O(N^4)+O(N^6)expm", "~20-50x",
             "Exact + Weyl-quantized angle-dependent Seidel\n"
             "    cross-terms (c22 r^2*theta^2, c42 r^4*theta^2,\n"
             "    c24 r^2*theta^4, c04 theta^4, c06 theta^6)",
             "Nothing significant -- most complete scalar model"),
            ("Vector Weyl (coating)", "O(8N^6)expm+eig", "~200-500x",
             "Everything in Weyl + polarization-dependent AR\n"
             "    coating transmission (Jones matrices at all 4\n"
             "    surfaces, s/p splitting vs AOI)",
             "Nothing -- most complete model overall"),
        ]

        text.insert("end",
            "All modes share O(N^6) eigendecomposition as the bottleneck.\n"
            "N = N_max (per axis), so basis has N^2 modes.\n"
            "Prefactor is relative wall-clock time for operator construction.\n\n",
            "subheader")

        for name, cost, prefactor, captured, missed in modes:
            text.insert("end", f"{name}\n", "header")
            text.insert("end", f"  Build cost:  {cost}  (prefactor {prefactor})\n")
            text.insert("end", f"  Captures:    {captured}\n")
            text.insert("end", f"  Misses:      {missed}\n")
            text.insert("end", "\n")

        text.configure(state="disabled")

    def _browse_coating(self, var):
        """Open file dialog for coating stack JSON selection."""
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Select coating stack (.json)",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir=os.path.dirname(os.path.abspath(__file__)))
        if path:
            var.set(path)

    def _on_catseye_mode_change(self):
        """Show/hide options based on catseye mode."""
        mode = self.hg2d_catseye_mode.get()
        if mode == 'frft':
            self._seidel_frame.grid()
        else:
            self._seidel_frame.grid_remove()
        if mode == 'vector':
            self._coating_frame.grid()
        else:
            self._coating_frame.grid_remove()
        # Hide quartic/apod controls in vector mode (coating tables replace them)
        is_vector = (mode == 'vector')
        for w in self._quartic_widgets:
            w.grid_remove() if is_vector else w.grid()
        for w in self._apod_widgets:
            w.grid_remove() if is_vector else w.grid()

    def _on_telescope_change(self):
        """Show/hide telescope widgets and update default L_cavity."""
        tele = self.hg2d_telescope_enabled.get()
        if tele:
            for w in self._tele_widgets:
                w.grid()
            self.params['L_cavity'].set(
                f"{self._hg2d_default_L_tele:.3f}")
        else:
            for w in self._tele_widgets:
                w.grid_remove()
            self.params['L_cavity'].set(
                f"{self._default_L_simple:.1f}")
        self._on_disp_scan_toggle()

    def _on_disp_scan_toggle(self):
        """Show/hide displacement scan sub-parameters."""
        show = (self.disp_scan_enabled.get()
                and self.hg2d_telescope_enabled.get())
        for w in self._disp_scan_widgets:
            w.grid() if show else w.grid_remove()

    def _on_form_error_toggle(self):
        """Show/hide form error sub-parameters."""
        show = self.disorder_enabled.get()
        for w in self._form_error_widgets:
            w.grid() if show else w.grid_remove()
        if show:
            self._on_form_error_source_change()

    def _on_form_error_source_change(self):
        """Show/hide random vs file sub-widgets based on source selector."""
        is_random = (self.form_error_source.get() == 'random')
        for w in self._form_error_random_widgets:
            w.grid() if is_random else w.grid_remove()
        for w in self._form_error_file_widgets:
            w.grid() if not is_random else w.grid_remove()
        # Auto-load files when switching to file mode
        if not is_random:
            for surf in ('S1', 'S2'):
                if getattr(self, f'_fe_{surf}_data') is None:
                    raw = getattr(self, f'fe_{surf}_path_var').get().strip()
                    fp = raw.split('  (')[0].strip() if raw else ''
                    if fp and os.path.isfile(fp):
                        self._load_form_error_from_path(fp, surf)

    def _load_form_error_file(self, surface='S1'):
        """Open file dialog, then load the selected height error CSV."""
        from tkinter import filedialog
        fpath = filedialog.askopenfilename(
            title=f"Load {surface} height error map",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not fpath:
            return
        getattr(self, f'fe_{surface}_path_var').set(fpath)
        self._load_form_error_from_path(fpath, surface)

    def _load_form_error_from_path(self, fpath, surface='S1'):
        """Load a height error CSV (x_mm, y_mm, height_error_nm).

        The height error is converted to single-pass phase via
        phase = 2*pi*(n-1)*h / lambda, where n is the lens refractive
        index.  The data is regridded onto a uniform square grid for
        compatibility with build_form_error_from_basis.
        """
        from scipy.interpolate import RegularGridInterpolator
        try:
            n_lens = float(self.form_error_lens_n.get())
        except ValueError:
            n_lens = catseye_fox_li.n_glass
        try:
            data = np.genfromtxt(fpath, delimiter=',', skip_header=1)
            x_raw, y_raw, h_nm = data[:, 0], data[:, 1], data[:, 2]

            # Build regular grid from scattered data
            xu = np.unique(x_raw)
            yu = np.unique(y_raw)
            nx_raw, ny_raw = len(xu), len(yu)

            # Map to the native rectangular grid, filling gaps with 0
            h_rect = np.zeros((nx_raw, ny_raw))
            x_idx = np.searchsorted(xu, x_raw)
            y_idx = np.searchsorted(yu, y_raw)
            h_rect[x_idx, y_idx] = h_nm

            # Regrid onto a uniform square grid covering both axes
            extent = max(xu.max() - xu.min(), yu.max() - yu.min())
            center_x = 0.5 * (xu.min() + xu.max())
            center_y = 0.5 * (yu.min() + yu.max())
            n_sq = max(nx_raw, ny_raw)
            dx_sq = extent / (n_sq - 1)
            x_sq = center_x + (np.arange(n_sq) - n_sq // 2) * dx_sq

            interp = RegularGridInterpolator(
                (xu, yu), h_rect, method='linear',
                bounds_error=False, fill_value=0.0)
            Xq, Yq = np.meshgrid(x_sq, x_sq, indexing='ij')
            pts = np.column_stack([Xq.ravel(), Yq.ravel()])
            h_sq = interp(pts).reshape(n_sq, n_sq)

            # Convert height error (nm) to single-pass phase (radians):
            #   OPD = (n - 1) * h  for a transmissive surface
            #   phase = 2*pi * OPD / lambda
            wl_nm = catseye_fox_li.wavelength * 1e6  # mm -> nm
            h_rad = 2 * np.pi * (n_lens - 1.0) * h_sq / wl_nm

            setattr(self, f'_fe_{surface}_data', (h_rad, x_sq))

            rms_nm = np.sqrt(np.mean(h_nm**2))
            rms_opd_nm = (n_lens - 1.0) * rms_nm
            rms_waves = rms_opd_nm / wl_nm
            getattr(self, f'fe_{surface}_path_var').set(
                f"{fpath}  (h={rms_nm:.1f}nm, "
                f"OPD={rms_opd_nm:.1f}nm / {rms_waves:.4f}\u03bb)")
            self.log(f"Loaded {surface} height map: {fpath}")
            self.log(f"  Raw: {nx_raw}\u00d7{ny_raw}, "
                     f"regridded to {n_sq}\u00d7{n_sq}, "
                     f"dx={dx_sq:.4f}mm")
            self.log(f"  Height RMS={rms_nm:.1f}nm, "
                     f"OPD RMS (n-1)={rms_opd_nm:.1f}nm "
                     f"({rms_waves:.4f} waves), n={n_lens:.4f}")
            self._update_fe_density_plots()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            getattr(self, f'fe_{surface}_path_var').set(f"Error: {exc}")
            setattr(self, f'_fe_{surface}_data', None)

    def _update_fe_density_plots(self):
        """Refresh the S1/S2 form error density plots."""
        for surface, ax in [('S1', self._fe_ax_S1), ('S2', self._fe_ax_S2)]:
            ax.clear()
            ax.set_title(surface, fontsize=8, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            data = getattr(self, f'_fe_{surface}_data', None)
            if data is not None:
                h_rad, x_sq = data
                ext = [x_sq[0], x_sq[-1], x_sq[0], x_sq[-1]]
                # Convert radians back to nm for display
                wl_nm = catseye_fox_li.wavelength * 1e6
                try:
                    n_lens = float(self.form_error_lens_n.get())
                except ValueError:
                    n_lens = catseye_fox_li.n_glass
                nm_factor = (n_lens - 1.0)
                if nm_factor > 0:
                    h_nm = h_rad / (2 * np.pi) * wl_nm / nm_factor
                else:
                    h_nm = h_rad / (2 * np.pi) * wl_nm
                im = ax.imshow(h_nm.T, origin='lower', extent=ext,
                               cmap='RdBu_r', aspect='equal',
                               interpolation='bilinear')
                vmax = max(abs(h_nm.min()), abs(h_nm.max()))
                if vmax > 0:
                    im.set_clim(-vmax, vmax)
            else:
                ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                        ha='center', va='center', fontsize=7, color='0.6')
        self._fe_canvas.draw()

    def _on_ap_sweep_toggle(self):
        """Show/hide aperture sweep sub-parameters."""
        show = self.aperture_sweep_enabled.get()
        for w in self._ap_sweep_widgets:
            w.grid() if show else w.grid_remove()

    def get_param(self, key, dtype=float):
        try:
            return dtype(self.params[key].get())
        except ValueError:
            raise ValueError(f"Invalid value for {key}: {self.params[key].get()}")

    def start_sweep(self):
        if self.running:
            return
        self.running = True
        self.run_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.status_var.set("Running...")
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")
        threading.Thread(target=self._run_sweep, daemon=True).start()

    def _run_sweep(self):
        global _sw_L, _sw_aperture_radii
        global _sw_hg2d_N_max, _sw_hg2d_use_tele
        global _sw_hg2d_M_fwd_relay, _sw_hg2d_d_tele, _sw_hg2d_d_relay
        global _sw_hg2d_f_micro, _sw_hg2d_d_micro, _sw_hg2d_delta_micro
        global _sw_hg2d_ap_relay, _sw_hg2d_ap_micro, _sw_hg2d_eps_target
        global _sw_hg2d_screens_2d, _sw_hg2d_n_real
        global _sw_hg2d_r0_quartic, _sw_hg2d_apod_coeff, _sw_hg2d_r0_apod
        global _sw_hg2d_catseye_mode, _sw_hg2d_seidel_order
        global _sw_hg2d_beta_tilt, _sw_hg2d_coating_tables

        try:
            L_cavity = self.get_param("L_cavity")
            sigma = self.get_param("sigma")
            w_min = self.get_param("w_min")
            w_max = self.get_param("w_max")
            n_eps = self.get_param("n_eps", int)
            n_real = self.get_param("n_real", int)
            r_quartic = self.get_param("r_quartic")
            phi_quartic = self.get_param("phi_quartic")
            apod_coeff_val = self.get_param("apod_coeff")
            r0_apod = self.get_param("r0_apod")
            aperture_diam = self.get_param("aperture_diam")
        except ValueError as e:
            self.root.after(0, lambda: messagebox.showerror("Input Error", str(e)))
            self.root.after(0, self._sweep_done)
            return

        # Quartic phase
        if self.quartic_enabled.get() and phi_quartic > 0:
            r0 = r_quartic / (phi_quartic / (2.0 * np.pi))**0.25
            self._log_safe(f"Quartic: r0={r0:.4f}mm")
        else:
            r0 = None
            self._log_safe("Quartic phase: disabled")

        # Apodization
        if self.apod_enabled.get() and apod_coeff_val > 0:
            self._log_safe(f"Apodization: coeff={apod_coeff_val}, r0={r0_apod}mm")
        else:
            apod_coeff_val = None
            self._log_safe("Apodization: disabled")

        # Aperture list
        if self.aperture_sweep_enabled.get():
            try:
                ap_min = self.get_param("ap_min_diam")
                ap_max = self.get_param("ap_max_diam")
                ap_n = self.get_param("ap_n_steps", int)
            except ValueError as e:
                self.root.after(0, lambda: messagebox.showerror("Input Error", str(e)))
                self.root.after(0, self._sweep_done)
                return
            if self.ap_spacing.get() == "Logarithmic":
                aperture_diams = np.logspace(np.log10(ap_min), np.log10(ap_max), ap_n)
            else:
                aperture_diams = np.linspace(ap_min, ap_max, ap_n)
            aperture_radii = aperture_diams / 2.0
            self._log_safe(f"Aperture sweep: {ap_n} steps, "
                           f"[{ap_min:.1f}, {ap_max:.1f}]mm "
                           f"({self.ap_spacing.get().lower()})")
        else:
            aperture_diams = np.array([aperture_diam])
            aperture_radii = aperture_diams / 2.0
            self._log_safe(f"Aperture: {aperture_diam:.2f}mm diameter")

        n_ap = len(aperture_radii)

        _sw_L = L_cavity
        _sw_aperture_radii = list(aperture_radii)

        # Parse HG 2D telescope params (needed for stability scan)
        hg2d_tele_kwargs = {}
        try:
            hg2d_N_max = self.get_param("hg2d_N_max", int)
        except ValueError as e:
            self.root.after(0, lambda: messagebox.showerror("Input Error", str(e)))
            self.root.after(0, self._sweep_done)
            return

        # Parse and apply wavelength
        try:
            wl_nm = self.get_param("wavelength_nm", float)
        except ValueError as e:
            self.root.after(0, lambda: messagebox.showerror("Input Error", str(e)))
            self.root.after(0, self._sweep_done)
            return
        wl_mm = wl_nm * 1e-6
        if abs(wl_mm - catseye_fox_li.wavelength) > 1e-12:
            catseye_fox_li.set_wavelength(wl_mm)
            roundtrip_modal.reload_lens_params()
            self._log_safe(f"Wavelength set to {wl_nm:.1f} nm "
                           f"(n_glass={catseye_fox_li.n_glass:.6f})")
            # Re-parse relay lens at new wavelength
            if (self.hg2d_telescope_enabled.get()
                    and self._hg2d_relay is not None
                    and self._hg2d_relay.get('zmx_path')):
                self._reload_relay_at_wavelength(wl_mm)

        _sw_hg2d_N_max = hg2d_N_max
        _sw_hg2d_use_tele = self.hg2d_telescope_enabled.get()
        _sw_hg2d_catseye_mode = self.hg2d_catseye_mode.get()
        # Vector mode: coating tables replace quartic/apod — force disabled
        if _sw_hg2d_catseye_mode == 'vector':
            _sw_hg2d_r0_quartic = None
            _sw_hg2d_apod_coeff = None
            _sw_hg2d_r0_apod = None
            self._log_safe("Quartic/apod disabled (vector mode uses coating tables)")
        else:
            _sw_hg2d_r0_quartic = r0  # None if quartic disabled
            _sw_hg2d_apod_coeff = apod_coeff_val  # None if apod disabled
            _sw_hg2d_r0_apod = r0_apod
        _sw_hg2d_seidel_order = self.hg2d_seidel_order.get()

        # Vector mode: load coating stacks
        if _sw_hg2d_catseye_mode == 'vector':
            try:
                s1_path = self.coating_S1_path.get()
                s2_path = self.coating_S2_path.get()
                if not s1_path or not s2_path:
                    raise ValueError("Both S1 and S2 coating stack JSON files required")
                stack_S1 = hg2d_modal.load_coating_stack(s1_path)
                stack_S2 = hg2d_modal.load_coating_stack(s2_path)
                # Override deposition method from GUI (not from file)
                stack_S1['method'] = self.coating_S1_method.get()
                stack_S2['method'] = self.coating_S2_method.get()
                _sw_hg2d_coating_tables = {'S1': stack_S1, 'S2': stack_S2}
                n_S1 = len(stack_S1['n_layers'])
                n_S2 = len(stack_S2['n_layers'])
                self._log_safe(f"  Coating S1: {n_S1} layers, "
                               f"{stack_S1['method']}, "
                               f"n_sub={stack_S1['substrate_n']:.4f}")
                self._log_safe(f"  Coating S2: {n_S2} layers, "
                               f"{stack_S2['method']}, "
                               f"n_sub={stack_S2['substrate_n']:.4f}")
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "Coating Error", str(e)))
                self.root.after(0, self._sweep_done)
                return
        else:
            _sw_hg2d_coating_tables = None

        # HG2D beta_tilt (μrad → rad)
        try:
            hg2d_tilt_urad = self.get_param("hg2d_beta_tilt")
        except (ValueError, KeyError):
            hg2d_tilt_urad = 0.0
        _sw_hg2d_beta_tilt = hg2d_tilt_urad * 1e-6

        if _sw_hg2d_use_tele:
            try:
                _sw_hg2d_d_tele = self.get_param("hg2d_d_tele")
                _sw_hg2d_d_relay = self.get_param("hg2d_d_relay")
                _sw_hg2d_f_micro = self.get_param("hg2d_f_micro")
                _sw_hg2d_d_micro = self.get_param("hg2d_d_micro")
                _sw_hg2d_delta_micro = self.get_param("hg2d_delta_micro")
                _sw_hg2d_ap_micro = self.get_param("hg2d_ap_micro")
            except ValueError as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "Input Error", str(e)))
                self.root.after(0, self._sweep_done)
                return

            _sw_hg2d_eps_target = self.hg2d_eps_target.get()

            if self._hg2d_relay is None:
                self.root.after(0, lambda: messagebox.showerror(
                    "Missing Relay", "Load a relay lens .zmx file first."))
                self.root.after(0, self._sweep_done)
                return

            _sw_hg2d_M_fwd_relay = self._hg2d_relay['M_fwd']
            _sw_hg2d_ap_relay = self._hg2d_relay['clear_ap'] / 2.0

            hg2d_tele_kwargs = dict(
                M_fwd_relay=_sw_hg2d_M_fwd_relay,
                d_tele=_sw_hg2d_d_tele,
                d_relay=_sw_hg2d_d_relay,
                f_micro=_sw_hg2d_f_micro,
                d_micro=_sw_hg2d_d_micro,
                delta_micro=_sw_hg2d_delta_micro,
                ap_relay=_sw_hg2d_ap_relay,
                ap_micro=_sw_hg2d_ap_micro,
                use_telescope=True,
                eps_target=_sw_hg2d_eps_target)
        else:
            _sw_hg2d_M_fwd_relay = None
            _sw_hg2d_d_tele = None
            _sw_hg2d_d_relay = None
            _sw_hg2d_f_micro = None
            _sw_hg2d_d_micro = None
            _sw_hg2d_delta_micro = 0.0
            _sw_hg2d_ap_relay = None
            _sw_hg2d_ap_micro = 0.0
            _sw_hg2d_eps_target = 'asphere'
            hg2d_tele_kwargs = dict(use_telescope=False)

        # Stability boundaries (fine scan for accurate boundaries)
        if _sw_hg2d_use_tele:
            self._log_safe(f"Telescope: d_tele={_sw_hg2d_d_tele:.2f}, "
                           f"d_relay={_sw_hg2d_d_relay:.2f}, "
                           f"f_micro={_sw_hg2d_f_micro:.2f}, "
                           f"d_micro={_sw_hg2d_d_micro:.2f}, "
                           f"eps_target={_sw_hg2d_eps_target}, "
                           f"L={L_cavity:.2f}")
        self._log_safe("Finding stability boundaries...")
        eps_test = np.linspace(-1.0, 1.0, 5000)
        # Fast ABCD-only stability check (no ray tracing)
        stable_eps = [e for e in eps_test
                      if catseye_fox_li.hg2d_is_stable(
                          e, L_cavity, **hg2d_tele_kwargs)]
        if not stable_eps:
            msg = "ERROR: No stable region found!"
            self._log_safe(msg)
            self.root.after(0, self._sweep_done)
            return

        eps_lo, eps_hi = min(stable_eps), max(stable_eps)
        eps_range = eps_hi - eps_lo
        self._log_safe(f"Stability: [{eps_lo:.5f}, {eps_hi:.5f}]mm")

        # Rescale sweep range around center of stability region
        try:
            eps_scale = self.get_param("eps_range_scale")
        except (ValueError, KeyError):
            eps_scale = 1.0
        eps_center = 0.5 * (eps_lo + eps_hi)
        half_span = 0.5 * eps_range * eps_scale * 1.1  # 1.1 = original 10% margin
        eps_sweep = np.linspace(eps_center - half_span,
                                eps_center + half_span, n_eps)
        if abs(eps_scale - 1.0) > 0.01:
            self._log_safe(f"Eps range rescaled by {eps_scale:.2f}x")

        # Generate or load phase screens
        _want_file = (self.disorder_enabled.get()
                      and self.form_error_source.get() == 'file')
        if _want_file:
            # Auto-load from path entries if not already loaded
            for surf in ('S1', 'S2'):
                if getattr(self, f'_fe_{surf}_data') is None:
                    raw = getattr(self, f'fe_{surf}_path_var').get().strip()
                    fp = raw.split('  (')[0].strip() if raw else ''
                    if fp and os.path.isfile(fp):
                        self._load_form_error_from_path(fp, surf)
        _have_S1 = self._fe_S1_data is not None
        _have_S2 = self._fe_S2_data is not None
        use_file = _want_file and (_have_S1 or _have_S2)
        if use_file:
            # S1 screen (or None if only S2 loaded)
            h_S1, x_S1 = self._fe_S1_data if _have_S1 else (None, None)
            # S2 screen (will be ray-traced to S1 plane inside
            # build_form_error_from_basis)
            h_S2, x_S2 = self._fe_S2_data if _have_S2 else (None, None)
            for surf, hh in [('S1', h_S1), ('S2', h_S2)]:
                if hh is not None:
                    rms_w = np.sqrt(np.mean(hh**2)) / (2 * np.pi)
                    self._log_safe(f"  {surf} height map: "
                                   f"RMS={rms_w:.4f} waves, "
                                   f"{hh.shape[0]}x{hh.shape[1]}")
            # Pack into a single screen tuple with S2 info appended
            screens = [(h_S1, x_S1, h_S2, x_S2)]
            n_real = 1
        elif self.disorder_enabled.get() and sigma > 0:
            self._log_safe(f"Generating {n_real} random phase screens...")
            dx_screen = w_min / 4.0
            w_max_beam = 0.0
            for e in [eps_lo, eps_hi]:
                p_tmp = catseye_fox_li.hg2d_telescope_geometry(
                    e, L_cavity, **hg2d_tele_kwargs)
                if p_tmp is not None and p_tmp['w_S1'] > w_max_beam:
                    w_max_beam = p_tmp['w_S1']
            max_ap = max(aperture_radii)
            extent = max(2.0 * max_ap, 2.0 * 5.0 * w_max_beam)
            n_grid = int(np.ceil(extent / dx_screen))
            n_grid = 2**int(np.ceil(np.log2(max(n_grid, 64))))
            dx_screen = extent / n_grid

            screens = []
            for si in range(n_real):
                h, x = generate_bandlimited_phase_screen(
                    n_grid, dx_screen, w_min, w_max, sigma, seed=si)
                screens.append((h, x))
                rms = np.sqrt(np.mean(h**2)) / (2 * np.pi)
                self._log_safe(f"  seed {si}: RMS={rms:.6f} waves")
        else:
            self._log_safe("Form errors: disabled (1 realization)")
            n_real = 1
            n_grid = 64
            dx_screen = 0.5
            h = np.zeros((n_grid, n_grid))
            x = (np.arange(n_grid) - n_grid // 2) * dx_screen
            screens = [(h, x)]

        if use_file or (self.disorder_enabled.get() and sigma > 0):
            _sw_hg2d_screens_2d = screens
        else:
            _sw_hg2d_screens_2d = None
            n_real = 1

        _sw_hg2d_n_real = n_real
        worker_fn = _compute_one_hg2d_eps
        N_2d = hg2d_N_max * hg2d_N_max
        self._log_safe(f"Solver: HG 2D, N_max={hg2d_N_max} "
                       f"({N_2d} modes)")
        if _sw_hg2d_use_tele:
            self._log_safe(f"  Telescope: d_tele={_sw_hg2d_d_tele}mm, "
                           f"d_relay={_sw_hg2d_d_relay}mm, "
                           f"f_micro={_sw_hg2d_f_micro}mm")
            if abs(_sw_hg2d_delta_micro) > 1e-10:
                self._log_safe(f"  Micro shift: {_sw_hg2d_delta_micro}mm")
        _mode_labels = {'diagonal': 'Diagonal FrFT',
                        'frft': f'FrFT screens (Seidel {_sw_hg2d_seidel_order})',
                        'exact': 'Exact catseye (ray-traced)',
                        'weyl': 'Weyl (exact + angle Seidel)',
                        'parity': 'Parity catseye (approx)',
                        'vanvleck': 'Van Vleck (eikonal)',
                        'vector': 'Vector (coating + Weyl)'}
        self._log_safe(f"  Catseye: {_mode_labels.get(_sw_hg2d_catseye_mode, _sw_hg2d_catseye_mode)}")
        if abs(_sw_hg2d_beta_tilt) > 1e-15:
            self._log_safe(f"  M2 tilt: {_sw_hg2d_beta_tilt*1e6:.1f} urad")

        # Displacement scan (HG2D telescope only)
        do_disp_scan = (_sw_hg2d_use_tele
                        and self.disp_scan_enabled.get())
        if do_disp_scan:
            try:
                disp_min = self.get_param("disp_min")
                disp_max = self.get_param("disp_max")
                disp_n = self.get_param("disp_n_steps", int)
            except ValueError as e:
                self.root.after(0, lambda: messagebox.showerror(
                    "Input Error", str(e)))
                self.root.after(0, self._sweep_done)
                return
            disp_values = np.linspace(disp_min, disp_max, max(disp_n, 1))
            n_disp = len(disp_values)
            self._log_safe(
                f"Displacement scan: {n_disp} values "
                f"from {disp_min:.4f} to {disp_max:.4f} mm")
        else:
            if (_sw_hg2d_use_tele
                    and not self.disp_scan_enabled.get()):
                self._log_safe("Displacement scan: checkbox not checked")
            disp_values = None
            n_disp = 1

        # Build task list
        if do_disp_scan:
            # 3-tuple tasks: (eps, ap_idx, delta)
            tasks = [(eps, ai, delta)
                     for delta in disp_values
                     for eps in eps_sweep
                     for ai in range(n_ap)]
        else:
            # 2-tuple tasks: (eps, ap_idx)
            tasks = [(eps, ai) for eps in eps_sweep for ai in range(n_ap)]
        n_tasks = len(tasks)
        self._log_safe(f"Tasks: {n_eps}eps x {n_ap}ap"
                       f"{f' x {n_disp}disp' if do_disp_scan else ''}"
                       f" = {n_tasks} "
                       f"({n_real} realizations each)")

        n_workers = min(os.cpu_count() or 4, n_tasks)

        self.root.after(0, lambda: self.progress_var.set(0.0))
        self.root.after(0, lambda: self.progress_label.set(f"0 / {n_tasks}"))

        t_start = time.time()
        results_raw = []
        # ThreadPool: np.linalg.eig releases GIL; fork deadlocks
        # with macOS Accelerate.
        with ThreadPool(n_workers) as pool:
            for i, result in enumerate(pool.imap_unordered(worker_fn, tasks)):
                # result is a list of dicts (one per realization)
                if result is not None:
                    results_raw.extend(result)
                pct = 100.0 * (i + 1) / n_tasks
                elapsed = time.time() - t_start
                rate = (i + 1) / elapsed
                eta = (n_tasks - i - 1) / rate if rate > 0 else 0
                _i, _pct, _n, _eta = i + 1, pct, n_tasks, eta
                self.root.after(0, lambda p=_pct: self.progress_var.set(p))
                self.root.after(0, lambda ii=_i, nn=_n, e=_eta:
                    self.progress_label.set(f"{ii} / {nn}  (ETA {e:.0f}s)"))
        t_total = time.time() - t_start

        self.root.after(0, lambda: self.progress_var.set(100.0))
        self.root.after(0, lambda: self.progress_label.set(
            f"{n_tasks} / {n_tasks}  ({t_total:.1f}s total)"))
        self._log_safe(f"Done in {t_total:.1f}s ({t_total/max(n_tasks,1):.2f}s/task)")

        # Check for Seidel 6 fallback
        if (_sw_hg2d_seidel_order >= 6
                and any(r.get('deg6_skipped') for r in results_raw if r)):
            self._log_safe(
                "Seidel 6: degree-6 screens skipped (bad convergence "
                "at this N_max), falling back to Seidel 4", tag="warning")

        # Organize results
        if do_disp_scan and disp_values is not None:
            def _find_disp_idx(dm):
                return int(np.argmin(np.abs(disp_values - dm)))

            all_disp_results = {
                di: {ai: {si: [] for si in range(n_real)}
                     for ai in range(n_ap)}
                for di in range(n_disp)}
            for r in results_raw:
                if r is None:
                    continue
                di = _find_disp_idx(r.get('delta_micro', 0.0))
                all_disp_results[di][r['ap_idx']][r['real_idx']].append(r)
            for di in range(n_disp):
                for ai in range(n_ap):
                    for si in range(n_real):
                        all_disp_results[di][ai][si].sort(
                            key=lambda x: x['eps'])
            all_results = all_disp_results[0]
        else:
            all_disp_results = None
            all_results = {ai: {si: [] for si in range(n_real)}
                           for ai in range(n_ap)}
            for r in results_raw:
                if r is None:
                    continue
                all_results[r['ap_idx']][r['real_idx']].append(r)
            for ai in range(n_ap):
                for si in range(n_real):
                    all_results[ai][si].sort(key=lambda x: x['eps'])

        # Compute beam profile at midpoint epsilon
        eps_mid = (eps_lo + eps_hi) / 2.0
        use_tele = _sw_hg2d_use_tele
        geom_mid = catseye_fox_li.hg2d_telescope_geometry(
            eps_mid, L_cavity, **hg2d_tele_kwargs)
        if geom_mid is not None:
            bw_kwargs = dict(
                ct_asph=catseye_fox_li.ct,
                M_fwd_asph=catseye_fox_li.M_fwd_lens,
                use_telescope=use_tele)
            if use_tele:
                bw_kwargs.update(
                    d_tele=_sw_hg2d_d_tele,
                    ct_relay=self._hg2d_relay['ct'],
                    M_fwd_relay=self._hg2d_relay['M_fwd'],
                    d_relay=_sw_hg2d_d_relay,
                    f_micro=_sw_hg2d_f_micro,
                    d_micro=_sw_hg2d_d_micro)
            z_arr, w_arr, elements = beam_waist_profile(
                geom_mid, **bw_kwargs)
        else:
            z_arr = w_arr = elements = None

        # Off-axis data for beam profile
        delta_S1_mid = geom_mid.get('delta_S1', 0.0) if geom_mid else 0.0

        # Pre-compute mode shapes in worker thread (avoid blocking GUI)
        mode_shapes = None
        if (n_ap == 1 and not do_disp_scan and geom_mid is not None):
            try:
                _info_tmp = {
                    'geom_mid': geom_mid, 'eps_mid': eps_mid,
                    'N_max': _sw_hg2d_N_max,
                    'catseye_mode': _sw_hg2d_catseye_mode,
                }
                mode_shapes = _compute_mode_shapes(
                    _info_tmp, all_results[0], n_real)
            except Exception as exc:
                print(f"[mode shapes] worker computation failed: {exc}")

        plot_info = {
            'all_results': all_results,
            'n_real': n_real,
            'n_ap': n_ap,
            'aperture_diams': aperture_diams,
            'L_cavity': L_cavity,
            'sigma': sigma,
            'w_min': w_min,
            'w_max': w_max,
            'r0': r0,
            'z_arr': z_arr,
            'w_arr': w_arr,
            'elements': elements,
            'eps_mid': eps_mid,
            'use_telescope': use_tele,
            'delta_S1_mid': delta_S1_mid,
            'ct_asph': catseye_fox_li.ct,
            'relay': self._hg2d_relay if use_tele else None,
            'ct_relay': (self._hg2d_relay['ct']
                         if use_tele and self._hg2d_relay else None),
            'd_tele': _sw_hg2d_d_tele if use_tele else None,
            'd_relay': _sw_hg2d_d_relay if use_tele else None,
            'f_micro': _sw_hg2d_f_micro if use_tele else None,
            'd_micro': _sw_hg2d_d_micro if use_tele else None,
            'delta_micro': (_sw_hg2d_delta_micro
                            if use_tele else 0.0),
            'M_fwd_asph': catseye_fox_li.M_fwd_lens,
            'M_fwd_relay': (self._hg2d_relay['M_fwd']
                            if use_tele and self._hg2d_relay else None),
            'geom_mid': geom_mid,
            'N_max': _sw_hg2d_N_max,
            'catseye_mode': _sw_hg2d_catseye_mode,
            'do_disp_scan': do_disp_scan,
            'disp_values': disp_values,
            'all_disp_results': all_disp_results,
            'mode_shapes': mode_shapes,
        }
        self.root.after(0, lambda: self._update_plot(plot_info))
        self.root.after(0, self._sweep_done)

    def _log_safe(self, msg, tag=None):
        self.root.after(0, lambda: self.log(msg, tag=tag))

    def _sweep_done(self):
        self.running = False
        self.run_btn.config(state="normal")
        self.save_btn.config(state="normal")
        self.status_var.set("Ready")
        self._save_state()

    def _update_plot(self, info):
        all_results = info['all_results']
        n_real = info['n_real']
        n_ap = info['n_ap']
        aperture_diams = info['aperture_diams']
        L_cavity = info['L_cavity']
        sigma = info['sigma']
        w_min = info['w_min']
        w_max = info['w_max']
        r0 = info['r0']

        # Remove mode shape axes from previous runs
        for extra_ax in getattr(self, '_mode_insets', []):
            try:
                self.fig.delaxes(extra_ax)
            except Exception:
                pass
        self._mode_insets = []

        # Remove any twin axes from previous runs before clearing
        for ax in self.axes.flat:
            for child in self.fig.axes[:]:
                if child not in self.axes.flat and child.bbox.bounds == ax.bbox.bounds:
                    self.fig.delaxes(child)
        for ax in self.axes.flat:
            ax.clear()
            ax.set_visible(True)

        # Build title
        title_parts = [f'L={L_cavity:.0f}mm, sigma={sigma}w, w=[{w_min},{w_max}]mm']
        if r0 is not None:
            title_parts.append(f'r0={r0:.1f}mm')
        title = ', '.join(title_parts)

        if info.get('do_disp_scan') and info.get('all_disp_results'):
            try:
                self._plot_displacement_scan(info, title)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.log(f"Displacement scan plot failed: {exc}", tag="error")
                # Fall back to single-aperture plot
                self._plot_single_aperture(
                    all_results[0], n_real,
                    aperture_diams[0], title, info)
        elif n_ap == 1:
            self._plot_single_aperture(all_results[0], n_real,
                                        aperture_diams[0], title, info)
        else:
            self._plot_multi_aperture(all_results, n_real, n_ap,
                                       aperture_diams, title, info)

        self.fig.tight_layout(rect=[0, 0, 1, 0.92])

        # Create mode shape insets after tight_layout so positions are final
        if getattr(self, '_pending_mode_data', None) is not None:
            self._create_mode_insets(self._pending_mode_data)
            self._pending_mode_data = None

        self.canvas_plot.draw()

    def _create_mode_insets(self, mode_data):
        """Create density + cut insets in top-right subplot (after tight_layout)."""
        I_ideal, I_best, ext, best_si, w_um, plane = mode_data
        ax = self.axes[0, 1]

        # Positions are now final after tight_layout
        pos = ax.get_position()
        pos_tl = self.axes[0, 0].get_position()
        gap = 0.008
        h_cut = 0.07
        h_gap = 0.015
        h_title = 0.04  # reserve space for the parent axis title
        top = pos_tl.y0 + pos_tl.height - h_title
        h_img = top - pos.y0 - h_cut - h_gap
        w_img = (pos.width - gap) / 2.0

        ax_L = self.fig.add_axes(
            [pos.x0, pos.y0 + h_cut + h_gap, w_img, h_img])
        ax_R = self.fig.add_axes(
            [pos.x0 + w_img + gap, pos.y0 + h_cut + h_gap,
             w_img, h_img])
        ax_B = self.fig.add_axes(
            [pos.x0, pos.y0, pos.width, h_cut])

        for sub_ax, img, label in [
            (ax_L, I_ideal, 'Ideal'),
            (ax_R, I_best, f'Best (seed {best_si})')
        ]:
            sub_ax.imshow(img.T, origin='lower', cmap=_MODE_CMAP,
                          extent=[-ext, ext, -ext, ext],
                          aspect='equal', interpolation='bilinear')
            sub_ax.set_title(label, fontsize=8)
            sub_ax.tick_params(labelsize=6)
        ax_L.set_ylabel(u'y (\u03bcm)', fontsize=7)
        ax_L.set_xlabel(u'x (\u03bcm)', fontsize=7)
        ax_R.set_yticklabels([])
        ax_R.set_ylabel('')
        ax_R.set_xlabel(u'x (\u03bcm)', fontsize=7)

        # Horizontal cut at x=0
        n_pts = I_ideal.shape[0]
        mid = n_pts // 2
        y_um = np.linspace(-ext, ext, n_pts)
        cut_ideal = I_ideal[mid, :]
        cut_best = I_best[mid, :]
        peak_i = np.max(cut_ideal)
        peak_b = np.max(cut_best)
        cut_ideal_n = cut_ideal / peak_i if peak_i > 0 else cut_ideal
        cut_best_n = cut_best / peak_b if peak_b > 0 else cut_best
        ax_B.plot(y_um, cut_ideal_n, '-', color=_PASTEL_BLUE, lw=1.0,
                  label='Ideal')
        ax_B.plot(y_um, cut_best_n, '--', color=_PASTEL_GREEN, lw=1.0,
                  label='Perturbed')
        ax_B.set_xlim(-ext, ext)
        ax_B.set_ylim(0, 1.05)
        ax_B.set_xlabel(u'y (\u03bcm)', fontsize=7)
        ax_B.set_ylabel('I (norm)', fontsize=6)
        ax_B.tick_params(labelsize=5)
        ax_B.legend(fontsize=5, loc='upper right')

        # Synchronize zoom between the two density plots
        self._syncing_zoom = False

        def _sync_zoom(src_ax, dst_ax, attr):
            if self._syncing_zoom:
                return
            self._syncing_zoom = True
            try:
                if attr == 'xlim':
                    dst_ax.set_xlim(src_ax.get_xlim())
                else:
                    dst_ax.set_ylim(src_ax.get_ylim())
                ax_B.set_xlim(src_ax.get_ylim())
                self.canvas_plot.draw_idle()
            finally:
                self._syncing_zoom = False

        ax_L.callbacks.connect(
            'xlim_changed', lambda a: _sync_zoom(ax_L, ax_R, 'xlim'))
        ax_L.callbacks.connect(
            'ylim_changed', lambda a: _sync_zoom(ax_L, ax_R, 'ylim'))
        ax_R.callbacks.connect(
            'xlim_changed', lambda a: _sync_zoom(ax_R, ax_L, 'xlim'))
        ax_R.callbacks.connect(
            'ylim_changed', lambda a: _sync_zoom(ax_R, ax_L, 'ylim'))

        self._mode_insets = [ax_L, ax_R, ax_B]

    @staticmethod
    def _valid_eps_range(eps_arr, *fin_arrays):
        """Find index range where any finesse array has values >= 1.

        Returns (i_lo, i_hi) slice indices, or (0, len(eps_arr)) if all valid.
        """
        n = len(eps_arr)
        any_valid = np.zeros(n, dtype=bool)
        for fin in fin_arrays:
            if fin is not None:
                any_valid |= np.isfinite(fin) & (fin >= 1.0)
        if not np.any(any_valid):
            return 0, n
        indices = np.where(any_valid)[0]
        return int(indices[0]), int(indices[-1]) + 1

    def _plot_single_aperture(self, results_by_real, n_real, ap_diam, title,
                               info=None):
        """Plot with individual realizations visible (single aperture)."""
        self.fig.suptitle(f'Finesse vs Epsilon ({n_real} realizations, '
                          f'aperture={ap_diam:.1f}mm)\n{title}', fontsize=10)

        _real_color = '0.55'  # grey for individual realizations

        ref = results_by_real[0]
        if not ref:
            return

        eps_arr = np.array([r['eps'] for r in ref]) * 1e3
        all_fin = []
        for si in range(n_real):
            data = results_by_real[si]
            if data:
                all_fin.append(np.array([r['finesse_exact'] for r in data]))
        all_fin = np.array(all_fin) if all_fin else None

        # Unperturbed finesse (needed by multiple panels)
        fin0 = np.array([r['finesse0'] for r in ref])
        mask = np.isfinite(fin0) & (fin0 > 0)

        # Top-left: coating reflectance (vector mode) or all realizations (log)
        ax = self.axes[0, 0]
        if _sw_hg2d_catseye_mode == 'vector' and _sw_hg2d_coating_tables is not None:
            self._plot_coating_reflectance(ax, info)
        else:
            for si in range(n_real):
                data = results_by_real[si]
                if not data:
                    continue
                ea = np.array([r['eps'] for r in data]) * 1e3
                fe = np.array([r['finesse_exact'] for r in data])
                ax.semilogy(ea, fe, '-', color=_real_color, markersize=2,
                            lw=1.2, alpha=0.6)
            if all_fin is not None and len(all_fin) > 1:
                fin_min = np.min(all_fin, axis=0)
                fin_max = np.max(all_fin, axis=0)
                ax.fill_between(eps_arr, fin_min, fin_max,
                                alpha=0.15, color='0.4')
            if np.any(mask):
                ax.semilogy(eps_arr[mask], fin0[mask], 'k--', lw=0.7, alpha=0.3,
                            label='unperturbed')
                ax.legend(fontsize=6)
            ax.set_xlabel('epsilon (um)')
            ax.set_ylabel('Finesse')
            ax.set_title('All realizations (log)')
            ax.grid(True, alpha=0.3, which='both')

        # Top-right: mode shape density plots (ideal vs best realization)
        ax = self.axes[0, 1]
        mode_data = info.get('mode_shapes') if info else None
        if mode_data is not None:
            I_ideal, I_best, ext, best_si, w_um, plane = mode_data

            # Hide parent axis decorations but keep it visible so
            # tight_layout still reserves the space
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f'Mode at {plane} (w={w_um:.2f} um)')

            # Defer inset creation until after tight_layout
            self._pending_mode_data = mode_data
        else:
            if all_fin is not None:
                fin_mean = np.mean(all_fin, axis=0)
                fin_std = np.std(all_fin, axis=0)
                fin_min = np.min(all_fin, axis=0)
                fin_max = np.max(all_fin, axis=0)
                ax.semilogy(eps_arr, fin_mean, '.-', color=_PASTEL_BLUE,
                            markersize=4, lw=2.0, label='mean')
                ax.fill_between(eps_arr, fin_mean - fin_std,
                                fin_mean + fin_std, alpha=0.25,
                                color=_PASTEL_BLUE, label='mean +/- std')
                ax.fill_between(eps_arr, fin_min, fin_max,
                                alpha=0.1, color=_PASTEL_BLUE,
                                label='min-max')
                if np.any(mask):
                    ax.semilogy(eps_arr[mask], fin0[mask], 'k--', lw=0.7,
                                alpha=0.3, label='unperturbed')
            ax.set_xlabel('epsilon (um)')
            ax.set_ylabel('Finesse')
            ax.set_title('Statistics (log)')
            ax.legend(fontsize=6)
            ax.grid(True, alpha=0.3, which='both')

        # Bottom-left: all realizations linear + mode phase on right axis
        ax = self.axes[1, 0]
        # Find valid epsilon range (finesse >= 1 for any curve)
        fin_arrays = [fin0]
        if all_fin is not None:
            fin_arrays.extend(list(all_fin))
        i_lo, i_hi = self._valid_eps_range(eps_arr, *fin_arrays)
        s = slice(i_lo, i_hi)

        for si in range(n_real):
            data = results_by_real[si]
            if not data:
                continue
            ea = np.array([r['eps'] for r in data]) * 1e3
            fe = np.array([r['finesse_exact'] for r in data])
            ax.plot(ea[s], fe[s], '-', color=_real_color, markersize=2,
                    lw=1.2, alpha=0.6)
        if all_fin is not None and len(all_fin) > 1:
            fin_min = np.min(all_fin, axis=0)
            fin_max = np.max(all_fin, axis=0)
            ax.fill_between(eps_arr[s], fin_min[s], fin_max[s],
                            alpha=0.15, color='0.4')
        if np.any(mask):
            ax.plot(eps_arr[s][mask[s]], fin0[s][mask[s]], 'k--', lw=0.7,
                    alpha=0.3, label='unperturbed')
            ax.legend(fontsize=6, loc='upper left')
        # Zoom y-axis to the perturbed realizations (unperturbed may go off top)
        if all_fin is not None and all_fin.size > 0:
            fin_vals = all_fin[:, i_lo:i_hi]
            fv = fin_vals[np.isfinite(fin_vals) & (fin_vals > 0)]
            if fv.size > 0:
                y_lo = max(0, np.min(fv) * 0.85)
                y_hi = np.max(fv) * 1.15
                ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel('epsilon (um)')
        ax.set_ylabel('Finesse')
        ax.set_title('All realizations (linear)')
        ax.grid(True, alpha=0.3)

        # Right axis: mode phase (rad) from unperturbed eigenvalue
        ax2 = ax.twinx()
        phase0 = np.array([np.angle(r['lam0']) for r in ref])
        ax2.plot(eps_arr[s], phase0[s], '-', color='C0', lw=1.0, alpha=0.6)
        ax2.set_ylim(-np.pi, np.pi)
        ax2.set_ylabel('Mode phase (rad)', color='C0')
        ax2.tick_params(axis='y', colors='C0')

        # Bottom-right: beam profile
        self._plot_beam_waist(self.axes[1, 1], info)

    def _plot_multi_aperture(self, all_results, n_real, n_ap, aperture_diams,
                              title, info=None):
        """Plot with aperture as the color dimension (multi-aperture sweep)."""
        self.fig.suptitle(f'Finesse vs Epsilon: Aperture Sweep '
                          f'({n_real} realizations per aperture)\n{title}',
                          fontsize=10)

        cmap = plt.cm.Blues
        colors = cmap(np.linspace(0.3, 0.8, n_ap))

        # For each aperture, compute mean/std/min/max over realizations
        ap_stats = {}
        for ai in range(n_ap):
            ref = all_results[ai][0]
            if not ref:
                continue
            eps_arr = np.array([r['eps'] for r in ref]) * 1e3
            fins = []
            fins0 = []
            for si in range(n_real):
                data = all_results[ai][si]
                if data:
                    fins.append(np.array([r['finesse_exact'] for r in data]))
                    fins0.append(np.array([r['finesse0'] for r in data]))
            if not fins:
                continue
            fins = np.array(fins)
            fins0 = np.array(fins0)
            ap_stats[ai] = {
                'eps': eps_arr,
                'mean': np.mean(fins, axis=0),
                'std': np.std(fins, axis=0),
                'min': np.min(fins, axis=0),
                'max': np.max(fins, axis=0),
                'mean0': np.mean(fins0, axis=0),
            }

        # Top-left: unperturbed finesse vs epsilon for each aperture (log)
        ax = self.axes[0, 0]
        for ai in range(n_ap):
            if ai not in ap_stats:
                continue
            s = ap_stats[ai]
            mask = np.isfinite(s['mean0']) & (s['mean0'] > 0)
            if np.any(mask):
                ax.semilogy(s['eps'][mask], s['mean0'][mask], '-',
                            color=colors[ai], lw=1.5,
                            label=f'{aperture_diams[ai]:.1f}mm')
        ax.set_xlabel('epsilon (um)')
        ax.set_ylabel('Finesse')
        ax.set_title('Unperturbed (log)')
        ax.legend(fontsize=6, title='Aperture')
        ax.grid(True, alpha=0.3, which='both')

        # Top-right: perturbed mean finesse vs epsilon for each aperture (log)
        ax = self.axes[0, 1]
        for ai in range(n_ap):
            if ai not in ap_stats:
                continue
            s = ap_stats[ai]
            ax.semilogy(s['eps'], s['mean'], '-', color=colors[ai], lw=1.5,
                        label=f'{aperture_diams[ai]:.1f}mm')
            ax.fill_between(s['eps'], s['mean'] - s['std'], s['mean'] + s['std'],
                            alpha=0.15, color=colors[ai])
        ax.set_xlabel('epsilon (um)')
        ax.set_ylabel('Finesse')
        ax.set_title('Perturbed mean (log)')
        ax.legend(fontsize=6, title='Aperture')
        ax.grid(True, alpha=0.3, which='both')

        # Bottom-left: perturbed mean finesse vs epsilon (linear) + mode phase
        ax = self.axes[1, 0]
        # Find valid epsilon range across all apertures
        all_mean_fins = [ap_stats[ai]['mean'] for ai in range(n_ap)
                         if ai in ap_stats]
        ref_eps = next((ap_stats[ai]['eps'] for ai in range(n_ap)
                        if ai in ap_stats), None)
        if ref_eps is not None:
            i_lo, i_hi = self._valid_eps_range(ref_eps, *all_mean_fins)
            s = slice(i_lo, i_hi)
        else:
            s = slice(None)

        for ai in range(n_ap):
            if ai not in ap_stats:
                continue
            st = ap_stats[ai]
            ax.plot(st['eps'][s], st['mean'][s], '-', color=colors[ai], lw=2.0,
                    label=f'{aperture_diams[ai]:.1f}mm')
            ax.fill_between(st['eps'][s],
                            (st['mean'] - st['std'])[s],
                            (st['mean'] + st['std'])[s],
                            alpha=0.15, color=colors[ai])
        ax.set_xlabel('epsilon (um)')
        ax.set_ylabel('Finesse')
        ax.set_title('Perturbed mean (linear)')
        ax.legend(fontsize=6, title='Aperture', loc='upper left')
        ax.grid(True, alpha=0.3)

        # Right axis: mode phase from first aperture's unperturbed eigenvalue
        for ai in range(n_ap):
            ref = all_results[ai][0]
            if ref:
                ax2 = ax.twinx()
                eps_arr = np.array([r['eps'] for r in ref]) * 1e3
                phase0 = np.array([np.angle(r['lam0']) for r in ref])
                ax2.plot(eps_arr[s], phase0[s], '-', color=_PASTEL_BLUE,
                         lw=1.0, alpha=0.6)
                ax2.set_ylabel('Mode phase (rad)', color=_PASTEL_BLUE)
                ax2.tick_params(axis='y', colors=_PASTEL_BLUE)
                break

        # Bottom-right: peak finesse vs aperture diameter
        ax = self.axes[1, 1]
        peak_pert = []
        peak_unpert = []
        diams_valid = []
        for ai in range(n_ap):
            if ai not in ap_stats:
                continue
            s = ap_stats[ai]
            peak_pert.append(np.max(s['mean']))
            m0 = s['mean0']
            peak_unpert.append(np.max(m0[np.isfinite(m0)]) if np.any(np.isfinite(m0)) else 0)
            diams_valid.append(aperture_diams[ai])
        if diams_valid:
            ax.plot(diams_valid, peak_unpert, 'k--o', markersize=3, lw=0.7, alpha=0.3,
                    label='unperturbed')
            ax.plot(diams_valid, peak_pert, '-o', color=_PASTEL_BLUE,
                    markersize=5, lw=2.0, label='perturbed')
            ax.set_xlabel('Aperture diameter (mm)')
            ax.set_ylabel('Peak finesse')
            ax.set_title('Peak finesse vs aperture')
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

    def _plot_displacement_scan(self, info, title):
        """Plot finesse vs eps as a family of curves, one per displacement."""
        all_disp_results = info['all_disp_results']
        disp_values = info['disp_values']
        n_real = info['n_real']
        n_ap = info['n_ap']
        aperture_diams = info['aperture_diams']

        n_disp = len(disp_values)
        cmap = plt.cm.Blues
        colors = [cmap(0.4 + 0.5 * i / max(n_disp - 1, 1))
                  for i in range(n_disp)]

        self.fig.suptitle(
            f'Displacement Scan ({n_real} real, '
            f'ap={aperture_diams[0]:.1f}mm)\n{title}', fontsize=10)

        # Gather stats per displacement
        disp_eps = {}
        disp_fin_mean = {}
        disp_fin_std = {}
        disp_fin0_mean = {}
        disp_phase0 = {}
        for di, delta in enumerate(disp_values):
            res_ap0 = all_disp_results[di][0]
            eps_arr = None
            ref_data = None
            for si in range(n_real):
                data = res_ap0.get(si, [])
                if data:
                    eps_arr = np.array([r['eps'] for r in data]) * 1e3
                    if ref_data is None:
                        ref_data = data
                    break
            if eps_arr is None:
                continue
            fins = []
            fins0 = []
            for si in range(n_real):
                data = res_ap0.get(si, [])
                if data:
                    fins.append(np.array([r['finesse_exact'] for r in data]))
                    fins0.append(np.array([r['finesse0'] for r in data]))
            if not fins:
                continue
            fins = np.array(fins)
            fins0 = np.array(fins0)
            disp_eps[di] = eps_arr
            disp_fin_mean[di] = np.nanmean(fins, axis=0)
            disp_fin_std[di] = (np.nanstd(fins, axis=0) if n_real > 1
                                else np.zeros_like(eps_arr))
            disp_fin0_mean[di] = np.nanmean(fins0, axis=0)
            if ref_data is not None:
                disp_phase0[di] = np.array([np.angle(r['lam0'])
                                            for r in ref_data])

        # [0,0]: Round-trip eigenvalue phase vs epsilon (OPL + Gouy)
        ax = self.axes[0, 0]
        for di, delta in enumerate(disp_values):
            if di not in disp_phase0:
                continue
            eps_arr = disp_eps[di]
            phase = np.unwrap(disp_phase0[di])
            mask = np.isfinite(phase)
            if np.any(mask):
                ax.plot(eps_arr[mask], phase[mask] / np.pi, '-',
                        color=colors[di], lw=1.2,
                        label=f'{delta*1e3:.1f} um')
        ax.set_xlabel('epsilon (um)')
        ax.set_ylabel('arg(\u03bb\u2080) / \u03c0')
        ax.set_title('Round-trip phase (OPL + Gouy)')
        ax.legend(fontsize=5, title='offset', ncol=2)
        ax.grid(True, alpha=0.3)

        # [0,1]: Peak finesse vs displacement
        ax = self.axes[0, 1]
        disp_um = disp_values * 1e3
        peak_pert_mean = []
        peak_pert_std = []
        peak_unpert = []
        for di in range(n_disp):
            if di in disp_fin_mean:
                fm = disp_fin_mean[di]
                fs = disp_fin_std[di]
                valid = np.isfinite(fm) & (fm > 0)
                if np.any(valid):
                    idx_peak = np.argmax(fm[valid])
                    peak_pert_mean.append(fm[valid][idx_peak])
                    peak_pert_std.append(fs[valid][idx_peak])
                else:
                    peak_pert_mean.append(np.nan)
                    peak_pert_std.append(0.0)
                f0 = disp_fin0_mean[di]
                valid0 = np.isfinite(f0) & (f0 > 0)
                peak_unpert.append(np.nanmax(f0[valid0])
                                   if np.any(valid0) else np.nan)
            else:
                peak_pert_mean.append(np.nan)
                peak_pert_std.append(0.0)
                peak_unpert.append(np.nan)
        peak_pert_mean = np.array(peak_pert_mean)
        peak_pert_std = np.array(peak_pert_std)
        peak_unpert = np.array(peak_unpert)
        ax.errorbar(disp_um, peak_pert_mean, yerr=peak_pert_std,
                     fmt='.-', color=_PASTEL_BLUE, lw=2.0, capsize=3,
                     label='perturbed')
        ax.plot(disp_um, peak_unpert, 'k--o', markersize=3, lw=0.7, alpha=0.3,
                label='unperturbed')
        ax.set_xlabel('Displacement (um)')
        ax.set_ylabel('Peak finesse')
        ax.set_title('Peak finesse vs displacement')
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)

        # [1,0]: Perturbed mean finesse vs epsilon (linear, family) + mode phase
        ax = self.axes[1, 0]

        for di, delta in enumerate(disp_values):
            if di not in disp_fin_mean:
                continue
            eps_arr = disp_eps[di]
            fm = disp_fin_mean[di]
            # Trim per-displacement to valid range (F >= 1)
            i_lo, i_hi = self._valid_eps_range(eps_arr, fm)
            sv = slice(i_lo, i_hi)
            fm_plot = np.where(np.isinf(fm), np.nan, fm)
            ax.plot(eps_arr[sv], fm_plot[sv], '-',
                    color=colors[di], lw=2.0,
                    label=f'{delta*1e3:.1f} um')
        ax.set_xlabel('epsilon (um)')
        ax.set_ylabel('Finesse')
        ax.set_title('Perturbed mean (linear)')
        ax.legend(fontsize=5, title='offset', ncol=2, loc='upper left')
        ax.grid(True, alpha=0.3)

        # Right axis: mode phase (rad) from zero-displacement unperturbed eigenvalue
        if 0 in disp_phase0 and 0 in disp_eps:
            i0_lo, i0_hi = self._valid_eps_range(
                disp_eps[0], disp_fin_mean.get(0))
            sv0 = slice(i0_lo, i0_hi)
            ax2 = ax.twinx()
            ax2.plot(disp_eps[0][sv0], disp_phase0[0][sv0],
                     '-', color=_PASTEL_BLUE, lw=1.0, alpha=0.6)
            ax2.set_ylabel('Mode phase (rad)', color=_PASTEL_BLUE)
            ax2.tick_params(axis='y', colors=_PASTEL_BLUE)

        # Diagnostic log: beam parameters at peak finesse for each displacement
        self.log("\n--- Displacement scan diagnostics (at peak F) ---")
        self.log(f"  {'offset_um':>10s}  {'delta_S1_um':>11s}  "
                 f"{'w_S1_mm':>8s}  {'half_tr':>8s}  "
                 f"{'F_unpert':>9s}  {'F_pert':>9s}  "
                 f"{'eps_peak_um':>11s}")
        for di, delta in enumerate(disp_values):
            if di not in disp_fin_mean:
                continue
            res_ap0 = all_disp_results[di][0]
            ref_data = None
            for si in range(n_real):
                data = res_ap0.get(si, [])
                if data:
                    ref_data = data
                    break
            if ref_data is None:
                continue
            fm = disp_fin_mean[di]
            f0 = disp_fin0_mean[di]
            valid = np.isfinite(fm) & (fm > 0)
            if not np.any(valid):
                continue
            idx_peak = np.argmax(fm[valid])
            # Map back to the original index
            valid_indices = np.where(valid)[0]
            idx_orig = valid_indices[idx_peak]
            r = ref_data[idx_orig]
            w_s1 = r.get('w_S1', 0.0)
            d_s1 = r.get('delta_S1', 0.0)
            ht = r.get('half_trace', 0.0)
            f_unp = f0[idx_orig] if np.isfinite(f0[idx_orig]) else 0.0
            f_pert = fm[idx_orig]
            eps_pk = r['eps'] * 1e3
            self.log(f"  {delta*1e3:10.1f}  {d_s1*1e3:11.3f}  "
                     f"{w_s1:8.4f}  {ht:8.5f}  "
                     f"{f_unp:9.1f}  {f_pert:9.1f}  "
                     f"{eps_pk:11.2f}")
        self.log("---")

        # [1,1]: Beam profile with displaced trajectories
        self._plot_beam_waist_disp(self.axes[1, 1], info)

    def _plot_beam_waist_disp(self, ax, info):
        """Draw beam waist with displaced cavity axis trajectories."""
        z_arr = info.get('z_arr')
        w_arr = info.get('w_arr')
        elements = info.get('elements')
        disp_values = info.get('disp_values')
        geom_mid = info.get('geom_mid')

        if z_arr is None or w_arr is None:
            ax.text(0.5, 0.5, 'No beam data', ha='center', va='center',
                    transform=ax.transAxes)
            return

        # On-axis beam envelope
        ax.fill_between(z_arr, -w_arr, w_arr,
                         color=_PASTEL_BLUE_LIGHT, alpha=0.3)
        ax.plot(z_arr, w_arr, '-', color=_PASTEL_BLUE, lw=0.8)
        ax.plot(z_arr, -w_arr, '-', color=_PASTEL_BLUE, lw=0.8)

        # Draw elements
        max_w = np.max(w_arr) * 1.3
        ct_asph = info.get('ct_asph', catseye_fox_li.ct)
        for elem in elements:
            if elem['type'] == 'mirror':
                draw_mirror_on_axis(ax, elem['z'], max_w)
                ax.text(elem['z'], max_w * 1.05, elem['label'],
                        ha='center', va='bottom', fontsize=7)
            elif elem['type'] == 'asphere':
                if elem.get('flipped', False):
                    # Flipped: S2 on left, S1 on right
                    _asph1_neg = {p: -c for p, c in
                                  catseye_fox_li.asph1.items()}
                    draw_lens_on_axis(
                        ax, elem['z'], ct_asph,
                        -catseye_fox_li.R2, 0.0, {},
                        -catseye_fox_li.R1, catseye_fox_li.k1,
                        _asph1_neg,
                        catseye_fox_li.aperture_radius,
                        color=_PASTEL_BLUE_LIGHT)
                else:
                    draw_lens_on_axis(
                        ax, elem['z'], ct_asph,
                        catseye_fox_li.R1, catseye_fox_li.k1,
                        catseye_fox_li.asph1,
                        catseye_fox_li.R2, 0.0, {},
                        catseye_fox_li.aperture_radius,
                        color=_PASTEL_BLUE_LIGHT)
                ax.text(elem['z'] + ct_asph / 2,
                        max_w * 1.05, 'Asph',
                        ha='center', va='bottom', fontsize=7)
            elif elem['type'] == 'relay':
                relay = info.get('relay')
                if relay is not None:
                    ct_r = info.get('ct_relay', relay['ct'])
                    R2_r = relay['R2'] if np.isfinite(relay['R2']) else 1e30
                    draw_lens_on_axis(
                        ax, elem['z'], ct_r,
                        relay['R1'], relay.get('k1', 0.0),
                        relay.get('asph1', {}),
                        R2_r, relay.get('k2', 0.0),
                        relay.get('asph2', {}),
                        relay['clear_ap'] / 2.0,
                        color=_PASTEL_GREEN)
                    ax.text(elem['z'] + ct_r / 2,
                            max_w * 1.05, 'Relay',
                            ha='center', va='bottom', fontsize=7)
            elif elem['type'] == 'micro':
                draw_thin_lens_on_axis(
                    ax, elem['z'], elem['f'], max_w * 0.5,
                    color=_PASTEL_GOLD)
                ax.text(elem['z'], max_w * 1.05, 'Micro',
                        ha='center', va='bottom', fontsize=7)

        # Draw displaced trajectories for each displacement value
        use_tele = info.get('use_telescope', False)
        if (disp_values is not None and use_tele and geom_mid is not None):
            d_tele = info.get('d_tele')
            d_relay = info.get('d_relay')
            f_micro = info.get('f_micro')
            d_micro = info.get('d_micro')
            M_fwd_asph = info.get('M_fwd_asph')
            M_fwd_relay = info.get('M_fwd_relay')
            ct_r = info.get('ct_relay', 0)
            d1 = geom_mid['d1']

            n_disp = len(disp_values)
            cmap = plt.cm.Blues
            for di, delta in enumerate(disp_values):
                if abs(delta) < 1e-12:
                    continue
                color = cmap(0.3 + 0.5 * di / max(n_disp - 1, 1))

                # Compute displaced cavity axis
                delta_short = catseye_fox_li.compute_short_arm_delta_tele(
                    delta, f_micro, d_micro,
                    d_relay, M_fwd_relay, M_fwd_asph, d_tele)
                M_short = (catseye_fox_li._abcd_bwd(M_fwd_asph)
                           @ catseye_fox_li.mat_free(d_tele)
                           @ catseye_fox_li._abcd_bwd(M_fwd_relay)
                           @ catseye_fox_li.mat_free(d_relay)
                           @ catseye_fox_li._thin_lens_abcd(f_micro)
                           @ catseye_fox_li.mat_free(2.0 * d_micro)
                           @ catseye_fox_li._thin_lens_abcd(f_micro)
                           @ catseye_fox_li.mat_free(d_relay)
                           @ M_fwd_relay
                           @ catseye_fox_li.mat_free(d_tele)
                           @ M_fwd_asph)
                Delta_S1, theta_S1 = \
                    catseye_fox_li.compute_cavity_axis_displacement_tele(
                        delta_short, M_short, d1)

                # Propagate axis through elements
                axis = np.array([Delta_S1, theta_S1])
                z_axis = [0.0]
                y_axis = [Delta_S1 - theta_S1 * d1]  # at M1

                z_axis.append(d1)
                y_axis.append(Delta_S1)

                axis_out = M_fwd_asph @ axis
                z_axis.append(d1 + ct_asph)
                y_axis.append(axis_out[0])

                if d_tele is not None:
                    axis_relay = catseye_fox_li.mat_free(d_tele) @ axis_out
                    z_relay = d1 + ct_asph + d_tele
                    z_axis.append(z_relay)
                    y_axis.append(axis_relay[0])

                    if M_fwd_relay is not None:
                        axis_out_r = M_fwd_relay @ axis_relay
                        z_axis.append(z_relay + ct_r)
                        y_axis.append(axis_out_r[0])

                        if d_relay is not None:
                            axis_micro = (catseye_fox_li.mat_free(d_relay)
                                          @ axis_out_r)
                            z_micro = z_relay + ct_r + d_relay
                            z_axis.append(z_micro)
                            y_axis.append(axis_micro[0])

                            if f_micro and d_micro:
                                M_micro_abcd = \
                                    catseye_fox_li._thin_lens_abcd(f_micro)
                                axis_post = M_micro_abcd @ axis_micro
                                axis_M2 = (catseye_fox_li.mat_free(d_micro)
                                           @ axis_post)
                                z_axis.append(z_micro + d_micro)
                                y_axis.append(axis_M2[0])

                z_axis = np.array(z_axis)
                y_axis = np.array(y_axis)

                w_at_axis = np.interp(z_axis, z_arr, w_arr)
                ax.fill_between(z_axis, y_axis - w_at_axis,
                                y_axis + w_at_axis,
                                alpha=0.12, color=color)
                ax.plot(z_axis, y_axis, '--', color=color, lw=0.8,
                        label=f'{delta*1e3:.0f} um')

            ax.legend(fontsize=5, title='offset', ncol=2, loc='upper right')

        eps_mid = info.get('eps_mid', 0.0)
        ax.set_xlabel('z (mm)')
        ax.set_ylabel('Beam radius (mm)')
        ax.set_title(f'Beam profile (eps={eps_mid*1e3:.1f} um)')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-max_w * 1.2, max_w * 1.2)

    def _plot_coating_reflectance(self, ax, info):
        """Plot AR coating reflectance vs AOI for vector mode diagnostics."""
        stacks = _sw_hg2d_coating_tables
        if stacks is None:
            ax.text(0.5, 0.5, 'No coating loaded', ha='center', va='center',
                    transform=ax.transAxes, color='gray')
            return

        wl_nm = catseye_fox_li.wavelength * 1e6  # mm → nm
        aoi_deg = np.linspace(0, 55, 200)

        for surf_key, ls in [('S1', '-'), ('S2', '--')]:
            stack = stacks[surf_key]
            aoi, Rs, Rp = hg2d_modal.coating_stack_reflectance(
                stack, aoi_deg, wavelength_nm=wl_nm, direction='air_to_glass')
            method = stack.get('method', 'ALD')
            ax.semilogy(aoi, Rs * 100, ls, color=_PASTEL_BLUE, lw=1.2,
                        label=f'{surf_key} s-pol ({method})')
            ax.semilogy(aoi, Rp * 100, ls, color=_PASTEL_GREEN, lw=1.2,
                        label=f'{surf_key} p-pol ({method})')

        # Mark max AOI in the beam at r = w_S1
        geom = info.get('geom_mid') if info else None
        w_S1 = geom.get('w_S1') if geom else None
        if w_S1 is not None:
            try:
                # Estimate AOI at r = w_S1 using S1 sag derivative
                r = min(w_S1, catseye_fox_li.clear_ap / 2)
                sp = catseye_fox_li._sag_deriv(r, catseye_fox_li.curv1,
                                               catseye_fox_li.k1,
                                               catseye_fox_li.asph1)
                max_aoi = np.degrees(np.arctan(abs(sp)))
                ax.axvline(max_aoi, color=_PASTEL_GREEN, ls=':', lw=1,
                           label=f'beam edge ({max_aoi:.1f}°)')
            except Exception:
                pass

        ax.set_xlabel('AOI (degrees)')
        ax.set_ylabel('Reflectance (%)')
        ax.set_title(f'AR Coating Reflectance ({wl_nm:.0f} nm)')
        ax.legend(fontsize=5, loc='upper left')
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xlim(0, 55)

    def _plot_beam_waist(self, ax, info):
        """Draw beam waist w(z) with optical elements and displaced axis."""
        z_arr = info.get('z_arr')
        w_arr = info.get('w_arr')
        elements = info.get('elements')

        if z_arr is None or w_arr is None:
            ax.text(0.5, 0.5, 'No beam data', ha='center', va='center',
                    transform=ax.transAxes)
            return

        # Beam envelope
        ax.fill_between(z_arr, -w_arr, w_arr,
                         color=_PASTEL_BLUE_LIGHT, alpha=0.4)
        ax.plot(z_arr, w_arr, '-', color=_PASTEL_BLUE, lw=1, label='w(z)')
        ax.plot(z_arr, -w_arr, '-', color=_PASTEL_BLUE, lw=1)

        # Draw elements
        max_w = np.max(w_arr) * 1.3
        ct_asph = info.get('ct_asph', catseye_fox_li.ct)
        for elem in elements:
            if elem['type'] == 'mirror':
                draw_mirror_on_axis(ax, elem['z'], max_w)
                ax.text(elem['z'], max_w * 1.05, elem['label'],
                        ha='center', va='bottom', fontsize=7)
            elif elem['type'] == 'asphere':
                if elem.get('flipped', False):
                    # Flipped: S2 on left, S1 on right
                    _asph1_neg = {p: -c for p, c in
                                  catseye_fox_li.asph1.items()}
                    draw_lens_on_axis(
                        ax, elem['z'], ct_asph,
                        -catseye_fox_li.R2, 0.0, {},
                        -catseye_fox_li.R1, catseye_fox_li.k1,
                        _asph1_neg,
                        catseye_fox_li.aperture_radius,
                        color=_PASTEL_BLUE_LIGHT)
                else:
                    draw_lens_on_axis(
                        ax, elem['z'], ct_asph,
                        catseye_fox_li.R1, catseye_fox_li.k1,
                        catseye_fox_li.asph1,
                        catseye_fox_li.R2, 0.0, {},
                        catseye_fox_li.aperture_radius,
                        color=_PASTEL_BLUE_LIGHT)
                ax.text(elem['z'] + ct_asph / 2,
                        max_w * 1.05, 'Asph',
                        ha='center', va='bottom', fontsize=7)
            elif elem['type'] == 'relay':
                relay = info.get('relay')
                if relay is not None:
                    ct_r = info.get('ct_relay', relay['ct'])
                    R2_r = relay['R2'] if np.isfinite(relay['R2']) else 1e30
                    draw_lens_on_axis(
                        ax, elem['z'], ct_r,
                        relay['R1'], relay.get('k1', 0.0),
                        relay.get('asph1', {}),
                        R2_r, relay.get('k2', 0.0),
                        relay.get('asph2', {}),
                        relay['clear_ap'] / 2.0,
                        color=_PASTEL_GREEN)
                    ax.text(elem['z'] + ct_r / 2,
                            max_w * 1.05, 'Relay',
                            ha='center', va='bottom', fontsize=7)
            elif elem['type'] == 'micro':
                draw_thin_lens_on_axis(
                    ax, elem['z'], elem['f'], max_w * 0.5,
                    color=_PASTEL_GOLD)
                ax.text(elem['z'], max_w * 1.05, 'Micro',
                        ha='center', va='bottom', fontsize=7)

        # Draw displaced cavity axis if off-axis
        delta_S1 = info.get('delta_S1_mid', 0.0)
        geom_mid = info.get('geom_mid')
        use_tele = info.get('use_telescope', False)
        if abs(delta_S1) > 1e-10 and geom_mid is not None:
            theta_S1 = geom_mid.get('theta_S1', 0.0)
            d1 = geom_mid['d1']
            M_fwd_asph = info.get('M_fwd_asph')

            # Build axis trace through cavity
            z_axis = [0.0]
            y_axis = [delta_S1 - theta_S1 * d1]  # at M1

            # M1 -> S1
            z_axis.append(d1)
            y_axis.append(delta_S1)

            # Through asphere
            axis = np.array([delta_S1, theta_S1])
            axis_out = M_fwd_asph @ axis
            z_axis.append(d1 + ct_asph)
            y_axis.append(axis_out[0])

            if use_tele:
                d_tele = info.get('d_tele')
                d_relay = info.get('d_relay')
                f_micro = info.get('f_micro')
                d_micro = info.get('d_micro')
                M_fwd_relay = info.get('M_fwd_relay')
                ct_r = info.get('ct_relay', 0)

                if d_tele is not None:
                    axis_relay = catseye_fox_li.mat_free(d_tele) @ axis_out
                    z_relay = d1 + ct_asph + d_tele
                    z_axis.append(z_relay)
                    y_axis.append(axis_relay[0])

                    if M_fwd_relay is not None:
                        axis_out_r = M_fwd_relay @ axis_relay
                        z_axis.append(z_relay + ct_r)
                        y_axis.append(axis_out_r[0])

                        if d_relay is not None:
                            axis_micro = (catseye_fox_li.mat_free(d_relay)
                                          @ axis_out_r)
                            z_micro = z_relay + ct_r + d_relay
                            z_axis.append(z_micro)
                            y_axis.append(axis_micro[0])

                            if f_micro and d_micro:
                                M_micro = catseye_fox_li._thin_lens_abcd(
                                    f_micro)
                                axis_post = M_micro @ axis_micro
                                axis_M2 = (catseye_fox_li.mat_free(d_micro)
                                           @ axis_post)
                                z_axis.append(z_micro + d_micro)
                                y_axis.append(axis_M2[0])
            else:
                # Simple catseye: just propagate to M2
                d2 = geom_mid.get(
                    'd2', catseye_fox_li.BFD + geom_mid['eps'])
                axis_M2 = catseye_fox_li.mat_free(d2) @ axis_out
                z_axis.append(d1 + ct_asph + d2)
                y_axis.append(axis_M2[0])

            z_axis = np.array(z_axis)
            y_axis = np.array(y_axis)

            # Draw displaced beam envelope
            w_at_axis = np.interp(z_axis, z_arr, w_arr)
            ax.fill_between(z_axis, y_axis - w_at_axis,
                            y_axis + w_at_axis,
                            alpha=0.15, color=_PASTEL_GREEN)
            ax.plot(z_axis, y_axis, '--', color=_PASTEL_GREEN, lw=1.0,
                    label=f'axis ({delta_S1*1e3:.1f} um)')
            ax.legend(fontsize=5, loc='upper right')

        eps_mid = info.get('eps_mid', 0.0)
        ax.set_xlabel('z (mm)')
        ax.set_ylabel('Beam radius (mm)')
        ax.set_title(f'Beam profile (eps={eps_mid*1e3:.1f} um)')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-max_w * 1.2, max_w * 1.2)

    def _block_if_running(self):
        """Block lens/relay mutations while a sweep is running.

        set_lens()/relay loading rewrite ~30 catseye_fox_li module globals
        non-atomically while sweep worker threads read them, producing torn
        geometry and silently wrong finesse values for in-flight tasks.
        """
        if self.running:
            messagebox.showinfo(
                "Sweep running",
                "A sweep is currently running.  Lens changes are disabled "
                "until it finishes — changing the lens mid-sweep would "
                "corrupt the in-flight results.")
            return True
        return False

    def _load_lens(self):
        """Load a lens from a Zemax .zmx file."""
        if self._block_if_running():
            return
        from tkinter import filedialog, simpledialog
        path = filedialog.askopenfilename(
            title="Select Zemax file",
            filetypes=[("Zemax files", "*.zmx"), ("All files", "*.*")])
        if not path:
            return

        try:
            result = parse_zmx(path, wavelength_mm=catseye_fox_li.wavelength)
        except Exception as e:
            messagebox.showerror("Parse Error", f"Failed to parse {path}:\n{e}")
            return

        # Handle unknown glass
        n_glass = result['n_glass']
        if n_glass is None:
            n_str = simpledialog.askstring(
                "Unknown Glass",
                f"Glass '{result['glass_name']}' not in database.\n"
                f"Enter refractive index at "
                f"{catseye_fox_li.wavelength*1e6:.0f}nm:",
                parent=self.root)
            if n_str is None:
                return
            try:
                n_glass = float(n_str)
            except ValueError:
                messagebox.showerror("Error", f"Invalid index: {n_str}")
                return

        # Store parsed result for flip support
        result['n_glass'] = n_glass
        self._loaded_asphere = result
        self.flip_asphere.set(False)

        # Apply lens (and optional cell window).  The cell faces are flat
        # and never receive a coating — only S1/S2 of the lens do.
        cell_info = result.get('cell')
        cell_kw = None
        if cell_info and cell_info.get('n_glass'):
            cell_kw = {
                'thickness':   cell_info['thickness'],
                'n_glass':     cell_info['n_glass'],
                'glass_name':  cell_info['glass_name'],
                'air_gap_before': cell_info['air_gap_before'],
                'vacuum_after':   cell_info['vacuum_after'],
                'clear_ap':       cell_info.get('clear_ap', result['clear_ap']),
            }

        R2 = result['R2'] if np.isfinite(result['R2']) else 1e30
        catseye_fox_li.set_lens(
            R1_new=result['R1'],
            k1_new=result['k1'],
            asph1_new=result['asph1'],
            R2_new=R2,
            ct_new=result['ct'],
            clear_ap_new=result['clear_ap'],
            n_glass_new=n_glass,
            cell_new=cell_kw,
        )
        roundtrip_modal.reload_lens_params()
        reload_lens_params()

        # Update GUI
        self.params['aperture_diam'].set(f"{result['clear_ap']:.4f}")
        cell_suffix = ""
        if cell_kw is not None:
            cell_suffix = (f"  + cell t={cell_kw['thickness']:.2f}mm "
                           f"({cell_kw['glass_name']})")
        self.lens_info_var.set(
            f"{result['name']}: f={catseye_fox_li.f_eff:.2f}mm, "
            f"BFD={catseye_fox_li.BFD:.2f}mm, "
            f"n={n_glass:.4f}{cell_suffix}")
        self.log(f"Loaded lens: {result['name']}")
        self.log(f"  S1: R={result['R1']:.4f}mm, k={result['k1']:.4f}")
        R2_val = result['R2']
        self.log(f"  S2: R={'flat' if not np.isfinite(R2_val) else f'{R2_val:.4f}mm'}")
        self.log(f"  ct={result['ct']:.4f}mm, glass={result['glass_name']}")
        if cell_kw is not None:
            self.log(f"  Cell: t={cell_kw['thickness']:.4f}mm "
                     f"({cell_kw['glass_name']}, n={cell_kw['n_glass']:.4f})")
            self.log(f"        air gap (lens→cell) = "
                     f"{cell_kw['air_gap_before']:.3f}mm, "
                     f"vacuum (cell→focus) = "
                     f"{cell_kw['vacuum_after']:.3f}mm")
            self.log(f"        coating applied to lens S1/S2 only "
                     f"(cell assumed perfect AR)")
        self.log(f"  f={catseye_fox_li.f_eff:.4f}mm, "
                 f"BFD={catseye_fox_li.BFD:.4f}mm  "
                 f"(includes cell shift)" if cell_kw else
                 f"  f={catseye_fox_li.f_eff:.4f}mm, "
                 f"BFD={catseye_fox_li.BFD:.4f}mm")

        # Retune cavity defaults for the new asphere so we don't leave the
        # user with telescope distances and L_cavity that were sized for the
        # previous (probably much shorter-focal-length) lens.
        self._retune_cavity_defaults_for_current_asphere()

        self._draw_lens_diagram()
        self._lens_diagram_canvas.draw()

    def _retune_cavity_defaults_for_current_asphere(self):
        """Recompute d_tele / d_relay / L_cavity defaults using the currently
        loaded asphere and (if any) the currently loaded relay.  Without this,
        loading a new asphere into a cavity sized for the previous one is
        liable to produce 'No stable region found' errors at sweep time."""
        M_fwd_a = catseye_fox_li.M_fwd_lens
        BFD_a = catseye_fox_li.BFD            # cell-adjusted if a cell is loaded
        f_eff_a = catseye_fox_li.f_eff
        ct_a = catseye_fox_li.ct

        # Cat's-eye default: scale with the lens characteristics so the round
        # trip is well inside the stable region.  L=2·BFD+2·ct is empirically
        # robust for the lenses we've tested (both the original sub-mm singlet
        # and the 17 mm-focal-length Optimax).
        L_cat = max(2.0 * BFD_a + 2.0 * ct_a, 5.0 * ct_a)

        if self._hg2d_relay is not None:
            # Telescope mode: recompute d_tele / d_relay / centered L_cavity
            # using the new asphere ABCD with the existing relay.
            M_fwd_relay = self._hg2d_relay['M_fwd']
            f_relay = self._hg2d_relay['f_eff']
            FFD_relay = -M_fwd_relay[1, 1] / M_fwd_relay[1, 0]
            FFD_asph = -M_fwd_a[1, 1] / M_fwd_a[1, 0]
            new_d_tele  = FFD_asph + FFD_relay
            # 'BFD' for the relay was computed at load time and not modified by
            # the asphere swap; recompute from the relay's stored ABCD.
            new_d_relay = -M_fwd_relay[0, 0] / M_fwd_relay[1, 0]
            self.params['hg2d_d_tele'].set(f"{new_d_tele:.3f}")
            self.params['hg2d_d_relay'].set(f"{new_d_relay:.3f}")

            try:
                f_micro = self.get_param("hg2d_f_micro")
                d_micro = self.get_param("hg2d_d_micro")
            except Exception:
                f_micro = d_micro = None

            if f_micro and d_micro:
                M_bwd_a   = catseye_fox_li._abcd_bwd(M_fwd_a)
                M_micro   = catseye_fox_li._thin_lens_abcd(f_micro)
                M_tele_half = (catseye_fox_li.mat_free(d_micro) @ M_micro
                               @ catseye_fox_li.mat_free(new_d_relay)
                               @ M_fwd_relay
                               @ catseye_fox_li.mat_free(new_d_tele))
                M_tele_RT = (catseye_fox_li._abcd_bwd(M_tele_half)
                             @ M_tele_half)
                P = M_bwd_a @ M_fwd_a
                Q = M_bwd_a @ np.array([[0, 1], [0, 0]]) @ M_fwd_a
                t0 = np.trace(M_tele_RT @ P)
                t1 = np.trace(M_tele_RT @ Q)
                if abs(t1) > 1e-6:
                    d1_center = -t0 / (2.0 * t1)
                    self._hg2d_default_L_tele = d1_center + ct_a / 2.0
                else:
                    self._hg2d_default_L_tele = L_cat
            else:
                self._hg2d_default_L_tele = L_cat

            if self.hg2d_telescope_enabled.get():
                # Verify the recomputed telescope L is actually stable; if not,
                # try scaling f_micro up — the default micro lens is sized for
                # the previous (much shorter f) asphere and is usually too
                # short once you swap in a longer-focal-length one.  If no
                # f_micro in [f_asph .. 50·f_asph] makes the cavity stable,
                # fall back to cat's-eye.
                def _stable_at(fm_try, L_try):
                    return catseye_fox_li.hg2d_is_stable(
                        0.0, L_try,
                        M_fwd_relay=M_fwd_relay,
                        d_tele=new_d_tele, d_relay=new_d_relay,
                        f_micro=fm_try, d_micro=fm_try,  # cat's-eye: d=f
                        use_telescope=True,
                        eps_target=self.hg2d_eps_target.get())

                # Try the user's current micro first
                fm_choice = None
                if f_micro and d_micro and _stable_at(f_micro, self._hg2d_default_L_tele):
                    fm_choice = f_micro
                else:
                    # Scan: smallest stable f_micro between f_asph and 50·f_asph
                    for fm_try in np.linspace(max(5.0, f_eff_a),
                                              50.0 * f_eff_a, 60):
                        # Recompute centered L for this f_micro
                        M_micro_t = catseye_fox_li._thin_lens_abcd(fm_try)
                        M_tele_half_t = (catseye_fox_li.mat_free(fm_try)
                                         @ M_micro_t
                                         @ catseye_fox_li.mat_free(new_d_relay)
                                         @ M_fwd_relay
                                         @ catseye_fox_li.mat_free(new_d_tele))
                        M_tele_RT_t = (catseye_fox_li._abcd_bwd(M_tele_half_t)
                                       @ M_tele_half_t)
                        t0_t = np.trace(M_tele_RT_t @ P)
                        t1_t = np.trace(M_tele_RT_t @ Q)
                        L_try = (-t0_t / (2.0 * t1_t) + ct_a / 2.0
                                 if abs(t1_t) > 1e-6 else L_cat)
                        if _stable_at(fm_try, L_try):
                            fm_choice = fm_try
                            self._hg2d_default_L_tele = L_try
                            break

                if fm_choice is not None:
                    self.params['L_cavity'].set(
                        f"{self._hg2d_default_L_tele:.3f}")
                    if fm_choice != f_micro:
                        self.params['hg2d_f_micro'].set(f"{fm_choice:.3f}")
                        self.params['hg2d_d_micro'].set(f"{fm_choice:.3f}")
                        self.log(f"  auto-tuned f_micro/d_micro → "
                                 f"{fm_choice:.1f} mm so telescope mode is "
                                 f"stable")
                else:
                    # No f_micro made telescope stable — drop to cat's-eye.
                    self.hg2d_telescope_enabled.set(False)
                    self.params['L_cavity'].set(f"{L_cat:.3f}")
                    self.log("  telescope mode disabled (no f_micro in "
                             "[f_asph, 50·f_asph] gave stability with this "
                             "relay); using cat's-eye")
            else:
                self.params['L_cavity'].set(f"{L_cat:.3f}")
        else:
            # No relay loaded; force the simple cat's-eye default
            self.params['L_cavity'].set(f"{L_cat:.3f}")

        self.log(f"  retuned cavity defaults: "
                 f"L_cavity={self.params['L_cavity'].get()}mm  "
                 f"(f_asph={f_eff_a:.2f}mm, BFD={BFD_a:.2f}mm)")

    def _load_relay_lens(self):
        """Load a relay lens from a Zemax .zmx file."""
        if self._block_if_running():
            return
        from tkinter import filedialog, simpledialog
        path = filedialog.askopenfilename(
            title="Select Relay Lens Zemax file",
            filetypes=[("Zemax files", "*.zmx"), ("All files", "*.*")])
        if not path:
            return

        try:
            result = parse_zmx(path, wavelength_mm=catseye_fox_li.wavelength)
        except Exception as e:
            messagebox.showerror("Parse Error",
                                 f"Failed to parse relay lens {path}:\n{e}")
            return

        n_glass = result['n_glass']
        if n_glass is None:
            n_str = simpledialog.askstring(
                "Unknown Glass",
                f"Glass '{result['glass_name']}' not in database.\n"
                f"Enter refractive index at "
                f"{catseye_fox_li.wavelength*1e6:.0f}nm:",
                parent=self.root)
            if n_str is None:
                return
            try:
                n_glass = float(n_str)
            except ValueError:
                messagebox.showerror("Error", f"Invalid index: {n_str}")
                return

        # Store original parsed values for flip support
        result['n_glass'] = n_glass
        self._loaded_relay = result
        self.flip_relay.set(False)

        R2_relay = result['R2'] if np.isfinite(result['R2']) else 1e30
        M_fwd_relay = catseye_fox_li.thick_lens_abcd(
            n_glass, result['R1'], R2_relay, result['ct'])
        f_relay = -1.0 / M_fwd_relay[1, 0]

        self._hg2d_relay = {
            'M_fwd': M_fwd_relay,
            'n_glass': n_glass,
            'R1': result['R1'],
            'R2': R2_relay,
            'ct': result['ct'],
            'clear_ap': result['clear_ap'],
            'f_eff': f_relay,
            'name': result['name'],
            'zmx_path': path,
        }

        self._hg2d_relay_info_var.set(
            f"{result['name']}: f={f_relay:.2f}mm, "
            f"ap={result['clear_ap']:.1f}mm")

        # Update telescope defaults for new relay (flipped asphere: S1 faces relay)
        FFD_relay = -M_fwd_relay[1, 1] / M_fwd_relay[1, 0]
        FFD_asph = (-catseye_fox_li.M_fwd_lens[1, 1]
                    / catseye_fox_li.M_fwd_lens[1, 0])
        new_d_tele = FFD_asph + FFD_relay
        new_d_relay = result['BFD']
        self.params['hg2d_d_tele'].set(f"{new_d_tele:.2f}")
        self.params['hg2d_d_relay'].set(f"{new_d_relay:.2f}")

        # Recompute centered L_cavity (flipped asphere layout)
        # Round trip = M_tele_RT @ M_catseye(d1)
        # M_catseye(d1) = M_bwd_a @ mat_free(2*d1) @ M_fwd_a = P + 2*d1*Q
        f_micro = self.get_param("hg2d_f_micro")
        d_micro = self.get_param("hg2d_d_micro")
        M_fwd_a = catseye_fox_li.M_fwd_lens
        M_bwd_a = catseye_fox_li._abcd_bwd(M_fwd_a)
        M_micro = catseye_fox_li._thin_lens_abcd(f_micro)
        M_tele_half = (catseye_fox_li.mat_free(d_micro) @ M_micro
                       @ catseye_fox_li.mat_free(new_d_relay) @ M_fwd_relay
                       @ catseye_fox_li.mat_free(new_d_tele))
        M_tele_RT = (catseye_fox_li._abcd_bwd(M_tele_half)
                     @ M_tele_half)
        P = M_bwd_a @ M_fwd_a
        Q = M_bwd_a @ np.array([[0, 1], [0, 0]]) @ M_fwd_a
        t0 = np.trace(M_tele_RT @ P)
        t1 = np.trace(M_tele_RT @ Q)
        if abs(t1) > 1e-6:
            d1_center = -t0 / (2.0 * t1)
            self._hg2d_default_L_tele = d1_center + catseye_fox_li.ct / 2.0
        else:
            # Confocal reflector (C~0): stable at any L_cavity
            self._hg2d_default_L_tele = catseye_fox_li.BFD + catseye_fox_li.ct / 2.0
        if self.hg2d_telescope_enabled.get():
            self.params['L_cavity'].set(
                f"{self._hg2d_default_L_tele:.3f}")

        self.log(f"Loaded relay: {result['name']}, f={f_relay:.2f}mm")

    def _reload_relay_at_wavelength(self, wl_mm):
        """Re-parse the relay lens .zmx file at a new wavelength."""
        zmx_path = self._hg2d_relay.get('zmx_path')
        if not zmx_path:
            return
        try:
            result = parse_zmx(zmx_path, wavelength_mm=wl_mm)
        except Exception as e:
            self._log_safe(f"Warning: relay re-parse failed: {e}")
            return
        n_glass_r = result['n_glass']
        if n_glass_r is None:
            self._log_safe("Warning: relay glass unknown at new wavelength")
            return
        R2_r = result['R2'] if np.isfinite(result['R2']) else 1e30
        M_r = catseye_fox_li.thick_lens_abcd(n_glass_r, result['R1'],
                                              R2_r, result['ct'])
        f_relay = -1.0 / M_r[1, 0]
        self._hg2d_relay.update({
            'M_fwd': M_r,
            'n_glass': n_glass_r,
            'f_eff': f_relay,
        })
        # Update d_tele and d_relay defaults
        FFD_relay = -M_r[1, 1] / M_r[1, 0]
        FFD_asph = (-catseye_fox_li.M_fwd_lens[1, 1]
                    / catseye_fox_li.M_fwd_lens[1, 0])
        self.params['hg2d_d_tele'].set(f"{FFD_asph + FFD_relay:.2f}")
        self.params['hg2d_d_relay'].set(f"{result['BFD']:.2f}")
        self._log_safe(f"  Relay re-parsed at {wl_mm*1e6:.0f}nm: "
                       f"n={n_glass_r:.6f}, f={f_relay:.2f}mm")

    def _apply_asphere_flip(self):
        """Toggle asphere orientation (swap S1 <-> S2)."""
        if self._block_if_running():
            # Restore the checkbox to its pre-click state
            self.flip_asphere.set(not self.flip_asphere.get())
            return
        src = self._loaded_asphere
        if self.flip_asphere.get():
            # Flipped: old S2 becomes new S1, old S1 becomes new S2
            R1_use = -src['R2']
            k1_use = src.get('k2', 0.0)
            asph1_use = dict(src.get('asph2', {}))
            R2_use = -src['R1']
        else:
            # Normal orientation
            R1_use = src['R1']
            k1_use = src['k1']
            asph1_use = dict(src['asph1'])
            R2_use = src['R2']

        R2_safe = R2_use if np.isfinite(R2_use) else 1e30
        catseye_fox_li.set_lens(
            R1_new=R1_use, k1_new=k1_use, asph1_new=asph1_use,
            R2_new=R2_safe, ct_new=src['ct'],
            clear_ap_new=src['clear_ap'],
            n_glass_new=src.get('n_glass', catseye_fox_li.n_glass),
        )
        roundtrip_modal.reload_lens_params()
        reload_lens_params()

        orient = "flipped" if self.flip_asphere.get() else "normal"
        self.lens_info_var.set(
            f"{src.get('name', '?')} ({orient}): "
            f"f={catseye_fox_li.f_eff:.2f}mm, "
            f"BFD={catseye_fox_li.BFD:.2f}mm")
        R2_str = 'flat' if not np.isfinite(R2_use) else f'{R2_use:.4f}'
        self.log(f"Asphere {orient}: S1 R={R1_use:.4f}, S2 R={R2_str}")
        self._draw_lens_diagram()
        self._lens_diagram_canvas.draw()

    def _apply_relay_flip(self):
        """Toggle relay lens orientation (swap S1 <-> S2)."""
        if self._hg2d_relay is None or self._loaded_relay is None:
            return
        src = self._loaded_relay
        if self.flip_relay.get():
            R1_use = -src['R2']
            R2_use = -src['R1']
        else:
            R1_use = src['R1']
            R2_use = src['R2']

        R1_safe = R1_use if np.isfinite(R1_use) else 1e30
        R2_safe = R2_use if np.isfinite(R2_use) else 1e30
        n_glass = src['n_glass']
        M_fwd = catseye_fox_li.thick_lens_abcd(
            n_glass, R1_safe, R2_safe, src['ct'])
        f_relay = -1.0 / M_fwd[1, 0]

        self._hg2d_relay.update({
            'M_fwd': M_fwd,
            'R1': R1_safe,
            'R2': R2_safe,
            'f_eff': f_relay,
        })

        # Update telescope defaults
        FFD_relay = -M_fwd[1, 1] / M_fwd[1, 0]
        BFD_relay = -M_fwd[0, 0] / M_fwd[1, 0]
        FFD_asph = (-catseye_fox_li.M_fwd_lens[1, 1]
                    / catseye_fox_li.M_fwd_lens[1, 0])
        self.params['hg2d_d_tele'].set(f"{FFD_asph + FFD_relay:.2f}")
        self.params['hg2d_d_relay'].set(f"{BFD_relay:.2f}")

        orient = "flipped" if self.flip_relay.get() else "normal"
        self._hg2d_relay_info_var.set(
            f"{src.get('name', '?')} ({orient}): "
            f"f={f_relay:.2f}mm, ap={src['clear_ap']:.1f}mm")
        R2_str = 'flat' if not np.isfinite(R2_use) else f'{R2_use:.4f}'
        self.log(f"Relay {orient}: S1 R={R1_use:.4f}, S2 R={R2_str}")

    def _reset_lens(self):
        """Reset lens to default AFL12-18."""
        if self._block_if_running():
            return
        d = _DEFAULT_LENS
        self._loaded_asphere = dict(d)
        self.flip_asphere.set(False)

        catseye_fox_li.set_lens(
            R1_new=d['R1'], k1_new=d['k1'], asph1_new=d['asph1'],
            R2_new=d['R2'], ct_new=d['ct'], clear_ap_new=d['clear_ap'],
            n_glass_new=d['n_glass'],
        )
        roundtrip_modal.reload_lens_params()
        reload_lens_params()

        self.params['aperture_diam'].set(str(d['clear_ap']))
        self.lens_info_var.set(
            f"{d['name']}: f={catseye_fox_li.f_eff:.2f}mm, "
            f"BFD={catseye_fox_li.BFD:.2f}mm")
        self.log(f"Reset to default lens: {d['name']}")

    def save_plot(self):
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("All", "*.*")],
            initialfile="finesse_sweep.png")
        if path:
            self.fig.savefig(path, dpi=150, bbox_inches='tight')
            self.log(f"Saved: {path}")


def main():
    root = tk.Tk()
    root.geometry("1260x720")
    app = FinesseSweepGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
