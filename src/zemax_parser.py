#!/usr/bin/env python3
"""
Zemax .zmx file parser for singlet lens prescriptions.

Reads a Zemax sequential lens file (.zmx), extracts the lens surfaces,
and returns parameters compatible with the cavity simulation.

Handles both UTF-16 (common for Zemax files) and ASCII/UTF-8 encoding.
"""

import numpy as np
import os


# ================================================================
# Glass database — Sellmeier coefficients
# n²(λ) = 1 + Σ Bᵢ λ² / (λ² - Cᵢ)
# λ in µm, Cᵢ in µm²
# ================================================================

GLASS_DB = {
    # Fused silica (Malitson 1965)
    'SILICA': {
        'B': [0.6961663, 0.4079426, 0.8974794],
        'C': [0.00467914826, 0.01351206324, 97.93400253],
    },
    'F_SILICA': None,       # alias
    'FUSEDSILICA': None,    # alias
    'SIO2': None,           # alias

    # Schott N-BK7
    'N-BK7': {
        'B': [1.03961212, 0.231792344, 1.01046945],
        'C': [0.00600069867, 0.0200179144, 103.560653],
    },
    'BK7': None,            # alias

    # Schott N-SF11
    'N-SF11': {
        'B': [1.73759695, 0.313747346, 1.89878101],
        'C': [0.01318870700, 0.0623068142, 155.236290],
    },

    # Schott N-LAK22
    'N-LAK22': {
        'B': [1.14229781, 0.535138441, 1.04088385],
        'C': [0.00585778594, 0.0198546147, 100.834017],
    },

    # CDGM D-ZK3 / D-ZK3M (nd=1.589, Vd=61.2)
    'D-ZK3': {
        'B': [1.35512170, 0.13432527, 1.03351937],
        'C': [0.00709925459, 0.02396925270, 100.8556590],
    },
    'D-ZK3M': None,        # alias (mounted version)

    # OHARA S-LAH66
    'S-LAH66': {
        'B': [1.77931763, 0.338149866, 2.08734474],
        'C': [0.01337141820, 0.0614890634, 174.017590],
    },

    # Schott N-SF6
    'N-SF6': {
        'B': [1.72448482, 0.390104889, 1.04572858],
        'C': [0.01348719470, 0.0569318095, 118.557185],
    },

    # Schott N-SF5
    'N-SF5': {
        'B': [1.52481889, 0.187085527, 1.42729015],
        'C': [0.01125475600, 0.0588995392, 129.141675],
    },

    # CDGM H-ZF7LA
    'H-ZF7LA': {
        'B': [1.87543831, 0.37375749, 1.76073907],
        'C': [0.01205969000, 0.05298260000, 161.80590000],
    },

    # Schott N-BK10
    'N-BK10': {
        'B': [1.15862252, 0.153696978, 0.785054008],
        'C': [0.00649190720, 0.0236178580, 80.3937738],
    },
}

# Resolve aliases
_ALIASES = {k: k for k, v in GLASS_DB.items() if v is not None}
_ALIASES['F_SILICA'] = 'SILICA'
_ALIASES['FUSEDSILICA'] = 'SILICA'
_ALIASES['SIO2'] = 'SILICA'
_ALIASES['BK7'] = 'N-BK7'
_ALIASES['D-ZK3M'] = 'D-ZK3'


def sellmeier_n(wavelength_um, B, C):
    """Compute refractive index from Sellmeier coefficients.

    Parameters:
        wavelength_um: wavelength in micrometers
        B: list of B coefficients [B1, B2, B3]
        C: list of C coefficients [C1, C2, C3] in µm²
    """
    lam2 = wavelength_um**2
    n2 = 1.0
    for bi, ci in zip(B, C):
        n2 += bi * lam2 / (lam2 - ci)
    return np.sqrt(n2)


def glass_index(glass_name, wavelength_mm):
    """Look up refractive index for a glass at a given wavelength.

    Parameters:
        glass_name: glass catalog name (e.g. 'N-BK7', 'D-ZK3M')
        wavelength_mm: wavelength in mm

    Returns:
        n: refractive index, or None if glass not found
    """
    name_upper = glass_name.strip().upper()
    resolved = _ALIASES.get(name_upper)
    if resolved is None:
        return None
    entry = GLASS_DB.get(resolved)
    if entry is None:
        return None
    wavelength_um = wavelength_mm * 1e3  # mm -> µm
    return sellmeier_n(wavelength_um, entry['B'], entry['C'])


# ================================================================
# .zmx file parser
# ================================================================

def _read_zmx_lines(filepath):
    """Read a .zmx file, handling UTF-16 and ASCII encodings.

    Returns list of stripped text lines.
    """
    raw = open(filepath, 'rb').read()

    # Check for UTF-16 BOM
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode('utf-16')
    else:
        # Check if file looks like UTF-16LE without BOM
        # (null bytes interleaved with ASCII)
        if len(raw) > 4 and raw[1:2] == b'\x00' and raw[3:4] == b'\x00':
            text = raw.decode('utf-16-le', errors='replace')
        else:
            text = raw.decode('utf-8', errors='replace')

    return text.splitlines()


def parse_zmx(filepath, wavelength_mm=780e-6):
    """Parse a Zemax .zmx file and return lens parameters.

    Supports singlet lenses (one glass region = two surfaces).
    Handles EVENASPH and STANDARD surface types.

    Parameters:
        filepath: path to .zmx file
        wavelength_mm: operating wavelength in mm (for glass index calculation)

    Returns:
        dict with:
            'name': lens name
            'R1': radius of curvature of S1 (mm), inf for flat
            'k1': conic constant of S1
            'asph1': {power: coeff} dict for S1
            'R2': radius of curvature of S2 (mm), inf for flat
            'k2': conic constant of S2
            'asph2': {power: coeff} dict for S2
            'ct': center thickness (mm)
            'clear_ap': clear aperture diameter (mm)
            'glass_name': glass catalog name
            'n_glass': refractive index (or None if unknown glass)
            'f_eff': effective focal length (mm)
            'BFD': back focal distance (mm)
            'wavelengths': list of wavelengths from file (µm, Zemax convention)
            'surfaces': list of all parsed surface dicts (for inspection)

    Raises:
        ValueError if no lens surfaces found or file unreadable.
    """
    lines = _read_zmx_lines(filepath)

    # Parse all surfaces
    surfaces = {}
    current_surf = None
    name = os.path.splitext(os.path.basename(filepath))[0]
    wavelengths = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        tokens = line.split()
        if not tokens:
            continue

        cmd = tokens[0].upper()

        if cmd == 'NAME' and len(tokens) > 1:
            name = ' '.join(tokens[1:])

        elif cmd == 'WAVM' and len(tokens) >= 3:
            try:
                wl = float(tokens[2])
                if wl > 0:
                    wavelengths.append(wl)
            except ValueError:
                pass

        elif cmd == 'SURF':
            try:
                current_surf = int(tokens[1])
                surfaces[current_surf] = {
                    'type': 'STANDARD',
                    'curv': 0.0,
                    'coni': 0.0,
                    'parms': {},
                    'disz': 0.0,
                    'glass': None,
                    'diam': 0.0,
                    'comm': '',
                }
            except (ValueError, IndexError):
                current_surf = None

        elif current_surf is not None:
            surf = surfaces[current_surf]

            if cmd == 'TYPE' and len(tokens) > 1:
                surf['type'] = tokens[1].upper()

            elif cmd == 'CURV' and len(tokens) > 1:
                try:
                    surf['curv'] = float(tokens[1])
                except ValueError:
                    pass

            elif cmd == 'CONI' and len(tokens) > 1:
                try:
                    surf['coni'] = float(tokens[1])
                except ValueError:
                    pass

            elif cmd == 'PARM' and len(tokens) > 2:
                try:
                    parm_num = int(tokens[1])
                    parm_val = float(tokens[2])
                    surf['parms'][parm_num] = parm_val
                except ValueError:
                    pass

            elif cmd == 'DISZ' and len(tokens) > 1:
                try:
                    if tokens[1].upper() == 'INFINITY':
                        surf['disz'] = float('inf')
                    else:
                        surf['disz'] = float(tokens[1])
                except ValueError:
                    pass

            elif cmd == 'GLAS' and len(tokens) > 1:
                surf['glass'] = tokens[1]

            elif cmd == 'DIAM' and len(tokens) > 1:
                try:
                    surf['diam'] = float(tokens[1])
                except ValueError:
                    pass

            elif cmd == 'COMM' and len(tokens) > 1:
                surf['comm'] = ' '.join(tokens[1:])

    # Find lens surfaces: first surface with GLAS defined is S1
    s1_idx = None
    for idx in sorted(surfaces.keys()):
        if surfaces[idx]['glass'] is not None:
            s1_idx = idx
            break

    if s1_idx is None:
        raise ValueError(f"No glass surface found in {filepath}")

    s2_idx = s1_idx + 1
    if s2_idx not in surfaces:
        raise ValueError(f"Surface {s2_idx} (S2) not found after glass surface {s1_idx}")

    s1 = surfaces[s1_idx]
    s2 = surfaces[s2_idx]

    # Use COMM from S1 as name if available
    if s1['comm']:
        name = s1['comm']

    # Extract S1 parameters
    curv1 = s1['curv']
    R1 = 1.0 / curv1 if abs(curv1) > 1e-15 else float('inf')
    k1 = s1['coni']

    # Asphere coefficients for S1: PARM n → coefficient of r^(2n)
    asph1 = {}
    if s1['type'] == 'EVENASPH':
        for parm_num, parm_val in s1['parms'].items():
            if abs(parm_val) > 0:
                power = 2 * parm_num
                if power >= 4:  # skip r² term (PARM 1) in the asph dict
                    asph1[power] = parm_val
                elif power == 2 and abs(parm_val) > 1e-15:
                    # r² term — add to asphere dict if nonzero
                    asph1[2] = parm_val

    # Extract S2 parameters
    curv2_val = s2['curv']
    R2 = 1.0 / curv2_val if abs(curv2_val) > 1e-15 else float('inf')
    k2 = s2['coni']

    asph2 = {}
    if s2['type'] == 'EVENASPH':
        for parm_num, parm_val in s2['parms'].items():
            if abs(parm_val) > 0:
                power = 2 * parm_num
                if power >= 4:
                    asph2[power] = parm_val
                elif power == 2 and abs(parm_val) > 1e-15:
                    asph2[2] = parm_val

    # Center thickness = DISZ of S1
    ct = s1['disz']
    if ct == float('inf') or ct <= 0:
        raise ValueError(f"Invalid center thickness: {ct}")

    # Clear aperture (diameter) = 2 * semi-diameter of S1
    clear_ap = 2.0 * s1['diam'] if s1['diam'] > 0 else 0.0

    # Glass
    glass_name = s1['glass'] if s1['glass'] else 'UNKNOWN'
    n_glass = glass_index(glass_name, wavelength_mm)

    # Compute ABCD matrix, focal length, BFD
    f_eff = None
    bfd = None
    if n_glass is not None:
        from catseye_fox_li import mat_free, mat_refr

        def _thick_lens_abcd(n, r1, r2, thickness):
            R1_val = r1 if np.isfinite(r1) else 1e30
            R2_val = r2 if np.isfinite(r2) else 1e30
            M_in = mat_refr(1.0, n, R1_val)
            M_prop = mat_free(thickness)
            M_out = mat_refr(n, 1.0, R2_val)
            return M_out @ M_prop @ M_in

        # Use actual R values for ABCD (handle sign convention)
        R2_for_abcd = R2 if np.isfinite(R2) else 1e30
        M = _thick_lens_abcd(n_glass, R1, R2_for_abcd, ct)
        if abs(M[1, 0]) > 1e-15:
            f_eff = -1.0 / M[1, 0]
            bfd = -M[0, 0] / M[1, 0]

    # ---- Optional trailing window (cell) ----
    # Look for another glass region AFTER the lens.  The cell is required to
    # be two flat surfaces with a single glass region between them; the air
    # gap from the lens output to the cell's front face is the DISZ of S2.
    cell = None
    sorted_idx = sorted(surfaces.keys())
    for idx in sorted_idx:
        if idx <= s2_idx:
            continue
        if surfaces[idx]['glass'] is None:
            continue
        cs1 = surfaces[idx]
        cs2_idx = idx + 1
        if cs2_idx not in surfaces:
            break
        cs2 = surfaces[cs2_idx]
        # Must be two flat surfaces (CURV=0)
        if abs(cs1['curv']) > 1e-12 or abs(cs2['curv']) > 1e-12:
            break
        cell_glass_name = cs1['glass']
        cell_n = glass_index(cell_glass_name, wavelength_mm)
        # air_gap_before = DISZ of the surface JUST before the cell glass (s2 or further)
        # In a simple "lens + cell" file we collapse any flat air surfaces between
        # lens S2 and the cell front into a single distance.
        air_gap_before = 0.0
        for k in range(s2_idx, idx):
            if surfaces[k]['disz'] not in (float('inf'),):
                air_gap_before += surfaces[k]['disz']
        cell = {
            'thickness': cs1['disz'],
            'glass_name': cell_glass_name,
            'n_glass': cell_n,
            'air_gap_before': air_gap_before,
            'vacuum_after': cs2['disz'],
            'clear_ap': 2.0 * cs1['diam'] if cs1['diam'] > 0 else 0.0,
            's1_idx': idx,
            's2_idx': cs2_idx,
        }
        break

    # De-duplicate wavelengths
    wl_unique = sorted(set(w for w in wavelengths if w > 0))

    return {
        'name': name,
        'R1': R1,
        'k1': k1,
        'asph1': asph1,
        'R2': R2,
        'k2': k2,
        'asph2': asph2,
        'ct': ct,
        'clear_ap': clear_ap,
        'glass_name': glass_name,
        'n_glass': n_glass,
        'f_eff': f_eff,
        'BFD': bfd,
        'cell': cell,
        'wavelengths': wl_unique,
        'surfaces': surfaces,
    }


# ================================================================
# CLI for testing
# ================================================================
if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python zemax_parser.py <file.zmx> [wavelength_nm]")
        sys.exit(1)

    path = sys.argv[1]
    wl_nm = float(sys.argv[2]) if len(sys.argv) > 2 else 780.0
    wl_mm = wl_nm * 1e-6

    result = parse_zmx(path, wavelength_mm=wl_mm)

    print(f"Lens: {result['name']}")
    print(f"  S1: R = {result['R1']:.4f} mm, k = {result['k1']:.6f}")
    if result['asph1']:
        for power, coeff in sorted(result['asph1'].items()):
            print(f"      A{power} = {coeff:+.6e}")
    else:
        print(f"      (no asphere coefficients)")
    R2_str = f"{result['R2']:.4f}" if np.isfinite(result['R2']) else "flat"
    print(f"  S2: R = {R2_str} mm, k = {result['k2']:.6f}")
    if result['asph2']:
        for power, coeff in sorted(result['asph2'].items()):
            print(f"      A{power} = {coeff:+.6e}")
    print(f"  ct = {result['ct']:.4f} mm")
    print(f"  Clear aperture = {result['clear_ap']:.4f} mm (diameter)")
    print(f"  Glass: {result['glass_name']}")
    if result['n_glass'] is not None:
        print(f"  n({wl_nm:.0f}nm) = {result['n_glass']:.6f}")
    else:
        print(f"  n = UNKNOWN (glass '{result['glass_name']}' not in database)")
    if result['f_eff'] is not None:
        print(f"  f_eff = {result['f_eff']:.4f} mm")
        print(f"  BFD = {result['BFD']:.4f} mm")
    if result.get('cell'):
        c = result['cell']
        n_str = f"{c['n_glass']:.4f}" if c['n_glass'] else "?"
        print(f"  Cell: t = {c['thickness']:.4f} mm, glass = {c['glass_name']} "
              f"(n={n_str})")
        print(f"        air gap before = {c['air_gap_before']:.4f} mm, "
              f"vacuum after = {c['vacuum_after']:.4f} mm")
    if result['wavelengths']:
        print(f"  File wavelengths: {[f'{w*1e3:.0f}nm' for w in result['wavelengths'][:3]]}")
