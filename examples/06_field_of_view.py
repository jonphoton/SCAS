#!/usr/bin/env python3
"""Example 6 -- a field-of-view calculation: how far off axis the cavity
array still works, and what stops it.

In an array, different cells of the microlens sit at different transverse
positions, so the cavity axis is steered by displacing the lenslet relative
to the asphere. `delta_micro` is that displacement. The solver finds the
new cavity axis as the fixed point of the displaced round trip, which
offsets the beam on the asphere by `delta_S1` and makes it sample the lens
off-centre.

A field of view is only meaningful once you say what counts as failure, so
this computes three different edges and reports which one binds:

  1. STABILITY. Past some offset the round trip is no longer stable and
     there is no bounded mode at all. A hard wall, and nothing can be
     traded against it.
  2. FINESSE. The mode grows at the asphere as it is steered, so the array
     cell clips it harder. Set a threshold -- here, half the on-axis
     finesse -- and find where it is crossed.
  3. FOCAL QUALITY. The spot at M1 degrades from aberration. Measured as a
     Strehl ratio: the peak intensity of the actual eigenmode divided by
     the peak of an ideal Gaussian carrying the same power with the same
     paraxial waist. 0.8 is the conventional "diffraction limited" line.

The three do not agree, and which one you care about depends on what the
cavity is for. The script prints all three and converts the answer into
array cells, since one cell pitch of lenslet displacement is one step
across the array.

It also prints the convergence check, because the finesse off axis needs a
bigger basis than the on-axis number does -- the steered mode carries more
high-order content, and an under-resolved basis will report it as loss.

    python3 examples/06_field_of_view.py         # ~1.5 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

N_MAX = 18
PITCH_MM = 0.1506           # microlens pitch; one cell = one step
STREHL_LIMIT = 0.80
OFFSETS = np.linspace(0.0, 4.6, 32)
REF = 2.4           # mm, a reference offset well inside the wall


def strehl_at_M1(v, N_max, w_M1):
    """Peak of the real eigenmode / peak of the ideal Gaussian of width w.

    Both normalised to the same total power, so this isolates aberration
    from any change in the paraxial waist. 1.0 is diffraction limited.
    """
    I, ext = C.mode_intensity(v, N_max, w_M1, n_pts=240, half_width=6.0)
    dx = (2.0 * ext) / (I.shape[0] - 1)
    power = I.sum() * dx * dx
    return (I.max() / power) / (2.0 / (np.pi * w_M1 ** 2))


def scan(cfg, N_max, with_cell=True):
    rows = []
    for dm in OFFSETS:
        g = (C.geometry(cfg, delta_micro=dm) if with_cell else
             C.geometry(cfg, delta_micro=dm, ap_micro=0.0))
        if g is None:
            rows.append(None)
            continue
        loss, F, v, _ = C.solve_fundamental(g, N_max=N_max, mode='weyl')
        rows.append(dict(dm=dm, loss=loss, F=F, w_S1=g['w_S1'],
                         w_M1=g['w_M1'], dS1=g['delta_S1'],
                         ap=g['aperture_radius'],
                         strehl=strehl_at_M1(v, N_max, g['w_M1'])))
    return rows


def first_crossing(x, y, level, below=True):
    """Where y first crosses `level`, linearly interpolated. None if never."""
    for i in range(len(y) - 1):
        a, b = y[i], y[i + 1]
        if (below and a >= level > b) or (not below and a <= level < b):
            f = (level - a) / (b - a)
            return x[i] + f * (x[i + 1] - x[i])
    return None


def main():
    print("Example 6 -- field of view of the cavity array\n")
    cfg = C.config()

    # --- converge first, then trust the sweep ---------------------------
    print("  convergence check at two offsets (finesse needs more basis")
    print("  off axis than on):")
    print(f"    {'N_max':>6} {'F on axis':>11} {'F at 3 mm':>11} "
          f"{'Strehl 3 mm':>12}")
    for N in (12, 14, 18, 22):
        g0 = C.geometry(cfg)
        g3 = C.geometry(cfg, delta_micro=3.0)
        _, F0, _, _ = C.solve_fundamental(g0, N_max=N, mode='weyl')
        _, F3, v3, _ = C.solve_fundamental(g3, N_max=N, mode='weyl')
        print(f"    {N:6d} {F0:11.0f} {F3:11.0f} "
              f"{strehl_at_M1(v3, N, g3['w_M1']):12.4f}")
    print(f"    -> using N_max = {N_MAX}\n")

    # --- the sweep, with and without the array cell ---------------------
    cell = scan(cfg, N_MAX, with_cell=True)
    open_ = scan(cfg, N_MAX, with_cell=False)

    live = [r for r in cell if r is not None]
    dm = np.array([r['dm'] for r in live])
    F = np.array([r['F'] for r in live])
    S = np.array([r['strehl'] for r in live])
    wS1 = np.array([r['w_S1'] for r in live])
    wM1 = np.array([r['w_M1'] for r in live])
    dS1 = np.array([r['dS1'] for r in live])

    lo = [r for r in open_ if r is not None]
    dm_o = np.array([r['dm'] for r in lo])
    F_o = np.array([r['F'] for r in lo])
    S_o = np.array([r['strehl'] for r in lo])

    print(f"  sweep (array cell in place, a = {live[0]['ap']:.3f} mm "
          f"at S1)")
    print(f"    {'offset':>7} {'cells':>6} {'dS1':>8} {'w_S1':>7} "
          f"{'w_M1':>7} {'Strehl':>7} {'F':>9}")
    for r in live[::3]:
        print(f"    {r['dm']:6.2f}mm {r['dm']/PITCH_MM:6.1f} "
              f"{r['dS1']:8.4f} {r['w_S1']:7.4f} {r['w_M1']*1e3:7.4f} "
              f"{r['strehl']:7.4f} {r['F']:9.0f}")

    # --- the three edges ------------------------------------------------
    wall = None
    for i, r in enumerate(cell):
        if r is None:
            wall = OFFSETS[i]
            break
    if wall is None:
        wall = float('inf')
    F_half = first_crossing(dm, F, F[0] / 2.0)
    S_lim = first_crossing(dm, S, STREHL_LIMIT)

    print(f"\n  three definitions of the edge:")
    print(f"    stability wall            "
          f"{wall:6.2f} mm  ({wall/PITCH_MM:5.1f} cells)"
          if np.isfinite(wall) else
          f"    stability wall            beyond the scan")
    if F_half:
        print(f"    finesse halves            {F_half:6.2f} mm  "
              f"({F_half/PITCH_MM:5.1f} cells)   F = {F[0]/2:.0f}")
    else:
        print(f"    finesse halves            not within the scan")
    if S_lim:
        print(f"    Strehl drops below {STREHL_LIMIT:.1f}   {S_lim:6.2f} mm  "
              f"({S_lim/PITCH_MM:5.1f} cells)")
    else:
            print(f"    Strehl drops below {STREHL_LIMIT:.1f}   not within the "
              f"scan (min {S[F > 1e3].min():.3f} where a mode still exists)")

    binding = min([x for x in (wall, F_half, S_lim) if x is not None
                   and np.isfinite(x)])
    which = ('stability' if binding == wall else
             'finesse' if binding == F_half else 'focal quality')
    print(f"\n  BINDING LIMIT: {which}, at {binding:.2f} mm "
          f"= +-{binding/PITCH_MM:.0f} cells "
          f"({2*binding/PITCH_MM:.0f} across the field).")

    # compare the two aperture cases at the SAME offset, well inside the
    # wall -- comparing at the last scanned point would compare two
    # already-collapsed modes and mean nothing.
    i = int(np.argmin(np.abs(dm - REF)))
    j = int(np.argmin(np.abs(dm_o - REF)))
    print(f"\n  What limits it, read at a matched offset of {dm[i]:.2f} mm:")
    print(f"    with the array cell    F {F[0]:.0f} -> {F[i]:.0f}   "
          f"({F[0]/F[i]:.1f}x)")
    print(f"    cell removed           F {F_o[0]:.0f} -> {F_o[j]:.0f}   "
          f"({F_o[0]/F_o[j]:.2f}x)")
    print(f"    w at the asphere       {wS1[0]:.4f} -> {wS1[i]:.4f} mm   "
          f"({100*(wS1[i]/wS1[0]-1):.0f}% bigger)")
    print(f"    Strehl at M1           {S_o[0]:.4f} -> {S_o[j]:.4f}")
    print(f"\n  Take the cell away and the finesse is nearly flat out to "
          f"here, so the")
    print(f"  {F[0]/F[i]:.1f}x fall is the CELL, not the optics. And it is "
          f"not the cell clipping a")
    print(f"  bigger mode either -- the mode grows only "
          f"{100*(wS1[i]/wS1[0]-1):.0f}% at the asphere. What the cell "
          f"cuts is")
    print(f"  light that off-axis aberration scatters out of the "
          f"fundamental: coma")
    print(f"  costs nothing until an aperture collects the bill.")
    print(f"\n  Meanwhile the Strehl never falls below "
          f"{S_o[dm_o <= binding].min():.3f} inside the field, so the focus")
    print(f"  stays diffraction limited throughout. In THIS build the field "
          f"of view is")
    print(f"  set by the array cell, with the stability wall as the "
          f"backstop -- not by")
    print(f"  the focal quality of the lens.")
    print(f"\n  Note the trap: the paraxial waist at M1 SHRINKS off axis,")
    print(f"  {wM1[0]*1e3:.4f} -> {wM1.min()*1e3:.4f} um. Read on its own "
          f"it says the focus")
    print(f"  improves. Example 7 is about why that reading is wrong.")

    _plot(dm, F, S, wS1, wM1, dS1, dm_o, F_o, S_o, wall, F_half, S_lim,
          binding, which)


def _plot(dm, F, S, wS1, wM1, dS1, dm_o, F_o, S_o, wall, F_half, S_lim,
          binding, which):
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    def walls(ax):
        if np.isfinite(wall):
            ax.axvspan(wall, dm.max() + 0.5, color='0.88', zorder=0)
            ax.text(wall, ax.get_ylim()[1], ' unstable', fontsize=7,
                    color='0.4', va='top', rotation=90)
        ax.axvline(binding, color='#d98f7d', lw=1.6, ls='--',
                   label=f'FoV edge ({which})')

    ax = axes[0]
    ax.semilogy(dm, F, 'o-', color='#1f77b4', lw=1.7, ms=4,
                label='with the array cell')
    ax.semilogy(dm_o, F_o, 's--', color='#7dc98f', lw=1.5, ms=4,
                label='cell removed')
    if F_half:
        ax.axhline(F[0] / 2, color='0.5', lw=1, ls=':',
                   label='half the on-axis F')
    ax.set_xlim(0, dm.max() + 0.3)
    walls(ax)
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('Finesse')
    ax.set_title('Finesse off axis: mostly the cell clipping', fontsize=10)
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3, which='both')

    ax = axes[1]
    # A Strehl read off a mode the cavity can barely hold is meaningless --
    # near the wall the eigenmode is not a focus any more. Plot it only
    # where the finesse says there is still a mode worth measuring.
    ok = F > 1e3
    ok_o = F_o > 1e3
    ax.plot(dm[ok], S[ok], 'o-', color='#1f77b4', lw=1.7, ms=4,
            label='with the array cell')
    ax.plot(dm_o[ok_o], S_o[ok_o], 's--', color='#7dc98f', lw=1.5, ms=4,
            label='cell removed')
    if (~ok).any():
        ax.axvspan(dm[ok].max(), dm.max() + 0.5, color='0.94', zorder=0)
    ax.axhline(STREHL_LIMIT, color='0.5', lw=1.2, ls=':',
               label=f'diffraction limit {STREHL_LIMIT}')
    ax.set_ylim(min(0.78, S[ok].min() - 0.03), 1.03)
    ax.set_xlim(0, dm.max() + 0.3)
    walls(ax)
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('Strehl at M1')
    ax.set_title('Focal quality: still diffraction limited', fontsize=10)
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(dm, wS1, 'o-', color='#1f77b4', lw=1.7, ms=4,
            label='w at the asphere (mm)')
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('w_S1 (mm)', color='#1f77b4')
    ax.tick_params(axis='y', colors='#1f77b4')
    ax2 = ax.twinx()
    ax2.plot(dm, wM1 * 1e3, 's--', color='#d98f7d', lw=1.6, ms=4)
    ax2.set_ylabel('paraxial w_M1 (um)', color='#d98f7d')
    ax2.tick_params(axis='y', colors='#d98f7d')
    ax.set_xlim(0, dm.max() + 0.3)
    walls(ax)
    ax.set_title('The mode grows at the lens and the paraxial\n'
                 'waist shrinks at the focus — see example 7', fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.suptitle('Field of view: three edges, and the one that binds',
                 fontsize=12)
    fig.tight_layout()
    C.savefig(fig, '06_field_of_view.png')


if __name__ == '__main__':
    main()
