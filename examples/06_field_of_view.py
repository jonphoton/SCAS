#!/usr/bin/env python3
"""Example 6 -- a field-of-view calculation: how far off axis this cavity
array still works, and which of three different failures arrives first.

In an array, different cells of the microlens sit at different transverse
positions, so the cavity axis is steered by displacing the lenslet.
`delta_micro` is that displacement; the solver finds the new cavity axis as
the fixed point of the displaced round trip, which tilts the beam at the
asphere by `theta_S1` and makes it sample the lens off axis.

"Field of view" means nothing until you say what counts as failure, so this
computes three edges and reports which binds:

  1. STABILITY. Past some offset the round trip is unstable and there is no
     bounded mode at all. A hard wall; nothing trades against it.
  2. FINESSE. The mode grows at the asphere as it is steered and the array
     cell clips it harder. Threshold: half the on-axis finesse.
  3. FOCAL QUALITY. The spot at the small-waist plane degrades from coma.
     Threshold: Strehl 0.8, the conventional diffraction-limited line.

They do not agree, and the order matters: for this build the FOCUS fails
first. Not by a landslide over the finesse criterion -- 0.91 mm against
1.02 mm -- but decisively over the stability wall at 4.45 mm, which is the
number you would quote if you only asked "does it still resonate". That is
a factor of five on the usable field.

ON MEASURING (3) PROPERLY. The focal quality here is NOT read off the modal
solver. Its exact catseye operator collapses asphere -> M1 -> asphere into
one object, and since that arm is what inverts the beam (round-trip
A = -1), the odd aberration is already cancelled inside it -- so the mode
it reports at M1 looks clean no matter how comatic the real focus is. The
Strehl below is computed by Fourier optics from the ray-traced single-pass
pupil instead, with no modal basis in it. Example 7 is entirely about that
distinction and shows the comatic spot.

    python3 examples/06_field_of_view.py         # ~2 min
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
REF = 2.4                   # mm, a reference offset well inside the wall


def scan(cfg, N_max, with_cell=True):
    rows = []
    for d in OFFSETS:
        g = (C.geometry(cfg, delta_micro=d) if with_cell else
             C.geometry(cfg, delta_micro=d, ap_micro=0.0))
        if g is None:
            rows.append(None)
            continue
        loss, F, v, _ = C.solve_fundamental(g, N_max=N_max, mode='weyl')
        p = C.atom_plane_psf(g['theta_S1'], g['w_S1'], g['d_short'])
        rows.append(dict(dm=d, loss=loss, F=F, w_S1=g['w_S1'],
                         w_M1=g['w_M1'], th=g['theta_S1'],
                         ap=g['aperture_radius'], strehl=p['strehl'],
                         wfe=p['wfe']))
    return rows


def first_crossing(x, y, level):
    """Where y first falls through `level`, linearly interpolated."""
    for i in range(len(y) - 1):
        if y[i] >= level > y[i + 1]:
            f = (level - y[i]) / (y[i + 1] - y[i])
            return x[i] + f * (x[i + 1] - x[i])
    return None


def main():
    print("Example 6 -- field of view of the cavity array\n")
    cfg = C.config()

    print("  convergence check (the finesse needs more basis off axis than")
    print("  on; the Strehl is a ray-trace quantity and does not depend on")
    print("  N_max at all):")
    def _compute():
        ladder = []
        for N in (12, 14, 18, 22):
            f0 = C.solve_fundamental(C.geometry(cfg), N_max=N,
                                     mode='weyl')[1]
            f3 = C.solve_fundamental(C.geometry(cfg, delta_micro=3.0),
                                     N_max=N, mode='weyl')[1]
            ladder.append((N, f0, f3))
        return dict(ladder=ladder,
                    cell=scan(cfg, N_MAX, with_cell=True),
                    open_=scan(cfg, N_MAX, with_cell=False))

    data = C.cached('06_field_of_view', _compute)
    print(f"    {'N_max':>6} {'F on axis':>11} {'F at 3 mm':>11}")
    for N, f0, f3 in data['ladder']:
        print(f"    {N:6d} {f0:11.0f} {f3:11.0f}")
    print(f"    -> using N_max = {N_MAX}\n")

    cell, open_ = data['cell'], data['open_']

    live = [r for r in cell if r is not None]
    dm = np.array([r['dm'] for r in live])
    F = np.array([r['F'] for r in live])
    S = np.array([r['strehl'] for r in live])
    wS1 = np.array([r['w_S1'] for r in live])
    wM1 = np.array([r['w_M1'] for r in live])
    th = np.array([r['th'] for r in live])

    lo = [r for r in open_ if r is not None]
    dm_o = np.array([r['dm'] for r in lo])
    F_o = np.array([r['F'] for r in lo])

    print(f"  sweep (array cell in place, a = {live[0]['ap']:.3f} mm at S1)")
    print(f"    {'offset':>7} {'cells':>6} {'tilt':>9} {'w_S1':>7} "
          f"{'Strehl':>7} {'F':>9}")
    for r in live[::3]:
        print(f"    {r['dm']:6.2f}mm {r['dm']/PITCH_MM:6.1f} "
              f"{r['th']*1e3:7.2f}mr {r['w_S1']:7.4f} {r['strehl']:7.4f} "
              f"{r['F']:9.0f}")

    wall = next((OFFSETS[i] for i, r in enumerate(cell) if r is None),
                float('inf'))
    F_half = first_crossing(dm, F, F[0] / 2.0)
    S_lim = first_crossing(dm, S, STREHL_LIMIT)

    print(f"\n  three definitions of the edge:")
    edges = []
    if np.isfinite(wall):
        print(f"    stability wall           {wall:6.2f} mm  "
              f"({wall/PITCH_MM:5.1f} cells)")
        edges.append((wall, 'stability'))
    if F_half:
        print(f"    finesse halves           {F_half:6.2f} mm  "
              f"({F_half/PITCH_MM:5.1f} cells)   F = {F[0]/2:.0f}")
        edges.append((F_half, 'finesse'))
    if S_lim:
        print(f"    Strehl through {STREHL_LIMIT:.1f}      {S_lim:6.2f} mm  "
              f"({S_lim/PITCH_MM:5.1f} cells)")
        edges.append((S_lim, 'focal quality'))

    binding, which = min(edges)
    print(f"\n  BINDING LIMIT: {which}, at {binding:.2f} mm "
          f"= +-{binding/PITCH_MM:.0f} cells "
          f"({2*binding/PITCH_MM:.0f} across the field).")

    i = int(np.argmin(np.abs(dm - REF)))
    j = int(np.argmin(np.abs(dm_o - REF)))
    print(f"\n  What each limit is made of, at a matched {dm[i]:.2f} mm:")
    print(f"    with the array cell    F {F[0]:.0f} -> {F[i]:.0f}   "
          f"({F[0]/F[i]:.1f}x)")
    print(f"    cell removed           F {F_o[0]:.0f} -> {F_o[j]:.0f}   "
          f"({F_o[0]/F_o[j]:.2f}x)")
    print(f"    w at the asphere       {wS1[0]:.4f} -> {wS1[i]:.4f} mm   "
          f"({100*(wS1[i]/wS1[0]-1):.0f}% bigger)")
    print(f"    Strehl at the focus    {S[0]:.4f} -> {S[i]:.4f}")
    print(f"\n  The finesse loss is the CELL: take the cell away and it is")
    print(f"  nearly flat out to here. And it is not the cell clipping a")
    print(f"  bigger mode either -- the mode grows only "
          f"{100*(wS1[i]/wS1[0]-1):.0f}% at the asphere. The")
    print(f"  cell is cutting light that off-axis aberration scatters out")
    print(f"  of the fundamental.")
    print(f"\n  But the focus has already gone by then. It crosses "
          f"{STREHL_LIMIT:.1f} at")
    print(f"  {S_lim:.2f} mm, {F_half/S_lim:.1f}x earlier than the finesse "
          f"criterion and {wall/S_lim:.1f}x earlier")
    print(f"  than the wall, and by {dm[i]:.1f} mm it is down to "
          f"{S[i]:.2f}. So for this build the")
    print(f"  field of view is set by COMA AT THE FOCUS, and the cavity is")
    print(f"  still resonating happily while the spot is ruined.")
    print(f"\n  Note the trap: the paraxial waist at M1 SHRINKS off axis,")
    print(f"  {wM1[0]*1e3:.4f} -> {wM1.min()*1e3:.4f} um. Read alone it says "
          f"the focus improves.")

    um_per_mm = C.atom_plane_scale(cfg)
    print(f"\n  (one mm of lenslet offset moves the focus "
          f"{um_per_mm:.2f} um at the atom plane; one {PITCH_MM*1e3:.1f} um"
          f" cell steps it {um_per_mm*PITCH_MM:.2f} um)")
    _plot(dm, F, S, wS1, wM1, th, dm_o, F_o, wall, F_half, S_lim,
          binding, which, um_per_mm)


def _plot(dm, F, S, wS1, wM1, th, dm_o, F_o, wall, F_half, S_lim,
          binding, which, um_per_mm):
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.2))

    def walls(ax):
        if np.isfinite(wall):
            ax.axvspan(wall, dm.max() + 0.5, color='0.88', zorder=0)
        ax.axvline(binding, color='#c0392b', lw=1.8, ls='--',
                   label=f'FoV edge: {which}')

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
    ax.set_title('Finesse: the cell clips')
    C.add_atom_axis(ax, um_per_mm)
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3, which='both')

    ax = axes[1]
    ax.plot(dm, S, 'D-', color='#c0392b', lw=2.2, ms=6,
            label='Strehl at the focus (ray trace)')
    ax.axhline(STREHL_LIMIT, color='0.4', lw=1.2, ls=':',
               label=f'diffraction limit {STREHL_LIMIT}')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, dm.max() + 0.3)
    walls(ax)
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('Strehl at the focus')
    ax.set_title('Focal quality: this binds')
    C.add_atom_axis(ax, um_per_mm)
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(dm, wS1, 'o-', color='#1f77b4', lw=1.7, ms=4)
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('w_S1 (mm)', color='#1f77b4')
    ax.tick_params(axis='y', colors='#1f77b4')
    ax2 = ax.twinx()
    ax2.plot(dm, wM1 * 1e3, 's--', color='#7dc98f', lw=1.6, ms=4)
    ax2.set_ylabel('paraxial w_M1 (um)', color='#7dc98f')
    ax2.tick_params(axis='y', colors='#7dc98f')
    ax.set_xlim(0, dm.max() + 0.3)
    walls(ax)
    ax.set_title('Mode grows at the lens,\n'
                 'waist shrinks at the focus')
    C.add_atom_axis(ax, um_per_mm)
    ax.grid(True, alpha=0.3)

    fig.suptitle('Field of view: three edges, and the one that binds is '
                 'the focus — not the finesse', y=0.955)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    C.savefig(fig, '06_field_of_view.png')


if __name__ == '__main__':
    main()
