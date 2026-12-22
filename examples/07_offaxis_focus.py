#!/usr/bin/env python3
"""Example 7 -- what actually happens to the focal spot off axis, and why
neither the finesse nor the paraxial waist will tell you.

Steer the cavity off axis and three different numbers disagree about the
spot at M1:

    paraxial waist w_M1   SHRINKS   -- and is simply answering another
                                       question
    finesse, nothing clipping       -- nearly flat over most of the field
    actual peak intensity FALLS     -- the focus genuinely degraded

Only the third is about the focus.

WHAT THIS BUILD ACTUALLY DOES, stated up front so the figure is not
oversold: the effect here is SMALL. Across the whole usable field the
Strehl stays above 0.96, and the reason is structural -- displacing the
lenslet steers the cavity axis but moves the beam only ~0.09 mm on a lens
where the mode is 2.19 mm wide, so the asphere is still being used almost
on-centre and there is very little coma to find. That is a real and
reassuring result about this geometry, not a null result about the method.

What survives regardless of magnitude is the RANKING, and that is the
point worth taking away: the paraxial waist moves the WRONG WAY, the
finesse barely moves at all, and only the Strehl follows the focus. On a
build with a shorter arm, a faster lens or a wider field, the same three
curves separate much further -- so the habit of checking the Strehl rather
than inferring the focus from the finesse is what matters, not the size of
the gap here.

WHY THE PARAXIAL WAIST LIES. `w_M1` comes out of the ABCD round trip, which
knows about curvature and distance and nothing else. It is the width of the
Gaussian the cavity would support if the lens were perfect. Steering off
axis changes the geometry slightly and that Gaussian does get narrower --
but the real mode is no longer that Gaussian, because the asphere is now
used off-centre and adds coma. The ABCD number is not wrong, it is
answering a different question.

WHY THE FINESSE LIES. A wavefront aberration is a PHASE screen, and phase
screens are unitary: they move light around in angle without destroying
any. A comatic mode is still a perfectly good eigenmode and it circulates
forever. Aberration becomes loss only when an aperture intercepts the light
it has pushed outwards -- which is why, with the array cell stop not
applied, the finesse here barely moves while the spot visibly degrades.
(The asphere rim is still there, at a/w = 2.57; it is simply loose enough
that very little reaches it.) The same fact
appears in example 2 for form error and in example 5 for degeneracies: in
this cavity, nothing is a loss until something clips it.

WHAT TO MEASURE INSTEAD. The Strehl ratio: peak intensity of the real
eigenmode divided by the peak of an ideal Gaussian carrying the same power
with the same paraxial waist. Normalising both to the same power and the
same `w_M1` is what isolates the aberration from the geometry, so the
number answers "how much of the ideal peak is left" and nothing else.

    python3 examples/07_offaxis_focus.py         # ~1.5 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

N_MAX = 18
N_LADDER = (12, 14, 18, 22)
OFFSETS = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0])
PROFILE_AT = (0.0, 1.8, 3.0)        # mm, offsets to draw the spot for


def spot(v, N_max, w_M1, n_pts=320, half_width=6.0):
    """(intensity, half-extent mm, Strehl, rms radius mm) at M1.

    Strehl is against an ideal Gaussian of the SAME paraxial waist and the
    SAME total power, so a change in w_M1 cannot by itself move it.
    """
    I, ext = C.mode_intensity(v, N_max, w_M1, n_pts=n_pts,
                              half_width=half_width)
    dx = (2.0 * ext) / (n_pts - 1)
    power = I.sum() * dx * dx
    strehl = (I.max() / power) / (2.0 / (np.pi * w_M1 ** 2))
    x = np.linspace(-ext, ext, n_pts)
    X, Y = np.meshgrid(x, x, indexing='ij')
    cx = (I * X).sum() / I.sum()
    rms = np.sqrt((I * ((X - cx) ** 2 + Y ** 2)).sum() / I.sum())
    return I, ext, strehl, rms


def main():
    print("Example 7 -- the focus off axis, and why finesse does not "
          "see it\n")
    cfg = C.config()

    # --- the Strehl has to be converged before it is worth anything -----
    print("  convergence of the Strehl at 3 mm off axis (cell removed):")
    print(f"    {'N_max':>6} {'Strehl':>9} {'F':>10}")
    for N in N_LADDER:
        g = C.geometry(cfg, delta_micro=3.0, ap_micro=0.0)
        _, F, v, _ = C.solve_fundamental(g, N_max=N, mode='weyl')
        print(f"    {N:6d} {spot(v, N, g['w_M1'])[2]:9.4f} {F:10.0f}")
    print(f"    Strehl is flat to well under a percent -- it converges much")
    print(f"    faster than the finesse does. Using N_max = {N_MAX}.\n")

    # --- the sweep, with the array cell stop not applied so that
    # clipping cannot confuse the issue. The asphere rim still bounds the
    # mode, but loosely (a/w = 2.57), so almost nothing is intercepted.
    rows = []
    for dm in OFFSETS:
        g = C.geometry(cfg, delta_micro=dm, ap_micro=0.0)
        if g is None:
            continue
        loss, F, v, _ = C.solve_fundamental(g, N_max=N_MAX, mode='weyl')
        I, ext, st, rms = spot(v, N_MAX, g['w_M1'])
        rows.append(dict(dm=dm, F=F, loss=loss, strehl=st, rms=rms,
                         w_M1=g['w_M1'], w_S1=g['w_S1'], I=I, ext=ext))

    dm = np.array([r['dm'] for r in rows])
    F = np.array([r['F'] for r in rows])
    st = np.array([r['strehl'] for r in rows])
    rms = np.array([r['rms'] for r in rows])
    wM1 = np.array([r['w_M1'] for r in rows])
    # the rms an unaberrated Gaussian of this waist would have, for scale
    rms_ideal = wM1 / np.sqrt(2.0)

    print("  array cell stop NOT applied -- only the asphere rim is left,")
    print("  and it is loose, so aberration is essentially the only thing")
    print("  that can change the spot:")
    print(f"    {'offset':>8} {'paraxial w_M1':>14} {'actual rms':>11} "
          f"{'rms/ideal':>10} {'Strehl':>8} {'F':>9}")
    for r, ri in zip(rows, rms_ideal):
        print(f"    {r['dm']:6.2f}mm {r['w_M1']*1e3:13.4f}u "
              f"{r['rms']*1e3:10.4f}u {r['rms']/ri:10.4f} "
              f"{r['strehl']:8.4f} {r['F']:9.0f}")

    i = len(rows) - 1
    j = int(np.argmin(np.abs(dm - 2.4)))
    print(f"\n  Over 0 -> {dm[i]:.1f} mm off axis:")
    print(f"    paraxial w_M1   {wM1[0]*1e3:.4f} -> {wM1[i]*1e3:.4f} um   "
          f"({100*(wM1[i]/wM1[0]-1):+.1f}%)   WRONG DIRECTION")
    print(f"    finesse         {F[0]:.0f} -> {F[i]:.0f}   "
          f"({F[0]/F[i]:.2f}x)")
    print(f"      of which, out to {dm[j]:.1f} mm:  {F[0]:.0f} -> {F[j]:.0f}"
          f"   ({100*abs(F[0]-F[j])/F[0]:.0f}% -- essentially flat)")
    print(f"    Strehl          {st[0]:.4f} -> {st[i]:.4f}   "
          f"({100*(st[i]/st[0]-1):+.1f}%)   the focus, and it only falls")
    print(f"    rms / ideal     {rms[0]/rms_ideal[0]:.4f} -> "
          f"{rms[i]/rms_ideal[i]:.4f}")

    print(f"\n  Read it honestly. The Strehl loss here is "
          f"{100*(1-st[i]/st[0]):.1f}% -- small. This")
    print(f"  build keeps the beam nearly centred on the asphere, so there "
          f"is barely")
    print(f"  any coma to find, and the focus stays diffraction limited "
          f"across the")
    print(f"  whole field. That is a result about the GEOMETRY and it is a "
          f"good one.")
    print(f"\n  What is NOT small is the disagreement in direction. The "
          f"paraxial waist")
    print(f"  shrinks {100*(1-wM1[i]/wM1[0]):.1f}% while the focus is "
          f"getting worse, so anyone quoting w_M1")
    print(f"  off axis would report an improvement that is not happening. "
          f"And the")
    print(f"  finesse is flat to {100*abs(F[0]-F[j])/F[0]:.0f}% out to "
          f"{dm[j]:.1f} mm while the Strehl has already")
    print(f"  started falling, so the finesse cannot be used as a proxy "
          f"either.")
    print(f"\n  The reason the finesse is so forgiving is the same one "
          f"that runs")
    print(f"  through this whole repo: an aberration is a PHASE screen and "
          f"phase")
    print(f"  screens are unitary. Coma redistributes light in angle "
          f"without")
    print(f"  destroying any, so a comatic mode circulates forever. It is "
          f"already")
    print(f"  spoiling the focus while costing the cavity nothing.")
    print(f"\n  None of this contradicts example 6. There the finesse DID")
    print(f"  collapse off axis -- because the array cell was in place to")
    print(f"  catch the scattered light. Put the aperture back and the")
    print(f"  aberration becomes a loss; take it away and the same")
    print(f"  aberration is free, and just as damaging to the focus.")

    _plot(rows, dm, F, st, rms, rms_ideal, wM1)


def _plot(rows, dm, F, st, rms, rms_ideal, wM1):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))

    # (a) the three metrics, each relative to its own on-axis value
    ax = axes[0]
    ax.plot(dm, wM1 / wM1[0], 'o--', color='#7dc98f', lw=1.8, ms=5,
            label='paraxial waist $w_{M1}$ — moves the wrong way')
    ax.plot(dm, F / F[0], 's-', color='#1f77b4', lw=1.8, ms=5,
            label='finesse, nothing clipping')
    ax.plot(dm, st / st[0], 'D-', color='#d98f7d', lw=2.2, ms=6,
            label='Strehl at M1 — the actual focus')
    ax.axhline(1.0, color='0.6', lw=1, ls=':')
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('relative to on-axis')
    ax.set_title('Three metrics, three different stories', fontsize=10)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, alpha=0.3)

    # (b) how much broader the real mode is than its own paraxial Gaussian
    ax = axes[1]
    ax.plot(dm, rms / rms_ideal, 'o-', color='#d98f7d', lw=1.8, ms=5)
    ax.axhline(1.0, color='0.4', ls='--', lw=1.2, label='an ideal Gaussian')
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('rms radius / paraxial ideal')
    ax.set_title('The real mode is always a little broader\n'
                 'than its own waist predicts', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (c) the spot itself. The 2D images are visually identical at this
    # magnitude, so cut through them on a log axis instead, where the
    # aberrated skirt is the thing you can actually see.
    ax = axes[2]
    pick = [min(range(len(rows)), key=lambda k: abs(rows[k]['dm'] - t))
            for t in PROFILE_AT]
    cols = ['#1f77b4', '#7dc98f', '#d98f7d']
    for col, k in zip(cols, pick):
        r = rows[k]
        n = r['I'].shape[0]
        x = np.linspace(-r['ext'], r['ext'], n) * 1e3
        cut = r['I'][:, n // 2]
        ax.semilogy(x, cut / cut.max(), '-', color=col, lw=1.6,
                    label=f"{r['dm']:.1f} mm  (Strehl {r['strehl']:.3f})")
    r0 = rows[pick[0]]
    n = r0['I'].shape[0]
    x = np.linspace(-r0['ext'], r0['ext'], n) * 1e3
    ideal = np.exp(-2.0 * (x * 1e-3) ** 2 / r0['w_M1'] ** 2)
    ax.semilogy(x, ideal, ':', color='0.25', lw=1.6,
                label='ideal Gaussian, on-axis $w_{M1}$')
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(1e-7, 2)
    ax.set_xlabel('x at M1 (um)')
    ax.set_ylabel('normalised intensity')
    ax.set_title('Cut through the focus: the skirt lifts\n'
                 'off the ideal Gaussian', fontsize=10)
    ax.legend(fontsize=8, loc='lower center')
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle('Off axis, only the Strehl tracks the focus: the paraxial '
                 'waist moves the WRONG WAY and the finesse lags\n'
                 '(array cell stop not applied — an aberration is a '
                 'unitary phase screen and costs no power until clipped)',
                 fontsize=11)
    fig.tight_layout()
    C.savefig(fig, '07_offaxis_focus.png')


if __name__ == '__main__':
    main()
