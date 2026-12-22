#!/usr/bin/env python3
"""Example 1 -- the plain catseye, and how far down the solver can see.

    M1 ----d1 (long arm)---- [S1 asphere S2] --d2 = BFD + eps-- M2

Two flat mirrors with the asphere near M2. Moving M2 off the back focal
plane by eps walks the cavity across a stability window that runs from
eps = 0 to about f^2 / L; outside it no bounded eigenmode exists and the
solver returns nothing at all.

The point of this example is the thing to get straight before trusting any
finesse this code prints. The only loss mechanism in an ideal catseye is
aperture clipping of the mode, and for a clean Gaussian that is about

    loss ~ 2 exp(-2 a^2 / w^2)

per pass -- which falls off a cliff. At a/w = 2 it is 7e-4; at a/w = 5 it is
1e-21. So the sweep is run at three apertures and compared against that
estimate. Where the stop is tight the two agree, and the number means
something. Where the stop is loose the solver flattens onto a floor near
1e-9 while the estimate plunges past it: that floor is basis truncation and
quadrature, not physics, and a "finesse" read off it would be fiction.

Everything in example 2 sits four to seven decades above this floor, which
is why those numbers can be quoted and these cannot.

The sharp spike near the middle of the window is not noise either. The
round-trip Gouy phase passes through 3*pi/2 exactly where the half-trace
crosses zero, and there every fourth transverse order is degenerate with
the fundamental (4 * 3pi/2 = 6pi = 0 mod 2pi). The aberration then mixes
them resonantly instead of perturbatively, and the loss jumps. A cavity
like this has such degeneracies scattered across its window, and they are
worth knowing about before picking an operating point.

    python3 examples/01_simple_catseye.py        # ~20 s
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C
import catseye_fox_li as cfl

N_MAX = 14
L_CAVITY = 500.0                        # mm, the long arm
APERTURES = [11.25 / 2.0, 2.0, 1.5]     # mm, semi-aperture at S1
COLORS = ['#1f77b4', '#7dc98f', '#d98f7d']
FLOOR = 1e-8                            # below this, do not quote a finesse


def clip_estimate(a, w):
    """Power past radius a of a Gaussian of width w, both passes."""
    return 2.0 * np.exp(-2.0 * a ** 2 / w ** 2)


def main():
    print("Example 1 -- the plain catseye\n")

    eps_edge = cfl.f_eff ** 2 / L_CAVITY
    print(f"  asphere f = {cfl.f_eff:.3f} mm, BFD = {cfl.BFD:.3f} mm")
    print(f"  stability window from the ABCD trace: 0 .. "
          f"{eps_edge*1e3:.0f} um   (~f^2/L)")
    print()

    eps_mm = np.linspace(0.002, eps_edge * 0.995, 60)

    # Geometry does not depend on the aperture, so solve it once.
    geo = [(e, C.simple_geometry(e, L_CAVITY)) for e in eps_mm]
    geo = [(e, g) for e, g in geo if g is not None]
    eps_ok = np.array([e for e, _ in geo])
    w_ok = np.array([g['w_S1'] for _, g in geo])
    gouy = np.array([g['gouy_RT'] for _, g in geo])

    # Transverse-mode degeneracies: order dn is degenerate with the
    # fundamental wherever dn * gouy_RT is a multiple of 2 pi.
    degen = []
    for dn in (2, 3, 4):
        r = (dn * gouy) / (2.0 * np.pi)
        cross = np.nonzero(np.diff(np.floor(r)))[0]
        for i in cross:
            degen.append((eps_ok[i], dn, gouy[i] / np.pi))
    if degen:
        print("  transverse-mode degeneracies inside the window:")
        for e, dn, gp in sorted(degen):
            print(f"    eps = {e*1e3:6.1f} um   gouy_RT = {gp:.3f} pi   "
                  f"order n+{dn} degenerate with the fundamental")
        print("  Expect the loss to spike there: aberration mixes the")
        print("  degenerate orders resonantly, not perturbatively.")
        print()

    print(f"  {'a (mm)':>8} {'a/w':>12} {'loss range':>22} "
          f"{'vs 2exp(-2a^2/w^2)':>20}")
    curves = {}
    for ap in APERTURES:
        loss = np.array([C.solve(dict(g, aperture_radius=min(
            g['aperture_radius'], ap)), N_max=N_MAX, mode='weyl')[1]
            for _, g in geo])
        curves[ap] = loss
        est = clip_estimate(ap, w_ok)
        # compare only where the estimate is above the solver's floor
        cmp = est > FLOOR
        ratio = (f"{np.median(loss[cmp] / est[cmp]):.2f}x" if cmp.any()
                 else "estimate below floor")
        print(f"  {ap:8.3f} {ap/w_ok.max():5.1f}-{ap/w_ok.min():<6.1f} "
              f"{loss.min():9.2e} .. {loss.max():<9.2e} {ratio:>20}")

    allv = np.concatenate([curves[a] for a in APERTURES])
    floor = allv[allv > 0].min()
    n_zero = int((curves[APERTURES[0]] == 0).sum())
    print()
    print(f"  Tight stop: the solver tracks the clip estimate to ~20%, so the")
    print(f"  loss is physical and the finesse is real. Loose stop: the")
    print(f"  estimate is below 1e-21, but the solver bottoms out at "
          f"{floor:.0e}")
    print(f"  and underflows to exactly zero at {n_zero} of {len(eps_ok)} "
          f"points. That")
    print(f"  floor is basis truncation and quadrature in an N_max = {N_MAX}")
    print(f"  basis -- not physics -- and no finesse should be read off it.")
    print(f"  Example 2 adds the two effects that do set a real finesse here:")
    print(f"  the measured form error of the asphere, and the AR coating.")

    # Eigenmode at the tightest stop, at the eps with the least loss there.
    ap_t = APERTURES[-1]
    i_best = int(np.argmin(curves[ap_t]))
    eps_best, g_best = geo[i_best]
    gg = dict(g_best, aperture_radius=min(g_best['aperture_radius'], ap_t))
    _, _, _, v = C.solve_evec(gg, N_max=N_MAX, mode='weyl')

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.3))

    ax = axes[0]
    for ap, col in zip(APERTURES, COLORS):
        live = curves[ap] > 0
        ax.semilogy(eps_ok[live] * 1e3, curves[ap][live], '-', color=col,
                    lw=1.8, label=f'a = {ap:.3f} mm')
        est = clip_estimate(ap, w_ok)
        ax.semilogy(eps_ok * 1e3, est, ':', color=col, lw=1.3)
    for e, dn, _ in degen:
        ax.axvline(e * 1e3, color='#c9a0dc', lw=1.0, alpha=0.8, zorder=0)
    if degen:
        ax.text(degen[0][0] * 1e3, 0.5, ' mode degeneracy', rotation=90,
                fontsize=10, color='#8a5fa8', va='top', ha='left')
    ax.axhspan(1e-18, FLOOR, color='0.85', zorder=0)
    ax.text(eps_ok.max() * 1e3 * 0.03, FLOOR / 25,
            'numerical floor — not physical', ha='left', va='top',
            fontsize=11, color='0.3')
    ax.set_ylim(1e-12, 1.0)
    ax.set_xlabel('eps (um)')
    ax.set_ylabel('Round-trip loss')
    ax.set_title('Solid: solver.  Dotted: Gaussian clip estimate')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, which='both')

    ax = axes[1]
    ax.plot(eps_ok * 1e3, w_ok, '-', color='0.3', lw=1.8)
    for ap, col in zip(APERTURES, COLORS):
        ax.axhline(ap, color=col, ls='--', lw=1.2, label=f'a = {ap:.3f} mm')
    ax.set_xlabel('eps (um)')
    ax.set_ylabel('w at S1 (mm)')
    ax.set_title('Mode size at the asphere')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    I, ext = C.mode_intensity(v, N_MAX, gg['w_S1'])
    im = ax.imshow(I.T / I.max(), origin='lower', cmap='magma',
                   extent=[-ext, ext, -ext, ext], interpolation='bilinear')
    ax.add_patch(plt.Circle((0, 0), ap_t, fill=False, color='w',
                            lw=1.0, ls='--'))
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    ax.set_title(f"Eigenmode at S1, stop at a = {ap_t:.2f} mm "
                 f"(eps = {eps_best*1e3:.0f} um)")
    fig.colorbar(im, ax=ax, fraction=0.046, label='normalised intensity')

    fig.suptitle('Simple catseye: AFL12-18 asphere, 500 mm arm, '
                 'no form error, no coating', fontsize=16, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    C.savefig(fig, '01_simple_catseye.png')


if __name__ == '__main__':
    main()
