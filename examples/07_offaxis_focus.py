#!/usr/bin/env python3
"""Example 7 -- off axis the FOCUS goes comatic while the FINESSE barely
notices, and you have to measure the focus to see it.

The spot at the small-waist plane and the round-trip loss answer different
questions, and off axis they diverge hard:

    round-trip loss / finesse    nearly flat -- the coma cancels
    spot at the small-waist plane  Strehl 1.00 -> 0.31 -- it does not

Both are correct. Which you care about depends on whether you are asking
about the cavity or about the focus.

WHY THEY DIFFER -- and the ABCD settles it. The catseye arm
asphere -> M1 -> asphere has round-trip A = -1: it INVERTS. The telescope
arm asphere -> M2 -> asphere has A ~ 0, a Fourier transform, which does
not. So the two asphere crossings that cancel each other are the one
before M1 and the one after it, and the small-waist plane sits BETWEEN
them. Light arriving there has crossed the asphere exactly once since the
last cancellation and carries a full single pass of coma. The cancellation
finishes only after the beam has left M1 and crossed back -- which is why
the beam heading into the telescope arm is clean while the focus is not,
and why the round-trip loss is nearly untouched.

WHAT THAT COSTS. One pass at the field angle this build reaches is 0.18
waves RMS, essentially all odd. The Strehl at the focus falls to 0.31 and
the spot grows a visible one-sided flare. Round trip, the odd part is
0.0002 waves -- a thousand times smaller -- so the finesse sails on.

A WARNING ABOUT THE SOLVER. The modal solver's eigenmode "at M1" does NOT
show this. Its exact catseye operator collapses asphere -> M1 -> asphere
into a single object, so the midpoint field never exists inside it and the
mode it reports already has the odd part cancelled away. That mode is the
right thing for the finesse and the wrong thing for the focus. This
example therefore computes the focus by ordinary Fourier optics from the
ray-traced single-pass pupil -- no modal basis anywhere in it -- and plots
the solver's number beside it as the cautionary curve.

The scale is checked on the way: the transform's own ideal waist has to
reproduce the paraxial w_M1 from the ABCD, and it does.

    python3 examples/07_offaxis_focus.py         # ~2 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C
import catseye_fox_li as cfl

N_MAX = 18
OFFSETS = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0])
PSF_AT = (0.0, 1.2, 3.0)
STREHL_LIMIT = 0.80


def modal_strehl(v, N_max, w_M1):
    """The solver's own mode at M1, for comparison. See the header."""
    I, ext = C.mode_intensity(v, N_max, w_M1, n_pts=256, half_width=6.0)
    dx = (2.0 * ext) / (I.shape[0] - 1)
    return (I.max() / (I.sum() * dx * dx)) / (2.0 / (np.pi * w_M1 ** 2))


def wfe_round_trip(theta, w, d_short, n=141):
    """Odd/even WFE of the full catseye round trip, for the contrast."""
    y = np.linspace(-2.0 * w, 2.0 * w, n)
    X, Y = np.meshgrid(y, y, indexing='ij')
    opl, _, _, ok = cfl.trace_catseye_round_trip_2d(
        X, Y, theta, d_short, cfl.curv2, cfl.n_glass, cfl.ct,
        cfl.curv1, cfl.k1, cfl.asph1)
    wt = np.exp(-2.0 * (X ** 2 + Y ** 2) / w ** 2) * ok
    A = np.column_stack([np.ones(X.size), X.ravel(), Y.ravel(),
                         (X ** 2 + Y ** 2).ravel()])
    sw = np.sqrt(wt.ravel())
    o = np.nan_to_num(opl)
    c, *_ = np.linalg.lstsq(A * sw[:, None], o.ravel() * sw, rcond=None)
    r = (o.ravel() - A @ c).reshape(X.shape) / C.WL
    f = lambda a: np.sqrt(np.sum(wt * a ** 2) / np.sum(wt))
    return f(r), f(0.5 * (r - r[::-1, ::-1])), f(0.5 * (r + r[::-1, ::-1]))


def main():
    print("Example 7 -- the focus goes comatic, the finesse does not\n")
    cfg = C.config()
    g0 = C.geometry(cfg, ap_micro=0.0)

    # --- which arm inverts? this is what decides the whole example -----
    M_t = cfg['M_fwd_tube']
    M_mic = cfl._thin_lens_abcd(cfg['f_micro'])
    half = (cfl.mat_free(cfg['d_micro']) @ M_mic
            @ cfl.mat_free(cfg['d_relay']) @ M_t
            @ cfl.mat_free(cfg['d_tele']))
    A_tele = (cfl._abcd_bwd(half) @ half)[0, 0]
    A_cat = (cfl._abcd_bwd(cfl.M_fwd_lens)
             @ cfl.mat_free(2 * g0['d1']) @ cfl.M_fwd_lens)[0, 0]
    print("  which arm inverts the beam (round-trip ABCD element A):")
    print(f"    catseye   asphere -> M1 -> asphere   A = {A_cat:+.4f}"
          f"   {'INVERTS' if abs(A_cat + 1) < 0.3 else 'does not invert'}")
    print(f"    telescope asphere -> M2 -> asphere   A = {A_tele:+.4f}"
          f"   {'INVERTS' if abs(A_tele + 1) < 0.3 else 'does not invert'}")
    print("    -> the cancelling pair straddles M1, so the small-waist")
    print("       plane sees ONE pass of coma. That is the whole example.\n")

    # --- scale check on the Fourier-optics focus ------------------------
    r0 = C.atom_plane_psf(0.0, g0['w_S1'], g0['d_short'])
    print(f"  scale check: transform's ideal waist "
          f"{r0['w_ideal_um']:.4f} um vs paraxial w_M1 "
          f"{g0['w_M1']*1e3:.4f} um, on-axis Strehl {r0['strehl']:.4f}\n")

    def _rows():
        out = []
        for dm in OFFSETS:
            g = C.geometry(cfg, delta_micro=dm, ap_micro=0.0)
            if g is None:
                continue
            loss, F, v, _ = C.solve_fundamental(g, N_max=N_MAX, mode='weyl')
            p = C.atom_plane_psf(g['theta_S1'], g['w_S1'], g['d_short'])
            rt = wfe_round_trip(g['theta_S1'], g['w_S1'], g['d_short'])
            out.append(dict(dm=dm, F=F, th=g['theta_S1'], w_M1=g['w_M1'],
                            w_S1=g['w_S1'], psf=p, rt=rt,
                            mstrehl=modal_strehl(v, N_MAX, g['w_M1'])))
        return out

    rows = C.cached('07_offaxis_rows', _rows)

    dm = np.array([r['dm'] for r in rows])
    th = np.array([r['th'] for r in rows])
    F = np.array([r['F'] for r in rows])
    S_atom = np.array([r['psf']['strehl'] for r in rows])
    S_modal = np.array([r['mstrehl'] for r in rows])
    wM1 = np.array([r['w_M1'] for r in rows])
    wfe1 = np.array([r['psf']['wfe'] for r in rows])
    odd1 = np.array([r['psf']['odd'] for r in rows])
    rt = np.array([r['rt'] for r in rows])

    print("  the focus, by Fourier optics from the ray-traced pupil:")
    print(f"    {'offset':>8} {'tilt':>9} {'1-pass WFE':>11} {'odd':>9} "
          f"{'RT odd':>9} | {'FOCUS S':>8} {'modal S':>8} {'F':>8}")
    for r in rows:
        print(f"    {r['dm']:6.2f}mm {r['th']*1e3:7.2f}mr "
              f"{r['psf']['wfe']:10.4f}w {r['psf']['odd']:8.4f}w "
              f"{r['rt'][1]:8.4f}w | {r['psf']['strehl']:8.4f} "
              f"{r['mstrehl']:8.4f} {r['F']:8.0f}")

    i = len(rows) - 1
    print(f"\n  Over 0 -> {dm[i]:.1f} mm off axis:")
    print(f"    one-pass WFE at the pupil  {wfe1[0]:.4f} -> {wfe1[i]:.4f} "
          f"waves, {100*odd1[i]/wfe1[i]:.0f}% of it odd")
    print(f"    round-trip odd WFE         {rt[0,1]:.4f} -> {rt[i,1]:.4f} "
          f"waves  ({odd1[i]/max(rt[i,1],1e-9):.0f}x smaller -- cancelled)")
    print(f"    STREHL AT THE FOCUS        {S_atom[0]:.4f} -> "
          f"{S_atom[i]:.4f}   <- what the atoms sit in")
    print(f"    finesse                    {F[0]:.0f} -> {F[i]:.0f}")
    print(f"    solver's mode at M1        {S_modal[0]:.4f} -> "
          f"{S_modal[i]:.4f}   <- does NOT see it")
    print(f"    paraxial waist w_M1        {wM1[0]*1e3:.4f} -> "
          f"{wM1[i]*1e3:.4f} um   <- moves the WRONG WAY")

    lim = None
    for k in range(len(dm) - 1):
        if S_atom[k] >= STREHL_LIMIT > S_atom[k + 1]:
            f_ = (STREHL_LIMIT - S_atom[k]) / (S_atom[k+1] - S_atom[k])
            lim = dm[k] + f_ * (dm[k+1] - dm[k])
            break
    if lim:
        print(f"\n  The focus crosses Strehl {STREHL_LIMIT:.1f} at "
              f"{lim:.2f} mm of lenslet offset.")
        print(f"  That is the real field-of-view limit for this build, and")
        print(f"  it arrives BEFORE the finesse has done anything "
              f"interesting.")
    print(f"\n  Three different right answers to three different questions:")
    print(f"    'will it resonate?'        -> the finesse, nearly flat")
    print(f"    'how big is the mode?'     -> the paraxial waist, shrinking")
    print(f"    'how good is the focus?'   -> the Strehl, collapsing")
    print(f"  Only the last one is about the spot. The solver's mode at M1")
    print(f"  answers the first question, not the third -- see the header.")

    um_per_mm = C.atom_plane_scale(cfg)
    print(f"\n  (one mm of lenslet offset moves the focus "
          f"{um_per_mm:.2f} um at the atom plane)")
    _plot(rows, dm, th, F, S_atom, S_modal, wM1, wfe1, odd1, rt, lim,
          um_per_mm)


def _plot(rows, dm, th, F, S_atom, S_modal, wM1, wfe1, odd1, rt, lim,
          um_per_mm):
    fig = plt.figure(figsize=(13.2, 10.0))
    gs = fig.add_gridspec(2, 3, hspace=0.52, wspace=0.30,
                          left=0.065, right=0.98, top=0.845, bottom=0.055)

    # (a) the metrics, each relative to on-axis
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(dm, wM1 / wM1[0], 'o--', color='#7dc98f', lw=1.8, ms=5,
            label='paraxial waist $w_{M1}$ — moves the wrong way')
    ax.plot(dm, F / F[0], 's-', color='#1f77b4', lw=1.8, ms=5,
            label='finesse — the coma cancels, so it barely moves')
    ax.plot(dm, S_modal / S_modal[0], '^:', color='#9467bd', lw=1.8, ms=6,
            label="solver's mode at M1 — cannot see the coma")
    ax.plot(dm, S_atom / S_atom[0], 'D-', color='#c0392b', lw=2.6, ms=7,
            label='STREHL AT THE FOCUS — what the atoms sit in')
    if lim:
        ax.axvline(lim, color='#c0392b', ls='--', lw=1.3, alpha=0.7)
        ax.annotate(f'Strehl 0.8 at {lim:.2f} mm', (lim, 1.0),
                    textcoords='offset points', xytext=(8, -12),
                    fontsize=14, color='#c0392b')
    ax.axhline(1.0, color='0.6', lw=1, ls=':')
    ax.set_xlabel('lenslet offset (mm)')
    ax.set_ylabel('relative to on-axis')
    ax.set_title('Four metrics — only one is about the focus',
                 fontsize=17, pad=32)
    C.add_atom_axis(ax, um_per_mm)
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3)

    # (b) why the finesse survives: one pass vs round trip
    ax = fig.add_subplot(gs[0, 2])
    t = np.abs(th) * 1e3
    ax.semilogy(t[1:], odd1[1:], 'o-', color='#c0392b', lw=2.2, ms=6,
                label='ONE PASS, odd (coma)')
    ax.semilogy(t[1:], rt[1:, 1], 's-', color='#1f77b4', lw=2.2, ms=6,
                label='ROUND TRIP, odd')
    ax.semilogy(t[1:], rt[1:, 2], 's--', color='#9ec9e2', lw=1.5, ms=5,
                label='round trip, even')
    ax.axhline(1 / 14.0, color='0.45', ls=':', lw=1.2,
               label='Marechal $\\lambda/14$')
    ax.set_xlabel('field tilt (mrad)')
    ax.set_ylabel('WFE (waves RMS)')
    ax.set_title('The cancellation that\nsaves the finesse',
                 fontsize=16, pad=32)
    C.add_atom_axis_from_tilt(ax)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, which='both')

    # (c-e) the focus itself
    pick = [min(range(len(rows)), key=lambda q: abs(rows[q]['dm'] - v))
            for v in PSF_AT]
    for col, q in enumerate(pick):
        r = rows[q]
        p = r['psf']
        ax = fig.add_subplot(gs[1, col])
        e = p['extent_um']
        ax.imshow(p['image'].T, origin='lower', cmap='magma',
                  extent=[-e, e, -e, e], vmin=0, vmax=1,
                  interpolation='bilinear')
        th_c = np.linspace(0, 2 * np.pi, 200)
        ax.plot(p['w_ideal_um'] * np.cos(th_c),
                p['w_ideal_um'] * np.sin(th_c), '--', color='w', lw=1.0)
        lim_um = 4.0 * p['w_ideal_um']
        ax.set_xlim(-lim_um, lim_um)
        ax.set_ylim(-lim_um, lim_um)
        ax.set_xlabel('x at the focus (um)')
        if col == 0:
            ax.set_ylabel('y at the focus (um)   [tilt axis]')
        ax.set_title(f"offset {r['dm']:.1f} mm,  tilt "
                     f"{abs(r['th'])*1e3:.1f} mrad\n"
                     f"Strehl {p['strehl']:.3f}   (finesse {r['F']:.0f})")

    fig.suptitle('Off axis the focus goes comatic while the finesse holds '
                 '— the catseye cancels the coma only AFTER the focus\n'
                 'Dashed circle: the ideal waist. Focus computed by Fourier '
                 'optics from the ray-traced pupil, no modal basis.',
                 y=0.985)
    C.savefig(fig, '07_offaxis_focus.png')


if __name__ == '__main__':
    main()
