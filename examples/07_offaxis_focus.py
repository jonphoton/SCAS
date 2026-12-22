#!/usr/bin/env python3
"""Example 7 -- off axis the focus barely degrades, and the reason is worth
knowing: the catseye cancels its own coma.

Steer the cavity off axis and three numbers disagree about the spot at M1:

    paraxial waist w_M1   SHRINKS   -- it is answering another question
    finesse, nothing clipping       -- nearly flat over most of the field
    actual peak intensity FALLS     -- the focus degraded, but only a little

The last one is the focus, and it only loses a few percent across the whole
usable field. That is a surprising claim for a fast singlet used off axis,
so most of this example is spent testing it rather than asserting it.

WHY IT IS SURPRISING. At the field angle this build reaches, ONE PASS
through the asphere picks up about 0.20 waves RMS of wavefront error, and
it is almost pure coma -- the odd part is ~0.203 waves against ~0.004 even.
A 0.20-wave aberration puts the Strehl near 0.2. If that survived, the
focus would be ruined.

WHY IT DOES NOT SURVIVE. A catseye inverts the beam. Light crossing the
asphere at +y on the way in crosses at -y on the way back, and coma is ODD,
so the second pass subtracts almost exactly what the first pass added. The
script traces both and finds the odd content falling from ~0.203 waves in
one pass to ~0.0002 waves over the round trip -- a factor of about a
thousand. What is left is the EVEN residual, ~0.02 waves, and that is what
sets the small degradation the modal solver reports.

So the honest answer to "are the tails really that small?" is yes -- and
not because the lens is good off axis, because one pass is dreadful off
axis, but because the round trip undoes the odd part of it. The residual
tails are NOT comatic; they are even-order aberration.

THE CROSS-CHECK. That round-trip wavefront gives an independent Strehl,
exp(-(2 pi sigma)^2), from ray tracing alone with no modal basis anywhere
near it. The script prints it beside the modal answer. They agree to a few
percent, which is the real evidence that the small numbers are physics and
not a term missing from the operator.

    python3 examples/07_offaxis_focus.py         # ~2 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C
import catseye_fox_li as cfl

N_MAX = 18
N_LADDER = (12, 14, 18, 22)
OFFSETS = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0])
PROFILE_AT = (0.0, 1.8, 3.0)
N_TRACE = 141               # grid for the ray-traced wavefront checks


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


def wfe_one_pass(theta, w):
    """Gaussian-weighted WFE of ONE pass S1 -> asphere -> focus, in waves.

    Returns (total, odd, even). A meridional trace is enough: the tilt is
    along one axis and coma is odd along that axis. Piston, tilt and
    defocus are removed first -- a cavity absorbs those for free, so they
    are not aberration as far as the mode is concerned.
    """
    y = np.linspace(-2.0 * w, 2.0 * w, 401)
    opl = np.array([cfl._trace_ray_half_trip_yt(
        yy, theta, cfl.n_glass, cfl.ct, cfl.curv1, cfl.k1, cfl.asph1,
        cfl.BFD, cfl.curv2) for yy in y])
    wt = np.exp(-2.0 * y ** 2 / w ** 2)
    A = np.column_stack([np.ones_like(y), y, y ** 2])
    c, *_ = np.linalg.lstsq(A * wt[:, None], opl * wt, rcond=None)
    r = opl - A @ c
    f = lambda a: np.sqrt(np.sum(wt * a ** 2) / np.sum(wt)) / C.WL
    return f(r), f(0.5 * (r - r[::-1])), f(0.5 * (r + r[::-1]))


def wfe_round_trip(theta, w, d_short):
    """Same, for the full catseye round trip: in, off M1, and back out."""
    y = np.linspace(-2.0 * w, 2.0 * w, N_TRACE)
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
    r = (o.ravel() - A @ c).reshape(X.shape)
    f = lambda a: np.sqrt(np.sum(wt * a ** 2) / np.sum(wt)) / C.WL
    # a catseye inverts the beam, so "odd" here means under point inversion
    return f(r), f(0.5 * (r - r[::-1, ::-1])), f(0.5 * (r + r[::-1, ::-1]))


def main():
    print("Example 7 -- the focus off axis, and the coma that cancels\n")
    cfg = C.config()

    print("  convergence of the Strehl at 3 mm off axis:")
    print(f"    {'N_max':>6} {'Strehl':>9} {'F':>10}")
    for N in N_LADDER:
        g = C.geometry(cfg, delta_micro=3.0, ap_micro=0.0)
        _, F, v, _ = C.solve_fundamental(g, N_max=N, mode='weyl')
        print(f"    {N:6d} {spot(v, N, g['w_M1'])[2]:9.4f} {F:10.0f}")
    print(f"    Strehl converges far faster than the finesse. "
          f"Using N_max = {N_MAX}.\n")

    rows = []
    for dm in OFFSETS:
        g = C.geometry(cfg, delta_micro=dm, ap_micro=0.0)
        if g is None:
            continue
        loss, F, v, _ = C.solve_fundamental(g, N_max=N_MAX, mode='weyl')
        I, ext, st, rms = spot(v, N_MAX, g['w_M1'])
        rows.append(dict(dm=dm, F=F, strehl=st, rms=rms, w_M1=g['w_M1'],
                         w_S1=g['w_S1'], th=g['theta_S1'],
                         d_short=g['d_short'], I=I, ext=ext))

    dm = np.array([r['dm'] for r in rows])
    F = np.array([r['F'] for r in rows])
    st = np.array([r['strehl'] for r in rows])
    rms = np.array([r['rms'] for r in rows])
    wM1 = np.array([r['w_M1'] for r in rows])
    th = np.array([r['th'] for r in rows])
    rms_ideal = wM1 / np.sqrt(2.0)

    print("  array cell stop NOT applied -- only the asphere rim is left,")
    print("  and it is loose, so aberration is essentially the only thing")
    print("  that can change the spot:")
    print(f"    {'offset':>8} {'tilt at S1':>11} {'paraxial w_M1':>14} "
          f"{'Strehl':>8} {'F':>9}")
    for r in rows:
        print(f"    {r['dm']:6.2f}mm {r['th']*1e3:9.2f}mr "
              f"{r['w_M1']*1e3:13.4f}u {r['strehl']:8.4f} {r['F']:9.0f}")

    i = len(rows) - 1
    j = int(np.argmin(np.abs(dm - 2.4)))
    print(f"\n  Over 0 -> {dm[i]:.1f} mm off axis:")
    print(f"    paraxial w_M1   {wM1[0]*1e3:.4f} -> {wM1[i]*1e3:.4f} um   "
          f"({100*(wM1[i]/wM1[0]-1):+.1f}%)   WRONG DIRECTION")
    print(f"    finesse         {F[0]:.0f} -> {F[i]:.0f}   "
          f"({F[0]/F[i]:.2f}x), though only "
          f"{100*abs(F[0]-F[j])/F[0]:.0f}% of that by {dm[j]:.1f} mm")
    print(f"    Strehl          {st[0]:.4f} -> {st[i]:.4f}   "
          f"({100*(st[i]/st[0]-1):+.1f}%)")

    # ---------------- is that small number believable? ------------------
    w = rows[0]['w_S1']
    d_short = rows[0]['d_short']
    th_max = abs(th).max()
    probe = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0]) * th_max
    print(f"\n  Testing it, by ray trace alone. Wavefront error, Gaussian")
    print(f"  weighted, piston/tilt/defocus removed. ONE PASS against the")
    print(f"  full catseye ROUND TRIP:")
    print(f"    {'tilt':>9} | {'1pass tot':>10} {'odd':>9} {'even':>9} "
          f"| {'RT tot':>8} {'RT odd':>9} {'RT even':>9}")
    sp, rt = [], []
    for t in probe:
        a = wfe_one_pass(t, w)
        b = wfe_round_trip(t, w, d_short)
        sp.append(a)
        rt.append(b)
        print(f"    {t*1e3:7.2f}mr | {a[0]:9.4f}w {a[1]:8.4f}w "
              f"{a[2]:8.4f}w | {b[0]:7.4f}w {b[1]:8.4f}w {b[2]:8.4f}w")
    sp = np.array(sp)
    rt = np.array(rt)

    k = int(np.argmin(np.abs(probe - th_max)))
    print(f"\n  At the largest tilt this build reaches "
          f"({probe[k]*1e3:.2f} mrad):")
    print(f"    one pass:   {sp[k,0]:.4f} waves, almost all ODD "
          f"({sp[k,1]:.4f}) -- that is coma,")
    print(f"                and alone it would give a Strehl of "
          f"{np.exp(-(2*np.pi*sp[k,0])**2):.2f}.")
    print(f"    round trip: {rt[k,0]:.4f} waves, only {rt[k,1]:.4f} odd -- "
          f"the coma has")
    print(f"                cancelled by a factor of "
          f"{sp[k,1]/max(rt[k,1],1e-9):.0f}.")
    print(f"\n  That is the catseye doing it. The beam is INVERTED between")
    print(f"  the two crossings, so light entering at +y returns at -y;")
    print(f"  coma is odd, so the second pass subtracts what the first")
    print(f"  added. What survives is the EVEN residual, {rt[k,2]:.4f} "
          f"waves.")
    print(f"  The remaining tails are not comatic tails at all.")

    # ---------------- cross-check the modal answer ----------------------
    print(f"\n  Cross-check. That round-trip wavefront gives a Strehl with")
    print(f"  no modal basis in it anywhere. Against the solver:")
    print(f"    {'offset':>8} {'tilt':>9} {'ray-trace S':>12} "
          f"{'modal S':>9} {'ratio':>7}")
    for r in rows[::2]:
        b = wfe_round_trip(r['th'], w, d_short)
        s_rt = np.exp(-(2 * np.pi * b[0]) ** 2)
        print(f"    {r['dm']:6.2f}mm {r['th']*1e3:7.2f}mr {s_rt:12.4f} "
              f"{r['strehl']:9.4f} {r['strehl']/s_rt:7.3f}")
    print(f"  Two independent routes agreeing. The small degradation is")
    print(f"  physics, not a term missing from the operator.")

    _plot(rows, dm, F, st, rms, rms_ideal, wM1, th, probe, sp, rt)


def _plot(rows, dm, F, st, rms, rms_ideal, wM1, th, probe, sp, rt):
    fig = plt.figure(figsize=(14.2, 8.4))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24,
                          left=0.07, right=0.97, top=0.88, bottom=0.08)

    ax = fig.add_subplot(gs[0, 0])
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

    # the headline: one pass vs round trip, odd vs even
    ax = fig.add_subplot(gs[0, 1])
    t = probe * 1e3
    ax.semilogy(t[1:], sp[1:, 1], 'o-', color='#c0392b', lw=2.2, ms=6,
                label='ONE PASS, odd (coma)')
    ax.semilogy(t[1:], sp[1:, 2], 'o--', color='#e8a598', lw=1.5, ms=5,
                label='one pass, even')
    ax.semilogy(t[1:], rt[1:, 1], 's-', color='#1f77b4', lw=2.2, ms=6,
                label='ROUND TRIP, odd (coma)')
    ax.semilogy(t[1:], rt[1:, 2], 's--', color='#9ec9e2', lw=1.5, ms=5,
                label='round trip, even')
    ax.axhline(1 / 14.0, color='0.45', ls=':', lw=1.2,
               label='Marechal, $\\lambda/14$')
    ax.set_xlabel('field tilt at the asphere (mrad)')
    ax.set_ylabel('wavefront error (waves RMS)')
    ax.set_title('The catseye inverts the beam, so the coma\n'
                 'subtracts itself on the way back', fontsize=10)
    ax.legend(fontsize=7.5, loc='lower right')
    ax.grid(True, alpha=0.3, which='both')

    # the focus itself
    ax = fig.add_subplot(gs[1, 0])
    pick = [min(range(len(rows)), key=lambda q: abs(rows[q]['dm'] - v))
            for v in PROFILE_AT]
    for col, q in zip(['#1f77b4', '#7dc98f', '#d98f7d'], pick):
        r = rows[q]
        n = r['I'].shape[0]
        x = np.linspace(-r['ext'], r['ext'], n) * 1e3
        cut = r['I'][:, n // 2]
        ax.semilogy(x, cut / cut.max(), '-', color=col, lw=1.6,
                    label=f"{r['dm']:.1f} mm  (Strehl {r['strehl']:.3f})")
    r0 = rows[pick[0]]
    n = r0['I'].shape[0]
    x = np.linspace(-r0['ext'], r0['ext'], n) * 1e3
    ax.semilogy(x, np.exp(-2.0 * (x * 1e-3) ** 2 / r0['w_M1'] ** 2), ':',
                color='0.25', lw=1.6, label='ideal Gaussian')
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(1e-7, 2)
    ax.set_xlabel('x at M1 (um)')
    ax.set_ylabel('normalised intensity')
    ax.set_title('Cut through the focus: the skirt lifts a little,\n'
                 'and it is 100:1 EVEN residual, not coma', fontsize=10)
    ax.legend(fontsize=8, loc='lower center')
    ax.grid(True, alpha=0.3, which='both')

    # modal vs ray trace
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(probe * 1e3, np.exp(-(2 * np.pi * rt[:, 0]) ** 2), 's-',
            color='#1f77b4', lw=1.8, ms=6,
            label='ray trace, round trip: $e^{-(2\\pi\\sigma)^2}$')
    ax.plot(np.abs(th) * 1e3, st, 'D', color='#d98f7d', ms=7,
            label='modal solver')
    ax.plot(probe * 1e3, np.exp(-(2 * np.pi * sp[:, 0]) ** 2), 'o:',
            color='#c0392b', lw=1.4, ms=5,
            label='what ONE pass alone would give')
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel('field tilt at the asphere (mrad)')
    ax.set_ylabel('Strehl at M1')
    ax.set_title('Two independent routes agree — and show how\n'
                 'much the round trip is saving', fontsize=10)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, alpha=0.3)

    fig.suptitle('Off axis: the focus holds up because the catseye cancels '
                 'its own coma, not because one pass is good\n'
                 '(array cell stop not applied, so clipping cannot confuse '
                 'the comparison)', fontsize=11)
    C.savefig(fig, '07_offaxis_focus.png')


if __name__ == '__main__':
    main()
