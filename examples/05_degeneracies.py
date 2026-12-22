#!/usr/bin/env python3
"""Example 5 -- transverse-mode degeneracies, and why the finesse drops at
them even with a perfect asphere and perfect coatings.

No form error here, no coating loss. The lens is ideal, the mirrors are
ideal, and the only loss mechanism left in the cavity is the aperture.
Sweeping eps across the stability window still walks the finesse through a
sharp drop -- a factor of 5000 in round-trip loss, at one specific eps,
with nothing imperfect anywhere in the model.

WHERE TO LOOK. The round-trip Gouy phase `psi` advances with eps, and a
transverse mode of order n accumulates `n psi` per round trip. Whenever

    q psi = 2 pi p          for small integers p, q

order `n+q` returns in phase with the fundamental and the two are
degenerate. That is pure ABCD -- no solve needed -- so the script predicts
every degeneracy with q <= 6 first, then samples densely at each predicted
eps and only then solves. The positions are a prediction, not a fit.

NOT ALL OF THEM COST ANYTHING, and that is the interesting part. Of the
five degeneracies in this window, exactly one produces a loss spike. The
other four are invisible. Two rules decide it:

  * PARITY. The catseye round trip is a retroreflector and the lens
    aberration is an even function of radius, so it can only couple orders
    differing by an EVEN number. Every odd-q degeneracy is forbidden by
    symmetry before it can do any harm.
  * COUPLING ORDER. Among the even ones, the aberration is dominated by its
    spherical `r^4` term, which drives dn = 4 (and dn = 2). Reaching dn = 6
    needs the much weaker `r^6` term. So q = 4 bites hard and q = 6 barely
    registers.

NOT BECAUSE THE MODE GOT BIGGER. At the q = 4 degeneracy the fundamental is
at its SMALLEST in the whole window -- `w_S1` is flat to four digits across
the spike and `a/w` never moves -- so the Gaussian clip law
`2 exp(-2a^2/w^2)` predicts a perfectly smooth loss there and misses the
spike by a factor of 5000. The script divides the solved loss by that law
precisely to subtract the ordinary clipping trend; what is left is the
degeneracy, standing alone.

WHAT IS ACTUALLY LOST. The eigenmode's CONTENT changes. Off degeneracy the
aberration couples the fundamental to order n+4 weakly, suppressed by their
phase mismatch. On degeneracy the mismatch is zero, the coupling is
resonant, and the eigenmode acquires a real admixture of high-order modes
whose skirts reach much further out in radius -- the n = 8 content rises
four orders of magnitude. THAT is what the stop clips.

THE PROOF. Imagine the lens were infinitely large and could not clip at
all: the spike leaves. The script runs the degeneracy twice over a ladder
of N_max -- once at a realistic stop, once with the stop pushed so far
outside the mode that nothing is ever intercepted -- and the no-clipping
loss falls towards zero while the realistic one converges to a real value.
A round trip that clips nothing is unitary however degenerate it is.
Degeneracy alone costs nothing; degeneracy plus a stop costs a lot.

    python3 examples/05_degeneracies.py          # ~2 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fractions import Fraction

import common as C
import catseye_fox_li as cfl

L_CAVITY = 500.0            # mm
AP_WORK = 1.5               # mm, a working stop: a/w ~ 3
AP_NOCLIP = 20.0            # mm, so far outside the mode nothing clips
N_SCAN = 20
N_LADDER = (10, 12, 14, 16, 20, 24, 28)
N_CONTENT = 20
Q_MAX = 6


def clip_law(a, w):
    """Ordinary Gaussian clipping -- the smooth trend to divide out."""
    return 2.0 * np.exp(-2.0 * a ** 2 / w ** 2)


def predict(eps, psi, q_max=Q_MAX):
    """Every eps where q*psi = 2 pi p, q <= q_max. ABCD only, no solve."""
    out = []
    for q in range(2, q_max + 1):
        v = q * psi
        for i in np.nonzero(np.diff(np.floor(v)))[0]:
            p = int(np.floor(v[i + 1]))
            if Fraction(p, q).denominator != q:
                continue                    # already caught at smaller q
            f = (p / q - psi[i]) / (psi[i + 1] - psi[i])
            out.append(dict(eps=eps[i] + f * (eps[i + 1] - eps[i]),
                            p=p, q=q, ratio=p / q))
    return sorted(out, key=lambda d: d['eps'])


def modal_content(v, N_max):
    """Power per total transverse order n = nx + ny."""
    c = np.abs(v.reshape(N_max, N_max)) ** 2
    out = np.zeros(2 * N_max - 1)
    for nx in range(N_max):
        for ny in range(N_max):
            out[nx + ny] += c[nx, ny]
    return out / out.sum()


def main():
    print("Example 5 -- transverse-mode degeneracies "
          "(ideal asphere, no coating)\n")
    eps_edge = cfl.f_eff ** 2 / L_CAVITY

    # --- coarse pass: the Gouy phase, and the prediction ---------------
    coarse = np.linspace(0.002, eps_edge * 0.998, 400)
    cg = [(e, C.simple_geometry(e, L_CAVITY)) for e in coarse]
    cg = [(e, g) for e, g in cg if g is not None]
    e_c = np.array([e for e, _ in cg])
    psi_c = np.array([g['gouy_RT'] for _, g in cg]) / (2 * np.pi)

    print(f"  {L_CAVITY:.0f} mm arm, window 0 .. {eps_edge*1e3:.0f} um")
    print(f"  psi/2pi runs {psi_c.min():.4f} .. {psi_c.max():.4f}\n")

    degs = predict(e_c, psi_c)
    print(f"  PREDICTED from the ABCD trace alone, before any solve:")
    for d in degs:
        par = "even -- allowed" if d['q'] % 2 == 0 else "odd  -- PARITY FORBIDDEN"
        print(f"    eps = {d['eps']*1e3:7.2f} um   psi/2pi = {d['p']}/{d['q']}"
              f" = {d['ratio']:.4f}   n+{d['q']}   {par}")

    # --- sample densely where we predicted something -------------------
    pts = [np.linspace(0.002, eps_edge * 0.998, 160)]
    for d in degs:
        pts.append(np.linspace(d['eps'] - 0.004, d['eps'] + 0.004, 41))
    eps = np.unique(np.concatenate(pts))
    eps = eps[(eps > 0.002) & (eps < eps_edge * 0.998)]

    geo = [(e, C.simple_geometry(e, L_CAVITY)) for e in eps]
    geo = [(e, g) for e, g in geo if g is not None]
    eps = np.array([e for e, _ in geo])
    w = np.array([g['w_S1'] for _, g in geo])
    psi = np.array([g['gouy_RT'] for _, g in geo]) / (2 * np.pi)

    print(f"\n  solving {len(eps)} points at a = {AP_WORK} mm, "
          f"N_max = {N_SCAN} (dense near each prediction)...")
    sc = C.cached('05_degeneracies_scan', lambda: [
        (r[0], r[3]) for r in (
            C.solve_fundamental(dict(g, aperture_radius=AP_WORK),
                                N_max=N_SCAN, mode='weyl')
            for _, g in geo)])
    loss = np.array([r[0] for r in sc])
    was_dom = np.array([r[1] for r in sc])
    est = clip_law(AP_WORK, w)
    excess = loss / est          # ordinary clipping divided out

    print(f"\n  loss / Gaussian-clip law, at each predicted degeneracy")
    print(f"  (this ratio is ~1 wherever the loss is ordinary clipping)\n")
    print(f"    {'eps (um)':>9} {'n+q':>5} {'parity':>7} {'w_S1':>7} "
          f"{'a/w':>6} {'loss':>11} {'excess':>9}")
    for d in degs:
        i = int(np.argmin(np.abs(eps - d['eps'])))
        j = slice(max(0, i - 6), i + 7)
        k = j.start + int(np.argmax(excess[j]))
        d['excess'] = excess[k]
        d['loss'] = loss[k]
        d['eps_meas'] = eps[k]
        print(f"    {d['eps']*1e3:9.2f} {('n+%d' % d['q']):>5} "
              f"{('even' if d['q'] % 2 == 0 else 'odd'):>7} {w[k]:7.4f} "
              f"{AP_WORK/w[k]:6.2f} {loss[k]:11.3e} {excess[k]:8.0f}x")
    base = np.median(excess)
    print(f"    {'(typical)':>9} {'':>5} {'':>7} {'':>7} {'':>6} "
          f"{'':>11} {base:8.1f}x")

    strongest = max(degs, key=lambda d: d['excess'])
    q = strongest['q']
    print(f"\n  Only n+{q} does anything: {strongest['excess']:.0f}x the "
          f"ordinary clipping, while every")
    print(f"  other predicted degeneracy sits within a factor of a few of "
          f"it. The odd-q")
    print(f"  ones are forbidden outright -- the aberration is even in "
          f"radius and the")
    print(f"  catseye is a retroreflector, so only even dn couples. Among "
          f"the even ones,")
    print(f"  the r^4 (spherical) term drives dn = 4; dn = 6 needs r^6 and "
          f"is far weaker.")

    # --- is it clipping? repeat with a lens that cannot clip ----------
    e_on = strongest['eps_meas']
    e_off = e_on - 0.0045
    g_on = C.simple_geometry(e_on, L_CAVITY)
    g_off = C.simple_geometry(e_off, L_CAVITY)
    print(f"\n  Is it clipping? Compare eps = {e_on*1e3:.2f} um (on) with "
          f"{e_off*1e3:.2f} um (off).")
    print(f"  w_S1 = {g_on['w_S1']:.4f} vs {g_off['w_S1']:.4f} mm -- the "
          f"fundamental is the same size.\n")
    print(f"     {'N_max':>6} {'a=%.1f on' % AP_WORK:>12} "
          f"{'a=%.1f off' % AP_WORK:>12} {'no clip, on':>12} "
          f"{'no clip, off':>12}")
    lad = {k: [] for k in ('wk_on', 'wk_off', 'op_on', 'op_off')}
    for N in N_LADDER:
        row = [C.solve_fundamental(dict(gg, aperture_radius=a),
                                   N_max=N, mode='weyl')[0]
               for gg, a in ((g_on, AP_WORK), (g_off, AP_WORK),
                             (g_on, AP_NOCLIP), (g_off, AP_NOCLIP))]
        for k, v in zip(('wk_on', 'wk_off', 'op_on', 'op_off'), row):
            lad[k].append(v)
        print(f"     {N:6d} {row[0]:12.3e} {row[1]:12.3e} "
              f"{row[2]:12.3e} {row[3]:12.3e}")

    c_on, c_off = lad['wk_on'][-1], lad['wk_off'][-1]
    print(f"\n     With the stop, on degeneracy:  {c_on:.2e}  "
          f"-> F = {C.finesse(c_on):.0f}")
    print(f"     With the stop, off:            {c_off:.2e}  "
          f"-> F = {C.finesse(c_off):.0f}")
    print(f"     Lens unable to clip, on:       {lad['op_on'][-1]:.1e}, "
          f"and still falling with N_max.")
    print(f"     A round trip that clips nothing is unitary no matter how")
    print(f"     degenerate it is, so that last column is basis truncation,")
    print(f"     not physics. The degeneracy costs nothing on its own; the")
    print(f"     stop cutting the content it mixes in costs everything.")

    # --- what the eigenmode is made of ---------------------------------
    l_on, _, v_on, dom_on = C.solve_fundamental(
        dict(g_on, aperture_radius=AP_WORK), N_max=N_CONTENT, mode='weyl')
    l_off, _, v_off, dom_off = C.solve_fundamental(
        dict(g_off, aperture_radius=AP_WORK), N_max=N_CONTENT, mode='weyl')
    m_on, m_off = modal_content(v_on, N_CONTENT), modal_content(v_off,
                                                                N_CONTENT)
    print(f"\n  Eigenmode content by transverse order (N_max = {N_CONTENT}):")
    print(f"     {'n':>3} {'off':>12} {'on':>12} {'ratio':>9}")
    for n in range(0, 3 * q + 1):
        if m_off[n] < 1e-20 and m_on[n] < 1e-20:
            continue                        # parity-forbidden, exactly zero
        tag = f'  <- multiple of {q}' if n and n % q == 0 else ''
        print(f"     {n:3d} {m_off[n]:12.3e} {m_on[n]:12.3e} "
              f"{m_on[n]/m_off[n]:8.0f}x{tag}")
    hi_on, hi_off = m_on[1:].sum(), m_off[1:].sum()
    print(f"     power outside the n=0 component: {hi_off:.2e} off -> "
          f"{hi_on:.2e} on  ({hi_on/hi_off:.0f}x)")
    print(f"\n  Odd orders are empty to ~1e-24 in BOTH: the fundamental has")
    print(f"  even parity and the aberration is even, so it can only ever")
    print(f"  mix with even orders. That is the selection rule, read")
    print(f"  straight off the eigenvector.")
    if not dom_on:
        print(f"\n  AND the fundamental is no longer the surviving mode.")
        print(f"  Off degeneracy it is the lowest-loss mode in the cavity.")
        print(f"  On it, the fundamental is hurt so much more than some")
        print(f"  other family that |lambda|_max belongs to a different")
        print(f"  mode entirely -- which is why this example tracks the")
        print(f"  fundamental by its overlap on (0,0) rather than by")
        print(f"  taking the largest eigenvalue. Taking the largest would")
        print(f"  have quietly reported a different mode's loss here.")

    _plot(eps, psi, w, loss, est, excess, degs, strongest, lad,
          m_on, m_off, e_on, e_off)


def _plot(eps, psi, w, loss, est, excess, degs, strongest, lad,
          m_on, m_off, e_on, e_off):
    q = strongest['q']
    fig = plt.figure(figsize=(12.8, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28,
                          left=0.06, right=0.98, top=0.855, bottom=0.07)

    # (a) Gouy phase and the predicted crossings
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(eps * 1e3, psi, '-', color='#1f77b4', lw=1.8)
    for d in degs:
        even = d['q'] % 2 == 0
        col = '#d98f7d' if even else '0.65'
        ax.axhline(d['ratio'], color='0.9', lw=0.8, zorder=0)
        ax.plot(d['eps'] * 1e3, d['ratio'], 'o' if even else 'x',
                color=col, ms=7, mew=2)
        ax.annotate(f"{d['p']}/{d['q']}", (d['eps'] * 1e3, d['ratio']),
                    textcoords='offset points', xytext=(6, -11),
                    fontsize=14, color='#8a4a38' if even else '0.45')
    ax.plot([], [], 'o', color='#d98f7d', ms=7, label='even q — allowed')
    ax.plot([], [], 'x', color='0.65', ms=7, mew=2,
            label='odd q — parity forbidden')
    ax.set_xlabel('eps (um)')
    ax.set_ylabel(r'round-trip Gouy phase  $\psi / 2\pi$')
    ax.set_title(r'Predicted, not fitted:' '\n'
                 r'$n{+}q$ resonates where $q\psi = 2\pi p$')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)

    # (b) the loss, against the ordinary clipping law
    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(eps * 1e3, loss, '-', color='#1f77b4', lw=1.4,
                label=f'solver, a = {AP_WORK} mm')
    ax.semilogy(eps * 1e3, est, ':', color='0.35', lw=1.6,
                label=r'Gaussian clip  $2e^{-2a^2/w^2}$')
    for d in degs:
        even = d['q'] % 2 == 0
        ax.axvline(d['eps'] * 1e3, color='#d98f7d' if even else '0.78',
                   lw=1.1 if even else 0.9, alpha=0.9)
        ax.annotate(f"n+{d['q']}", (d['eps'] * 1e3, loss.max() * 2.2),
                    rotation=90, fontsize=13, ha='right', va='top',
                    color='#8a4a38' if even else '0.5')
    ax.set_ylim(loss[loss > 0].min() / 4, loss.max() * 9)
    ax.set_xlabel('eps (um)')
    ax.set_ylabel('round-trip loss')
    ax.set_title('Ideal asphere and coating:\nthe loss spikes anyway')
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3, which='both')

    # (c) excess over the clipping law — the trend removed
    ax = fig.add_subplot(gs[1, 0])
    ax.semilogy(eps * 1e3, excess, '-', color='#7dc98f', lw=1.5)
    ax.axhline(1.0, color='0.35', ls='--', lw=1.2,
               label='ordinary clipping')
    for d in degs:
        even = d['q'] % 2 == 0
        ax.axvline(d['eps'] * 1e3, color='#d98f7d' if even else '0.8',
                   lw=1.1 if even else 0.9, alpha=0.9)
    ax.annotate(f"n+{q}\n{strongest['excess']:.0f}x",
                (strongest['eps'] * 1e3, strongest['excess']),
                textcoords='offset points', xytext=(10, -4), fontsize=15,
                color='#8a4a38')
    ax.set_xlabel('eps (um)')
    ax.set_ylabel('loss / Gaussian-clip law')
    ax.set_title('Divide out ordinary clipping:\none degeneracy is left')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, which='both')

    # (d) the eigenmode content
    ax = fig.add_subplot(gs[1, 1])
    n = np.arange(len(m_on))
    keep = n <= 3 * q + 2
    wd = 0.4
    ax.bar(n[keep] - wd / 2, np.maximum(m_off[keep], 1e-18), wd,
           color='0.65', label=f'off  (eps = {e_off*1e3:.1f} um)')
    ax.bar(n[keep] + wd / 2, np.maximum(m_on[keep], 1e-18), wd,
           color='#d98f7d', label=f'on   (eps = {e_on*1e3:.1f} um)')
    for m in range(q, 3 * q + 1, q):
        ax.axvline(m, color='#8a4a38', lw=0.9, ls=':', alpha=0.8)
    ax.set_yscale('log')
    ax.set_ylim(1e-18, 4)
    ax.set_xlabel('transverse order  n = nx + ny')
    ax.set_ylabel('fraction of eigenmode power')
    ax.set_title(f'On degeneracy the mode takes on order n+{q} and its\n'
                 f'multiples; odd orders stay empty (parity)')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y', which='both')

    fig.suptitle('Transverse-mode degeneracies with a perfect asphere: '
                 'predicted from the Gouy phase, paid for at the aperture',
                 y=0.985)
    C.savefig(fig, '05_degeneracies.png')


if __name__ == '__main__':
    main()
