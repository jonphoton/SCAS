#!/usr/bin/env python3
"""Example 3 -- the loss budget, taken apart.

Example 2 showed three numbers. This one asks where each comes from, which
is the question that decides what to spend money on.

Three things get separated here.

1. WHICH APERTURE BINDS. The mode is clipped by whichever of the asphere
   rim, the tube clear aperture and the lenslet cell maps tightest back to
   S1. The code maps all three and keeps the smallest; this prints the
   ladder so the binding one is visible rather than assumed.

2. WHICH SURFACE'S FORM ERROR MATTERS. S1 and S2 both have measured maps,
   and they are not interchangeable: the ray trace through the thick lens
   compresses S1 radii into smaller S2 radii, so the mode's outer skirt
   samples a surface the measurement covers in a much smaller patch.

3. ALD vs IBS. Same stack, different deposition. ALD is conformal, IBS is
   directional and thins as cos(tilt), so on a surface that reaches >30 deg
   of tilt at the rim the IBS stack detunes towards the edge.

Finally the measured S1 RMS is scaled up and down to extract the scaling law
and invert it: how good would the surface have to be for a target finesse.

    python3 examples/03_loss_budget.py           # ~1 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

N_MAX = 14
N_QUAD = 800
GAINS = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
TARGETS = [1000, 2000, 5000, 10000, 20000]


def main():
    print("Example 3 -- the loss budget\n")
    cfg = C.config()
    g = C.geometry(cfg)
    w = g['w_S1']

    # ---------------------------------------------------------- 1. apertures
    print("  1. which aperture binds, all mapped back to S1")
    ladder = [
        ('asphere rim', C.geometry(cfg, ap_micro=0.0, use_tube_ap=False)),
        ('+ tube clear aperture', C.geometry(cfg, ap_micro=0.0)),
        ('+ lenslet cell', C.geometry(cfg)),
    ]
    print(f"    {'aperture set':24s} {'a at S1':>9} {'a/w':>7} "
          f"{'loss':>11} {'F':>9}")
    for name, gg in ladder:
        _, loss, F = C.solve(gg, N_max=N_MAX, mode='weyl')
        print(f"    {name:24s} {gg['aperture_radius']:8.4f}  "
              f"{gg['aperture_radius']/gg['w_S1']:6.3f} {loss:11.3e} "
              f"{F:9.0f}")
    print(f"    the {C.AP_MICRO_DEFAULT*2e3:.1f} um lenslet cell maps to "
          f"{ladder[-1][1]['aperture_radius']:.4f} mm at S1, inside the")
    print(f"    {cfg['ap_asph']:.3f} mm rim -- so the array pitch, not the "
          f"lens, sets the stop.")
    print()

    # -------------------------------------------------------- 2. S1 vs S2
    print("  2. which measured surface costs the power")
    _, l_ideal, F_ideal = C.solve(g, N_max=N_MAX, mode='weyl')
    surf = {}
    print(f"    {'screen':24s} {'RMS (nm)':>9} {'d_loss':>11} {'F':>9}")
    for name, kw, csv in [
            ('S1 only (aspheric)', dict(use_S1=True,  use_S2=False), C.S1_CSV),
            ('S2 only (spherical)', dict(use_S1=False, use_S2=True), C.S2_CSV),
            ('both', dict(use_S1=True,  use_S2=True), None)]:
        F_m = C.form_matrix(N_MAX, w, n_quad=N_QUAD, **kw)
        _, loss, F = C.solve(g, N_max=N_MAX, F=F_m, mode='weyl')
        rms = f"{C.map_stats(csv)['rms_nm']:9.2f}" if csv else f"{'-':>9}"
        surf[name] = (loss - l_ideal, F)
        print(f"    {name:24s} {rms} {loss-l_ideal:11.3e} {F:9.0f}")

    d1, d2 = surf['S1 only (aspheric)'][0], surf['S2 only (spherical)'][0]
    ratio_rms = (C.map_stats(C.S1_CSV)['rms_nm']
                 / C.map_stats(C.S2_CSV)['rms_nm'])
    print(f"    S1 adds {d1:.3e}. S2 adds {d2:+.1e} -- which is NEGATIVE, so")
    print(f"    it is not a small loss but no resolvable loss at all: it sits")
    print(f"    at the solver's floor, and the sign is numerical noise. Do")
    print(f"    not quote a ratio against it. Yet S2's own RMS is only")
    print(f"    {ratio_rms:.1f}x smaller than S1's, so the map alone would not")
    print("    have predicted this. The ray trace is why: r_S2 = trace(r_S1)")
    print("    compresses radii, so the mode's outer skirt lands on a small,")
    print("    smooth inner patch of S2 and never sees most of what was")
    print("    measured there.")
    print()

    # ---------------------------------------------------------- 3. coatings
    print("  3. ALD vs IBS, same 5-layer stack")
    coat = {}
    for m in ('ALD', 'IBS'):
        _, loss, F = C.solve(g, N_max=N_MAX, mode='vector',
                             coatings=C.coating_tables(m))
        coat[m] = (loss - l_ideal, F)
        print(f"    {m:6s} d_loss {loss-l_ideal:10.3e}   F = {F:7.0f}")
    print(f"    IBS costs {coat['IBS'][0]/coat['ALD'][0]:.2f}x what ALD does:")
    print("    the directional deposit thins as cos(tilt), and this asphere")
    print("    passes 30 deg of surface tilt before the rim.")
    print()

    # ------------------------------------------------- 4. the scaling law
    print("  4. scaling the measured S1 map, to get the law and invert it")
    losses = []
    for gain in GAINS:
        F_m = (None if gain == 0 else
               C.form_matrix(N_MAX, w, n_quad=N_QUAD, gain=gain,
                             use_S1=True, use_S2=False))
        _, loss, F = C.solve(g, N_max=N_MAX, F=F_m, mode='weyl')
        losses.append(loss - l_ideal)
        print(f"    gain {gain:4.2f}  ->  RMS "
              f"{gain*C.map_stats(C.S1_CSV)['rms_nm']:6.2f} nm   "
              f"d_loss {loss-l_ideal:10.3e}   F {F:8.0f}")
    losses = np.array(losses)

    rms_nm = GAINS * C.map_stats(C.S1_CSV)['rms_nm']
    # Fit where the screen is weak. phi^2 is the leading term, so the law
    # bends once the screen stops being a perturbation; including gain 1.5
    # and 2.0 would bias k and the spec that comes out of it.
    fit = (GAINS > 0) & (GAINS <= 1.0)
    k = np.sum(losses[fit] * rms_nm[fit] ** 2) / np.sum(rms_nm[fit] ** 4)
    resid = np.abs(losses[fit] - k * rms_nm[fit] ** 2) / losses[fit]
    resid_all = (np.abs(losses[GAINS > 0] - k * rms_nm[GAINS > 0] ** 2)
                 / losses[GAINS > 0])
    print(f"    quadratic fit over gain <= 1:  d_loss = {k:.4e} * RMS_nm^2")
    print(f"      worst residual {resid.max()*100:.1f}% there, "
          f"{resid_all.max()*100:.1f}% once gain 1.5-2.0 are included --")
    print(f"      the law is a weak-screen expansion and bends above that.")
    print("    Quadratic because a weak phase screen scatters an amplitude")
    print("    proportional to phi and a POWER proportional to phi^2; the")
    print("    screen itself is unitary, so none of that is loss until an")
    print("    aperture throws the scattered light away.")
    print()
    print(f"    {'target F':>9} {'S1 RMS needed':>15} {'re-solved F':>12}")
    # The fit gives a starting guess; one Newton step on the solved loss
    # removes the few-percent fit bias, so the quoted RMS is the RMS that
    # actually produces the target when you solve it again.
    rms0 = C.map_stats(C.S1_CSV)['rms_nm']
    needs = []
    for T in TARGETS:
        d_need = np.pi / T - l_ideal
        rms_need = np.sqrt(max(d_need, 0) / k)
        for _ in range(2):
            gain = rms_need / rms0
            F_m = C.form_matrix(N_MAX, w, n_quad=N_QUAD, gain=gain,
                                use_S1=True, use_S2=False)
            _, loss_c, F_chk = C.solve(g, N_max=N_MAX, F=F_m, mode='weyl')
            d_got = loss_c - l_ideal
            if d_got <= 0:
                break
            rms_need *= np.sqrt(d_need / d_got)
        needs.append((T, rms_need, F_chk))
        print(f"    {T:9d} {rms_need:14.2f} nm {F_chk:12.0f}")
    print(f"    against the {C.map_stats(C.S1_CSV)['rms_nm']:.2f} nm this "
          f"surface actually has.")

    _plot(ladder, surf, coat, rms_nm, losses, k, needs, l_ideal, F_ideal)


def _plot(ladder, surf, coat, rms_nm, losses, k, needs, l_ideal, F_ideal):
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.5))

    ax = axes[0]
    names = [n for n, _ in ladder]
    aps = [gg['aperture_radius'] for _, gg in ladder]
    ax.barh(range(len(names)), aps, color=['#1f77b4', '#7dc98f', '#d98f7d'])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.replace('+ ', '+\n') for n in names], fontsize=12)
    for i, a in enumerate(aps):
        ax.text(a + 0.05, i, f'{a:.3f} mm', va='center', fontsize=12)
    ax.set_xlabel('semi-aperture mapped to S1 (mm)')
    ax.set_title('Which aperture binds', fontsize=13)
    ax.set_xlim(0, max(aps) * 1.35)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    labels = ['S1 only', 'S2 only', 'both', 'ALD', 'IBS']
    vals = [surf['S1 only (aspheric)'][0], surf['S2 only (spherical)'][0],
            surf['both'][0], coat['ALD'][0], coat['IBS'][0]]
    cols = ['#d98f7d', '#d98f7d', '#d98f7d', '#7dc98f', '#7dc98f']
    # A bar cannot show "unresolvable". Anything at or below the ideal floor
    # is drawn AS the floor, hatched, and called out -- never as a tiny bar,
    # which would read as a small measured value instead of no value.
    heights, hatches = [], []
    for v in vals:
        below = v <= l_ideal
        heights.append(l_ideal if below else v)
        hatches.append('//' if below else '')
    bars = ax.bar(labels, heights, color=cols)
    for b, h, v in zip(bars, hatches, vals):
        if h:
            b.set_hatch(h)
            b.set_edgecolor('0.3')
            b.set_alpha(0.45)
            ax.text(b.get_x() + b.get_width() / 2, l_ideal * 1.3,
                    f'{v:+.0e}\nbelow floor', ha='center', va='bottom',
                    fontsize=10, color='0.25')
    ax.set_yscale('log')
    ax.set_ylim(l_ideal / 3, max(vals) * 6)
    ax.set_ylabel('added round-trip loss')
    ax.axhline(l_ideal, color='0.4', ls='--', lw=1,
               label=f'ideal floor ({l_ideal:.1e})')
    ax.set_title('Form error (left) vs coating (right)', fontsize=13)
    ax.legend(fontsize=11, loc='upper center')
    ax.grid(True, alpha=0.3, axis='y', which='both')
    ax.tick_params(axis='x', labelsize=9)

    ax = axes[2]
    nz = rms_nm > 0
    ax.loglog(rms_nm[nz], losses[nz], 'o', color='#1f77b4', ms=6,
              label='solved')
    xs = np.logspace(np.log10(rms_nm[nz].min() * 0.6),
                     np.log10(rms_nm.max() * 1.3), 50)
    ax.loglog(xs, k * xs ** 2, '-', color='0.4', lw=1.4,
              label=f'{k:.2e} x RMS$^2$')
    for T, rms_need, _ in needs:
        ax.axvline(rms_need, color='#7dc98f', lw=0.8, alpha=0.7)
        ax.text(rms_need, losses[nz].max() * 1.6, f'F={T//1000}k',
                rotation=90, fontsize=10, ha='right', va='top', color='0.3')
    ax.set_xlabel('S1 whole-aperture RMS (nm)')
    ax.set_ylabel('added round-trip loss')
    ax.set_title('Loss is quadratic in surface RMS', fontsize=13)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle('Cavity array loss budget: apertures, surfaces, coatings, '
                 'and the surface spec they imply', fontsize=16, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    C.savefig(fig, '03_loss_budget.png')


if __name__ == '__main__':
    main()
