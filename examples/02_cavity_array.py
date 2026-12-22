#!/usr/bin/env python3
"""Example 2 -- the cavity array, with the AR coating and the MEASURED form
error of the asphere. This is the headline configuration.

    M1(planar) --d1-- [S2 asphere S1] --d_tele-- [tube] --d_relay--
                                    [lenslet] --d_micro-- M2(planar)

Nothing below is hand-entered. d_tele, d_relay and d1 are solved from the
two lens prescriptions (`common.config`), the form error is read from the
measured height maps in `data/`, and the coating is the 5-layer AR stack in
`src/default_AR_coating.json`.

The run reports the finesse four ways, because the interesting number is not
any one of them but how far apart they are:

    ideal                     geometry and apertures only
    + AR coating              vector Weyl, polarization-resolved
    + measured form error     scalar Weyl, unitary screen crossed twice
    + both

and then sweeps eps across the stability window, where the two loss channels
behave quite differently: the form error is flat and the coating is not.

    python3 examples/02_cavity_array.py          # ~1 min
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

N_MAX = 14
N_QUAD = 800            # quadrature points across the measured disk
EPS_SWEEP = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4]) * 1e-3    # mm
METHOD = 'IBS'          # deposition process of the AR stack


def main():
    print("Example 2 -- the cavity array\n")

    cfg = C.config()
    g = C.geometry(cfg)
    if g is None:
        raise SystemExit("centred build came back unstable -- check the install")

    print("  build (all solved from the .zmx prescriptions)")
    print(f"    asphere     f = {cfg['f_asph']:.3f} mm, "
          f"rim = {cfg['ap_asph']:.3f} mm, flipped (S2 faces M1)")
    print(f"    tube        {cfg['tube_name']}, f = {cfg['f_tube']:.2f} mm")
    print(f"    lenslet     f_u = {cfg['f_micro']:.2f} mm, "
          f"beta = {cfg['beta']:.2f}")
    print(f"    d1          {cfg['L_cavity']:.3f} mm   (centre of the window)")
    print(f"    d_tele      {cfg['d_tele']:.3f} mm")
    print(f"    d_relay     {cfg['d_relay']:.3f} mm")
    print(f"    d_micro     {cfg['d_micro']:.3f} mm")
    print()
    print("  mode")
    print(f"    w at S1     {g['w_S1']:.4f} mm")
    print(f"    w at M1     {g['w_M1']*1e3:.4f} um")
    print(f"    aperture    {g['aperture_radius']:.4f} mm at S1  "
          f"(a/w = {g['aperture_radius']/g['w_S1']:.3f})")
    which = ("the lenslet cell" if g['aperture_radius'] < cfg['ap_asph'] - 1e-9
             else "the asphere rim")
    print(f"    binding     {which}")
    print()

    s1 = C.map_stats(C.S1_CSV)
    s2 = C.map_stats(C.S2_CSV)
    print("  measured form error (over the measured disk)")
    for nm, st in (('S1 (aspheric front)', s1), ('S2 (spherical back)', s2)):
        print(f"    {nm:22s} {st['rms_nm']:6.2f} nm RMS, "
              f"{st['pv_nm']:6.2f} nm PV, r <= {st['r_support_mm']:.3f} mm, "
              f"{st['dx_um']:.1f} um sampling")
    print(f"    -> single pass        {s1['rms_waves_1pass']:.4f} waves RMS "
          f"from S1 alone, at {C.WL_NM:.0f} nm")
    print()

    coat = C.coating_tables(METHOD)
    F_screen = C.form_matrix(N_MAX, g['w_S1'], n_quad=N_QUAD)

    cases = [
        ('ideal',              dict(mode='weyl')),
        ('+ AR coating',       dict(mode='vector', coatings=coat)),
        ('+ form error',       dict(mode='weyl', F=F_screen)),
        ('+ both',             dict(mode='vector', coatings=coat,
                                    F=F_screen)),
    ]

    print(f"  finesse at eps = 0, N_max = {N_MAX}, {METHOD} coating")
    print(f"    {'case':16s} {'round-trip loss':>16} {'finesse':>10}")
    budget = {}
    for name, kw in cases:
        _, loss, F = C.solve(g, N_max=N_MAX, **kw)
        budget[name] = (loss, F)
        print(f"    {name:16s} {loss:16.4e} {F:10.0f}")

    l_ideal = budget['ideal'][0]
    l_coat = budget['+ AR coating'][0] - l_ideal
    l_form = budget['+ form error'][0] - l_ideal
    l_both = budget['+ both'][0]
    print()
    print("  where the loss goes")
    print(f"    geometry + apertures  {l_ideal:10.3e}  "
          f"{100*l_ideal/l_both:5.1f}%")
    print(f"    AR coating            {l_coat:10.3e}  "
          f"{100*l_coat/l_both:5.1f}%")
    print(f"    asphere form error    {l_form:10.3e}  "
          f"{100*l_form/l_both:5.1f}%")
    print(f"    {'(sum)':21s} {l_ideal+l_coat+l_form:10.3e}  "
          f"against {l_both:.3e} solved together")

    # eps sweep: does the answer move across the stability window?
    print()
    print(f"  eps sweep ({len(EPS_SWEEP)} points across the window)")
    sweep = {name: [] for name, _ in cases}
    eps_live, w_live = [], []
    for eps in EPS_SWEEP:
        ge = C.geometry(cfg, eps=eps)
        if ge is None:
            continue
        eps_live.append(eps)
        w_live.append(ge['w_S1'])
        Fe = C.form_matrix(N_MAX, ge['w_S1'], n_quad=N_QUAD)
        for name, kw in cases:
            kw2 = dict(kw)
            if kw2.pop('F', None) is not None:
                kw2['F'] = Fe
            sweep[name].append(C.solve(ge, N_max=N_MAX, **kw2)[2])
    eps_live = np.array(eps_live)
    w_live = np.array(w_live)
    print(f"    w_S1 runs {w_live.min():.3f} .. {w_live.max():.3f} mm "
          f"(a/w {g['aperture_radius']/w_live.max():.2f} .. "
          f"{g['aperture_radius']/w_live.min():.2f})")
    for name, _ in cases:
        v = np.array(sweep[name])
        print(f"    {name:16s} F = {v.min():9.0f} .. {v.max():<9.0f}  "
              f"(x{v.max()/max(v.min(),1e-9):.1f} across the window)")

    v_form = np.array(sweep['+ form error'])
    v_coat = np.array(sweep['+ AR coating'])
    print()
    print("  Two different behaviours, and the difference is the physics:")
    print(f"    form error is FLAT (x{v_form.max()/v_form.min():.1f}). It is a")
    print("      fixed height map, so the phase it imprints does not care")
    print("      about eps; it already dominates its own budget, so moving")
    print("      within the window cannot help.")
    print(f"    coating is NOT (x{v_coat.max()/v_coat.min():.0f}). Its loss is")
    print("      an angle-of-incidence effect, and near the edges of the")
    print("      window w_S1 balloons, pushing the mode onto steeper parts")
    print("      of the asphere where an IBS stack is most detuned.")
    print("  So the build wants to sit near the centre of the window, and")
    print("  there the two channels are comparable. See example 3 for how")
    print("  they combine, and example 4 for which spatial frequencies of")
    print("  the form error actually cost the power.")

    _plot(cfg, g, budget, eps_live, sweep, cases, s1, F_screen)


def _plot(cfg, g, budget, eps_live, sweep, cases, s1, F_screen):
    fig = plt.figure(figsize=(15.6, 9.4))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.55,
                      left=0.05, right=0.985, top=0.855,
                      bottom=0.07)

    # (a) the measured S1 height map
    ax = fig.add_subplot(gs[0, 0])
    H, xs, r_sup = C.load_map(C.S1_CSV)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    Hm = np.where(np.hypot(X, Y) <= r_sup, H, np.nan)
    lim = np.nanpercentile(np.abs(Hm), 99)
    im = ax.imshow(Hm.T, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim,
                   extent=[xs[0], xs[-1], xs[0], xs[-1]],
                   interpolation='nearest')
    ax.add_patch(plt.Circle((0, 0), g['aperture_radius'], fill=False,
                            color='k', lw=1.2, ls='--'))
    ax.add_patch(plt.Circle((0, 0), g['w_S1'], fill=False, color='k',
                            lw=1.0, ls=':'))
    ax.set_title(f"Measured S1 height error\n{s1['rms_nm']:.1f} nm RMS, "
                 f"{s1['pv_nm']:.0f} nm PV", fontsize=13)
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    fig.colorbar(im, ax=ax, fraction=0.046, label='height error (nm)')

    # (b) the eigenmode at S1, ideal vs fully loaded
    coat = C.coating_tables(METHOD)
    _, _, _, v0 = C.solve_evec(g, N_max=N_MAX, mode='weyl')
    _, _, _, v1 = C.solve_evec(g, N_max=N_MAX, mode='vector',
                               coatings=coat, F=F_screen)
    ax = fig.add_subplot(gs[0, 1])
    I0, ext = C.mode_intensity(v0, N_MAX, g['w_S1'], half_width=2.6)
    I1, _ = C.mode_intensity(v1, N_MAX, g['w_S1'], half_width=2.6)
    n = I0.shape[0]
    cut = np.linspace(-ext, ext, n)
    ax.semilogy(cut, I0[n // 2, :] / I0.max(), '-', color='#1f77b4', lw=1.6,
                label='ideal')
    ax.semilogy(cut, I1[n // 2, :] / I1.max(), '-', color='#d98f7d', lw=1.6,
                label='+ coating + form error')
    ax.axvline(g['aperture_radius'], color='k', ls='--', lw=1)
    ax.axvline(-g['aperture_radius'], color='k', ls='--', lw=1)
    ax.set_ylim(1e-9, 2)
    ax.set_xlabel('x at S1 (mm)')
    ax.set_ylabel('normalised intensity')
    ax.set_title('Eigenmode cut at S1\n(dashed: the lenslet cell)',
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')

    # (c) loss budget
    ax = fig.add_subplot(gs[0, 2])
    l_ideal = budget['ideal'][0]
    parts = [('geometry\n+ apertures', l_ideal, '#1f77b4'),
             ('AR coating', budget['+ AR coating'][0] - l_ideal, '#7dc98f'),
             ('asphere\nform error', budget['+ form error'][0] - l_ideal,
              '#d98f7d')]
    ax.bar([p[0] for p in parts], [max(p[1], 1e-12) for p in parts],
           color=[p[2] for p in parts])
    ax.set_yscale('log')
    ax.set_ylabel('round-trip loss')
    tot = budget['+ both'][0]
    for i, p in enumerate(parts):
        ax.text(i, max(p[1], 1e-12) * 1.25, f"{100*p[1]/tot:.1f}%",
                ha='center', fontsize=12)
    ax.set_title(f"Loss budget at eps = 0\ntotal F = {budget['+ both'][1]:.0f}",
                 fontsize=13)
    ax.grid(True, alpha=0.3, axis='y', which='both')

    # (d) finesse across the stability window
    ax = fig.add_subplot(gs[1, :2])
    cols = {'ideal': '#1f77b4', '+ AR coating': '#7dc98f',
            '+ form error': '#d98f7d', '+ both': '#000000'}
    for name, _ in cases:
        ax.semilogy(eps_live * 1e3, sweep[name], 'o-', ms=4, lw=1.6,
                    color=cols[name], label=name)
    ax.set_xlabel('eps (um)')
    ax.set_ylabel('Finesse')
    ax.set_title('Finesse across the stability window', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')

    # (e) the numbers
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    lines = [f"N_max = {N_MAX}, n_quad = {N_QUAD}",
             f"coating: {METHOD}, 5-layer AR", "",
             f"{'case':16s}{'F':>9}"]
    for name, _ in cases:
        lines.append(f"{name:16s}{budget[name][1]:9.0f}")
    lines += ["",
              f"w_S1      {g['w_S1']:.4f} mm",
              f"w_M1      {g['w_M1']*1e3:.3f} um",
              f"aperture  {g['aperture_radius']:.4f} mm",
              f"a / w     {g['aperture_radius']/g['w_S1']:.3f}",
              f"S1 RMS    {s1['rms_nm']:.2f} nm"]
    ax.text(0.0, 1.0, "\n".join(lines), va='top', ha='left',
            family='monospace', fontsize=12, transform=ax.transAxes)

    fig.suptitle('Cavity array: asphere + tube lens + microlens array '
                 'between planar mirrors', fontsize=16, y=0.985)
    C.savefig(fig, '02_cavity_array.png')


if __name__ == '__main__':
    main()
