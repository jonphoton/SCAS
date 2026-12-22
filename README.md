# SCAS — Simonlab CavityArray Simulator

SCAS computes the **diffraction-limited eigenmodes and finesse** of catseye
Fabry-Perot cavities built around thick aspheric singlets, including the
cavity-array geometry: an asphere, a tube lens and a microlens array
sandwiched between two planar mirrors.

The answer comes from the dominant eigenvalue of a round-trip operator
built in a 2D Hermite-Gaussian basis — no spatial grid, because fractional
Fourier transforms are diagonal in that basis. What it keeps:

- wavefront aberration by vectorized ray tracing through aspheric surfaces,
  including coordinate remapping, the Jacobian and TIR
- angle-dependent Seidel cross-terms, Weyl-quantized
- polarization-dependent AR coating transmission, by thin-film transfer
  matrix, with the ALD and IBS deposition processes distinguished
- measured surface height maps, or random band-limited form error
- finite apertures at the lens, the tube and the array cell

![the app](images/app_screenshot.png)

---

## Quick start

```bash
python3 -m pip install -r requirements.txt

# the app
cd src && python3 gui_finesse_sweep.py

# or the examples, which need no interaction
python3 examples/01_simple_catseye.py        # ~20 s, checks the install
python3 examples/02_cavity_array.py          # ~30 s, the headline result
```

- **[docs/GUIDE.md](docs/GUIDE.md)** — how to use the repo, how to drive it
  from Python, and the five things that decide whether a finesse out of it
  means anything.
- **[docs/MODES.md](docs/MODES.md)** — every mode and switch, what it
  changes, and when it is worth the cost.
- **[docs/wavetrace_technical_note.pdf](docs/wavetrace_technical_note.pdf)**
  — the algorithms: the ABCD foundation, the modal solver, the multi-screen
  decomposition, the catseye operator hierarchy, the coating model.
- **[docs/frft_screens_note.pdf](docs/frft_screens_note.pdf)** — derivation
  of the multi-screen FrFT decomposition.

---

## The two geometries

### Simple catseye

```
M1 ----d1 (long arm)---- S1[Asphere]S2 --d2 = BFD + eps-- M2
```

Two flat mirrors with the asphere near M2. Displacing M2 by `eps` walks the
cavity through a stability window running from 0 to about `f^2 / L`.

### Cavity array

```
M1(planar) --d1-- S2[Asphere]S1 --d_tele-- [Tube] --d_relay--
                                [Lenslet] --d_micro-- M2(planar)
```

The asphere is flipped so it sits in the catseye arm carrying the small
waist on M1; the tube lens and the microlens array form a magnifying
telescope toward M2. Every lenslet sees the same geometry, so one cell is
solved and the array pitch enters as an aperture.

Nothing in the build is hand-entered — `d_tele`, `d_relay` and `d1` are all
solved from the two lens prescriptions.

---

## The worked example

`examples/02_cavity_array.py` runs the stock build — the AFL12-18 asphere,
the LA4579 f = 304 mm tube lens, a 4.8 mm lenslet at `beta = 0.5`, between
two planar mirrors — with the shipped 5-layer AR stack and the **measured**
height maps of the asphere's two surfaces in `data/`.

![cavity array](images/02_cavity_array.png)

```
  mode
    w at S1     2.1880 mm
    w at M1     1.1460 um
    aperture    4.7726 mm at S1  (a/w = 2.181)
    binding     the lenslet cell

  finesse at eps = 0, N_max = 14, IBS coating
    case              round-trip loss    finesse
    ideal                  7.7081e-05      40756
    + AR coating           4.5401e-03        690
    + form error           6.4308e-03        487
    + both                 1.0888e-02        287
```

Three things fall out of that, and each has its own example:

- **The geometry is not the limit** — it is 0.7% of the loss. The coating
  and the surface are 41% and 58%.
- **The binding aperture is the array cell, not the lens.** The 150.6 um
  cell maps to 4.77 mm at S1, inside the asphere's 5.625 mm rim, so the
  array pitch sets the clipping.
- **The two channels behave differently across the stability window.** The
  form-error finesse is flat to 20%; the coating varies 80-fold, because
  its loss is an angle-of-incidence effect and the mode grows near the
  window edges.

### Where the loss goes

![loss budget](images/03_loss_budget.png)

`examples/03_loss_budget.py` separates the apertures, the two measured
surfaces and the two deposition processes, then scales the measured map to
extract the law and invert it:

```
  d_loss = 1.2522e-05 * RMS_nm^2        (worst residual 3.9%)

   target F   S1 RMS needed  re-solved F
       1000          15.52 nm          998
       5000           6.52 nm         4996
      20000           2.41 nm        19957
```

against the 22.55 nm the measured surface actually has. S2's contribution
is below the solver's floor despite an RMS only 1.7x smaller — the ray
trace compresses S1 radii into smaller S2 radii, so the mode's outer skirt
never reaches most of what was measured there.

### Which spatial frequencies cost the power

![form error spectrum](images/04_form_error_spectrum.png)

`examples/04_form_error_spectrum.py` splits the measured map into octaves.
The spectrum is **flat per octave** from 0.2 to 25 cyc/mm at 6-10 nm each —
broadband tooling ripple, not figure error — so no single band carries the
loss and removing any one of them barely moves the finesse. Polishing out
everything coarser than 2.5 mm period takes F from 489 to 549.

The left panel is the check that makes the rest believable: a pure
sinusoid of amplitude `A` must cost exactly `A^2` per round trip once its
scatter clears the cavity's acceptance. The chain returns 1.000, flat in
`A` to 0.1%.

### And the baseline

![simple catseye](images/01_simple_catseye.png)

`examples/01_simple_catseye.py` is the install check, and it is also where
the solver's own numerical floor is on display: against the analytic
Gaussian clip estimate the solver tracks to 20% where clipping is real, and
flattens onto a `~1e-9` floor where the estimate plunges past it. Any
finesse within a couple of decades of that floor is fiction.

---

## What ships

| | |
|---|---|
| `src/` | the solver and the app |
| `data/` | measured height maps of the asphere's S1 and S2, `(x_mm, y_mm, height_error_nm)` on a ~15 um lattice over r <= 5.4 mm |
| `examples/` | the four demos above, plus `common.py`, the shared setup |
| `images/` | app screenshots and the figures the examples produce |
| `docs/` | the guide, the mode reference, and the two technical notes |

Lens prescriptions are Zemax `.zmx`; `Load Lens` and `Load Relay` in the
app swap in any other and recompute every derived distance.

---

## A note on reading finesse numbers

Four of them, in order of how often they bite:

1. **A phase screen is unitary.** Form error is not itself a loss — in a
   cavity with no apertures an aberrated mode is still an eigenmode and
   costs nothing. It becomes loss only where the scattered light is thrown
   away. Never quote a form-error finesse without the aperture set.
2. **`N_max` errs one way.** The basis bounds how much scattered light it
   can hold, so an under-resolved basis counts scattering as loss and
   overestimates it. A finesse that keeps rising with `N_max` has not
   converged.
3. **The quadrature converges separately from the basis.** A grid coarser
   than the measurement aliases away the mid spatial frequencies, which
   are exactly what scatters.
4. **There is a floor.** Around `1e-9` in round-trip loss at `N_max = 14`.

[docs/GUIDE.md](docs/GUIDE.md) has the long version.

---

## Requirements

Python 3.9+, NumPy, SciPy, Matplotlib, Tkinter. On macOS use a Homebrew or
python.org Python — the system one's Tk is too old to behave.
