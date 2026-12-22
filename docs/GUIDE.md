# Using SCAS

How the repository fits together, how to drive it from the GUI and from
Python, and the handful of ways it is easy to get a wrong number out of it.

For the switches themselves see [MODES.md](MODES.md).

---

## Install

```bash
git clone <repo-url> SCAS
cd SCAS
python3 -m pip install -r requirements.txt
```

Python 3.9 or newer, plus NumPy, SciPy, Matplotlib and Tkinter. Tkinter
ships with most Python builds; on macOS use a Homebrew or python.org
Python rather than the system one, whose Tk is too old to behave.

Check the install with the cheapest example:

```bash
python3 examples/01_simple_catseye.py
```

Twenty seconds, and it writes `images/01_simple_catseye.png`.

---

## Layout

```
src/        the solver and the app
  gui_finesse_sweep.py   the app
  catseye_fox_li.py      thick-lens ABCD, ray tracing, cavity geometry
  hg2d_modal.py          the 2D HG operators and the eigensolve
  seidel_screens.py      cross-term extraction and the multi-screen FrFT
  zemax_parser.py        .zmx prescriptions
  phase_screen_random.py band-limited random form error
  roundtrip_modal.py     LG radial solver (symmetric cavities only)
  huygens_radial.py      direct Huygens-Fresnel propagation
  *.zmx                  AFL12-18 (the original asphericon singlet,
                         used in air -- no window between lens and focus)
                         and LA4579 (tube lens)
  default_AR_coating.json, example_coating_S*.dat
  *.tex                  sources for the PDFs in docs/

data/       measured height maps of the stock asphere's two surfaces
examples/   runnable demos; common.py holds the shared setup
images/     app screenshots and the figures the examples produce
docs/       this guide, MODES.md, and the two technical notes
```

The example scripts import `examples/common.py`, which is the shortest
honest path from the lens files to a finesse. Read it before writing your
own driver — about 150 lines of substance, and it is the same arithmetic
the GUI does.

---

## Driving the app

```bash
cd src
python3 gui_finesse_sweep.py
```

![the app](../images/app_screenshot.png)

The left column is parameters, top to bottom: cavity geometry, the HG 2D
solver and its high-NA approach, the telescope arm, form errors, the
scalar coating stand-ins, the aperture sweep, numerical resolution. The
right side is a 2x2 results grid. The log pane under the buttons records
the configuration actually used — read it, because it reports overrides.

It opens on **Vector Weyl + Telescope + IBS**, the most complete and most
expensive configuration. For everyday work switch the high-NA approach to
**Weyl**: it is the full scalar physics for a few tens of milliseconds per
solve, against a few hundred times that for vector.

Settings persist in `src/.gui_state.json` between sessions. Delete that
file to get the defaults back.

---

## Driving it from Python

```python
import sys; sys.path.insert(0, 'src')
sys.path.insert(0, 'examples')
import common as C

cfg = C.config()                       # the cavity-array build
g   = C.geometry(cfg, eps=0.0)         # geometry at the window centre
lam, loss, F = C.solve(g, N_max=14, mode='weyl')
print(F)                               # ~40800, ideal

F_screen = C.form_matrix(14, g['w_S1'])            # the measured form error
coat     = C.coating_tables('IBS')                 # the AR stack
print(C.solve(g, N_max=14, F=F_screen, mode='vector', coatings=coat)[2])
```

`C.config()` recomputes every distance from the `.zmx` files, so changing a
lens changes the build. To use your own asphere:

```python
import catseye_fox_li as cfl
cfl.set_lens(R1_new=..., k1_new=..., asph1_new={4: ..., 6: ...},
             R2_new=..., ct_new=..., clear_ap_new=..., n_glass_new=...)
cfg = C.config()        # distances re-solve against the new lens
```

`set_lens` recomputes every module-level derived quantity — BFD, the ABCD
matrices, the eigenmode parameters — so call it before building geometry,
not after.

---

## The examples

| Script | Runtime | What it shows |
|---|---|---|
| `01_simple_catseye.py` | ~20 s | The plain catseye, the stability window, and how far down the solver can see before its own numerical floor takes over. Validates clipping against `2 exp(-2 a^2/w^2)`. |
| `02_cavity_array.py` | ~30 s | The headline build. Finesse with the AR coating, with the measured form error, and with both; the loss budget; the sweep across the window. |
| `03_loss_budget.py` | ~30 s | Which aperture binds, which surface's form error matters, ALD vs IBS, and the surface RMS a target finesse would require. |
| `04_form_error_spectrum.py` | ~40 s | The measured map octave by octave, against a known-answer check: a pure sinusoid must cost exactly `A^2` once its scatter clears the aperture. |
| `05_degeneracies.py` | ~2 min | With a perfect lens and perfect coatings, the finesse still drops hard at transverse-mode degeneracies. Predicts them from the Gouy phase, shows only the parity-allowed ones bite, and proves the loss is clipping by repeating it with a lens that cannot
clip. |
| `06_field_of_view.py` | ~2 min | A field-of-view calculation: stability wall (4.45 mm), finesse threshold (1.02 mm) and Strehl threshold (0.91 mm). The focus binds. |
| `07_offaxis_focus.py` | ~2 min | The focus goes comatic while the finesse holds, because the cancelling pair of asphere crossings straddles M1. Also the warning that the modal solver's mode at M1 cannot see this — compute focal quality from the ray-traced pupil. |

Run them from anywhere; they resolve paths relative to the repo.

---

## Getting a right number

Five things decide whether a finesse out of this code means anything.

### 1. Converge `N_max`, and know which way it errs

The basis is `N_max^2` modes and the eigensolve is `O(N_max^6)`. Raise
`N_max` until the answer stops moving. The failure is one-sided: the basis
bounds how much *scattered* light it can hold, so an under-resolved basis
counts scattered power as lost and **overestimates** the loss. A finesse
that rises as you add modes has not converged yet.

### 2. Converge the quadrature too, separately

Projecting a measured map into the basis is a numerical integral, and it
has its own resolution. The maps here are sampled at 15-17 um. A
quadrature grid spanning the full mode extent of +-14 mm at the GUI's
default density steps about 140 um — nearly ten times coarser than the
data, which aliases away the mid and high spatial frequencies that are
exactly what scatters.

`common.form_matrix` avoids this by restricting the quadrature to the
measured disk and using the identity

```
F = I + proj(exp(i phi) - 1)
```

which is exact, because `exp(i phi) - 1` vanishes wherever nothing was
measured. Same integral, every point spent where the screen lives.

### 3. Always say which apertures produced the number

A phase screen is unitary. Form error is not a loss until something throws
the scattered light away, so the same surface on the same cavity gives
very different finesses depending on whether the stop is the asphere rim,
the tube, or the lenslet cell. On the stock build it is the lenslet cell —
4.77 mm mapped back to S1, inside the 5.625 mm rim — so the array pitch,
not the lens, sets the loss. `examples/03_loss_budget.py` prints the
ladder.

### 4. Check against something you already know

Before trusting a new loss mechanism, give the code a problem whose answer
is fixed in advance. For a phase screen: a sinusoid of amplitude `A`
radians must cost exactly `A^2` per round trip once its scatter angle
clears the cavity's acceptance. `examples/04_form_error_spectrum.py` runs
that check and gets 1.000 to three figures, with the ratio flat in `A` to
0.1%. If that check fails, nothing downstream of it is worth reading.

### 4b. Watch for degeneracies before trusting a sweep

A finesse-vs-eps curve with a narrow hole in it is usually not a numerical
glitch. Wherever `q * psi = 2 pi p` for small integers, order `n+q` is
degenerate with the fundamental and the lens aberration mixes them
resonantly instead of perturbatively; the eigenmode picks up high-order
content and the stop clips it. `examples/05_degeneracies.py` predicts the
positions from the ABCD trace alone, before solving, and you should do the
same before reading anything off a sweep.

Two practical consequences. Degeneracies need a **bigger basis** than the
rest of the window, because the eigenmode genuinely contains high-order
content -- `N_max = 14` is fine elsewhere and not fine there. And at a
degeneracy the fundamental may stop being the lowest-loss mode, so taking
`|lambda|_max` quietly reports a different mode; use
`common.solve_fundamental`, which picks by overlap on (0,0) instead.

### 4c. The modal mode at M1 is not the focus

The exact catseye operator replaces the whole `asphere -> M1 -> asphere`
leg with one ray-traced operator. That arm is also the one that inverts the
beam -- its round-trip ABCD has `A = -1` -- so any ODD aberration cancels
*inside* the operator, and the midpoint field never exists as something you
can look at.

The consequence is sharp. Off axis the real spot at the small-waist plane
is comatic (Strehl 0.31 at 3 mm of lenslet offset in the stock build),
because light reaching it has crossed the asphere once since the last
cancellation. The solver's eigenmode at M1 reports 0.96, because its coma
has already been cancelled away. **Both numbers are correct for different
questions**: 0.96 for the round-trip loss and hence the finesse, 0.31 for
the focus.

So: never read focal quality off the modal eigenmode in a catseye. Compute
it from the ray-traced single-pass pupil instead --
`common.atom_plane_psf` does exactly that, by ordinary Fourier optics with
no modal basis in it, and checks its own scale against the paraxial waist.
`examples/07_offaxis_focus.py` is the worked case.

The same caution applies to any plane that sits *between* two crossings
that cancel. Ask where the inversion is before trusting a field at a
midpoint.

### 5. Know where the floor is

Every solver has a level below which it is reporting itself rather than
the cavity. Here it is a round-trip loss near `1e-9` at `N_max = 14`,
which is a finesse around `3e9`. `examples/01_simple_catseye.py` shows the
solver flattening onto that floor while the analytic clip estimate plunges
past it. Any finesse within a couple of decades of the floor is fiction.

---

## Cost, and what to do about it

Rough cost per solve on one core, `N_max = 14`:

| Mode | per solve |
|---|---|
| diagonal / frft / exact | ~10-50 ms |
| weyl | ~100 ms |
| vector | ~300 ms, and `2 N^2` eigenproblem |
| form-error matrix build | ~3 s, cached per `(grid, surfaces, band)` |

Sweeps multiply: `n_eps x n_ap x n_real`. The app runs them on a
`ThreadPool`, which works here because `numpy.linalg.eig` releases the GIL
on macOS Accelerate — about 5x on this machine. Note that `eigvals` does
*not* release it, which is why the code calls `eig` and discards the
vectors. Process-based parallelism with `fork` deadlocks against
Accelerate's BLAS; do not switch it.

If a sweep is going to take more than a few minutes, the form-error matrix
is usually the thing to hoist: it depends only on `w_S1`, so it can be
built once per eps and reused across realizations and apertures.

---

## Known limits

- **The LG radial solver cannot do 2D.** Its basis splits into independent
  azimuthal blocks, so 2D form errors, transverse displacement,
  non-circular apertures and tilt — all of which couple those blocks — are
  outside it. Use the HG 2D solver for any of them.
- **Fox-Li carries a ~2.6e-5 numerical loss artifact**, so it cannot
  resolve a finesse much above 1e5.
- **`beta = 1` is degenerate by construction.** At `d_micro = f_micro` the
  lenslet and M2 are a perfect retroreflector and the fundamental is not
  isolated. Keep `beta` away from 1.
- **The scalar quartic-phase and apodization controls are ignored in
  vector mode**, which models the coating properly instead. The log says
  so when it happens.
