# Examples

Four runnable demos. They take no arguments, resolve paths relative to the
repo, and each writes its figure into `../images/`.

```bash
python3 examples/01_simple_catseye.py        # ~20 s
python3 examples/02_cavity_array.py          # ~30 s
python3 examples/03_loss_budget.py           # ~30 s
python3 examples/04_form_error_spectrum.py   # ~40 s
python3 examples/05_degeneracies.py          # ~2 min
python3 examples/06_field_of_view.py         # ~1.5 min
python3 examples/07_offaxis_focus.py         # ~1.5 min
```

1-4 are about what an imperfect lens costs. 5-7 need no imperfections at
all: they are about the cavity itself.

| Script | What it shows |
|---|---|
| `01_simple_catseye.py` | The plain two-mirror catseye: the stability window, the transverse-mode degeneracies inside it, and the solver's own numerical floor — validated against the analytic Gaussian clip loss. The cheapest thing here, so run it first to check the install. |
| `02_cavity_array.py` | The headline build: asphere + tube lens + microlens array between planar mirrors, with the shipped AR coating and the measured form error. Finesse four ways, the loss budget, and the sweep across the stability window. |
| `03_loss_budget.py` | Taking that apart: which aperture binds, which measured surface costs the power, ALD vs IBS, and the surface RMS a target finesse would require. |
| `04_form_error_spectrum.py` | The measured map octave by octave, behind a known-answer check — a pure sinusoid of amplitude `A` must cost exactly `A^2` once its scatter clears the aperture. |
| `05_degeneracies.py` | **Perfect lens, perfect coating, and the finesse still collapses.** Transverse-mode degeneracies, predicted from the Gouy phase before any solve, then found exactly where predicted. Only one of the five costs anything — parity forbids the odd ones — and the loss is the aperture clipping high-order content the degeneracy mixes in, not the mode getting bigger. |
| `06_field_of_view.py` | A field-of-view calculation with three competing definitions of the edge — stability, finesse, focal quality — and which one binds. |
| `07_offaxis_focus.py` | Why the finesse is not a measure of focal quality, and why the paraxial waist is worse than useless off axis — it moves the wrong way. Then the surprise: one pass through the asphere is 0.18 waves of nearly pure coma, but the catseye inverts the beam and cancels it ~1000×, so the focus survives. Cross-checked against a ray trace with no modal basis in it. |

`common.py` holds the shared setup: the cavity-array build solved from the
`.zmx` prescriptions, the measured form-error screens, the coating stacks,
and a one-line solve. It is the shortest honest path from the lens files to
a finesse — read it before writing your own driver.
