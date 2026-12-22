# Modes

Every switch in SCAS, what it changes, and when it is worth the cost.

The app is one window: a scrollable parameter column on the left, a 2x2
results grid on the right. Settings persist between runs in
`src/.gui_state.json` (git-ignored), so the app reopens where you left it.

---

## 1. Cavity topology

One checkbox, **Telescope**, picks between the two builds. Both use the
stock asphere (AFL12-18, the original asphericon singlet) in air, with
nothing between the lens and the focus.

### Telescope off — the simple catseye

```
M1 ----d1 (long arm)---- S1[Asphere]S2 --d2 = BFD + eps-- M2
```

Two flat end mirrors with the aspheric singlet near M2. M2's displacement
`eps` from the back focal plane tunes the cavity through its stability
window, which runs from `eps = 0` to roughly `f^2 / L` — 204 um for the
stock asphere on a 500 mm arm, 10 um on a 10 m arm.

Cheap, and the right place to start. See `examples/01_simple_catseye.py`.

### Telescope on — the cavity array

```
M1 --d1 = BFD + eps-- S2[Asphere]S1 --d_tele-- [Tube] --d_relay--
                                   [Lenslet] --d_micro-- M2
```

The asphere is **flipped** (S2 faces M1) so it sits in the catseye arm
carrying the small waist on M1; the tube lens and the microlens form a
magnifying telescope toward M2. Every lenslet of the array sees the same
geometry, so one lenslet cell is solved and the array pitch enters only as
an aperture (**Micro aperture**, the cell *radius* in mm).

At the stock build — f_u = 4.8 mm, beta = 0.5 — the mode is w = 2.19 mm at
the asphere and 1.15 um at M1, and the stability window is only about
+-5 um wide. See `examples/02_cavity_array.py`.

| Parameter | Meaning |
|---|---|
| `d_tele` | asphere S1 to tube lens. Default: the two front focal distances summed. |
| `d_relay` | tube lens to lenslet. Default: the tube's back focal distance. |
| `f_micro` | lenslet focal length. |
| `d_micro` | lenslet to M2, `= beta * f_micro`. **`beta < 1` matters**: at `beta = 1` the lenslet and M2 form a perfect retroreflector, the round trip is degenerate and the fundamental is not isolated. Detuning lifts that. |
| `Micro offset` | transverse displacement of the lenslet, for off-axis work. |
| `Micro aperture` | the cell radius. 0 disables it. |
| `Eps target` | whether `eps` moves the **asphere** or the **relay**. |

**Flip** checkboxes on the asphere and the relay reverse each element.
Flipping the asphere is what makes telescope mode work; `Load Lens (.zmx)`
and `Load Relay (.zmx)` swap in any other prescription and recompute every
derived distance from the new ABCD matrices.

---

## 2. High-NA approach — the catseye operator

This is the main accuracy/cost dial, and the one worth understanding. All
seven build the same object — the operator for one round trip through the
lens and back off M2 — and differ in how much physics they keep. All share
an `O(N^6)` eigendecomposition as the floor, so the prefactor below is the
cost of *building* the operator relative to the cheapest.

The app has a **descriptions** link beside the selector showing this same
table at runtime.

| Mode | Build cost | Captures | Misses |
|---|---|---|---|
| **Diagonal FrFT** | `O(N^4)`, 1x | Clip + radial aberration at S1 as one symmetric phase screen; paraxial FrFT propagation | Angle-dependent aberration, coordinate remapping, thick-lens refraction, TIR |
| **FrFT screens** | `O(N^4) + O(kN^2)`, ~1x | Diagonal, plus quartic Seidel screens at fractional Gouy planes (position-only `r^4`, exactly unitary) | Angle cross-terms, remapping, TIR |
| **Parity (approx)** | `O(N^4)`, ~1-2x | Leading-order retroreflector parity + first-order Jacobian | Higher-order remapping, full thick-lens OPL, angle terms, TIR |
| **Van Vleck (eikonal)** | `O(N^4)`, ~1.1x | Exact thick-lens OPL + WKB amplitude from `d^2S/dr dr'` | Mode mixing from angle-dependent aberration (M2 treated semiclassically) |
| **Exact (ray-traced)** | `O(N^4)`, ~2-5x | Full ray-traced round trip: `OPL(r->r')`, coordinate remapping, Jacobian, TIR clipping | Angle-dependent Seidel cross-terms — every `r` is treated as normal incidence |
| **Weyl (exact + angle)** | `O(N^4) + O(N^6)` expm, ~20-50x | Exact, plus Weyl-quantized angle cross-terms `c22 r^2 th^2`, `c42 r^4 th^2`, `c24 r^2 th^4`, `c04 th^4`, `c06 th^6` | Nothing significant. The most complete **scalar** model. |
| **Vector Weyl (coating)** | `O(8N^6)` expm + eig, ~200-500x | Weyl, plus polarization-dependent AR transmission: Jones matrices at all four surface crossings, s/p split against local AOI | Nothing. The most complete model. |

**Which to use.** `weyl` for anything where the answer is geometry, form
error or apertures — it is the complete scalar physics for a few tens of
milliseconds per solve. `vector` only when the coating is in question: it
doubles the basis to `2 N^2` (one block per polarization) and costs a few
hundred times more to build. `exact` is the reference for checking the
cheaper ones. `diagonal` and `frft` are useful mainly for seeing how much
the high-NA terms are worth on your build.

**Seidel order** (4 or 6) appears only for `FrFT screens`, and sets whether
sixth-order cross-terms are included in the screen fit.

---

## 3. AR coating — ALD vs IBS

Visible only in **Vector Weyl**. Load a stack JSON per surface and pick a
deposition process. The stack file is layers listed outermost first:

```json
{ "lambda_design_nm": 780.0, "substrate_n": 1.45367,
  "layers": [ {"n": 1.48286, "d_nm": 137.75}, ... ] }
```

The process is not bookkeeping — it changes the physics:

- **ALD** is conformal. Every layer keeps its design thickness everywhere,
  so the stack is detuned only by the angle of incidence.
- **IBS** is directional. Layer thickness falls as `cos(surface tilt)`, so
  on a surface that reaches past 30 deg of tilt before its rim — which the
  stock asphere does — the stack is physically thinner towards the edge and
  detuned on top of the AOI effect.

On the stock build this is worth a factor of 3.5 in coating loss
(`examples/03_loss_budget.py`). The reflectance-vs-AOI curve for the loaded
stacks is plotted in the results grid whenever vector mode is active.

---

## 4. Form errors

A checkbox enables them; a radio picks the source.

### Random

Band-limited Gaussian noise, flat 2D PSD inside a spatial-frequency
annulus. Set **RMS (waves)**, **Min/Max wavelength (mm)** and a number of
**Realizations**; each realization is swept independently and the results
are shown as a band with its statistics. Use it for tolerancing — what
finesse distribution a *class* of surfaces would give.

### From file

Measured height maps, one CSV per surface, columns `x_mm, y_mm,
height_error_nm`. The repo ships the two measured maps of the stock
asphere in `data/`. Height becomes single-pass OPD through `(n-1) h`, with
**Lens index n** as that `n`.

The two surfaces are not combined naively. For each quadrature point at
radius `r` on S1 the code ray-traces the thick lens to find where that ray
actually lands on S2, and adds the two heights there:

```
phi(r) = phi_S1(r) + phi_S2(r_S2(r)),     r_S2 = trace_S1_to_S2(r)
```

The resulting screen is projected into the HG basis as one operator `F` and
applied at both S1 crossings, `F C F`.

**The thing to keep in mind:** a phase screen is unitary, so form error is
not itself a loss. In a cavity with no apertures an aberrated mode is still
an eigenmode and costs nothing. It becomes loss only where the light it
scatters is thrown away — past the asphere rim, past the TIR cut on the
backward pass, or out of the lenslet cell. A form-error finesse is
meaningless without stating the aperture set that produced it.

---

## 5. Scalar stand-ins for coating effects

Both are **ignored in Vector Weyl**, which models the coating properly.
They exist so that the cheap scalar modes can carry an approximate coating
cost.

- **Quartic phase error at the lens** — `phi(r) = phi_ref (r/r_ref)^4`,
  standing in for the coating's angle-dependent phase. Applied as an exact
  unitary screen via eigendecomposition of `r^4`, not linearized: a
  linearized `(I + i k a r^4)` is not passive and will invent gain.
- **Apodizing filter at the lens** — an amplitude roll-off
  `sqrt(max(0, 1 - c (r/r0)^4))`, standing in for the coating's
  angle-dependent loss. Note it reaches zero at `r = r0 / c^(1/4)` and is
  clamped there, so it is a soft stop as well as a taper.

---

## 6. Sweeps

| Sweep | What it varies | Notes |
|---|---|---|
| **Epsilon** (always on) | defocus across the stability window | The window is detected from the ABCD trace and logged. **Epsilon sweep points** sets the sampling; **Eps range rescale** multiplies the half-span about the window centre, so < 1 zooms in and > 1 walks past the edges. |
| **Aperture sweep** | stop diameter, linear or logarithmic | Reports peak finesse vs aperture. The honest way to find where clipping takes over. |
| **Scan displacement** | lenslet transverse offset | Telescope mode only. The mode walks across the asphere and samples different field curvature. |
| **M2 tilt** | tilt in urad | Adds off-axis Seidel terms. Breaks rotational symmetry, so the HG 2D solver is required. |

Sweeps combine: an aperture sweep inside an epsilon sweep over N
realizations is `n_eps x n_ap x n_real` solves, run on a thread pool.

---

## 7. Solvers

The GUI drives the HG 2D modal solver. The others are in the source for
cross-checking.

| Solver | Basis | Handles | Limits |
|---|---|---|---|
| **HG 2D modal** (`hg2d_modal.py`) | 2D Hermite-Gaussian | Everything above | The one the app uses |
| **LG radial** (`roundtrip_modal.py`) | Laguerre-Gaussian | Rotationally symmetric cavities | Decomposes into independent azimuthal-order blocks, so it **cannot** represent 2D form errors, transverse displacement, non-circular apertures or tilt — all of which couple those blocks |
| **Fox-Li** (`catseye_fox_li.py`) | spatial grid | Collins-integral power iteration | Carries a ~2.6e-5 numerical loss artifact; do not read a finesse above ~1e5 from it |
| **Huygens radial** (`huygens_radial.py`) | surface-to-surface | Direct diffraction integral | Radial only; slow. Optional C kernel in `_huygens_kernel.c` |

**Numerical resolution.** `N_max` is modes per axis, so the basis is
`N_max^2` and the eigensolve is `O(N_max^6)`. 12-14 is the working range.
Raise it until the answer stops moving — and note that `N_max` bounds how
much *scattered* light the basis can hold, so an under-resolved basis
silently counts scattered power as lost and **overestimates** loss.

---

## 8. Reading the results grid

Four panels, which adapt to the configuration:

- **Top left** — AR coating reflectance vs AOI in vector mode; otherwise
  every realization's finesse vs eps on a log axis, with the unperturbed
  curve dashed.
- **Top right** — the eigenmode at the tightest plane (M1 in telescope
  mode, M2 in simple mode): ideal and perturbed side by side, with a cut.
- **Bottom left** — finesse vs eps on a linear axis, zoomed to the
  perturbed realizations, with the round-trip mode phase on the right axis.
- **Bottom right** — the beam profile `w(z)` through the whole cavity with
  the elements drawn in, or peak finesse vs aperture / displacement when
  those sweeps are on.

The log pane beneath the controls reports the configuration actually used,
the task count and the timing. Read it: it is the record of what was
solved, and it will tell you when a mode you selected was overridden.
