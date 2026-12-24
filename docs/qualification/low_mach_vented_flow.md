# Vented low-Mach flow performance

**24 December 2026.** The two optional changes reduced the median time for
the first 5 ms of the Run 40b case from **105.96 s to 82.76 s** (1.28×).
At the host's tighter advection tolerance the same case took **75.94 s**
(1.40×). Fewer complete correctors account for the gain. The original
targets of 3.5 s per evaluation, 16 evaluations, 56 s per step and 2×
speedup remain unmet.

## Matched comparison

The standalone prescribed-power driver used Hydra-TF `54928404` and
SimpleFluid `7c674f4af`. A local copy of the driver mapped the
[solver policies and timing switches](../guides/solver_timings.md#hydra-tf-integration)
without changing the Hydra-TF checkout. All 21 measurements used one Release
driver and the same GCC 16.2.1 RelWithDebInfo libraries (O2, native
architecture, LTO, debug symbols disabled), Trilinos 17.2.0-dev and
Open MPI 5.0.11. Four ranks shared one six-core i5-12500 socket with
12 logical CPUs and one OpenMP thread per rank. Each launch checked
source and binary provenance, rank bindings, environment and loaded
libraries. The source manifest and build patch matched the committed tree.

The annular composite had 35,760 cells, 44 mm XY spacing, 10 mm axial
spacing, eight wall layers and topology-aware partitioning. The volume
power density was 5.6576 GW/m³ with axial gradient 0.05 and radial peak
0.20. The three finite native cubic Beta-1 segments and tail used the
Run 40b mass bounds and 6:tail5 panel selection. The first step had zero
bubble stock, births and escape. Neither neutron feedback nor a vessel
thermal participant was active in this driver.

Pressure always used GMRES with MueLu at 1e-10. Each overridden equation
used BiCGStab with ILU0. The linear iteration limit was 1,000. A0 through
B2 kept 1e-10 for all roles. S1 independently tested 1e-15 for momentum
and carrier transport. All variants kept grouped carrier transport, the
same source and flow caps (20 and 80), height cap (30), source tolerance
(1e-8), conservation tolerance (2e-10) and all acceptance checks.

Each row summarizes three independent launches in varied order. Wall time
covers advance and host validation. Cell dumps, checkpoint setup and
reporting are outside this interval. Seconds per evaluation divide total
step time by all source calls, including discarded height trials.

| Case | Overrides | Warm heights | Calls by height | Median s | Range s | s/eval | Speedup |
|---|---|---|---|---:|---:|---:|---:|
| A0 | None | No | 10/7/7 | 105.96 | 105.44–106.13 | 4.42 | 1.00× |
| A1 | Momentum | No | 10/7/7 | 104.67 | 104.39–105.07 | 4.36 | 1.01× |
| A2 | Carrier | No | 7/7/7 | 94.60 | 93.77–94.90 | 4.50 | 1.12× |
| A3 | Both | No | 7/7/7 | 93.32 | 93.18–94.42 | 4.44 | 1.14× |
| B1 | None | Yes | 10/6/5 | 96.73 | 95.52–98.51 | 4.61 | 1.10× |
| B2 | Both | Yes | 7/6/5 | 82.76 | 82.45–82.79 | 4.60 | 1.28× |
| S1 | Both, tighter | Yes | 6/6/5 | 75.94 | 75.43–76.00 | 4.47 | 1.40× |

The archived 114.48 s LowMachMixture and 6.00 s Boussinesq observations
use different models and builds. Only the freshly matched A0 defines
speedups here.

## Where time went

These are medians of the maximum rank-local sum over all heights, in
seconds. Each substage is included in its parent. Different ranks may
supply different maxima.

| Interval | A0 | A3 | B2 | S1 |
|---|---:|---:|---:|---:|
| Geometry preparation | 1.41 | 1.42 | 1.36 | 1.36 |
| All correctors | 101.95 | 89.38 | 78.62 | 71.86 |
| Material transport | 21.59 | 20.68 | 18.24 | 14.56 |
| ↳ Carrier assembly | 0.74 | 0.64 | 0.56 | 0.51 |
| ↳ Carrier preconditioner setup | 0.36 | 0.30 | 0.25 | 0.24 |
| ↳ Carrier Krylov passes | 0.29 | 0.08 | 0.06 | 0.10 |
| ↳ Carrier consistency checks and repair | 11.86 | 12.59 | 11.10 | 7.94 |
| ↳ Sectional transport | 4.20 | 3.48 | 3.11 | 2.87 |
| Sources | 25.38 | 21.86 | 18.88 | 17.63 |
| ↳ Fourier face stages | 7.61 | 6.61 | 5.77 | 5.35 |
| ↳ Sectional source preparation | 7.79 | 6.75 | 5.80 | 5.49 |
| Thermodynamic pressure and caloric recovery | 6.53 | 5.74 | 4.83 | 4.63 |
| Momentum | 15.54 | 12.46 | 10.77 | 10.29 |
| ↳ Momentum assembly | 3.10 | 2.67 | 2.28 | 2.17 |
| ↳ Momentum preconditioner setup | 2.13 | 0.87 | 0.74 | 0.71 |
| ↳ Momentum Krylov passes | 0.26 | 0.21 | 0.18 | 0.21 |
| Projection | 30.31 | 26.59 | 23.62 | 22.29 |
| ↳ Pressure preconditioner setup | 0.79 | 0.67 | 0.58 | 0.56 |
| ↳ Pressure Krylov passes | 21.86 | 19.26 | 17.27 | 16.23 |
| Fourier guess correction | 0.58 | 0.44 | 0.37 | 0.38 |

The baseline built 24 carrier and 72 momentum preconditioners. Their
setup times were small compared with the pressure Krylov passes. Pressure
required 114 batch iterations per evaluation, totaling 2,736 for A0,
2,052 for B2 and 1,938 for S1. The archived 0.636 s figure summed
overlapping rank waits at EQMOM node fences. It cannot measure total EQMOM
execution. Sectional transport and source preparation were measurable
even on this empty-bubble step.

Changing the carrier solver reduced the first height from ten evaluations
to seven. The [warm predictor](../architecture/low_mach_vented_surface_escape.md#initial-guesses-at-successive-heights)
saved three more evaluations on subsequent heights. At B2's final height,
the fourth evaluation still failed the Fourier comparison at a normalized
1.71e7 and the fifth passed at 0.152. S1 spent more Krylov iterations
on advection but reduced the number of carrier refinements from 91 to 28.

## Numerical checks

All 21 single-step launches passed. Each configuration reproduced identical
saved cell fields on its three runs. The largest absolute differences across
all owned cells from the matching A0 in each round were

| Quantity | B2 | S1 |
|---|---:|---:|
| Temperature (K) | 5.12e-13 | 2.27e-13 |
| Absolute pressure (Pa) | 1.30e-7 | 1.20e-8 |
| Velocity component (m/s) | 4.89e-12 | 3.57e-12 |
| Cell mass (kg) | 9.58e-16 | 1.22e-16 |
| Dissolved hydrogen (mol/cell) | 1.36e-20 | 1.36e-20 |

B2's absolute mass and hydrogen residuals were 6.88e-12 kg and 2.40e-17 mol.
Its energy residual was 5.53e-6 J on 3.07 MJ deposited. S1 closed mass
to reported zero, hydrogen to 2.40e-17 mol and energy to 6.62e-9 J.
The worst reported pressure residual ratio across the seven cases stayed
below 1e-10. The discrete geometric conservation residual was at most
2.96e-17 m³/s.

## Longer interval and rejection boundary

One additional run per selected policy used the prescribed cadence of
four 5 ms intervals followed by a 1 ms attempt. The table covers only
the four accepted steps. All had zero gas volume fraction throughout.

| Case | 0–5 ms (s) | 5–10 ms (s) | 10–15 ms (s) | 15–20 ms (s) | Total s | Calls | Refinements | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 106.72 | 118.29 | 117.51 | 124.99 | 467.51 | 100 | 390 | 1.00× |
| B2 | 83.50 | 107.20 | 117.26 | 117.27 | 425.23 | 88 | 559 | 1.10× |
| S1 | 76.19 | 93.50 | 94.05 | 98.34 | 362.08 | 78 | 199 | 1.29× |

Across all four endpoints, S1 differed from A0 by at most 4.55e-13 K,
2.24e-8 Pa and 7.39e-12 m/s per velocity component. Its maximum absolute
cumulative energy residual was 2.83e-8 J. Corresponding B2 maxima were
1.77e-12 K, 3.34e-7 Pa, 1.14e-11 m/s and 1.79e-5 J. The prescribed source
uses the evolving mesh, so deposition can differ slightly across runs.
The cumulative input was about 12.32 MJ at 20 ms.

**All three five-step runs failed at Step 5.** Each rank reported that the
mixture EOS state was outside the declared temperature or pressure range
after one source call. Each host reported rejection and checkpoint
restoration. The historical Run 40b failure occurred at the same step.
The fresh A0 matched the archived accepted physical and iteration metrics
through 20 ms. No bounds, time steps or iteration caps were changed to
continue past the failure.

For this case the tighter host advection tolerance is worth retaining
when enabling the split policies and warm heights. The four-step result
is a single comparison. It does not establish performance for later
high-void steps or a fully coupled Hydra-TF run.

## Verification scope

The final predictor passed 22 focused GCC Debug serial and ABI registrations
and eight MPI registrations, plus 24 RelWithDebInfo serial and ABI
registrations and ten MPI registrations. Both configurations ran on two
and four ranks, with no skips in these final selections. The ELF audits
counted 1,434 and 1,424 SimpleFluid API symbols respectively. A separate
fault-injection build corrupted only the last rank's prior pressure.
On one, two and four ranks the solver discarded the seed collectively
and matched the cold state and fluxes.

Independent tests exercised the cap acceleration, bracket interpolation,
vacant gas pressure bounds, moving tilted faces, initially isothermal
contacts, active birth, film transfer, escape, turbulence, vessel heat,
retained-trial rollback and portable continuation. These are numerical
and transaction checks. No full-suite, hosted CI, high-void throughput
or physical validation claim follows from them.
