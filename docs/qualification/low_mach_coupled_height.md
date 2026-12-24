# Coupled height and heat convergence in a vented annulus

## Scope and setup

This focused comparison uses the heated cap in
[`testLowMachAnnularComposite.cc`](../../src/solvers/unitTests/testLowMachAnnularComposite.cc).
Each preview starts with a hydrostatic liquid column at 298.15 K, a pressure
of 101325 Pa at the free surface and an empty sectional gas inventory.
The mitered annulus has radii of 0.04 and 0.25 m and an initial depth of
0.5 m. A prescribed heat source with radial and axial variation acts over
one 5 ms step. The nominal power density is 5.6576 × 10⁹ W/m³.
The molecular conductivity is 0.55 W/(m K).

The three policies use the same pressure solve (GMRES with MueLu) and the
same momentum and carrier solves (BiCGStab with ILU0). The linear tolerance
is 1e-10 with up to 1000 iterations. The source and thermal relative
tolerances are 1e-8 and 2e-9. Every policy uses the same
[signed heat scale](../architecture/low_mach_reacting_flow.md#temperature-resolution-in-the-fourier-comparison).
The controller permits 30 height attempts. The 20-evaluation source budget
applies per height for nested solves and to the entire coupled step.

## Reproduction

Run the following commands from the source root with the matching GCC
preset dependencies.

```sh
cmake --preset GCC-ninja-multi
cmake --build --preset GCC-RelWithDebInfo --target testLowMachAnnularComposite --parallel 3
ctest --preset GCC-RelWithDebInfo --no-tests=error -V --repeat until-fail:3 \
  -R '^LowMachAnnularComposite\.CoupledPicardHeatedCapKeepsFourierAndPressureGates$'
ctest --preset GCC-RelWithDebInfo --no-tests=error -V \
  -R '^LowMachCoupledPicard_[24]procs$'
```

The test builds each vessel afresh and always executes cold nested, warm
nested and coupled in that order. Each measurement covers the controller
preview. It excludes setup and commit. The callback count is checked
against owned cell counts and each height's source evaluations. All
comparisons below use the same executable. The timing is descriptive.
Only the reduction in evaluations is a performance assertion.

## Measurements

The local measurements on 25 December 2026 used revision `e7214ae50`, GCC 16.2.1,
Trilinos 17.2.0, Open MPI 5.0.11 and the GCC RelWithDebInfo preset with
`-O2`, link-time optimization and one OpenMP thread per rank. The two
tables below describe the three single-rank repetitions.

| Height policy | Source evaluations by height | Total | Median preview (s) | Range (s) | Gross maximum | Fourier maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cold nested | 6, 5, 5 | 16 | 0.967 | 0.959–1.014 | 0.00670 | 0.340 |
| Warm nested | 6, 5, 3 | 14 | 0.813 | 0.812–0.834 | 0.0144 | 0.706 |
| Coupled Picard | 1, 1, 1, 1, 2 | 6 | 0.461 | 0.425–0.540 | 0.000514 | 0.00651 |

The coupled solver used four provisional projections and two evaluations
on the final geometry. The nested solvers tried fewer heights and completed
a full fixed point at each. The ratio of median preview times was 2.10
for cold nested to coupled and 1.77 for warm nested to coupled.

| Reference for the coupled endpoint | Largest velocity difference (m/s) | Largest temperature difference (K) | Largest absolute pressure difference (Pa) |
| --- | ---: | ---: | ---: |
| Cold nested | 3.81e-9 | 6.93e-12 | 2.92e-4 |
| Warm nested | 3.81e-9 | 1.02e-11 | 2.92e-4 |

The maximum absolute mass imbalance across the three policies was
2.585e-9 kg. The largest absolute energy imbalance after subtracting
prescribed heat and pressure work was 2.0761e-3 J. Both met the configured
2e-10 conservation tolerance on the respective initial inventories. The
test also checks swept volume, occupancy, physical continuity, surface
level and top pressure. Neither the order of the policies nor machine
load was randomized. The ratios apply to this small, initially gas-free
case and provide no timing estimate for active nucleation or high void
fraction.

The two- and four-rank checks reproduced all three evaluation sequences.
Across both partitions the coupled endpoint differed from the corresponding
nested solutions by at most 3.87e-9 m/s, 1.03e-11 K and 2.96e-4 Pa. Both
checks also exercised active film transfer and retained-preview commit
after an injected receiver failure on one rank.

## Related failure and restart coverage

- [Vented surface tests](../../src/solvers/unitTests/testLowMachVentedSurfaceEscape.cc)
  exercise signed heating, a continuity failure within the level tolerance,
  pressure backtracking, a timestep cut, evaluation limits and v14 restart.
- [Face coupling tests](../../src/solvers/unitTests/testReactingMixtureFaceCoupling.cc)
  exchange heat between equal cells with a known temperature change. Swapping
  the source and thermal tolerances changes acceptance according to the thermal
  tolerance. [Face adapter tests](../../src/solvers/unitTests/testLowMachFaceTransportAdapter.cc)
  check skew geometry, signed reversals near equilibrium and exact directional
  receipts.
- [Turbulence tests](../../src/solvers/unitTests/testLowMachTurbulence.cc)
  include a two-cell case with an eightfold drop in conductivity. The solver
  at `dccc2f4fe` exhausted its single corrector at a normalized eddy heat
  residual of 4.967. The updated comparison reaches the analytic midpoint
  in one evaluation.
