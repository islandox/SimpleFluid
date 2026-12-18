# QBMM and EQMOM Qualification Contract

This contract defines the numerical oracles, convergence gates, and distributed transaction/restart checks required to qualify QBMM and EQMOM implementations. Keep raw test logs, XML outputs, wall-clock timings, and reference shard inventories in local build artifacts.

## Verification vs. Physical Validation Policy

- **Numerical Qualification:** Passing unit, operator, and coupled-solver oracles establishes arithmetic accuracy, discrete conservation, moment realizability, and MPI/restart determinism for the supplied laws.
- **Physical Validation:** `closure_validated` remains `false` in the solver reports. Spatial or temporal convergence of quadrature moments does not validate empirical nucleation, coalescence, breakup, slip, or high-void closures; physical qualification requires independent experimental or reference-resolved comparisons for the chosen application closure set.

## Kernel and Arithmetic Oracles

The kernel and local-population fixtures live in `src/MoM/unitTests`.
Transport, shared-node preview, and restart fixtures run from
`src/solvers/unitTests`.

- **QMOM Inversion & Conditioning:** Verify exact vacuum, rank-1 monodisperse consistency ($32\epsilon$), rank-2 Jacobi reconstruction ($128\epsilon$, e.g., weights $[2, 3]$ at scaled masses $[1, 4]$ giving $[5, 14, 50, 194]$ and Jacobi entries $a_0 = 14/5$, $b_1 = 54/25$, $a_1 = 11/5$), near-singular uncertainty rejection, and rejection of massless-support candidates (such as $[2, 1, 1, 1]$).
- **Constructive Event Algebra:** Independently verify birth, growth/resize, coalescence ($1+4 \to 5 \implies \Delta H = [-1, 0, 8, 60]$), breakup ($5 \to 1+4$), explicit complete disappearance, mole-changing mass-conserving reactions ($2A \to B$), rejection of selective/composition-violating packets, and finite-donor reservation under simultaneous competing withdrawals.
- **Film Transfer, Step Doubling & EQMOM:** Verify recentered implicit film transfer at stiff and subnormal limits, adaptive source step-doubling convergence against fine half-steps (including births from zero stock), mixed `PhysicalMass` / `CubeRootPhysicalMass` EQMOM coordinate round-trips ($256\epsilon$ pack, $512\epsilon$ primary, $4096\epsilon$ secondary certificates), and cut-split coalescence/breakup conservation.
- **Strict Centered EQMOM:** Run legacy `{2, 2, 2}` and centered `{3, 2, 2}` on identical raw blocks generated from exact-rational kernel moments rounded once to binary64. Check resolved local means, weights, and widths with scale-relative tolerances. Verify rank and support boundaries, separated admissible widths, unresolved tangencies and merging nodes, and physical kg collapse independently of the $512\epsilon$ raw-order and kg certificates. Record whether a limit arises in supplied raw orders, physical node representation, compact recovery, or the secondary rule. Schema encoding revision 2 and archive v13 bind the inversion policy to exact canonical bytes.
- **Native cubic Beta1.** Check the `{3, 2, 3}` basis against independent Beta integrals for shifted and zero origins, narrow kernels, both endpoints and the reciprocal width near the upper chord. Exercise one through four finite segments, mixed five-moment siblings, positive mixtures, exact stationary slots, tiny receivers and atomic migration. Require $256\epsilon$ compact recovery with preserved rank, $512\epsilon$ primary reconstruction and $4096\epsilon$ secondary reproduction of count, first moment, normalized curvature and kg. Check the order-four squared-mass sum against an independent degree-six expansion for both Step 12 cell 24457 projections. Retain byte identity and reduction controls for existing five-moment schemas.
- **Kernel-adapted restricted rules.** In `testEqmomKernelPanels`, check normalized Gaussian moments through degree $2n-1$ against multiprecision rising factorials. Compare restricted raw orders, cubic curvature and physical kg against independent incomplete integrals and physical polynomials. Exercise mapped endpoints, local peak windows and both residual tails, and verify that the reference path still controls omission and rejection. Check the captured Run 26, 28 and 32 donor panels and Run 28 conditional density ratios separately from the legacy node-indexed film fixtures. Count allocations during fixed-capacity construction only. Record density work including target quadrature, deep-tail derivatives and candidate anchors.
- **Routed film policies.** Compare Legacy and adapted children with independently integrated manufactured exchange, outlet, native destination and Hermite crossing observables. Include a discontinuity that must reject, a nonmonotone map with two zero preimages, a stationary neighbor and first occupation from a tiny tail. Keep the Run 28 and 32 recorded node arrays on Legacy. Compare new child nodes at their own physical masses. Reconstruct the Run 33 cell 24516 dissolved balance independently and check both the trace curvature discrepancy and the current acceptance decision. Compare chronological receipts and substep schedules before attributing a timing difference to quadrature.
- **Interior three-kernel Beta closure.** Check the positive-width diagonal transition and exact dyadic reflection of the continuous and atomic rules. Use independent rational rising-factorial deconvolution to bracket the first loss of a shape margin even when the actual shoulder later clears one width again. Distinguish an interior atomic pin from one that collapses in physical kg. Exercise reference CDF underflow, cross $\mu=0.5$ with fixed skew and continue an isolated algebraic root through the upper cut. Keep separated bimodal controls, ambiguous roots and the opt-in extreme-spike rejection cases.
- **Compact widths and rank.** Check the homogeneous soft minimum through tiny intervals and both sides of equality. Reflect a dyadic, strongly pinned initial rule whose moving pin would cross its initial cap. Require positive width for both orientations. Keep the infeasible-margin atomic control. Run 20 Step 10 cell 24352 must remain `IllConditioned`. Check narrow births near $\mu=0.0055$ through an affine shrinkage substep, including the exact positive deconvolved Hankel determinant, continuous donors and the independent order and stock balances.
- **Stateless activation.** At $\chi=0,0.25,0.5,0.75,1$ sweep the smaller fraction through $10^{-3}$ and $10^{-4}$ and separately sweep the endpoint shape through $2$ and $1.5$. Sweep $Z$ from 4 to 20, $f$ from $10^{-8}$ to $0.1$ and $\eta$ from $1.05$ to 3. Include simultaneous activation, separated modes, and a saturated span crossing. Every partial blend must satisfy $Z<12$, $f>10^{-4}$ and $\eta>1.5$. Reconstruct each group independently with rational moments. Check the combined five raw orders and physical kg within $10^{-14}$, exact compact round-trip, and 8, 20 or 12 positive secondary samples at order four. Reflect the two groups independently. In `testLowMachEqmomNativeLoop` check the eighth global report slot and local status, including an empty owner under MPI.
- **Continuous film on the ramps.** Compare the lower exit to an independently bracketed preimage and incomplete Beta integral, and $\int m^2\,dN$ to the degree-six binomial contraction. Check positive source panels, one-sided slopes at the activation boundaries, and the disappearance of a shape constraint near $\eta=1.13071209$. The endpoint sweep has decreasing exits. The fraction sweep can have a smooth minimum as the three-node width responds to the fourth moment. Check bounded variation and increasing squared mass on both fixtures. Retain the subnormal fourth order in the frozen low-weight component using both fresh and cached queries.
- **Step 12 cell 24276.** Start with the exact inversion 219 moments at node 348 for correctors 18 and 19. Check the former lower exits against the logged leading components and dissolved endpoints. The trace lacks diffusivity, so the local film fixture infers it from those data. Compare the new bulk and tail densities, squared mass, half-step 110 dissolution and paired inventories. Both resulting rules must be `ThreeKernels`. Earlier singular cell 24421 controls exercise `LegacyContinuation` explicitly while a separate strict test checks the new interior donor and native balance.
- **Step 12 cell 24457.** Certify the PRE, physical first-half and physical full-step blocks as pure `ThreeKernels`. Check exact compact repacking, the moving left pin, zero binary64 overlap tail, fixed-cut dissolution and squared mass. Combine film, birth and Hermite overlap from PRE with relative tolerance 0.02 and zero absolute tolerance. Require no further halving, no projection, zero join traffic and balanced native count and H₂ transfers. These local reconstructed-law tests do not qualify a distributed transient or establish convergence of its outer corrector.
- **Explicit Beta Reduction:** Verify the mass-root solution against exact-rational Beta integrals for tiny and large widths and shifted cubic cuts. Check exact $M_0$, $M_1$, native stock, and untouched sibling orders after compact recovery. Certify per-segment kg and the signed quadratic-plus-cubic kg identity at $512\epsilon$, then apply the existing primary and secondary certificates to the proposed and reconciled blocks. Verify idempotence, Jensen and upper-chord declines, non-unimodal and separated predecessors, and the uniform/atomic counterexample. At policy limits test equality and adjacent binary64 thresholds for the between-primary fraction, raw defect, and central defect. A resolved algebraic width alone establishes neither eligibility nor compact representability.
- **Mass-Targeted Beta Birth:** Verify affine and cubic targets against independent moment oracles, including cut distances, large cubic offsets, and $m_*/a^3=10^{-18}$ at zero origin. At that microbubble target exercise $\rho=0.005,0.01,0.025$, and compare absolute and relative widths at shared targets with shape parameters below, at, and above one. Check positive replay and per-event count, kg, and all species, including a finite donor one ULP short, competing withdrawals, and excluded species. Exercise chronological replay, downstream sources, active capillarity, and the Boussinesq count-per-cell callback. Treat source-rule and compact representability as separate numerical gates from the builder's analytic mass certificate.
- **Overlapping EQMOM Chain.** Verify equal-cut canonical bytes, original assignment cuts, touching bands, and rejection of three-way overlap. Check exact dyadic packet count balance including a unit donor with a $2^{-60}$ transfer. Exercise adjacent kg endpoints, straight-through and partial transfers across two joins, direct dissolution, finite escape, and opposite traffic with equal counts and unequal kg. Check routed film realizability on both sides of unit endpoint powers. Compare monotone trajectories at 1, 2, 4, 8, and 16 substeps against Hermite survival ratios at $64\epsilon$ without re-inversion, then check native re-inversion and hard-cut behavior. Compare full and compact receipts, check paired donor-upwind impulse and thermal replay, and exercise v13 continuation and changed-join rollback on empty-owner layouts. A nonlinear growth and reversal comparison against independently refined particle histories remains a separate qualification gate.
- **Overlap Film Increment and Partition.** Check growth and shrinkage whose dissolved change is half the adjacent binary64 spacing. Compare bubble mass and directional traffic against an analytic implicit solve. Resolve both preimages of each band edge and a lower outlet in a manufactured nonmonotone map. Check the combined native endpoint and cubic clustering rule against exact power integrals for shapes below and above one.
- **Overlap Donor, Equilibrium, and Hard-Cut Controls.** Reject an in-band split birth when one dissolved species is one ULP short, with the protected compact receipt unchanged. Check exact preservation of either label in each overlap over successive zero-coefficient and active-equilibrium steps. For a small mass translation of a Beta$(1,2)$ root-mass distribution, compare the positive analytic upper-tail count and kg with the exact zero of the hard-cut secondary rule through 16 subdivisions. Check resolved overlap traffic for the same drift. Evaluate the nonlinear cycle separately with independently refined particle counts and timesteps. Require improvement over the matched hard-cut run in physical moments and gross directional transfer, with improvement greater than the reference refinement uncertainty.
- **Overlap Stationary Atom and Far-Tail Certificates.** Verify $128\epsilon$ raw-order agreement on the degenerate Gamma and Beta witnesses and rejection of higher-order perturbations above that bound. Recover a stationary Gamma block exactly through active neighbor film steps when an alternative compact pivot certifies. For the retained Gamma panel, check that its subnormal restriction can be omitted while its resolved neighboring panel still reproduces the five native orders and physical kg. Exercise both representable and rejected occupied subnormal controls.
- **Mixed normal and subnormal restrictions.** Reproduce the Step 10 cell 24553 Beta panel and its ShiftedGamma counterpart with normal count, subnormal orders 1–3 and zero fourth order. Exercise fresh and cached rules, numerical kg and post-match failures, and a nearby certified positive rule. Check that a significant uniform Beta restriction with a normal count recovers all five orders and cubic kg even when a 128-bit shift leaves order four at zero. Reject unresolved significant counts and coincident fourth-order underflows after rescaling.
- **Deep normal restrictions.** Compare all five Run 25b Step 9 cell 24408 Beta1 orders against independent high-precision complementary Beta integrals at $10^{-12}$ relative tolerance. Require a nonempty certified rule on the captured panel and full support, including count and cubic kg. Repeat the restriction and positive-rule checks near $10^{-305}$ for Beta and exponential ShiftedGamma, and near $10^{-295}$ for ShiftedGamma with a large parent count. Use finite incomplete Gamma sums as independent references. Verify that an unresolved Gamma tail with five normal extensive orders can be omitted after numerical failure, while a significant panel with one count quantum rejects.
- **Small-shape Beta tails.** Compare both orientations on wide and narrow
  intervals against multiprecision incomplete integrals through order four.
  Straddle the second-shape boundary at 40 and the $2^{-700}$ routing guard.
  Check direct-path parity outside the guard, $10^{-12}$ relative accuracy
  for the routed values, positive film rules, physical kg and terminal-leaf
  conservation without further halving.
- **Routed film and donor comparisons.** Exercise the Run 26 Step 9 cell 24409 panel on donor 1 at zero dissolved increment, using the Run 22 neighboring Beta shape and a controlled $10^{-22}$ kg loss. Compare unit and $10^{-100}$ donor counts against an independent incomplete Beta integral at the default tolerance. Require a discontinuous unresolved loss to fail. Keep certified subnormal nodes with a normal total, exercise negligible subnormal counts including a single empty child, and reject omission for significant tails or subnormal parents. Check breakup and pair refinements with normal counts and subnormal fourth-order products.
- **Narrow film restrictions.** For Run 36 cell 24600, compare the five
  Beta orders with independent high-precision integrals. Require certified
  omission for the captured subnormal count and a retained rule for the
  same interval at parent weight $10^{20}$. Check fresh, cached and routed
  rules. Replay the terminal leaf with the recorded stocks, volume and
  threshold, without further halving. Verify the paired hydrogen ledger,
  count closure and zero births. Also check a normal extensive first moment
  that requires more than a 512-bit lift and an exponential restriction with
  a normal density and subnormal interval probability.
- **Underflow during restriction.** Recover all five normal orders of the Run 24 Step 9 cell 24408 Beta panel despite its subnormal enclosing probabilities. Require a certified rule. Move the same donor farther into the tail to exercise zero orders 0–1 and positive orders 2–4. Check that fresh and cached rules omit this tail and full-support integration preserves all five moments and physical kg. Use exponential tails on both sides of $2^{-200}$ to check that the fourth-order bound alone can prevent omission even with zero count. Exercise unresolved narrow Beta and ShiftedGamma restrictions, including rejection for a significant enclosing tail, a subnormal parent or normal extensive orders. The standalone restriction query must still reject unresolved intervals.
- **Small-weight Beta1 film.** Reproduce Run 22 Step 9 cell 24408 on the captured Join 0 panel with a three-quantum fourth order. Check that omitting the failed rule leaves all five represented parent orders unchanged and that the full-support rule certifies count, moments and kg. Exercise manufactured shrinkage and growth on the same donor, including backward traffic across Join 0, paired material balance and step doubling at relative tolerance 0.02 with zero absolute tolerance.

### Family-relative EQMOM step comparison

Check the [source step comparison](../architecture/qbmm_transport_and_coupling.md#eqmom-source-step-doubling) with zero absolute tolerance. A trace exemption requires both count and physical kg at both endpoints to be at most $\min(10^{-8},10^{-6}\,\mathrm{rtol})$ of the corresponding positive family scale. Apply this test separately to each gross direction at each join.

- Isolate a fourth-order discrepancy above 2% while all lower orders agree within 2%. Require rejection for a ShiftedGamma2 segment with count and mass shares near $10^{-14}$ and $10^{-5}$, and for a Beta2 segment with those shares reversed. Check a single active Beta2 with $M_4/N<10^{-12}$ down to a whole-cell inventory of $10^{-20}$ bubbles and $10^{-40}$ kg. For a zero-origin cubic Beta1 atom, check that a change below 1% in $M_1$ still rejects when the change in $Z$ exceeds 2%.
- Hold the endpoint atoms fixed while only one path crosses a hard cut. Require the forward discrepancy to reject on mass significance alone and the backward discrepancy on count significance alone. A crossing-only failure must identify the join and direction.
- At 2% relative tolerance, retain the refined cubic Beta1 $Z$ for a synthetic receiver matching Run 33 cell 24516 with count and mass shares near $1.1\times10^{-14}$ and $1.4\times10^{-12}$. Require rejection when either share alone reaches $2\times10^{-8}$.
- At relative tolerance $10^{-10}$, reclassify a $10^{-14}$ count share as active. When a trace channel has a larger relative discrepancy than a failing active channel, require the diagnostic to identify the active channel.

### Source-window cohorts and the planar ALE gas gate

- Keep the mixed Run 29 stepper as a regression control. Exercise the
  separated entry independently on the same vacuum interval. Check exact
  attempt counts, accepted halves, schedule replay, paired material expansions
  and compact receipt order.
- Check centered newborn rules at both ends of the support and for singular
  Beta densities. Perturb the mean by one binary64 step and verify the
  ordered nodes, weights and raw moments through degree three. For Run 35
  cell 24476, compare the 32 weights at correctors 29 and 30 with the
  independent 50-digit oracle to $10^{-12}$ relative. Require identical
  packet exit histories and changes below $10^{-11}$ in count, $Z$,
  dissolved and dispersed hydrogen, lower exits and dissolved returns.
- For cell 8273 compare 32, 64, 128 and 256 uniform stages inside one window.
  Set `SIMPLEFLUID_EQMOM_FINE_SWEEP=1` for the finer sequence through 2,048.
  Check decreasing final receiver count and forward kg defects, at most 2%
  change on the final doubling for all tracked channels, and normalized
  hydrogen and count drift within $4096\epsilon$. The fitted Step 14 pair
  exercises the terminal leaf size with no further halving. Neither local
  step acceptance nor agreement between temporal grids establishes the
  physical accuracy of repeatedly refitting incoming survivors.
- Exercise overlapping births with a positive band beyond the last Gaussian
  node, both directions of a join, terminal outlets and capillary replay.
  Force both comparison and trial exhaustion, leaving caller outputs intact.
- Test the [bounded gas comparison](../architecture/reacting_species_surface.md)
  immediately below, at and above the count scale. Require an active remote
  shape, stock or total count to block convergence. Check exact restoration
  and deterministic retry with prepared and ordinary callbacks, worker lanes
  and empty owners.

### Native cubic Beta1 first occupation

Use the three finite cuts at 2, 10 and 50 micrometres and a ShiftedGamma2 tail. Compute each overlap start at local $x=0.75$ from the preceding shifted lower root. Use relative tolerance 0.02, zero absolute tolerance and a limit of 12 halvings. To test trace acceptance at the refinement limit, allow zero further halvings.

- For the projected Step 12 cell 24457 predecessor, retain positive first-join transfer below one donor count ulp even though the relative forward count discrepancy exceeds 2%. Require two chronological half-steps, no refinement, hydrogen balance and positive receiver $Z$.
- From vacuum, the same mass-targeted birth has local mean about 0.05458 on the first segment. Its binary64 probability above 0.75 is zero. Require no join traffic and no additional refinement under the reconstructed film law.
- For a synthetic birth at $p=0.3$, $\sigma=0.003$, removing the positive tail above 0.75 leaves all five rounded donor orders unchanged. The full step transfers zero and the halves transfer about $2.94\times10^{-71}$ bubbles. Require the independently advanced half-step endpoint and receipts. Move the birth mean to 0.75 and require the significant first crossing to exhaust all 12 halvings with no endpoint or replay.
- Reproduce the Run 23 transfer scales with a manufactured saturating film law and a $10^{10}$-bubble Beta1 donor. Check roughly 48% disagreement in receiver count and forward kg. Preserve the refined transfer of about $1.54\times10^{-224}$ bubbles and $3.23\times10^{-242}$ kg, both chronological receipts and the native receiver invariants. This local fixture does not qualify a distributed transient.

Check forward count, crossing kg and destination invariants against independently refined conditional Hermite integrals at all three joins. Retain both labels at equilibrium, reverse through the interior joins, and check adjacent kg endpoints, opposing traffic, exhausted donors with simultaneous inflow, a $10^{-20}$ receiver and complete lower dissolution. Reject altered thermal curvature and join receipts. Exercise moving-volume slip, cap escape, prepared publication, exact rollback and continuation through v13 and v14. Test both directions of the Beta1/Beta2 mismatch, equal-width incompatible bases, changed overlap and invalid omission indices.

### Nonlinear Overlap Reversal Status

The registered nonlinear reversal test completes at 8 and 16 steps per leg with $\Delta t=0.0625$ s and $0.03125$ s. The independent particle oracle integrates the crossing polynomial analytically and checks both directional kg histories. Use 4096 particles and 128 substeps per leg, with 2048-by-128 and 4096-by-64 controls. Retain the 2048-by-64 and 4096-by-32 controls to check that the summed particle and temporal uncertainty decreases for each metric and each method. Record the errors against both reference resolutions. Require the improvement over the hard cut to exceed the sum of the two methods’ refinement uncertainties at both step counts.

The historical comparison below used the earlier 64-substep particle reference. Its summed uncertainty was 0.028791 for physical moments and 0.047002 for gross transfer.

| Steps per leg | Physical error, hard cut / overlap | Gross transfer error, hard cut / overlap |
| --- | ---: | ---: |
| 8 | 0.538848 / 0.487379 | 0.259443 / 0.040955 |
| 16 | 0.089403 / 0.053594 | 0.119862 / 0.035458 |

Weighting gross transfer by post-step kg produced a timestep-dependent overshoot when a packet finished past the band. The conditional crossing mass keeps the recorded transfer within the traversed interval. The separate retained overlap cycle reaches 1 s inside its test timeout. Its hard-cut comparison rejects compact recovery at 0.0625 s, which the pre-change hard-cut control reproduces.

## Transport and Coupled-Flow Oracles

- **Smooth-Interior Spatial & Temporal Convergence:** For `RealizableLinearSSPRK2` (`RealizabilityOnly` and `TvdMc`) on Cartesian, native cylindrical sector, and polar `SemiStructuredXY_Z` meshes, verify $\approx 2$nd-order convergence across $16^2 \to 32^2 \to 64^2$ grids for $(H_0\text{–}H_3, \text{species}, U)$ against Gauss quadrature of analytic vortex rotation, and confirm temporal refinement changes on the finest grid remain $< 5\%$ of the spatial error.
- **Monotonicity, Vacuum & Packet Returns:** Verify transport into exact vacuum without artificial floors, monotone step bounds, subnormal representation checks, and bit-for-bit conservation on `TvdMc` whole-packet upstream returns (including across MPI partition boundaries and empty-owner partitions).
- **Hydrostatic Balance & Gravity Forcing:** On Cartesian, native cylindrical sector/annulus, and polygonal disk/annulus vessels (serial, MPI-2, MPI-4), verify zero spurious velocity/face flux and binary64-consistent trapezoidal head defects under stratified, reversed, oblique, and zero gravity, plus opposite directional acceleration under pressure perturbations.
- **Coupled Plumes, Thermal Contacts & Planar ALE:** Verify donor-replay mass/drift-momentum parity on counterflow and circulating plumes (including azimuthal seam crossings), symmetric $(-Q_f, +Q_f)$ Fourier heat pairing with grid/timestep refinement, analytic ideal-gas planar ALE piston pressure/temperature/work laws ($n c_v \Delta T = -p_1 \Delta V$), `BulkGas` pool conversion, and capillary Laplace-pressure / $-2\sigma A / 3$ complete-disappearance energy conservation.

### Annular composite ALE

`testLowMachAnnularComposite` uses the polygonal annular mesh factory,
the native flow solver and the reacting controller. Run the discovered
serial tests, `LowMachAnnularComposite_{2,4}procs` and the separate
`LowMachAnnularGasIntegration_{2,4}procs` registrations. The following
checks exercise the component contracts together.

- Compare polygon area with the inscribed outer polygon minus the
  circumscribed inner polygon. Check both contiguous and topology-aware
  layouts, including mitered transitions, and reject incomplete caps.
- On a separate three-cell column, check the two fine faces that cover
  the lower cell's upper interface. Reconcile their signed sweeps, gas
  mass and ten moments with the coarse inventory. Restore into a new
  controller and exercise an empty owner at four ranks. A gap in the
  planar subdivision must reject before motion. Separate vertical joins
  test an area-weighted pressure datum and nonzero normal heat transfer
  even when temperatures at the two cell centers coincide.
- Manufacture a linear pressure increment on the moving mitered grid.
  Compare every interior pressure jump and signed normal flux, every
  prescribed exterior sweep and the velocity in every cell. Scale jump
  errors by the gradient norm times the center separation and flux
  errors by the velocity norm times the face area. Require nonzero
  tangential contributions at joins and a join across a partition.
- Verify a rounded uniform-density hydrostatic column remains exactly
  at rest. On a stratified mitered mesh, integrate the density head
  along a spanning tree and check the remaining edges for a closed
  loop with nonzero head. Measure the residual speed at two timesteps
  and require it to decrease with step size. A lateral perturbation must
  still accelerate the fluid in the expected direction.
- Check signed work and recovered pressure and temperature in a closed
  liquid and dispersed-gas piston for all four sectional schemes. The
  liquid volume remains fixed and both phases contribute to heat capacity.
- On the vented mesh use two overlapping cube-root segments with a
  lower-to-upper root ratio of 0.75. Seed two resolved kernels per
  segment. Exercise nonzero Celata sample slip, molecular conduction,
  viscous stress, a dissolved-film exchange on one geometry cell,
  chronological half steps and escape through the complete upper cap.
- Reconcile all ten transported moments against the initial stock and
  signed cap packets. Verify the dissolved gain against the gas debit,
  the two-phase energy and momentum balances, and a single credit to
  the accepted receiver. Reject exhausted corrector budgets and
  single-rank late failure without consuming an earlier valid trial.
- Repeat the active gas balance on a mitered annulus. Require nonzero
  gas transfer between regions and nonzero sweep on sloped faces.
  Report the material and moment defects relative to the corresponding
  initial stock and the energy defect relative to the sum of absolute
  old and new phase energies.
- Supply zero, heating and cooling vessel fluxes. Compare the participant
  and fluid ledgers with the signed flux times both wetted polygon
  perimeters, the trial height and the timestep. Restore the original
  participant and receiver after two commits. For ordered interphase
  heat, verify paired signed transfers, the absence of capillary
  redistribution and per-phase energy including pressure work.
- Run `LowMachAnnularV14Fresh_{1,2,4}procs_{Write,Read}` in separate
  processes. Compare the complete canonical second-step archive with
  uninterrupted advancement, including the cumulative receiver. For
  in-memory restore, check the change of QBMM origin from corrector to
  checkpoint explicitly. Recompute checksums after perturbing a single
  rank's geometry fingerprint, old volume or interior swept rate.
  Each failure must leave an earlier valid preview committable.

Related checks in `LowMachQbmmPlanarALETest` exercise discrete kinetic
packets, both linear limiters, a nonunit reference interval and immediate
re-export of a discrete archive to v14. `LowMachPressureContractsTest`
compares a quadratic field on two skew grids. `LowMachFaceTransportTest`
isolates a swept corner so every angular seam pair crosses a rank cut.
`LowMachViscousWallALE` checks exact viscous power for rigid rotation
and linear shear, plus expansion, contraction and rollback on annular
caps. Include `LowMachAnnularWallIntegration_{2,4}procs` for the larger
wall fixture.

`LowMachAnnularComposite.IntactFilmAndEscapeMatchOffAcrossTiledMovingInterface`
and `LowMachIntactComposite_{2,4}procs` combine two overlapping cubic
segments, Laplace pressure, Celata sample slip, film exchange on every
owner, viscous walls and Fourier heat across a moving coarse-to-fine
interface. Check the ten transported moments, signed gas energy, material
and momentum balances, opposite signs of net heat in the two upper cells
and a single receiver credit. Compare directional packets and canonical
v14 continuations across execution modes. Inject a detached event failure
and a late receiver refusal while retaining the first valid preview.

These are manufactured checks of the discretization and transactions.
The material and film parameters do not establish physical validity for
an application.

## Transactions, MPI, and Restart Oracles

`testLowMachEqmomNodePreview` compares native `sleep` and `threads`
previews with `off` on the same build and partition. Require bitwise
agreement of physical states, transport, raw moments, allocations, retained
substeps and thermal diagnostics. Check vacant cells, new births, competing
failures, collective fallback, retained trials and recovery after rejection.
Exercise the registered serial, two- and four-rank cases. With a valid
[physical core grant](../architecture/qbmm_transport_and_coupling.md#shared-node-eqmom-source-previews),
set `SIMPLEFLUID_EQMOM_TEST_REQUIRE_HELPERS=1` and
`SIMPLEFLUID_EQMOM_NODE_TRACE=1` to require helper calls and record actual
lanes. Compare idle-process CPU and wall time for identical 120 ms
delays in all three modes (`EQMOM_IDLE_PREVIEW`). Repeat with the Linux
futex hint disabled. The `EQMOM_NODE_FENCE` measurements cover only the
waiting thread during a single reduction. The intact composite case
reports first-preview wall time per mode without the artificial delay.
These checks establish execution and wait behavior. Throughput
comparisons require a matched workload.

- **Collective Empty-Owner Execution:** Exercise serial, MPI-2, and MPI-4 (including ranks owning zero cells/faces) across transport, source stage, reporting, and collective failure fences without deadlock.
- **Checkpoint & Portable Restart Parity:** Verify uninterrupted continuation vs. in-memory `checkpoint()`/`restore()` vs. fresh-process `serialize_qbmm_restart()`/`restore_qbmm_restart()` across supported versions (v5–v13), and maintain legacy wire-format continuation regressions.
- **Negative-Control Rejections:** Verify collective rejection (preserving accepted state and prior compatible previews intact) for corrupted shards, schema/catalog/limiter/acceleration/EOS-identity mismatches, transverse slip on cylindrical `KineticEuler`, and v12 archives loaded into v13 EQMOM receivers.

## Phase 4 Strict EQMOM Coverage

The focused serial and registered MPI-2/MPI-4 fixtures cover the v3 cubic birth and explicit Beta reduction as transport inputs, all four fixed schemes, closed planar work with zero and active capillarity, and the admitted capillary-free planar escape schemes. They check native species, kg, raw orders, retained donors, empty-owner participation, and late one-rank rejection. The Boussinesq cases also exercise the volumetric nucleation callback, the fourth-moment escape oracle, and rollback. Runtime projection remains disabled.

Separate v13 writer and reader fixtures run under the same partition size at one, two, and four ranks. They compare uninterrupted and fresh-process v3 archives and continuation receipts exactly. In-memory restore reproduces the continuation state and receipts with a fresh local geometry epoch. Both legacy-to-centered and centered-to-legacy archive transfers are rejected before mutation. These tests qualify the supplied discrete cases and leave `closure_validated = false`.

---

**Related Contracts:** [QBMM/EQMOM Kernel](../architecture/qbmm_kernel.md) · [Transport & Coupling](../architecture/qbmm_transport_and_coupling.md) · [Restart & Reporting](../architecture/qbmm_restart_and_reporting.md) · [Modeling Specification](../modeling/qbmm_reacting_bubbles.md)
