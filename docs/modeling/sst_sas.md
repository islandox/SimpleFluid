# SST-1994 with a SAS omega source

`SSTKOmegaSAS` is an opt-in source extension to SimpleFluid's original
Menter-1994 SST. It is not an SST-2003 replacement or a physically validated
scale-resolving turbulence model. Ordinary `SSTKOmega` keeps its vorticity
viscosity limiter, `20 beta_star k omega` k-production cap, computed Menter
gamma coefficients, blending, cross diffusion, buoyancy and wall treatment.

## Reference and equations

The algebraic reference is **OpenFOAM Foundation v13**:

- [kOmegaSSTSAS.C, Qsas](https://cpp.openfoam.org/v13/kOmegaSSTSAS_8C_source.html)
- [kOmegaSSTSAS.H, coefficients and literature reference](https://cpp.openfoam.org/v13/kOmegaSSTSAS_8H_source.html)
- [kOmegaSSTBase.C, parent formulation](https://cpp.openfoam.org/v13/kOmegaSSTBase_8C_source.html)

The reference header cites Egorov and Menter (2008), *Development and
Application of SST-SAS Model in the DESIDER Project*. The implementation here
is independently written mathematics; it has no OpenFOAM runtime dependency
and vendors no OpenFOAM source. The pointwise reference script below evaluates
the published expressions independently with 60-digit Decimal arithmetic.

For the existing positive, bounded transported k and omega, and the **active
parent** beta_star, kappa, and F1-blended beta and gamma:

$$
S_{ij}=\tfrac12(\partial_j U_i+\partial_i U_j),\quad
S^2=2\sum_{ij}S_{ij}^2,\quad H_U=|\nabla^2\mathbf U|_2,
$$

$$
L=\frac{\sqrt{k}}{\beta_*^{1/4}\omega},\quad
B=\beta/\beta_*-\gamma>0,\quad
\Delta=C_\Delta V^{1/3},
$$

$$
L_{\mathrm{vK},\mathrm{flow}}=\frac{\kappa\sqrt{S^2}}{H_U},\quad
L_{\mathrm{vK},\mathrm{grid}}=C_s\Delta\sqrt{\frac{\kappa\zeta_2}{B}},\quad
L_{\mathrm{vK}}=\max(L_{\mathrm{vK},\mathrm{flow}},L_{\mathrm{vK},\mathrm{grid}}),
$$

$$
P=\zeta_2\kappa S^2(L/L_{\mathrm{vK}})^2,\quad
D=\frac{2C}{\sigma_\Phi}k\max(|\nabla\omega|^2/\omega^2,|\nabla k|^2/k^2),
$$

$$
Q_{\mathrm{raw}}=\max(P-D,0),\qquad Q_{\mathrm{applied}}=\min(Q_{\mathrm{raw}},\omega/(f_t\Delta t)).
$$

SAS uses **strain**, although the parent viscosity limiter uses vorticity.
P, D, Qraw and Qapplied have units s^-2. L and the three von Karman lengths
have units m. H_U has units (m s)^-1. There is no density, void-fraction or
cell-volume multiplier in the supplied omega source. The existing
density-divided full-cell scalar transport integrates it with volume once.
The clipped net P-D is explicit; the existing implicit destruction and signed
cross-diffusion/buoyancy splitting remain intact.

The H_U=0 limit is evaluated analytically: P=0. There is **no curvature epsilon**
with an implicit length or time scale. The equivalent computation
`sqrt(S2)/Lvk = min(H_U/kappa, sqrt(S2)/Lvk_grid)` avoids 0/0 and overflow from
forming a large L/Lvk ratio. The intermediate algebra uses binary64 fused
multiply-add (FMA) and power-of-two scaling to form products and compare the
production, damping, and timestep cap. Required finite results outside the
representable range are rejected. Unbounded or unrepresentably large diagnostic
flow and selected lengths use the largest finite `real_t` as their display
value. The source calculation uses the scaled operands directly.
Affine roundoff curvature gives quadratically small production, without a
regularization-driven activation. Nonfinite state, inadmissible coefficients,
B<=0, nonpositive volumes/filter widths/timesteps are errors.

OpenFOAM v13's complete SST parent has different gamma defaults, a strain-based
viscosity limiter and a different production configuration. Only identical
**supplied source inputs and coefficients** can be compared pointwise here.
No whole-flow OpenFOAM agreement or exact OpenFOAM-parent mode is claimed.

## Configuration

The flat `Database` selector is `turbulence_model = "SSTKOmegaSAS"`.
There are no new aliases. Existing selections and defaults remain valid.
Typed settings live in `TurbulenceModelOptions::sas` (`SSTSASOptions`).

| Flat key (prefix `turbulence_sas_`) | Default | Type, unit and validity |
| --- | --- | --- |
| `enabled` | true | bool; false bypasses all SAS derivatives, filter storage and outputs |
| `diagnostics` | false | bool; allocate/register the eleven fields below only when active and true |
| `zeta2` | 3.51 | real, dimensionless, finite and >0 |
| `sigma_phi` | 2/3 | real, dimensionless, finite and >0 |
| `c` | 2 | real, dimensionless, finite and >=0 |
| `cs` | 0.11 | real, dimensionless, finite and >0 |
| `delta_multiplier` | 1 | real, dimensionless, finite and >0 |
| `time_limiter` | true | bool; false applies Qraw without the numerical cap |
| `cap_time_fraction` | 0.1 | real, dimensionless, finite and >0, including when cap disabled |

For example, the complete key for `cs` is `turbulence_sas_cs`. Ill-typed values
are rejected by `DatabaseOptionReader`; coefficients are checked even when the
source is disabled. Disable with the boolean, not singular coefficients.

There is no independent SAS kappa. SAS reads the actual SST coefficient. With
`resolvedLowReSST`, the existing `wall_kappa` and `wall_beta_1` settings
coordinate the parent and wall law; SAS sees the resulting parent beta and
gamma. With no wall treatment, the existing parent defaults apply, including
kappa=0.41. This preserves the parent configuration rather than adopting the
reference's independently configured SAS and SST constants.

`TimeStepperOptions::physical_time` defaults to true. A false value rejects
active SAS before either supported solver starts its trial step. Direct
`TurbulenceSolveDriver::advance` callers likewise supply the physical-time boolean
(last argument, default true) and an actual physical timestep. The repository's
pitzDaily and Shiri pseudo-transient search drivers explicitly call
`validate_time_mode(false)`. Such searches may produce an SST initialization,
but cannot use active SAS. The cap is a numerical startup safeguard; disabling
it does not turn pseudo-time into physical time.

## Derivatives, geometry and transport

`FVM/VectorLaplacian.hh` forwards to the shared host implementation in
`FVM/details/VectorLaplacian.hh`. It sums unit-coefficient component diffusion
fluxes and divides by the cell volume. On each face, with center displacement d
and outward area S, it uses `(S dot d)/|d|^2` times the component difference,
plus the reconstructed gradient dotted with the remaining area vector.
Interior gradients are averaged with the neighbor, including synchronized
partition ghosts. This is the full explicit non-orthogonal correction, not a
second first-derivative reconstruction, Laplacian of speed, full Hessian norm,
or variable-viscosity momentum diffusion.

`turbulence_gradient_scheme` selects `leastSquares` (default) or `gaussLinear`.
Active SAS uses the existing least-squares path or a coordinate-moment-corrected
Gauss-linear reconstruction for velocity, k, omega and buoyancy gradients.
For Gauss, face values are linearly interpolated, and `M grad(phi)=b` with
`M=sum(S_f d_f^T)/V` and `b=sum(S_f (phi_f-phi_P))/V`; d_f is the corresponding
interpolated center displacement, prescribed-face displacement or normal-foot
constraint. Curved-face normals use the same integrated area as the Laplacian.
This gives constant/affine preservation on skewed and curved cells; singular
moments are errors. This explicitly chosen SAS policy differs from an
uncorrected `Gauss linear` gradient. Ordinary SST and source-disabled SAS keep
their established gradient implementation; SST coefficients/formulation and
transport time/convection schemes are unchanged. SAS imports the current
owned velocity into existing candidate velocity storage before its stencil,
and synchronizes the velocity-gradient ghosts. The Laplacian result and filter
width are read only on owned cells and need no halo. Geometry is kept in a
SAS-only `TransportGeometryCache`; filter widths, Laplacian storage and optional
diagnostic fields are reused. The existing transport caches and graphs are
unchanged. A changed geometry epoch fails explicitly; this fixed-grid feature
does not refresh or accept moving-grid histories.

The derivative operates on global Cartesian vector components, including native
cylindrical sectors and closed annuli. For a radial curved face the SAS flux
uses the surface integral of the normal: the mesh midpoint-normal/arc-area
product is multiplied by `sin(dtheta/2)/(dtheta/2)`. This closes the area-vector
sum and preserves affine and rigid-rotation zero curvature. It adds no
cylindrical-component metric terms and does not alter the parent transport
operators. Manufactured refinement and transient swirl evidence are recorded
in the qualification summary below.

Native `SemiStructuredXY_Z` uses the same planar-face operator directly. Its
mesh ownership now supports MPI; the SAS qualification listed here retains its
existing serial semi-structured cases. Skewed triangular extrusions have
manufactured derivative/refinement and transient solver coverage. Slip uses
zero normal face velocity and zero normal derivative of tangential velocity.
Its Laplacian boundary flux is the normal projection only. A SAS-only cached
normal-foot reconstruction enforces this mixed condition even on skewed faces;
changing slip-patch membership requires reconfiguration. Ordinary SST and
source-disabled SAS retain their existing reconstruction. Periodic Cartesian
axes are selected with the native constructor
`OrthogonalCartesian3D(edges, Vec3D<bool>{px, py, pz})`; each periodic axis
requires at least two cells. Existing legacy translational face pairs also
support SAS when both partners are available in the overlap and pairing is
completed before fields/caches are configured. An unpaired periodic boundary
condition is rejected collectively. Center vectors, face distances, diffusion
and Rhie-Chow use the same periodic image. VTU retains physical endpoint
images. Fully periodic SST cases still require an explicit wall-distance
choice. Rotational sector pair transforms are not introduced. A cylindrical full
annulus has connected interior angular faces, not a boundary-value periodic
patch. Source-disabled SAS retains the established parent paths.

Supported active derivative paths are planar HEX_8/WEDGE_6 polyhedral legacy
meshes, native Cartesian, cylindrical and serial semi-structured handles, native planar unstructured handles (with the
existing partitioned adapter in MPI), and handles of existing STK meshes.
Native execution does not construct a legacy mesh. Prescribed velocity/no-slip
homogeneous Neumann outlet and mixed slip conditions are supported. Prescribed face
values and non-orthogonal corrections are honored. Quadratic orthogonal
interior differences are exact; the existing two-point Dirichlet boundary flux
has first-order boundary error. The manufactured skewed-prism refinement
measures a volume-weighted norm including boundary cells, not a claim of exact
quadratic derivatives everywhere.

Cube-root cell volume is an **initial SimpleFluid filter policy**, not a
universal SAS requirement. It ignores directional anisotropy in stretched
cells. For thin extrusions it depends on the chosen thickness; for
axisymmetric representations an arbitrary azimuthal thickness cannot qualify
three-dimensional turbulent resolution. These are numerical-resolution
limitations, not coefficient-tuning instructions.

Equation-by-equation scope: momentum and the two turbulence equations retain
their existing Backward Euler and implicit first-order upwind path. SAS adds no
BDF2 or linear-upwind turbulence option. Existing opt-in higher-order weighted
scalar and native temperature capabilities do not imply corresponding
momentum/turbulence accuracy. No DES length replacement, third equation, SGS
viscosity, or manual reduction of nu_t is introduced.

## Accepted steps and diagnostics

`TurbulenceModel` computes SAS once from the pre-transport k/omega and the
current projected velocity. `TurbulenceSolveDriver` advances k and then omega
with separate persistent workspaces. Both solves follow the complete
pressure-velocity correction loop, once per physical step. Their old-time
fields remain the preceding accepted k/omega. The post-solve closure refresh
updates viscosity and effective properties without re-evaluating SAS or
replacing the assembled record.

When requested, `output_fields()` publishes:

| Field | Meaning at the last accepted assembly |
| --- | --- |
| `sas_L` | Parent turbulence length |
| `sas_Lvk_flow`, `sas_Lvk_grid`, `sas_Lvk` | Flow length, grid lower bound, and selected length |
| `sas_delta` | Cube-root-volume filter width |
| `sas_production`, `sas_damping` | Unclipped P and D |
| `sas_Q_raw` | Nonnegative uncapped net source |
| `sas_Q_applied` | Source supplied to the accepted omega transport RHS |
| `sas_grid_limiter_active` | 1 exactly when grid length > flow length |
| `sas_time_limiter_active` | 1 exactly when enabled cap < Qraw |

`model.sas_statistics()` is available without allocating all diagnostic fields.
It reduces **owned cells only**: active cell fraction uses Qapplied>0, cap-active
fraction uses the strict cap condition above, extrema refer to Qapplied, and
volume measures use actual V. The integral is sum(V Qapplied), the mean divides
by sum(V), and active/capped volume fractions divide selected volumes by total
volume. A strict zero threshold can count negligible roundoff production; the
source extrema and integral quantify its significance. Statistics are invalid
until the first accepted step.

Candidate fields, source diagnostics and statistics publish only after both
solves and all derived-property checks succeed. `snapshot()`/`restore()` retain
the complete accepted turbulence state, wall data, gradients, effective
properties and source record and reject snapshots from another configuration
or geometry epoch. `restore_transported_state()` is a field-only restart: it
rebuilds the existing dependent state and clears SAS history (`valid=false`,
zero diagnostic fields), since no assembled source was supplied. Reconfiguration
rebuilds the registry; ordinary SST/laminar and disabled SAS expose no SAS fields.

The isothermal and Boussinesq solvers capture an accepted-state transaction
when SAS is active, including flow fields, material fields, turbulence and
public step/continuity diagnostics. Boussinesq also captures temperature and
source fields, so a later temperature rejection restores the preceding SAS
record. Solver scope is fixed-grid physical-time isothermal or Boussinesq
flow and its existing compatible optional models, including signed buoyancy
production and resolved SST
wall policy. The existing high-Re k-epsilon wall policy remains incompatible.
With `SIMPLEFLUID_ENABLE_NOX=ON`, `coupledNonlinear` freezes accepted turbulence
coefficients during the velocity-pressure solve and advances k/omega once
after its physical acceptance gates, using the physical timestep for SAS.
It supports the native isothermal and physical Boussinesq drivers within the
[NOX scope](../architecture/coupled_nonlinear_solver.md): fixed orthogonal
geometry, prescribed or axis-aligned slip velocity, Neumann pressure and
mesh periodic interfaces. Its existing free-surface, boiling,
legacy-driver and moving-grid restrictions remain. The accepted nonlinear
report participates in SAS rollback; a rejected downstream update can retry.
Material feedback is included in the SAS transaction, restoring its mirrors
as well as material and turbulence fields on failure. Scalar void diffusion
and collapse also participate, including alpha_g, alpha_l and source mirrors;
the RANS/SAS equations remain full-cell rather than phase weighted. Legacy ideal-gas and two-population model snapshots cover
transport histories, slip fluxes, populations and hydrogen ledgers. Bulk/wall
boiling also restores its source fields, steam/condensate ledger and pending
phase-change state. Fixed-grid planar volume budgets capture the free-surface
and liquid-mass owners, output fields, accepted history and failure state.
Both global-constant-mass and cell-mass policies participate. Lazy initialization
retains model ownership during a trial, so initialization and subsequent
failures can restore and retry. Existing incompatible physics combinations
(such as Sheng plus boiling, or closed-headspace fixed-temperature boiling)
remain rejected.
The existing laminar-only planar-ALE restriction remains. This does not add
conservative ALE turbulence, bubble-induced turbulence, interphase momentum,
transition, or new boiling/turbulent heat-flux closures.

## Reproduction and evidence

From the repository root, use the configured dependencies and choose an
existing `<output-dir>` for the activation example.

```sh
cmake --preset GCC-ninja-multi -DSIMPLEFLUID_MAX_TEST_PROCS=2
cmake --build --preset GCC-Debug --parallel 2 --target testSSTSASSource testSSTSASModel sst_sas_activation
ctest --test-dir build/gcc -C Debug -R 'SSTSAS|sst_sas_activation' --output-on-failure
python3 verification/sst_sas/pointwise_reference.py --check
python3 verification/sst_sas/compare_serial_mpi.py build/gcc/bin/Debug/sst_sas_activation
build/gcc/bin/Debug/sst_sas_activation "<output-dir>/sas_activation.vtu"
```

The last command writes the existing parallel VTU/PVTU output with all SAS
fields. The example is a two-step, 6x6x6 isothermal source-activation fixture
with smooth initial circulation, no-slip boundaries, and a controlled uniform
wall-distance override. It needs no IF97. Its `small_fixture` serial/MPI
registrations are independent of enlarged water-comparison defaults. It is
not a wall-resolved or sustained-turbulence benchmark. No external reference
manifest or tolerance is changed; pitzDaily physical qualification stays pending.

## Qualification status

The source and supported fixed-grid transient integration are implemented,
component-tested and solver-regression-tested. Recorded GCC and LLVM Debug
campaigns cover the independent Decimal pointwise source oracle, manufactured
derivatives, native/legacy paths, serial/MPI parity, source-disabled parent
equivalence, diagnostics, restart, stale geometry and rejection/retry.
Those native/legacy records predate production `Mesh` retirement. The migrated
native defaults require their own focused evidence. Arbitrary manually paired
imported periodic faces are retired; native Cartesian and composite periodic
contracts remain available.
The active-SAS NOX extension has enabled GCC coverage; its LLVM checks used
NOX disabled and do not establish enabled LLVM NOX support qualification.

Supported non-NOX extensions include cylindrical Cartesian components with
integrated radial normals, serial semi-structured prisms, mixed slip conditions,
translational periodic images, corrected Gauss-linear gradients and the existing
compatible material, void, gas-source, boiling and fixed-grid surface
transactions described above. The initial record's narrower support limits are
superseded by these implemented paths. Active tests require a nonzero source;
zero-source equivalence alone cannot qualify SAS integration.

Use `testSSTSASSource`, `testSSTSASModel`, `testSASSupportedPaths`, affected
turbulence/solver targets, and the `SSTSAS`, `SASSupportedPaths`, `SASNonlinear`
and optional-physics MPI registrations for focused changes. This status is
consolidated recorded evidence, not a fresh test execution. Planar ALE,
pseudo-time SAS, rotated periodic transformations and incompatible physics
pairings remain excluded. No full external-flow or experimental turbulence
validation, universal mesh-distortion accuracy, accelerator support or
long-running resolution study is inferred.

Status must remain distinct: **implemented → component-tested →
solver-regression-tested → externally compared → physically validated**.
Pointwise algebra comparison and serial/MPI consistency do not establish
whole-flow external agreement or physical scale resolution. Longer 3D
assessment, spatial/time refinement, spectra, resolved-energy partition and
appropriate experimental or qualified reference comparisons remain open.
