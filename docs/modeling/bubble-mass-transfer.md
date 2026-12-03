# Liquid-Side Bubble Mass Transfer Contract

The bubble mass transfer framework provides constitutive closures for species exchange between dispersed gas populations and the carrier liquid phase.

## Modeling Framework

- **Constitutive Selectors:** The system supports multiple Sherwood-number ($Sh$) correlations (e.g., `Hughmark`, `SphericalDiffusion`, `FengMichaelides`). Selectors define the mass-transfer coefficient $k_L$ based on local bubble diameter, relative slip, and material properties.
- **Thermodynamic Basis:** Equilibrium concentration is determined by the supplied fugacity and Henry’s law coefficients ($C_{eq} = H \cdot f$). Providers are responsible for maintaining thermodynamic consistency; the framework treats this as an authoritative input.
- **Evaluation Domains:** Selectors are validated against specific physical domains (e.g., $Re$, $Sc$, $Pe$ ranges). Out-of-bounds evaluation triggers explicit domain errors rather than silent extrapolation.

## Feng–Michaelides rigid-sphere bridge

Both endpoints use diameter-based $\mathrm{Pe}_d$ and $\mathrm{Sh}_d$. The
rigid endpoint (`FengMichaelidesRigid`) uses Feng and Michaelides (2000),
Eq. (4), through $\mathrm{Pe}_d=0.3$, the rigid-sphere correlation
$1+(1+\mathrm{Pe}_d)^{1/3}$ from Clift, Grace and Weber (1978),
*Bubbles, Drops, and Particles*, Eq. (3-49), on $[1,200]$, and the rigid
Eq. (19) fit $1.49(\mathrm{Pe}_d/2)^{0.322}$ from $\mathrm{Pe}_d=250$.
On $[0.3,1]$ and $[200,250]$, the cubic Hermite weight $t^2(3-2t)$
blends the two neighboring formulas, evaluated at the local $\mathrm{Pe}_d$.
Here $t$ runs from zero to one across each interval. The zero endpoint
slopes of the weight preserve the value and first derivative at each seam.
The low-Péclet blend has a shallow local decrease near Pe_d = 0.83.

Both endpoints require $\mathrm{Re}_d<1$ and $\mathrm{Pe}_d\le 10000$.
`FengMichaelidesClean` retains the mobile-interface Eq. (4) for
$0\le\mathrm{Pe}_d<1$ and Eq. (19) with exponent $0.435$ for
$200\le\mathrm{Pe}_d\le10000$. It rejects $1\le\mathrm{Pe}_d<200$.
The applicability categories continue to count pure Eq. (4) evaluations
separately. For the rigid endpoint, the operational-window category includes
the intermediate correlation, both blends, and the high-Péclet fit.

## Architectural Interface

- **Transport Coupling:** Film-stage mass transfer operates in conjunction with population transport. Slip velocities may be prescribed or dynamically calculated (e.g., Celata correlation) based on local carrier conditions.
- **Composable Population Processes:** [`src/equations/SpeciesBubbleProcesses.hh`](../../src/equations/SpeciesBubbleProcesses.hh) provides typed packet builders (`make_nucleation_process`, `make_population_number_process`, `make_population_dissolution_process`, `make_population_conversion_process`, `make_film_transfer_process`) that evaluate against the frozen post-chemistry population state and reserve all species and count donors together atomically.
- **Inventory Management:** The framework manages mass-event transfers between dissolved bins and dispersed populations. Events are subject to finite-donor limits to ensure species conservation without clipping or uncontrolled renormalization.
- **Atomicity:** Mass transfer events are processed as part of the coupled stage. The evaluation maintains a consistent internal state, ensuring that species receipts are correctly registered in the system's ledger.

## Integration Principles

- **Units:** All inputs and outputs must adhere to SI units.
- **Decoupling:** The mass-transfer evaluation is independent of bulk phase-energy solvers or interphase thermal heat-transfer closures. It focuses solely on the kinetic species exchange across the interfacial film.
- **Validation:** Constitutive laws must demonstrate consistency with established steady-state radial diffusion limits ($Sh=2$ for $Pe=0$) and respect their defined operational gate boundaries.
