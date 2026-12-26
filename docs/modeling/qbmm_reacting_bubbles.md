# QBMM-Compatible Reacting Bubble Modeling Specification

This specification defines the physical assumptions, moment coordinates, constitutive closures, and modeling boundaries for volume-averaged dispersed gas–liquid flow using Quadrature Methods of Moments (QMOM) and Sectional Extended QMOM (EQMOM).

## Scope and Separation of Concerns

- **Volume-Averaged Population Representation:** A quadrature node is an integration point representing an ensemble of bubbles within a control volume; it does not reconstruct bubble interfaces or track resolved cavities. Four moments (or finite-segment EQMOM moments) capture selected integral properties, not full distribution tails, size–composition correlations, or gas connectivity.
- **Orthogonal Model Layers:** Population representation (`QMOM` / `EQMOM`), the flow and thermodynamic backend (`LowMachMixtureSolver` / `ReactingMixtureCoupler`), and constitutive kinetics or slip closures are independent choices. Selecting QBMM does not add an independent gas-phase momentum equation, built-in drag/mass-transfer laws, or empirical reaction yields.
- **No Built-In Defaults:** Species catalogs, reaction mechanisms, thermal inputs, nucleation/birth spectra, coalescence/breakup kernels, and slip/drag closures must be supplied explicitly by the application.

## Coordinates and Extensive Moments

### Two-Node QMOM Mass Moments

For a control volume $V_c$, a named dispersed population family $b$ with positive immutable reference mass $x_*$ (kg/bubble) defines extensive scaled mass moments:

$$
H_{bk} = \int_0^\infty (x / x_*)^k \, dN_b(x), \qquad k = 0, 1, 2, 3,
$$

with bulk-volume moment densities $m_{bk} = x_*^k H_{bk} / V_c$ ($\mathrm{kg}^k / \mathrm{m}^3$). Single-authority ownership keeps material, count, and shape consistent:

- **Species Amounts ($n_{bs}$, mol/cell):** Canonical `CellSpeciesState` authority; determines total family mass $M_b = \sum_s W_s n_{bs}$ and derived first moment $H_{b1} = M_b / x_*$. Never transport or overwrite an independent $H_{b1}$ field.
- **Bubble Count ($H_{b0} = N_b$):** Canonical `phase_numbers` authority.
- **Shape State ($H_{b2}, H_{b3}$):** Owned extensive shape moments; quadrature weights, nodes, radii, and interfacial area are derived views only.
- **Fixed Composition:** Each family declares immutable mass fractions $Y_{bs} \ge 0$ ($\sum_s Y_{bs} = 1$) enforcing $W_s n_{bs} = Y_{bs} M_b$. Selective species transfers or gas-phase reactions that alter $Y_b$ reject under fixed-composition families.
- **Exact Absence & Migration:** An absent family has exact zero species, count, and higher moments (no epsilon floors or minimum radii). Fixed-composition molar-coordinate states convert via $W_{\mathrm{mix}}^{-1} = \sum_s Y_s / W_s$ and $m_k^{\mathrm{mass}} = W_{\mathrm{mix}}^k m_k^{\mathrm{mol}}$.

### Sectional EQMOM for Wide Mass Ranges

A sectional EQMOM family represents physical bubble mass $m$ (kg) across ordered finite Beta segments and an optional unbounded ShiftedGamma tail. Each segment uses an affine dimensionless coordinate $x$:
- **`PhysicalMass`:** $m = m_l + ax$ with one or two primary nodes (3 or 5 moments), preserving number and mass linearly through $M_0$ and $M_1$.
- **`CubeRootPhysicalMass`:** $s = m^{1/3} = b + ax$ with two primary nodes (5 moments), retaining the cubic mass functional through mixing and sources while compressing large mass ratios (e.g., $10^8$ kg ratio $\to \approx 464$ root-mass ratio).

A finite cubic segment also admits a [single Beta kernel](../architecture/qbmm_kernel.md#native-cubic-beta1) for sources and transport. Its three extensive invariants preserve count, first local moment and physical kg under mixing. The third channel combines the quadratic and cubic moments. Surface area and other higher observables depend on the reconstructed distribution.

The opt-in cubic overlap keeps each Beta upper mass fixed and shifts the next segment's origin into its support. A chain can include Beta–Beta and Beta–Gamma joins. Its total distribution is the sum of the native unweighted distributions. Each segment retains its own label and native moment block. Hermite survival in each band describes displacement-based film transfer. Stationary bubbles retain their labels. The fixed-composition family still owns one shared species inventory and energy.

For zero surface tension and common gas density $\rho_g$, exact volume is $G / \rho_g$ and interfacial area is $(36\pi)^{1/3} \rho_g^{-2/3} \int s^2 \, dN$. Positive surface tension uses a separate physical EOS/Laplace solve per sample. See [the piecewise EQMOM contract](../architecture/qbmm_kernel.md#piecewise-eqmom).

For positive surface tension, the search range intersects the gas EOS pressure bounds, the optional internal-pressure interval, and $q \ge p_l$. A pressure sample is stable when the slope of the Laplace residual $F(q) = q - p_l - 2\sigma/r(q)$ exceeds the stability margin floor of $10^{-12}$. A stable in-range warm pressure that resolves the residual still requires a stable upper endpoint and a monotone residual up to that sample. A negative residual at an unstable lower limit allows the solver to search for a stable lower sample for that bubble. The upper limit must be stable, and this search needs a stable bracket with opposite residual signs or an endpoint root. The solver checks stability and monotonicity at the sampled pressures on the admitted bracket. The supplied EOS and interval must describe a connected stable branch there. Continuous EQMOM support and represented-sample admission still apply to the original pressure range.

## Population Events and Unresolved BulkGas Pool

- **Constructive Atomic Events:** Local source substeps reconstruct a nonnegative atomic measure from the pre-material transported state, reserve all outgoing species and donor counts simultaneously, apply paired events, and compress back to quadrature:
  - **Birth & Growth/Resize:** Birth adds $B$ bubbles at mass $x_b$ ($\Delta H_k = B(x_b/x_*)^k$, $\Delta n_s = B Y_s x_b / W_s$). Continuous growth/dissolution moves atoms with paired species exchange ($\dot n_s = Y_s g / W_s$); reaching zero mass requires an explicit disappearance event.
  - **Coalescence & Breakup:** Coalescence of masses $x, y$ changes moments by $\Delta H_k = E[((x+y)/x_*)^k - (x/x_*)^k - (y/x_*)^k]$ ($\Delta H_0 = -E$, $\Delta H_1 = 0$), reserving two donor counts for same-node pairs. Breakup conserves mass ($\sum_j b_j x_j = x$) while modifying count and higher moments. Neither event conserves interfacial area.
- **Unresolved `BulkGas` Pool:** `SpeciesPhase::Resolved` bound to `PhaseRole::BulkGas` stores gas material and energy without bubble-size moments. Dispersed-to-pool drains remove matching atoms and count-death provenance; pool-to-dispersed births draw from an occupied compatible pool using an explicit birth spectrum. Exchange area is a supplied closure, not inferred from pool volume.

The [physical EQMOM interaction factories](eqmom_bubble_interactions.md)
provide opt-in rigid drainage and capillary/Weber breakup laws for these
events. The application supplies the local properties and maps.

### Mass-Targeted EQMOM Nucleation

`make_eqmom_beta_birth_for_mean_mass` takes a per-cell count rate, expected physical kg per bubble, a counterpart, and an explicit local width law. A volumetric rate is multiplied by the actual bulk cell volume once. For a `PhysicalMass` segment the coordinate mean is affine in the target. A `CubeRootPhysicalMass` segment solves for the mean of the cubic mass functional. This accounts for the second and third coordinate moments of the birth spectrum.

`AbsoluteLocal` supplies $\sigma$ directly. `FractionOfNearestEndpointDistance` supplies $\rho$ for $\sigma=\rho\min(\xi,1-\xi)$. For example, $\rho=0.01$ gives about 10% coordinate coefficient of variation near the lower cut and both Beta shapes are at least 100. At $m_*/a^3=10^{-18}$ on a zero-origin cubic segment, this width yields $\xi\simeq9.90\times10^{-7}$. Absolute $\sigma=0.01$ at the same target gives $\xi\simeq5.15\times10^{-15}$ and can leave the positive source rule unable to represent interior samples. The caller supplies the width law and its physical justification.

The local source step advances the frozen donor population before adding births. A newborn therefore has no film exposure until the next substep. Near a join, a full step from vacuum can have zero transfer while the second half of a subdivided step produces positive transfer. The relative discrepancy is one. With zero absolute tolerance, an active receiver or active crossing therefore requires refinement or rejection. The [family-relative step comparison](../architecture/qbmm_transport_and_coupling.md#eqmom-source-step-doubling) retains trace transfers in the accepted half-steps without requiring relative accuracy in the trace tail.

## Thermodynamics, Capillarity, and Algebraic Slip Closures

- **Common-Pressure vs. Capillary Closures:** Under common absolute pressure and zero surface tension, each node has volume $v_a = x_a v_b(p, T, Y_b)$, total phase volume $V_b = M_b v_b$, equivalent-sphere radius $r_a = (3 v_a / 4\pi)^{1/3}$, interfacial area $A_b = \sum_a N_a 4\pi r_a^2$, and Sauter mean diameter $d_{32} = 6 V_b / A_b$. Under active capillarity, each atom evaluates the gas EOS at its internal Laplace pressure $p_a = p_l + 2\sigma / r_a$ using the mechanical gas-energy basis; complete disappearance into liquid redistributes the mechanical residual $-2\sigma A / 3$ to liquid.
- **Intact escape** exports each outgoing sectional sample's signed gas internal energy, physical gas volume and momentum. At the [vented cap](../architecture/low_mach_vented_surface_escape.md#intact-bubbles-with-internal-laplace-pressure) the receiver reports $U_{\rm esc}+p_{\rm ambient}V_{\rm esc}$. Disappearance into liquid uses a separate energy balance and requires its own physical event.
- **Thermal & Pressure-Work Ownership:** Interphase material stages freeze event amounts and debit/credit donor partial-molar enthalpy at pressure-conditioned caloric anchors. The flow solver applies $-p(V_{\mathrm{final}} - V_{\mathrm{adv}})$ once from transported material volume $V_{\mathrm{adv}}$. Common temperature is required for QBMM; separate node temperatures and interfacial surface-energy transport remain excluded.
- **Algebraic Slip Closures:** Opt-in node and family slip evaluators support the following terminal drag models, gated by `ReportOnly` (default) or `RejectOutside` against uncorrected terminal Reynolds number $\mathrm{Re}_\infty$, physical diameter $d$, Eötvös number $\mathrm{Eo}$, and Morton number $\mathrm{Mo}$ (see [closure references](../references/README.md#algebraic-slip-closures)):

| Model | Terminal Drag & Configured Applicability |
| --- | --- |
| `Stokes` | Closed-form $C_D = 24 / \mathrm{Re}$; $\mathrm{Re}_\infty \le 1$; surface tension optional |
| `SchillerNaumann` | Continuous sphere drag with $0.44$ floor (Newton extension beyond limit); $\mathrm{Re}_\infty \le 1000$; surface tension optional |
| `Tomiyama1998Pure` / `SlightlyContaminated` / `FullyContaminated` | Three sphere branches sharing deformation floor $(8/3)\mathrm{Eo}/(\mathrm{Eo}+4)$; $0.01 \le \mathrm{Eo} \le 10^3$, $10^{-14} \le \mathrm{Mo} \le 10^7$, $10^{-3} \le \mathrm{Re}_\infty \le 10^5$; surface tension required |
| `Celata2007` | Celata terminal rise solve; $0.5\text{–}4$ mm diameter, $200 \le \mathrm{Re}_\infty \le 1500$, $0.1 \le \mathrm{Eo} \le 3.5$; surface tension required |

Optional Richardson–Zaki hindrance multiplies terminal speed by $(1-\alpha_g)^{n-1}$ (`RelativeVelocity`, default) or $(1-\alpha_g)^n$ (`DirectExponent`) using total physical gas fraction $\alpha_g \in [0, 1)$, either with a user override ($n \ge 1$ relative, $n \ge 0$ direct) or piecewise $\mathrm{Re}_\infty$ intervals ($4.65$ for $\mathrm{Re}_\infty < 0.2$; $4.35\,\mathrm{Re}_\infty^{-0.03}$ for $[0.2, 1)$; $4.45\,\mathrm{Re}_\infty^{-0.1}$ for $[1, 500)$; $2.39$ for $\mathrm{Re}_\infty \ge 500$).

## High-Void Interpretation and References

Mathematical moment realizability (`closure_evaluated`) does not establish physical validity (`closure_validated = false`) in dense or transitioning regimes, nor does mesh refinement cure quadrature closure error. Physical qualification requires experimental or reference-resolved validation for the supplied EOS, reaction kinetics, birth distributions, kernels, and drift closures.

### Companion Contracts and Primary Literature

- **Architecture & Verification:** [QBMM/EQMOM Kernel](../architecture/qbmm_kernel.md), [Transport & Coupling](../architecture/qbmm_transport_and_coupling.md), [Restart & Reporting](../architecture/qbmm_restart_and_reporting.md), and [Qualification](../verification/qbmm_qualification.md).
- **Method Literature:** Heylmun et al. (2019), *Comput. Phys. Commun.* 244, 187–204 ([DOI](https://doi.org/10.1016/j.cpc.2019.06.005)); Passalacqua et al. (2020), *Comput. Phys. Commun.* 248, 106993 ([DOI](https://doi.org/10.1016/j.cpc.2019.106993)); Bryngelson et al. (2020), *SoftwareX* 12, 100615 ([DOI](https://doi.org/10.1016/j.softx.2020.100615)); Marchisio & Fox (2005), *J. Aerosol Sci.* 36, 43–73 ([DOI](https://doi.org/10.1016/j.jaerosci.2004.07.009)).
