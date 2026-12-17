# TODO: SimpleFluid Multiphysics Roadmap

**Branch scope:** supplied reacting species, EQMOM/QBMM bubble populations,
Boussinesq and native low-Mach flow, and constrained planar ALE. VoF, general
AMR, and their geometry/remap work are maintained separately.

### Current priorities

1. Qualify supplied reaction/property laws and physical cases against the
   implemented species, donor, phase, and thermal contracts.
2. Qualify the authenticated `pitzDaily` acceptance manifest with converged,
   checked-in OpenFOAM and SimpleFluid profiles and evidence-based tolerances.
3. Decide whether the optional scalar-void transport/slip path is still needed
   alongside multispecies bubble-population transport, and implement or defer it.
4. Add demo validation checks for ParaView-readable output and
   disabled-reaction/boiling baseline behavior for the manufactured general demo.
5. Complete the user-facing configuration key/default/unit/validity reference.
6. Add quantitative physical validation for reacting/EQMOM bubble populations
   and a checked-in combined RANS-plus-bubble user example.
7. Physically validate and harden the constrained planar-ALE path, then qualify
   wider vapor transport/escape, prescribed inlet composition, and phase-aware
   conservative coupling before widening its support matrix (native multiphysics
   coupling, vented escape, wall thermal, SST/SST-SAS, and v14 coupled restart
   contracts are implemented in [docs/architecture/](docs/architecture/low_mach_coupled_qualification_and_restart.md)).
8. Close the remaining foundational validation gaps: Ghia cavity profile checks
   and bundled OpenFOAM centerline tolerances.

### Status map

See [README.md](README.md) for capability overview and project status.
Detailed workstream contracts and qualification criteria are tracked in:
- [docs/architecture/](docs/architecture/) (solver coupling, low-Mach reacting flow, QBMM/EQMOM contracts)
- [docs/modeling/](docs/modeling/) (reacting gas sources, bubble mass transfer, planar ALE budgets)
- [docs/verification/](docs/verification/) (region accuracy, scaling, and convergence contracts)

- Known limitation: normalized (`scale > 1`) QBMM implicit-film transfers reject extremely small `dissolved` stocks because the numerator scaling underflows; the regression suite currently pins that rejection.

## Active roadmap

See the specific project documentation above for detailed implementation contracts,
support matrices, and validation gates for active workstreams.
