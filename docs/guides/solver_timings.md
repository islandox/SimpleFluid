# Solver Performance Timing Contract

The solver timing framework provides rank-local, inclusive wall-clock measurements for solver phases, facilitating performance profiling and regression analysis.

## Timing Architecture

- **Inclusive Scopes:** Timers record inclusive wall-clock seconds for each solver stage (e.g., transport, projection, ALE transaction). Nested stages are included in the cumulative time of their parent phases.
- **Independence:** Timers operate independently of the solver's physical state. Checkpoint restoration, trial failures, and rollbacks are explicitly tracked as attempted work, preserving the fidelity of the performance data.
- **Snapshot Atomicity:** Timings are reported as snapshots. Resetting or querying requires serialized access relative to the solver's execution state to ensure consistency across the communicator.

## Operational Requirements

- **Instrumented Stages:** Primary phases (e.g., flow, turbulence, ALE) are instrumented via native scope-based timers. New stages must adhere to the inclusive timing pattern, ensuring that diagnostic times are consistent with the established flow-chart hierarchy.
- **Non-Collective Traversal:** Timing records are inherently rank-local. Aggregation of global performance metrics must be performed by the caller at a safe synchronization point; timers never perform MPI reductions.
- **Diagnostic Isolation:** Diagnostic timings (e.g., checkpoint restoration) exist outside physical snapshot validity. This allows developers to measure the overhead of transactional rollbacks and replay attempts independently of physical time.

## Integration Principles

- **Performance Qualification:** Comparisons of performance variants must use identical configurations (meshes, MPI ranks, numerical gates, solver backends). The timing snapshot should be assessed over an identical physical horizon to validate efficiency gains.
- **Diagnostic Usage:** Phase timings are intended for performance characterization. They should not be utilized as control mechanisms for the solver's physical advancement or as a substitute for explicit convergence gates.

For usage examples, see the instrumentation headers in `src/solvers/`.

## Vented low-Mach flow

The [height diagnostics](../architecture/low_mach_vented_surface_escape.md#per-height-work-diagnostics)
cover every attempted height of a successful preview, including pressure
retries. In nested mode, sum the height records to count all evaluations.
In [coupled Picard mode](../architecture/low_mach_vented_surface_escape.md#coupled-picard-iteration)
the flow and controller counters already include all heights. The source
stage index, gross-event and Fourier traces and vessel receipt describe the retained
geometry. Time the full advance separately to include publication, host
validation and rejected steps. The [nested comparison](../qualification/low_mach_vented_flow.md)
covers independent solver and warm-start selections. The
[coupled height comparison](../qualification/low_mach_coupled_height.md)
uses the same signed heat check in all three height configurations.

### Host integration

In the host's low-Mach physics setup, first populate `flow.linear` from
the pressure controls. To select different algorithms, copy that policy
and override the corresponding backend and preconditioner before constructing
the solver. A minimal mapping from the existing case inputs is

```cpp
const auto policy = [&](std::string_view backend, std::string_view preconditioner)
{
    auto result = flow.linear;
    result.backend = SimpleFluid::parse_linear_solver_backend(backend);
    result.preconditioner = SimpleFluid::parse_linear_preconditioner(preconditioner);
    return result;
};
flow.momentum_linear = policy(input.momentum_solver_backend, input.momentum_preconditioner);
flow.carrier_transport_linear = policy(input.temperature_solver_backend, input.temperature_preconditioner);

// Set these before moving the surface options into the reacting controller.
using Surface = SimpleFluid::Reacting::MixtureVentedSurfaceOptions;
surface.height_coupling = Surface::HeightCoupling::CoupledPicard;
surface.collect_height_timings = true;
```

The temperature selection applies to the shared unbound carrier operator,
including species and energy. Pressure, native QBMM and turbulence retain
their [existing policy](../architecture/low_mach_reacting_flow.md#linear-solver-selection).
The copy preserves the pressure tolerance, iteration limit and batch
settings for a controlled algorithm comparison. To evaluate the host's
fluid tolerance separately, set both overrides' `tolerance` to
`input.fluid_linear_tolerance` after checking it is positive and finite.
Rebuild the host with matching headers and libraries. Use the same effective
policies and height coupling on restart.

The default `Nested` policy converges a complete flow preview at each
elevation. Set `surface.warm_start_height_iterations = true` to transfer
guesses between nested solves. `CoupledPicard` transfers admissible
guesses automatically and shares the smaller flow and reacting corrector
limit across all elevations, including rejected pressure trials.
Collecting timings is optional for both policies.

For live flow diagnostics, report `maximum_event_residual` separately
from the optional `maximum_fourier_residual`. The latter uses
`flow.thermal_relative_tolerance`. On source exhaustion the two
accessors `gross_residual_evaluations()` and `fourier_residual_evaluations()`
describe the last attempted geometry. Check the optional witness before
reading a face ID, signed packets or uncertainty bounds.

For a vented controller, inspect `trial.diagnostics().vented_surface->height_timings`
after the preview. Sum each rank's times over heights and take rank maxima
at a safe reporting point. Count a shared corrector once across ranks.
Do not add nested times to their parent or infer EQMOM execution time
from the `EQMOM_NODE_FENCE` wait trace.
