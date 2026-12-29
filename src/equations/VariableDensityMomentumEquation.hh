/** @file VariableDensityMomentumEquation.hh
 * @brief Conservative density-weighted momentum closure with canonical face mass flux.
 */
#pragma once

#include "FVM/TransportAssemblyPacks.hh"
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshConcepts.hh"
#include "geometry/MeshHandle.hh"
#include "utils/export_helper.hh"

#include <functional>
#include <utility>

namespace SimpleFluid
{
/** Close rho*u using accepted/trial density and a caller-owned conservative mass flux.
 * Force is in N/m3. Pressure, gravity and non-Laplacian deviatoric stress belong to the caller.
 * Mass flux is kg/s, including ALE relative transport. Density and viscosity must have synchronized ghosts.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_EQUATIONS_EXPORT VariableDensityMomentumEquation
{
public:
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using field_type = typename MeshFieldTraits<Pack, MeshType>::scalar_cell_type;
    using velocity_field_type = typename MeshFieldTraits<Pack, MeshType>::vector_cell_type;
    using face_field_type = typename MeshFieldTraits<Pack, MeshType>::scalar_face_type;
    using vector_type = typename velocity_field_type::vec_type;
    using boundary_type = std::function<BoundaryCondition(int, size_t, size_t)>;
    using boundary_value_type = std::function<scalar_type(int, size_t, size_t)>;
    using force_type = std::function<vector_type(local_ordinal_type)>;

    struct StepInputs
    {
        const velocity_field_type& old_velocity;
        const field_type& old_density;
        const field_type& density;
        const face_field_type& mass_flux;
        const field_type& dynamic_viscosity;
        scalar_type time_step;
        force_type force = {};
        boundary_type boundary = {};
        boundary_value_type boundary_value = {};
        FVM::NonOrthogonalTreatment treatment = FVM::NonOrthogonalTreatment::Implicit;
        const FVM::ALEControlVolumeState* ale = nullptr;
        // Synchronized min(forward, backward) mass rate in kg/s. Nonnegative, orientation-independent
        // and zero on physical boundaries. Net advection and this common rate are separate terms.
        const face_field_type* bidirectional_mass_flux = nullptr;
    };

    struct ComponentScratch
    {
        SIMPLEFLUID_LOCAL explicit ComponentScratch(SP<const MeshType> mesh)
            : old_component(mesh, "old_velocity_component"),
              unit_advection_weight(mesh, scalar_type{1}, "mass_flux_unit_weight"),
              force_density(std::move(mesh), "momentum_force")
        {
        }

    private:
        friend class VariableDensityMomentumEquation;
        field_type old_component;
        field_type unit_advection_weight;
        velocity_field_type force_density;
    };

    /** Borrowed closure for a single synchronous assembly, before scratch is reused. */
    struct ClosedComponent
    {
        FVM::WeightedScalarTerms<Pack, MeshType> terms;
        FVM::CoefficientTransportBoundary<Pack, MeshType> boundary;
        FVM::WeightedScalarAssemblyOptions<Pack, MeshType> options;
        const FVM::ALEControlVolumeState* ale;
        const face_field_type* bidirectional_mass_flux;
    };

    explicit VariableDensityMomentumEquation(SP<const MeshType> mesh);

    SIMPLEFLUID_LOCAL const MeshType& mesh() const noexcept { return *d_mesh; }

    /** Collectively validate the step and evaluate and synchronize its force once. */
    void prepare_step(const StepInputs& input, ComponentScratch& scratch) const;

    /** Call after prepare_step for the same input and scratch. All ranks close the same axis in [0, 2]. */
    ClosedComponent close_component(size_t axis, const StepInputs& input, ComponentScratch& scratch) const;

private:
    template<TpetraTypePack, SimpleFluid::MeshType> friend class VariableDensityMomentumDriver;
    // Standalone components expose synchronized force samples. The
    // driver's fixed sequence consumes sources only on owned rows.
    enum class ComponentMode
    {
        Standalone,
        Sequence,
        SynchronizedSequence
    };
    SIMPLEFLUID_EQUATIONS_LOCAL void prepare_owned_inputs(const StepInputs& input, ComponentScratch& scratch) const;
    SIMPLEFLUID_EQUATIONS_LOCAL ClosedComponent close_axis(
        size_t axis, const StepInputs& input, ComponentScratch& scratch, ComponentMode mode) const;

    SP<const MeshType> d_mesh;
};
} // namespace SimpleFluid
