/** @file ReactingMixtureController.cc
 * @brief Frozen controller configuration, participant construction, and advancement lease.
 */
#include "solvers/details/ReactingMixtureController.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachQbmmConfiguration.hh"
#include "solvers/details/LowMachQbmmControllerRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/ReactingMixtureSourceEngine.hh"
#include "utils/Require.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <new>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace SimpleFluid::Reacting
{
using reacting_mixture_detail::Solver;
namespace Faces = low_mach_faces;

using qbmm_configuration_detail::compartment;
using qbmm_configuration_detail::passive_bulk_gas;

using reacting_mixture_detail::SourceEngine;

using qbmm_configuration_detail::configure_qbmm_sources;

namespace
{
void uniform_text(const Solver::Mesh& mesh, const std::string& text)
{
    collective_detail::collective_local_validation(mesh, "Reacting mixture schema length", [&]
        { require(text.size() <= size_t(std::numeric_limits<int>::max()), "Reacting configuration is too large."); });
    const int size = static_cast<int>(text.size());
    collective_detail::require_uniform_value(mesh, size, "Reacting mixture configuration length");
    std::vector<int> values, lower, upper;
    collective_detail::collective_local_validation(mesh, "Controller metadata buffers",
        [&]
        {
            values.assign(text.begin(), text.end());
            lower.resize(size);
            upper.resize(size);
        });
    if (size)
    {
        const auto comm = mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, size, values.data(), lower.data());
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, size, values.data(), upper.data());
    }
    require(lower == upper, "Reacting mixture configuration must agree on every rank.");
}

// Preallocate both object storage and its shared control block inside a local fence.
// Moved constructor inputs then enter the adapter's own communicating constructor without a rank-local allocation.
struct FaceStageStorage
{
    using Adapter = Faces::LowMachFaceTransportAdapter;
    alignas(Adapter) std::byte memory[sizeof(Adapter)];
    Adapter* value = nullptr;
    ~FaceStageStorage()
    {
        if (value)
            value->~Adapter();
    }
};

// Fence allocation before entering the communicating motion constructor.
struct PlanarMotionStorage
{
    alignas(Solver::PlanarMotion) std::byte memory[sizeof(Solver::PlanarMotion)];
    Solver::PlanarMotion* value = nullptr;
    ~PlanarMotionStorage()
    {
        if (value)
            std::destroy_at(value);
    }
};
} // namespace

ReactingMixtureCoupler::Implementation::Implementation(std::shared_ptr<Solver> solver, ReactingMixtureOptions controls)
    : flow(std::move(solver)), options(std::move(controls))
{
    const auto& mesh = *flow->mesh();
    const bool moving = options.planar_motion || options.vented_surface;
    collective_detail::require_uniform_value(
        mesh, static_cast<unsigned long long>(options.face_transport.size()), "Ordered controller face-stage count");
    collective_detail::require_uniform_value(
        mesh, options.qbmm_source_substep_relative_tolerance, "QBMM source substep relative tolerance");
    collective_detail::require_uniform_value(mesh, options.qbmm_source_maximum_substeps, "QBMM source substep budget");
    collective_detail::require_uniform_value(
        mesh, int(bool(options.vessel_thermal)), "Vessel thermal participant attachment");
    collective_detail::collective_local_validation(mesh, "Reacting mixture controller setup",
        [&]
        {
            validate_controller_options(mesh, moving);
            validate_phase_bindings();
            validate_face_options();
            validate_flow_cells();
        });
    if (this->options.vessel_thermal)
    {
        collective_detail::collective_local_validation(mesh, "Snapshot immutable vessel thermal options",
            [&]
            {
                this->options.vessel_thermal =
                    std::make_shared<const MixtureVesselThermalOptions>(*this->options.vessel_thermal);
            });
        vessel_thermal.emplace(*flow, this->options);
    }
    auto schema_signature = encode_configuration(mesh, moving);
    uniform_text(mesh, schema_signature);
    configuration_signature = schema_signature;
    construct_face_stages(mesh, moving);
    construct_motion(mesh, moving);
    acquire_lease(schema_signature, moving);
    diagnostics.flow.family_transport = flow->options().qbmm_model.family_transport;
}

void ReactingMixtureCoupler::Implementation::validate_controller_options(const Solver::Mesh& mesh, bool moving)
{
    require(options.mechanism && !options.phases.empty() && options.maximum_correctors >= 2 &&
                std::isfinite(options.source_relative_tolerance) && options.source_relative_tolerance > 0 &&
                options.liquid_phase < options.phases.size() && options.heat_phase < options.phases.size(),
        "Reacting mixture controller requires a mechanism, phases and valid iteration controls.");
    require((!options.source || !options.source_identity.empty()) && options.source_revision > 0,
        "A reaction source needs an explicit identity and a positive immutable revision.");
    if (!options.vented_surface)
        qbmm_detail::validate_capability(flow->options(), mesh, moving, options.body_acceleration);
    require(flow->initialized(), "Initialize low-Mach flow before constructing its reaction controller.");
    require(!(options.planar_motion && options.vented_surface),
        "Configure either prescribed planar motion or a vented surface.");
    if (options.vented_surface)
    {
        const auto& surface = *options.vented_surface;
        require(surface.mesh && surface.mesh.get() == flow->mesh().get(),
            "Vented surface requires the exact mutable mesh bound to the flow solver.");
        options.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(surface);
    }
    if (options.planar_motion)
    {
        const auto& law = *options.planar_motion;
        require(law.mesh && law.mesh.get() == flow->mesh().get() && !law.identity.empty() && law.revision > 0 &&
                    law.target_surface,
            "Prescribed planar motion requires its exact mutable mesh and immutable target law metadata.");
    }
    if (options.interphase)
    {
        const auto& event = *options.interphase;
        require(event.configuration && event.integrate && !event.metadata.identity.empty() &&
                    event.metadata.revision > 0 &&
                    event.metadata.schema_fingerprint == options.mechanism->catalog().fingerprint(),
            "Interphase kinetics needs explicit immutable slots, identity/revision/schema and a pure local "
            "law.");
        auto configuration = std::make_shared<const InterphaseConfiguration>(*event.configuration);
        options.interphase = std::make_shared<const MixtureInterphaseEventProvider>(
            MixtureInterphaseEventProvider{event.metadata, std::move(configuration), event.integrate});
        if (!flow->state().cells.empty())
            validate_interphase_configuration(*options.interphase->configuration, flow->state().cells.front().phases);
    }
    // Callback copies/immutable engine allocation are local and may fail even on an empty owner.
    const auto thermal_configuration = configure_qbmm_sources(*flow, options);
    source_engine = std::make_shared<const SourceEngine>(SourceEngine{flow, options, {}, thermal_configuration});
}

void ReactingMixtureCoupler::Implementation::validate_phase_bindings() const
{
    const auto& catalog = options.mechanism->catalog();
    const auto ns = catalog.species().size();
    require(options.phases.size() == flow->options().phase_roles.size(),
        "Controller physical bindings must match immutable flow roles, including empty owners.");
    for (size_t p = 0; p < options.phases.size(); ++p)
        if (flow->options().phase_roles[p].role == Solver::PhaseRole::DispersedGas)
            require(options.phases[p].phase == SpeciesPhase::Dispersed &&
                        options.phases[p].population == flow->options().phase_roles[p].identity,
                "Explicit dispersed role identity must match its named physical/chemical binding.");
    if (options.population_events)
    {
        const auto& law = *options.population_events;
        require(!law.identity.empty() && law.revision > 0 && law.schema_fingerprint == catalog.fingerprint() &&
                    law.evaluate,
            "Population provider needs explicit immutable identity/revision/schema and a pure local law.");
    }
    std::set<std::tuple<SpeciesId, SpeciesPhase, std::string>> mapped;
    for (size_t p = 0; p < options.phases.size(); ++p)
    {
        const auto& phase = options.phases[p];
        require(static_cast<size_t>(phase.phase) < static_cast<size_t>(SpeciesPhase::Count) &&
                    (phase.species_phases.empty() || phase.species_phases.size() == ns) &&
                    (phase.population.empty() || phase.phase == SpeciesPhase::Dispersed),
            "Invalid chemical-to-physical phase binding.");
        for (size_t i = 0; i < ns; ++i)
        {
            const auto target = compartment(phase, i);
            require(static_cast<size_t>(target) < static_cast<size_t>(SpeciesPhase::Count) &&
                        ((phase.phase == SpeciesPhase::Liquid &&
                             (target == SpeciesPhase::Liquid || target == SpeciesPhase::Dissolved)) ||
                            target == phase.phase),
                "Physical liquid may contain liquid and dissolved inventories only.");
            if (!passive_bulk_gas(*flow, p))
                require(mapped.emplace(catalog.species()[i].id, target, phase.population).second,
                    "A chemical compartment cannot belong to two physical phases.");
        }
    }
    require(options.phases[options.liquid_phase].phase == SpeciesPhase::Liquid,
        "The designated physical liquid must bind Liquid/Dissolved species together.");
    eqmom_native_detail::validate_configuration(*flow, options);
    for (size_t p = 0; p < options.phases.size(); ++p)
        if (p != options.liquid_phase)
            require(
                options.phases[p].phase == SpeciesPhase::Resolved || options.phases[p].phase == SpeciesPhase::Dispersed,
                "Only one physical liquid phase is supported; dissolved species share it.");
    if (options.interphase)
    {
        const auto& config = *options.interphase->configuration;
        require(config.phase_enthalpy.size() == options.phases.size() &&
                    config.metadata.schema_fingerprint == catalog.fingerprint(),
            "Interphase immutable phase/schema layout differs.");
        for (const auto& stage : config.stages)
            for (const auto& slot : stage.material)
            {
                const auto i = catalog.index(slot.species);
                require(slot.donor < options.phases.size() && slot.recipient < options.phases.size() &&
                            catalog.allows(slot.species, compartment(options.phases[slot.donor], i)) &&
                            catalog.allows(slot.species, compartment(options.phases[slot.recipient], i)),
                    "Interphase species must be explicitly allowed in both bound physical compartments.");
            }
    }
    for (const auto& reaction : options.mechanism->reactions())
        for (const auto& term : reaction.changes)
            require(mapped.contains({term.species, term.phase, term.population}),
                "A reaction references an unbound physical compartment.");
    if (flow->options().thermal_mode == PhaseThermalMode::SeparatePhaseTemperatures && !options.partition_heat)
        for (const auto& reaction : options.mechanism->reactions())
        {
            std::set<size_t> physical_phases;
            for (const auto& term : reaction.changes)
                physical_phases.insert(source_engine->phase_for(term.species, term.phase, term.population));
            require(physical_phases.size() <= 1,
                "Separate-temperature cross-phase chemistry needs explicit phase-energy allocation.");
        }
}

void ReactingMixtureCoupler::Implementation::validate_face_options() const
{
    const auto& catalog = options.mechanism->catalog();
    for (const auto& face : options.face_transport)
    {
        require(!face.identity.empty() && face.revision > 0 && face.schema_fingerprint == catalog.fingerprint() &&
                    face.physical_phase < options.phases.size() && (face.diffusion || face.fourier),
            "Invalid immutable face-stage identity/schema/physical role.");
        if (face.diffusion)
        {
            const auto& law = *face.diffusion;
            const auto& b = law.binding;
            require(!b.identity.empty() && b.revision > 0 && b.schemaFingerprint == catalog.fingerprint() &&
                        b.counterSpecies.has_value() && law.molar_conductance && law.partial_molar_enthalpy &&
                        !law.primary_species.empty() && b.energyConvention == options.mechanism->energy_convention(),
                "Diffusion requires explicit finite counter, laws and common energy/schema metadata.");
            require(source_engine->phase_for(*b.counterSpecies, b.counter.phase, b.counter.population) ==
                            face.physical_phase &&
                        catalog.allows(*b.counterSpecies, b.counter.phase),
                "Diffusion counter must belong to its declared physical carrier.");
            std::set<SpeciesId> primary;
            for (const auto id : law.primary_species)
                require(primary.insert(id).second && catalog.allows(id, b.transported.phase) &&
                            source_engine->phase_for(id, b.transported.phase, b.transported.population) ==
                                face.physical_phase &&
                            id != *b.counterSpecies,
                    "Diffusion primary/counter roles must be distinct and share one physical carrier.");
        }
        if (face.fourier)
            require(!face.fourier->identity.empty() && face.fourier->revision > 0 &&
                        face.fourier->schema_fingerprint == catalog.fingerprint() && face.fourier->conductance,
                "Fourier contact requires explicit immutable conductance metadata.");
    }
}

void ReactingMixtureCoupler::Implementation::validate_flow_cells() const
{
    const auto& catalog = options.mechanism->catalog();
    for (const auto& cell : flow->state().cells)
    {
        require(cell.phases.size() == options.phases.size(), "Physical phase schema does not match flow.");
        for (size_t p = 0; p < cell.phases.size(); ++p)
        {
            const auto& phase = cell.phases[p];
            require(phase.thermodynamics && phase.thermodynamics->catalog().fingerprint() == catalog.fingerprint() &&
                        phase.thermodynamics->energy_convention() == options.mechanism->energy_convention(),
                "Reaction and thermodynamic schema/energy conventions must agree.");
            require(phase.thermodynamics->kind() == (p == options.liquid_phase ? EOSKind::Liquid : EOSKind::Gas),
                "Physical phase binding and EOS kind must agree.");
        }
        require(cell.phases[options.liquid_phase].thermodynamics->kind() == EOSKind::Liquid,
            "The reaction liquid-volume carrier must use a liquid EOS.");
        (void) source_engine->species(cell);
    }
}

std::string ReactingMixtureCoupler::Implementation::encode_configuration(const Solver::Mesh& mesh, bool moving) const
{
    std::string schema_signature;
    collective_detail::collective_local_validation(mesh, "Controller immutable metadata encoding",
        [&]
        {
            std::ostringstream signature;
            signature.imbue(std::locale::classic());
            signature << std::hexfloat << options.mechanism->catalog().fingerprint() << ':' << bool(options.source)
                      << ':' << options.source_identity.size() << ':' << options.source_identity << ':'
                      << options.source_revision << ':' << options.maximum_correctors << ':'
                      << options.source_relative_tolerance << ':' << options.liquid_phase << ':' << options.heat_phase
                      << ':' << bool(options.partition_heat) << ':' << options.integration.maximumSubstep << ':'
                      << options.integration.maximumSubsteps << ':' << options.integration.maximumRetries << ':'
                      << int(options.mechanism->energy_convention());
            signature << ':' << options.phases.size() << ':' << options.mechanism->reactions().size();
            append_chemistry_signature(signature);
            append_population_signature(signature, moving);
            append_participant_signature(signature);
            schema_signature = signature.str();
        });
    return schema_signature;
}

void ReactingMixtureCoupler::Implementation::append_chemistry_signature(std::ostream& signature) const
{
    if (options.body_acceleration)
    {
        signature << ":body-acceleration-si-v1";
        for (size_t axis = 0; axis < 3; ++axis)
            signature << ':' << options.body_acceleration->component(axis);
    }
    for (const auto& phase : options.phases)
    {
        signature << ':' << int(phase.phase) << ':' << phase.population.size() << ':' << phase.population << ':'
                  << phase.species_phases.size();
        for (const auto kind : phase.species_phases)
            signature << ':' << int(kind);
    }
    for (const auto& reaction : options.mechanism->reactions())
    {
        signature << ':' << reaction.id << ':' << reaction.heatPerExtent << ':' << reaction.changes.size();
        for (const auto& term : reaction.changes)
            signature << ':' << term.species << ':' << int(term.phase) << ':' << term.population.size() << ':'
                      << term.population << ':' << term.coefficient;
    }
    signature << ':' << options.face_transport.size();
    for (const auto& face : options.face_transport)
    {
        signature << ':' << face.identity.size() << ':' << face.identity << ':' << face.revision << ':'
                  << face.schema_fingerprint << ':' << face.physical_phase << ':' << bool(face.diffusion) << ':'
                  << bool(face.fourier);
        if (face.diffusion)
        {
            const auto& law = *face.diffusion;
            const auto& b = law.binding;
            signature << ':' << b.identity.size() << ':' << b.identity << ':' << b.revision << ':'
                      << b.schemaFingerprint << ':' << *b.counterSpecies << ':' << int(b.energyConvention) << ':'
                      << int(b.transported.phase) << ':' << b.transported.population.size() << ':'
                      << b.transported.population << ':' << int(b.counter.phase) << ':' << b.counter.population.size()
                      << ':' << b.counter.population << ':' << law.primary_species.size();
            for (const auto id : law.primary_species)
                signature << ':' << id;
        }
        if (face.fourier)
            signature << ':' << face.fourier->identity.size() << ':' << face.fourier->identity << ':'
                      << face.fourier->revision << ':' << face.fourier->schema_fingerprint;
    }
    signature << ":population:" << bool(options.population_events);
}

void ReactingMixtureCoupler::Implementation::append_population_signature(std::ostream& signature, bool moving) const
{
    if (options.population_events)
    {
        const auto& law = *options.population_events;
        signature << ':' << law.identity.size() << ':' << law.identity << ':' << law.revision << ':'
                  << law.schema_fingerprint;
    }
    if (options.population_events)
    {
        signature << ":scope:" << options.population_events->populations.size();
        for (const auto& name : options.population_events->populations)
            signature << ':' << name.size() << ':' << name;
    }
    if (uses_qbmm_kinetic_transport(flow->options().qbmm_model))
    {
        const auto& model = flow->options().qbmm_model;
        signature << ":kinetic-euler-v1:" << model.kinetic_cfl << ':' << model.maximum_kinetic_substeps;
        if (moving)
            signature << ":planar-kinetic:" << qbmm_planar_kinetic_transport_revision;
        if (options.body_acceleration)
            signature << ":balanced-kinetic-pressure:" << Solver::balanced_kinetic_pressure_revision;
        for (const auto& binding : flow->options().qbmm_node_slip_laws)
            if (binding)
            {
                const auto metadata = qbmm_node_slip_signature(*binding);
                signature << ':' << metadata.size() << ':' << metadata;
            }
            else
                signature << ":0:";
    }
    if (uses_qbmm_linear_transport(flow->options().qbmm_model))
    {
        const auto& model = flow->options().qbmm_model;
        signature << ":realizable-linear-ssprk2:" << qbmm_linear_transport_revision << ':' << model.linear_cfl << ':'
                  << model.maximum_linear_substeps;
        if (model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc)
            signature << ":tvd-mc:" << qbmm_linear_tvd_mc_revision;
        if (moving)
            signature << ":planar-linear:" << qbmm_planar_linear_transport_revision;
        if (options.body_acceleration)
            signature << ":balanced-linear-pressure:" << Solver::balanced_linear_pressure_revision
                      << ":forced-linear-thermal:" << Solver::forced_linear_thermal_revision;
    }
    if (const auto& pool = flow->options().qbmm_bulk_gas_pool)
        signature << ":qbmm-bulk-gas-conversion-v1:" << pool->fingerprint();
    if (flow->options().qbmm_model.capillarity)
    {
        const auto& flow_options = flow->options();
        signature << ":qbmm-capillary-v1:" << static_cast<int>(flow_options.qbmm_capillary_energy_basis) << ':'
                  << flow_options.qbmm_surface_tension_laws.size();
        for (const auto& law : flow_options.qbmm_surface_tension_laws)
        {
            const auto encoded = law ? surface_tension_law_signature(*law) : std::string{};
            signature << ':' << encoded.size() << ':' << encoded;
        }
    }
    signature << ":qbmm:" << bool(options.qbmm_population);
    if (options.qbmm_population)
    {
        const auto& law = *options.qbmm_population;
        signature << ':' << law.metadata.identity.size() << ':' << law.metadata.identity << ':' << law.metadata.revision
                  << ':' << law.metadata.schema_fingerprint << ':' << bool(law.transfers);
        if (law.transfers)
            signature << conditioned_thermal_detail::signature(*law.transfers);
        if (!law.laws.empty())
        {
            signature << ":constitutive:" << bool(law.evaluate) << ':' << law.laws.size();
            for (const auto& supplied : law.laws)
            {
                const auto metadata = qbmm_law_signature(supplied->metadata);
                signature << ':' << metadata.size() << ':' << metadata;
            }
        }
        if (law.evaluate_joint)
            signature << ":joint-population-source-v1";
    }
    if (options.qbmm_source_substep_relative_tolerance > 0)
        signature << ":qbmm-source-step-doubling-v1:" << options.qbmm_source_substep_relative_tolerance << ':'
                  << options.qbmm_source_maximum_substeps;
    eqmom_native_detail::append_configuration_signature(signature, options);
}

void ReactingMixtureCoupler::Implementation::append_participant_signature(std::ostream& signature) const
{
    signature << ":planar:" << bool(options.planar_motion);
    if (options.planar_motion)
    {
        const auto& law = *options.planar_motion;
        signature << ':' << law.identity.size() << ':' << law.identity << ':' << law.revision;
    }
    if (options.vented_surface)
        signature << reacting_surface_detail::ReactingVentedSurface::signature(*options.vented_surface);
    if (vessel_thermal)
        signature << ":vessel-thermal:" << vessel_thermal->recipient_phase() << ':'
                  << vessel_thermal->configuration_signature().size() << ':'
                  << vessel_thermal->configuration_signature();
    signature << ":interphase:" << bool(options.interphase);
    if (options.interphase)
    {
        const auto& law = *options.interphase;
        signature << ':' << law.metadata.identity.size() << ':' << law.metadata.identity << ':' << law.metadata.revision
                  << ':' << law.metadata.schema_fingerprint << ':' << bool(law.integrate);
        const auto configuration = conditioned_thermal_detail::signature(*law.configuration);
        signature << ':' << configuration.size() << ':' << configuration;
    }
}

void ReactingMixtureCoupler::Implementation::construct_face_stages(const Solver::Mesh& mesh, bool moving)
{
    if (options.face_transport.empty())
        return;

    std::shared_ptr<SourceEngine> engine;
    std::shared_ptr<const SpeciesCatalog> catalog_alias;
    Faces::PhaseBindings bindings;
    collective_detail::collective_local_validation(mesh, "Immutable face-stage construction inputs",
        [&]
        {
            engine = std::make_shared<SourceEngine>(*source_engine);
            engine->face_stages.reserve(options.face_transport.size());
            // Aliasing ownership retains the mechanism/catalog lifetime without copying its immutable schema.
            catalog_alias = std::shared_ptr<const SpeciesCatalog>(options.mechanism, &options.mechanism->catalog());
            bindings.resize(options.phases.size());
            for (size_t p = 0; p < options.phases.size(); ++p)
                if (!passive_bulk_gas(*flow, p))
                    for (size_t s = 0; s < catalog_alias->species().size(); ++s)
                        bindings[p].push_back({compartment(options.phases[p], s), options.phases[p].population});
        });
    // Collective constructors run only after all phase/source/ordered-stage metadata agrees.
    const auto* cylinder = std::get_if<Solver::Mesh::CylindricalPtr>(&mesh.variant());
    const bool fixed_kinetic_seam = cylinder && (*cylinder)->is_theta_periodic() && !moving &&
                                    qbmm_detail::uses_axial_kinetic_transport(flow->options(), mesh);
    for (const auto& face : options.face_transport)
    {
        std::shared_ptr<FaceStageStorage> storage;
        Faces::Options prepared_options;
        Faces::PhaseBindings prepared_bindings;
        collective_detail::collective_local_validation(mesh, "Allocate one ordered face stage",
            [&]
            {
                storage = std::make_shared<FaceStageStorage>();
                prepared_options = face;
                prepared_bindings = bindings;
            });
        storage->value = ::new (static_cast<void*>(storage->memory)) Faces::LowMachFaceTransportAdapter(flow->mesh(),
            catalog_alias, std::move(prepared_options), std::move(prepared_bindings), flow->options().thermal_mode,
            fixed_kinetic_seam && face.fourier && !face.diffusion ? Faces::FaceTopology::ClosedAzimuthalFourier
                                                                  : Faces::FaceTopology::NonPeriodic,
            flow->options().qbmm_bulk_gas_pool && face.physical_phase == options.liquid_phase, &flow->options());
        // Aliasing does not allocate; the reserved vector preserves this exact immutable stage association.
        engine->face_stages.emplace_back(storage, storage->value);
    }
    source_engine = std::move(engine);
}

void ReactingMixtureCoupler::Implementation::construct_motion(const Solver::Mesh& mesh, bool moving)
{
    if (moving)
    {
        std::shared_ptr<PlanarMotionStorage> storage;
        collective_detail::collective_local_validation(mesh, "Allocate controller-owned planar motion",
            [&] { storage = std::make_shared<PlanarMotionStorage>(); });
        const auto& mutable_mesh = options.vented_surface ? options.vented_surface->mesh : options.planar_motion->mesh;
        const auto& motion_options =
            options.vented_surface ? options.vented_surface->motion : options.planar_motion->options;
        storage->value = ::new (static_cast<void*>(storage->memory)) Solver::PlanarMotion(mutable_mesh, motion_options);
        motion = std::shared_ptr<Solver::PlanarMotion>(storage, storage->value);
    }
    if (options.vented_surface)
    {
        vented_surface.emplace(*flow, options, *motion);
        collective_detail::collective_local_validation(mesh, "Vented surface initial diagnostics",
            [&] { diagnostics.vented_surface = vented_surface->initial_diagnostics(); });
    }
}

void ReactingMixtureCoupler::Implementation::acquire_lease(const std::string& schema_signature, bool moving)
{
    const bool legacy_compatible =
        !flow->options().qbmm_bulk_gas_pool && !flow->options().qbmm_model.capillarity && !moving &&
        !options.body_acceleration && options.qbmm_source_substep_relative_tolerance == 0 &&
        (!options.qbmm_population ||
            (options.qbmm_population->laws.empty() && !options.qbmm_population->evaluate_joint)) &&
        flow->options().qbmm_model.velocity == QbmmModelOptions::Velocity::SharedCarrier &&
        std::ranges::all_of(flow->options().qbmm_families,
            [](const auto& family) { return !family || family->closure_versions().laws.empty(); });
    const Solver::ControllerRestartDiagnostics restart{options.mechanism->reactions().size(), nullptr, &diagnostics};
    lease.emplace(flow->acquire_controller_for(schema_signature, legacy_compatible, options.body_acceleration,
        motion.get(), &restart, vessel_thermal.has_value() || vented_surface.has_value()));
}
} // namespace SimpleFluid::Reacting
