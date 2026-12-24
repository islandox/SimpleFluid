/** @file LowMachConfiguration.cc
 * @brief Validate local capabilities and agree on transport, phase and EOS settings before advancement.
 */

#include "FVM/details/FieldStoredTransportSystem.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "equations/details/LinearSolverOptionAgreement.hh"
#include "solvers/details/LowMachCarrierTransport.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachPlanarGeometry.hh"
#include "solvers/details/LowMachQbmmRestart.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include "solvers/details/LowMachTurbulence.hh"
#include "solvers/details/LowMachViscousMomentum.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using low_mach_detail::check;
using low_mach_detail::LO;
using low_mach_detail::resolved_carrier_identity;
using low_mach_detail::Solver;
using qbmm_restart_detail::restart_forced_physical_fingerprint;
} // namespace

Solver::Options LowMachMixtureSolver::Implementation::validate_mesh_options(const Mesh& mesh, Options options)
{
    // Mesh-specific collective paths must include ranks without local incidences.
    collective_detail::require_uniform_value(mesh, int(std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant())),
        "Low-Mach composite geometry selection");
    // Reject incomplete owned incidences collectively before constructing caches that traverse them.
    collective_detail::collective_local_validation(mesh, "Low-Mach mixture mesh capability",
        [&] { qbmm_detail::validate_capability(options, mesh, false, {}, false); });
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(options.qbmm_model.linear_slope_limiter), "Native QBMM linear slope limiter");
    viscous_momentum_detail::validate_options(mesh, options);
    turbulence_detail::State::validate_options(mesh, options);
    return options;
}

bool LowMachMixtureSolver::Implementation::validate_composite_frame() const
{
    const auto& mesh = *this->mesh;
    const auto* composite = std::get_if<Mesh::MultiRegionPtr>(&mesh.variant());
    if (!composite)
        return false;
    int local_skew = 0, skew = 0;
    collective_detail::collective_local_validation(mesh, "Low-Mach composite geometry and face incidence",
        [&]
        {
            const auto lease = acquire_mesh_execution(mesh);
            // The immutable provider catalog establishes connected regions and complete
            // matched interfaces. Recheck the actual transformed metrics and field halo.
            const auto local = [&](LO cell) { return cell >= 0 && static_cast<size_t>(cell) < mesh.num_local_cells(); };
            const auto finite = [](Vector v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
            const auto positive = [](double value) { return std::isfinite(value) && value > 0.; };
            for (size_t c = 0; c < mesh.num_local_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const double volume = mesh.cell_volume(cell);
                check(finite(mesh.cell_centroid(cell)) && positive(volume),
                    "Composite low-Mach cells require finite centers and positive volumes.");
            }
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                for (const auto face : mesh.faces(cell))
                {
                    const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
                    const bool wall = mesh.is_geometry_exterior_face(face);
                    check(local(owner) && mesh.is_owned_face(face) == mesh.is_owned_cell(owner) &&
                              (wall ? mesh.is_boundary_face(face) && owner == cell
                                    : !mesh.is_boundary_face(face) && local(neighbor) && owner != neighbor &&
                                          (cell == owner || cell == neighbor)),
                        "Composite incidence lacks a canonical face owner, physical wall or adjacent halo.");
                    const auto area = mesh.face_area_vector_outward(face, cell);
                    const auto offset = mesh.face_center_vector(face, cell);
                    const double magnitude = mesh.face_area(face);
                    check(finite(mesh.face_centroid(face)) && finite(area) && finite(offset) && positive(magnitude) &&
                              positive(offset.dot(offset)) && positive(area.dot(offset)),
                        "Composite faces require positive outward area and cell-to-face distance.");
                    if (!wall)
                    {
                        const auto direction = mesh.cell_center_vector(face, cell);
                        check(finite(direction) && positive(direction.dot(direction)) &&
                                  positive(area.dot(direction)) &&
                                  mesh.opposite_or_periodic_neighbor_cell(face, cell) ==
                                      (owner == cell ? neighbor : owner),
                            "Composite face requires two distinct adjacent cells with positive normal distance.");
                    }
                }
            }
            local_skew = FVM::detail::stored_transport_has_non_orthogonal_faces(mesh);
            if (local_skew)
                check(low_mach_detail::closed_affine_composite(**composite),
                    "Skew low-Mach geometry requires a closed affine composite with complete planar joins.");
        });
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_skew, &skew);
    if (skew)
        collective_detail::collective_local_validation(mesh, "Low-Mach composite operator policies",
            [&]
            {
                check(!turbulence_detail::State::active(options), "Skew composite transport requires laminar flow.");
                const auto nonsymmetric = [](const LinearSolverOptions& policy)
                {
                    return policy.backend != LinearSolverBackend::Cg &&
                           policy.preconditioner != LinearPreconditioner::DIC &&
                           policy.preconditioner != LinearPreconditioner::MueLuSymmetric;
                };
                check(nonsymmetric(options.linear) && nonsymmetric(momentum_linear) &&
                          nonsymmetric(carrier_transport_linear),
                    "Skew composite pressure, momentum and transport require nonsymmetric linear policies.");
            });
    return skew != 0;
}

LowMachMixtureSolver::Implementation::Implementation(
    SP<const Mesh> grid, std::vector<std::shared_ptr<const MixtureThermodynamics>> providers, Options controls)
    : mesh(EquationValidation::require_non_null_mesh(std::move(grid), "LowMachMixtureSolver")),
      eos(std::move(providers)), options(validate_mesh_options(*mesh, std::move(controls))),
      composite_skew(validate_composite_frame()), rho(mesh, "mixture_density"), old_rho(mesh, "accepted_density"),
      mu(mesh, "mixture_dynamic_viscosity"), mechanical_pressure(mesh, "mechanical_pressure"),
      old_scalar(mesh, "mixture_transport_old"), scalar(mesh, "mixture_transport_trial"),
      unit(mesh, 1.0, "mixture_unit_weight"), zero(mesh, 0.0, "mixture_no_diffusion"),
      published_rho(mesh, "accepted_mixture_density"), u(mesh, "continuous_velocity"),
      old_u(mesh, "accepted_continuous_velocity"), pressure_gradient(mesh, "mechanical_pressure_gradient"),
      published_u(mesh, "accepted_velocity"), flux(mesh, 0.0, "accepted_volume_flux"),
      trial_flux(mesh, 0.0, "trial_volume_flux"), mass_flux(mesh, 0.0, "actual_mass_flux"), geometry(*mesh),
      gradient_cache(mesh), momentum(mesh), momentum_driver(mesh), pressure(std::in_place, mesh),
      pressure_driver(std::in_place, mesh),
      turbulence(turbulence_detail::State::active(this->options)
                     ? std::make_unique<turbulence_detail::State>(mesh, this->options)
                     : nullptr)
{
    validate_local_configuration();
    agree_transport_controls();
    agree_population_bindings();
    agree_thermodynamic_providers();
    epoch = mesh_geometry_epoch(*mesh);
}

void LowMachMixtureSolver::Implementation::validate_local_configuration()
{
    collective_detail::collective_local_validation(*mesh, "Low-Mach mixture options",
        [&]
        {
            check(std::isfinite(options.minimum_pressure) && std::isfinite(options.maximum_pressure) &&
                      std::isfinite(options.volume_relative_tolerance) &&
                      std::isfinite(options.conservation_relative_tolerance) &&
                      std::isfinite(options.continuity_tolerance) && options.continuity_tolerance > 0,
                "Low-Mach physical tolerances and pressure bounds must be finite and positive.");
            check(std::isfinite(options.source_relative_tolerance) && options.source_relative_tolerance > 0 &&
                      std::isfinite(options.thermal_relative_tolerance) && options.thermal_relative_tolerance > 0,
                "Source/thermal corrector tolerances must be finite and positive.");
            check(!eos.empty() && options.minimum_pressure > 0 && options.maximum_pressure > options.minimum_pressure &&
                      options.maximum_correctors > 0 && options.maximum_pressure_iterations > 0 &&
                      options.volume_relative_tolerance > 0 && options.conservation_relative_tolerance > 0,
                "Low-Mach mixture options/providers are incomplete.");
            check(options.maximum_caloric_seed_evaluations > 0 && options.maximum_caloric_seed_evaluations <= 4096,
                "Caloric seed-search budget must be between 1 and 4096.");
            if (options.caloric_domain_provider)
                check(!options.caloric_domain_provider->identity.empty() &&
                          options.caloric_domain_provider->identity.size() <=
                              static_cast<size_t>(std::numeric_limits<int>::max()) &&
                          options.caloric_domain_provider->revision > 0 &&
                          bool(options.caloric_domain_provider->evaluate),
                    "Caloric domain provider identity/revision/callback is invalid.");
            check(options.thermal_mode == PhaseThermalMode::Equilibrium ||
                      options.thermal_mode == PhaseThermalMode::SeparatePhaseTemperatures,
                "Unknown low-Mach phase thermal mode.");
            check(eos.front() != nullptr, "Null mixture EOS.");
            for (const auto& provider : eos)
                check(provider && &provider->catalog() == &eos.front()->catalog() &&
                          provider->energy_convention() == eos.front()->energy_convention(),
                    "Every low-Mach phase must share catalog and caloric formation convention.");
            if (options.phase_roles.empty())
                for (const auto& provider : eos)
                    options.phase_roles.push_back(
                        {provider->kind() == EOSKind::Liquid ? PhaseRole::BulkLiquid : PhaseRole::BulkGas, {}});
            check(options.phase_roles.size() == eos.size(), "Physical phase-role schema must match EOS phases.");
            std::set<std::string> explicit_identities;
            std::set<FVM::CarrierId> carriers;
            for (size_t a = 0; a < eos.size(); ++a)
            {
                const auto& role = options.phase_roles[a];
                check(role.role == PhaseRole::BulkLiquid || role.role == PhaseRole::BulkGas ||
                          role.role == PhaseRole::DispersedGas,
                    "Unknown physical phase role.");
                check((role.role == PhaseRole::BulkLiquid) == (eos[a]->kind() == EOSKind::Liquid),
                    "Physical phase role/EOS kind mismatch.");
                const auto carrier = resolved_carrier_identity(role, a);
                check(role.identity.size() <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
                          (role.role != PhaseRole::DispersedGas || !role.identity.empty()) &&
                          (role.identity.empty() || explicit_identities.insert(role.identity).second) &&
                          carriers.insert(carrier).second,
                    "Physical phase identities must resolve to unique carrier identities; "
                    "dispersed identities must be explicit.");
            }
            qbmm_detail::validate_configuration(options, eos);
            if (qbmm_detail::uses_axial_kinetic_transport(options, *mesh))
                for (auto& law : options.qbmm_node_slip_laws)
                    if (law)
                        law = std::make_shared<const QbmmNodeSlipLaw>(*law);
            planar_owner = std::make_shared<const ALEGeometryCertificate::OwnerIdentity>();
            for (const auto* policy : {&std::as_const(options).linear, &momentum_linear, &carrier_transport_linear})
            {
                BelosLinearSolver<Pack>::validate_options(*policy);
                if (!options.qbmm_families.empty())
                    check(policy->absolute_tolerance == 0,
                        "Native QBMM requires the historical relative-only linear tolerance.");
            }
            if (std::holds_alternative<Mesh::MultiRegionPtr>(mesh->variant()))
                return; // validate_composite_frame checked the owned and halo incidences before cache construction.
            for (size_t f = 0; f < mesh->num_faces(); ++f)
            {
                const auto face = static_cast<LO>(f);
                if (mesh->is_geometry_exterior_face(face))
                    continue;
                const auto owner = mesh->owner_cell(face), neighbor = mesh->neighbor_cell(face);
                const auto owned = [&](LO cell)
                { return cell >= 0 && static_cast<size_t>(cell) < mesh->num_owned_cells(); };
                if (!owned(owner) && !owned(neighbor))
                    continue;
                check(owner >= 0 && neighbor >= 0, "An owned low-Mach incidence lacks its adjacent halo cell.");
                const auto displacement = mesh->cell_center_vector(face, owner);
                const auto normal = mesh->face_normal(face);
                if (uses_qbmm_linear_transport(options.qbmm_model))
                    check(std::isfinite(displacement.norm()) && displacement.norm() > 0,
                        "Realizable linear QBMM requires distinct adjacent cell centroids.");
                check(std::abs(displacement.dot(normal)) >= (1 - 1e-10) * displacement.norm(),
                    "Low-Mach geometry outside the composite path requires orthogonal mapped faces.");
            }
        });
}

void LowMachMixtureSolver::Implementation::agree_transport_controls() const
{
    collective_detail::require_uniform_value(
        *mesh, static_cast<int>(options.use_multi_rhs_transport), "Low-Mach multi-RHS transport selection");
    // Compare resolved values in a fixed order, including on empty owners. An explicit copy
    // of the default policy is equivalent to leaving the corresponding override unset.
    const auto agrees = [&](const LinearSolverOptions& policy)
    {
        const auto values = collective_detail::linear_controls(
            policy, policy.absolute_tolerance, policy.max_batch_width, policy.multi_rhs_policy);
        return collective_detail::uniform_controls(*mesh->owned_cell_map()->getComm(), values);
    };
    check(agrees(options.linear), "Low-Mach pressure linear options differ across ranks.");
    check(agrees(momentum_linear), "Low-Mach momentum linear options differ across ranks.");
    check(agrees(carrier_transport_linear), "Low-Mach carrier transport linear options differ across ranks.");
    collective_detail::require_uniform_value(*mesh, options.minimum_pressure, "Low-Mach minimum pressure");
    collective_detail::require_uniform_value(*mesh, options.maximum_pressure, "Low-Mach maximum pressure");
    collective_detail::require_uniform_value(*mesh, options.maximum_correctors, "Low-Mach maximum correctors");
    collective_detail::require_uniform_value(
        *mesh, options.maximum_pressure_iterations, "Low-Mach pressure iterations");
    collective_detail::require_uniform_value(*mesh, options.volume_relative_tolerance, "Low-Mach volume gate");
    collective_detail::require_uniform_value(*mesh, options.continuity_tolerance, "Low-Mach continuity gate");
    collective_detail::require_uniform_value(
        *mesh, options.conservation_relative_tolerance, "Low-Mach conservation gate");
    collective_detail::require_uniform_value(*mesh, options.source_relative_tolerance, "Low-Mach source gate");
    collective_detail::require_uniform_value(*mesh, options.thermal_relative_tolerance, "Low-Mach thermal gate");
    collective_detail::require_uniform_value(
        *mesh, options.maximum_caloric_seed_evaluations, "Caloric seed-search budget");
    collective_detail::require_uniform_value(
        *mesh, int(bool(options.caloric_domain_provider)), "Caloric domain provider presence");
    if (options.caloric_domain_provider)
    {
        const auto& provider = *options.caloric_domain_provider;
        collective_detail::require_uniform_value(*mesh, provider.identity.size(), "Caloric domain identity length");
        collective_detail::require_uniform_value(*mesh, provider.revision, "Caloric domain provider revision");
        std::string identity;
        collective_detail::collective_local_validation(
            *mesh, "Caloric domain metadata preparation", [&] { identity = provider.identity; });
        Teuchos::broadcast(*mesh->owned_cell_map()->getComm(), 0, static_cast<int>(identity.size()), identity.data());
        collective_detail::collective_local_validation(*mesh, "Caloric domain metadata",
            [&] { check(identity == provider.identity, "Caloric domain provider identity differs across ranks."); });
    }
    collective_detail::require_uniform_value(*mesh, eos.size(), "Low-Mach phase count");
    for (const auto& role : options.phase_roles)
    {
        collective_detail::require_uniform_value(*mesh, int(role.role), "Physical phase role");
        collective_detail::require_uniform_value(*mesh, role.identity.size(), "Physical phase identity length");
        std::string identity;
        collective_detail::collective_local_validation(
            *mesh, "Physical phase identity preparation", [&] { identity = role.identity; });
        Teuchos::broadcast(*mesh->owned_cell_map()->getComm(), 0, static_cast<int>(identity.size()), identity.data());
        collective_detail::collective_local_validation(*mesh, "Physical phase identity",
            [&] { check(identity == role.identity, "Physical phase identity differs across ranks."); });
    }
    collective_detail::require_uniform_value(
        *mesh, eos.front()->catalog().revision(), "Low-Mach species schema revision");
    collective_detail::require_uniform_value(*mesh, eos.front()->catalog().species().size(), "Low-Mach species count");
    collective_detail::require_uniform_value(*mesh, static_cast<int>(options.thermal_mode), "Low-Mach thermal mode");
    collective_detail::require_uniform_value(
        *mesh, eos.front()->catalog().fingerprint(), "Low-Mach species schema fingerprint");
    eqmom_native_detail::validate_configuration(*mesh, options, eos);
    if (!options.eqmom_families.empty())
        eqmom_native_detail::validate_geometry(*mesh, true);
}

void LowMachMixtureSolver::Implementation::agree_population_bindings() const
{
    collective_detail::require_uniform_value(*mesh, options.qbmm_families.size(), "Native QBMM phase layout");
    collective_detail::require_uniform_value(*mesh, int(options.qbmm_model.capillarity), "QBMM capillarity");
    collective_detail::require_uniform_value(
        *mesh, int(options.qbmm_capillary_energy_basis), "QBMM capillary energy basis");
    for (const auto& law : options.qbmm_surface_tension_laws)
    {
        collective_detail::require_uniform_value(*mesh, int(bool(law)), "QBMM surface-tension law presence");
        if (!law)
            continue;
        std::string signature, root_signature;
        collective_detail::collective_local_validation(*mesh, "Surface-tension law binding",
            [&]
            {
                signature = surface_tension_law_signature(*law);
                check(signature.size() <= size_t(std::numeric_limits<int>::max()),
                    "Surface-tension law signature is too large.");
                root_signature = signature;
            });
        collective_detail::require_uniform_value(*mesh, signature.size(), "Surface-tension law signature size");
        Teuchos::broadcast(
            *mesh->owned_cell_map()->getComm(), 0, static_cast<int>(root_signature.size()), root_signature.data());
        collective_detail::collective_local_validation(*mesh, "Surface-tension law signature",
            [&] { check(signature == root_signature, "Surface-tension laws differ across ranks."); });
    }
    collective_detail::require_uniform_value(*mesh, int(bool(options.qbmm_bulk_gas_pool)), "QBMM pool presence");
    if (options.qbmm_bulk_gas_pool)
        collective_detail::require_uniform_value(*mesh, options.qbmm_bulk_gas_pool->fingerprint(), "QBMM pool binding");
    if (!options.qbmm_families.empty())
    {
        collective_detail::require_uniform_value(*mesh, int(options.qbmm_model.velocity), "Native QBMM velocity mode");
        collective_detail::require_uniform_value(
            *mesh, int(options.qbmm_model.family_transport), "Native QBMM family transport method");
        if (options.qbmm_model.velocity == QbmmModelOptions::Velocity::NodeDependentSlip)
        {
            collective_detail::require_uniform_value(*mesh, options.qbmm_model.kinetic_cfl, "Kinetic CFL cap");
            collective_detail::require_uniform_value(
                *mesh, options.qbmm_model.maximum_kinetic_substeps, "Kinetic subcycle limit");
            bool requires_force = false;
            for (const auto& law : options.qbmm_node_slip_laws)
            {
                const auto dependency = law ? law->required_body_acceleration_m_per_s2 : std::nullopt;
                collective_detail::require_uniform_value(
                    *mesh, int(dependency.has_value()), "Kinetic law acceleration dependency presence");
                if (dependency)
                {
                    requires_force = true;
                    for (size_t axis = 0; axis < 3; ++axis)
                        collective_detail::require_uniform_value(*mesh,
                            std::bit_cast<unsigned long long>(dependency->component(axis)),
                            "Kinetic law acceleration dependency component");
                }
            }
            const bool axial_kinetic = qbmm_detail::uses_axial_kinetic_transport(options, *mesh);
            if (requires_force || axial_kinetic)
            {
                std::uint64_t physical_fingerprint = 0;
                collective_detail::collective_local_validation(*mesh, "Kinetic physical law declarations",
                    [&]
                    {
                        physical_fingerprint = restart_forced_physical_fingerprint(
                            options, eos, options.qbmm_model.family_transport, axial_kinetic);
                    });
                collective_detail::require_uniform_value(
                    *mesh, physical_fingerprint, "Kinetic physical provider binding");
            }
        }
        if (uses_qbmm_linear_transport(options.qbmm_model))
        {
            collective_detail::require_uniform_value(*mesh, options.qbmm_model.linear_cfl, "QBMM linear CFL cap");
            collective_detail::require_uniform_value(
                *mesh, options.qbmm_model.maximum_linear_substeps, "QBMM linear subcycle limit");
        }
    }
    for (const auto& family : options.qbmm_families)
    {
        collective_detail::require_uniform_value(*mesh, int(bool(family)), "Native QBMM phase binding");
        if (family)
        {
            const auto stamp = qbmm_family_stamp(*family);
            collective_detail::require_uniform_value(*mesh, stamp.catalog_fingerprint, "Native QBMM catalog");
            collective_detail::require_uniform_value(*mesh, stamp.family_fingerprint, "Native QBMM family");
            collective_detail::require_uniform_value(*mesh, stamp.mass_scale_kg, "Native QBMM mass scale");
        }
    }
}

void LowMachMixtureSolver::Implementation::agree_thermodynamic_providers() const
{
    collective_detail::require_uniform_value(
        *mesh, int(bool(options.mixture_dynamic_viscosity)), "Low-Mach viscosity closure presence");
    for (const auto& provider : eos)
    {
        collective_detail::require_uniform_value(*mesh, static_cast<int>(provider->kind()), "Low-Mach phase EOS kind");
        collective_detail::require_uniform_value(
            *mesh, static_cast<int>(provider->energy_convention()), "Low-Mach caloric convention");
        collective_detail::require_uniform_value(*mesh, static_cast<int>(provider->enthalpy_pressure_dependence()),
            "Immutable EOS enthalpy-pressure capability");
        const auto& bounds = provider->bounds();
        collective_detail::require_uniform_value(*mesh, bounds.minimum_temperature, "Low-Mach EOS minimum temperature");
        collective_detail::require_uniform_value(*mesh, bounds.maximum_temperature, "Low-Mach EOS maximum temperature");
        collective_detail::require_uniform_value(*mesh, bounds.minimum_pressure, "Low-Mach EOS minimum pressure");
        collective_detail::require_uniform_value(*mesh, bounds.maximum_pressure, "Low-Mach EOS maximum pressure");
    }
}
} // namespace SimpleFluid::Reacting
