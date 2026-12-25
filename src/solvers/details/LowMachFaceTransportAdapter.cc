/** @file LowMachFaceTransportAdapter.cc
 * @brief Conservative distributed source packets with explicit immutable supplied laws.
 */
#include "solvers/details/LowMachFaceTransportAdapter.hh"
#include "FVM/details/operators/LeastSquaresGeometry.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachEqmomCapillaryStock.hh"
#include "solvers/details/LowMachFourierScale.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachPlanarGeometry.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachRawSpeciesInventory.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/MetadataAgreement.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_OrdinalTraits.hpp>
#include <Tpetra_MultiVector.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>
#include <variant>

namespace SimpleFluid::Reacting::low_mach_faces
{
namespace
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
using detail::binary64::append_product;
using detail::binary64::product;
using detail::binary64::product_terms;
using MV = Pack::multi_vector_type;
using HostView = decltype(std::declval<MV&>().getLocalViewHost(Tpetra::Access::ReadWrite));
using ConstHostView = decltype(std::declval<const MV&>().getLocalViewHost(Tpetra::Access::ReadOnly));
using Vec3 = Mesh::Vec3;
bool uses_composite_fourier(const Mesh& mesh, const Options& options)
{
    return options.fourier && std::holds_alternative<Mesh::MultiRegionPtr>(mesh.variant());
}
double narrow(double value)
{
    require(std::isfinite(value), "Face transport amount/energy is not finitely representable without underflow.");
    return value;
}
double outward_bound(Sum bound)
{
    const double value = bound.value();
    if (!std::isfinite(value) || value <= std::numeric_limits<double>::min())
        return 0.;
    bound += -value;
    const double upper = bound.value() > 0 ? std::nextafter(value, std::numeric_limits<double>::infinity()) : value;
    return std::isfinite(upper) ? upper : 0.;
}
bool same(const DiffusionCompartment& a, const DiffusionCompartment& b)
{
    return a.phase == b.phase && a.population == b.population;
}
StageStamp stamp(const Flow::SourceStageContext& context)
{
    const auto& s = context.transport;
    return {&context.mesh, s.accepted_revision, s.accepted_generation, s.old_geometry_epoch, s.new_geometry_epoch,
        s.schema_fingerprint, s.accepted_time, s.time_step, s.stage};
}
std::uint64_t integer_identity(GO id)
{
    if constexpr (std::numeric_limits<GO>::is_signed)
        require(id >= 0, "Negative canonical face identity.");
    return static_cast<std::uint64_t>(id);
}
/** Read compact native descriptors only: never materialize the handle's
 * compatibility indexer or enumerate global cells/faces. Composite region
 * layouts and periodic interface descriptors are already retained metadata.
 */
template<class Geometry> bool has_native_periodicity(const Geometry& geometry)
{
    if constexpr (requires { geometry.indexer().periodic_dimensions[0]; })
        for (std::size_t axis = 0; axis < 3; ++axis)
            if (geometry.indexer().periodic_dimensions[axis])
                return true;
    if constexpr (requires { geometry.indexer().axial_periodic; })
        if (geometry.indexer().axial_periodic)
            return true;
    if constexpr (requires { geometry.layout().periodic[0]; })
        for (std::size_t axis = 0; axis < 3; ++axis)
            if (geometry.layout().periodic[axis])
                return true;
    if constexpr (requires {
                      geometry.interfaces();
                      geometry.regions();
                  })
    {
        for (const auto& connection : geometry.interfaces())
            if (std::visit(
                    [](const auto& interface)
                    {
                        if constexpr (requires { interface.periodic_translation; })
                            return bool(interface.periodic_translation);
                        else
                            return false;
                    },
                    connection))
                return true;
        for (const auto& region : geometry.regions())
            if (std::visit([](const auto& provider) { return has_native_periodicity(provider.topology()); }, region))
                return true;
    }
    return false;
}
void require_nonperiodic_native_topology(const Mesh& mesh)
{
    require(!mesh.visit([](const auto& geometry) { return has_native_periodicity(geometry); }),
        "Mixture face transport requires nonperiodic topology; native periodic seams are unsupported.");
}

std::size_t validate_cylindrical_seam(const Mesh& mesh, const Mesh::Cylindrical& cylinder)
{
    const auto& indexer = cylinder.indexer();
    const auto local = [&](LO cell) { return cell >= 0 && static_cast<std::size_t>(cell) < mesh.num_local_cells(); };
    const auto owned = [&](LO cell) { return local(cell) && mesh.is_owned_cell(cell); };
    std::set<GO> seam_faces;
    std::size_t owned_seam_faces = 0;
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const auto identity = mesh.face_geometry_global_id(face);
        require(std::in_range<std::size_t>(identity) && static_cast<std::size_t>(identity) < indexer.total_faces(),
            "Cylindrical Fourier contact has an invalid canonical face identity.");
        const auto native = indexer.face_id(static_cast<std::size_t>(identity));
        if (native.orientation != Mesh::Cylindrical::THETA_FACE || native.j != 0)
            continue;
        const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
        const bool own_face = mesh.is_owned_face(face);
        if (!own_face && !owned(owner) && !owned(neighbor))
            continue;
        require(seam_faces.insert(identity).second && !mesh.is_geometry_exterior_face(face) &&
                    !mesh.is_boundary_face(face) && local(owner) && local(neighbor) && owner != neighbor &&
                    own_face == owned(owner) && mesh.opposite_or_periodic_neighbor_cell(face, owner) == neighbor &&
                    mesh.opposite_or_periodic_neighbor_cell(face, neighbor) == owner,
            "Cylindrical Fourier contact requires one owned canonical seam face and its adjacent halo cell.");
        require(
            std::cmp_equal(mesh.cell_geometry_global_id(owner), indexer.cell_ordinal(cylinder.owner_cell(native))) &&
                std::cmp_equal(
                    mesh.cell_geometry_global_id(neighbor), indexer.cell_ordinal(cylinder.neighbor_cell(native))),
            "Cylindrical Fourier contact seam cells differ from the canonical native pair.");
        owned_seam_faces += own_face;
    }
    return owned_seam_faces;
}

CellSpeciesState zero_like(const CellSpeciesState& state)
{
    auto result = state;
    std::ranges::fill(result.amounts, 0.);
    for (auto& p : result.dispersedPopulations)
        std::ranges::fill(p.amounts, 0.);
    return result;
}
} // namespace

LowMachFaceTransportAdapter::LowMachFaceTransportAdapter(std::shared_ptr<const Mesh> mesh,
    std::shared_ptr<const SpeciesCatalog> catalog, Options options, PhaseBindings compartments,
    std::optional<PhaseThermalMode> thermal_mode, FaceTopology topology, bool require_occupied_liquid,
    const Flow::Options* capillary_options)
    : mesh_(std::move(mesh)), catalog_(std::move(catalog)), options_(std::move(options)),
      compartments_(std::move(compartments)), thermal_mode_(thermal_mode), topology_(topology),
      require_occupied_liquid_(require_occupied_liquid)
{
    if (!mesh_)
        throw std::invalid_argument("Face adapter requires a communicator-bearing mesh.");
    collective_detail::collective_local_validation(*mesh_, "Face adapter capillary binding",
        [&]
        {
            if (!capillary_options)
                return;
            const auto np = compartments_.size();
            const auto& sectional = capillary_options->eqmom_families;
            const auto& sectional_laws = capillary_options->eqmom_surface_tension_laws;
            const bool discrete = qbmm_detail::active_capillarity(*capillary_options);
            require((!discrete || capillary_options->qbmm_families.size() == np) &&
                        (sectional.empty() || sectional.size() == np) &&
                        (sectional_laws.empty() || (!sectional.empty() && sectional_laws.size() == np)),
                "Face capillary bindings must follow physical phase order.");
            if (!discrete && sectional.empty())
                return;
            capillary_energy_basis_ = capillary_options->qbmm_capillary_energy_basis;
            sectional_branch_ = capillary_options->eqmom_model.capillary_branch;
            sectional_domain_ = capillary_options->eqmom_model.capillary_domain;
            capillary_.resize(compartments_.size());
            for (std::size_t a = 0; a < np; ++a)
            {
                auto& binding = capillary_[a];
                if (!sectional.empty())
                    binding.sectional = sectional[a];
                if (!sectional_laws.empty())
                {
                    binding.law = sectional_laws[a];
                    require(!binding.law || binding.sectional, "A sectional face tension needs its population schema.");
                }
                if (qbmm_detail::active_capillary_family(*capillary_options, a))
                {
                    require(!binding.sectional, "A face phase cannot have both discrete and sectional populations.");
                    binding.discrete = capillary_options->qbmm_families[a];
                    require(bool(binding.discrete), "A discrete face tension needs its population schema.");
                    binding.law = capillary_options->qbmm_surface_tension_laws[a];
                }
            }
        });
    std::string signature;
    std::size_t local_seam_faces = 0, expected_seam_faces = 0;
    collective_detail::collective_local_validation(*mesh_, "Face adapter immutable configuration",
        [&]
        {
            require(catalog_ && !options_.identity.empty() && options_.revision > 0 &&
                        options_.schema_fingerprint == catalog_->fingerprint() &&
                        (options_.diffusion || options_.fourier),
                "Face adapter needs immutable identity/revision/schema and explicit laws.");
            const auto ns = catalog_->species().size();
            require(ns <= (std::numeric_limits<std::size_t>::max() - 8) / 3 &&
                        options_.physical_phase < compartments_.size() &&
                        compartments_[options_.physical_phase].size() == ns,
                "Face packet schema/phase is invalid.");
            std::set<std::tuple<SpeciesId, SpeciesPhase, std::string>> roles;
            for (const auto& phase : compartments_)
            {
                if (phase.empty())
                    continue; // Chemically passive physical gas, never the contact phase.
                require(phase.size() == ns, "Face phase bindings must explicitly cover catalog order.");
                for (std::size_t s = 0; s < ns; ++s)
                    require(static_cast<std::size_t>(phase[s].phase) < 4 &&
                                (phase[s].population.empty() || phase[s].phase == SpeciesPhase::Dispersed) &&
                                roles.emplace(catalog_->species()[s].id, phase[s].phase, phase[s].population).second,
                        "Face physical phases must bind unique valid chemical compartments.");
            }
            std::ostringstream text;
            text << options_.identity.size() << ':' << options_.identity << ':' << options_.revision << ':'
                 << options_.schema_fingerprint << ':' << options_.physical_phase << ':' << compartments_.size();
            for (const auto& phase : compartments_)
                for (const auto& c : phase)
                    text << ':' << int(c.phase) << ':' << c.population.size() << ':' << c.population;
            for (size_t p = 0; p < compartments_.size(); ++p)
                if (compartments_[p].empty())
                    text << ":passive:" << p;
            for (std::size_t p = 0; p < capillary_.size(); ++p)
                if (const auto& binding = capillary_[p]; binding.sectional)
                {
                    const auto& family = *binding.sectional;
                    const auto matches_family = [&](const auto& role)
                    { return role.phase == SpeciesPhase::Dispersed && role.population == family.population(); };
                    require(family.catalog_fingerprint() == catalog_->fingerprint() && compartments_[p].size() == ns &&
                                std::ranges::all_of(compartments_[p], matches_family) &&
                                (!thermal_mode_ || *thermal_mode_ == PhaseThermalMode::Equilibrium),
                        "A sectional face phase requires its matching dispersed population and equilibrium "
                        "temperature.");
                    require(!options_.diffusion || p != options_.physical_phase,
                        "Unpaired face diffusion cannot change sectional EQMOM material.");
                    text << ":sectional:" << p << ':' << family.fingerprint() << ':' << bool(binding.law) << ':'
                         << static_cast<int>(capillary_energy_basis_) << ':'
                         << sectional_domain_.small_size_continuation_certified << ':'
                         << sectional_domain_.unbounded_tail_certified << ':'
                         << bool(sectional_branch_.internal_pressure_interval) << ':'
                         << bool(sectional_branch_.pressure_seed_pa) << std::hexfloat;
                    if (const auto& range = sectional_branch_.internal_pressure_interval)
                        text << ':' << range->lower << ':' << range->upper;
                    if (const auto& seed = sectional_branch_.pressure_seed_pa)
                        text << ':' << *seed;
                    text << std::defaultfloat;
                    if (binding.law)
                    {
                        const auto law = surface_tension_law_signature(*binding.law);
                        text << ':' << law.size() << ':' << law;
                    }
                }
            text << ':' << bool(options_.diffusion) << ':' << bool(options_.fourier);
            if (options_.diffusion)
            {
                const auto& d = *options_.diffusion;
                const auto& b = d.binding;
                require(!b.identity.empty() && b.revision > 0 && b.schemaFingerprint == catalog_->fingerprint() &&
                            d.molar_conductance && d.partial_molar_enthalpy && !d.primary_species.empty(),
                    "Diffusion needs explicit coefficients, donor partial h and immutable metadata.");
                require(b.energyConvention == EnergyConvention::SensibleEnergy ||
                            b.energyConvention == EnergyConvention::IncludesFormationEnergy,
                    "Invalid diffusion caloric convention.");
                require(b.counterSpecies.has_value(), "Diffusion requires explicit finite counter-species selection.");
                const auto counter = catalog_->index(*b.counterSpecies);
                require(same(compartments_[options_.physical_phase][counter], b.counter) &&
                            catalog_->allows(*b.counterSpecies, b.counter.phase),
                    "Finite counter must belong to the same carrier.");
                std::set<SpeciesId> primary;
                for (const auto id : d.primary_species)
                {
                    const auto s = catalog_->index(id);
                    require(primary.insert(id).second &&
                                same(compartments_[options_.physical_phase][s], b.transported) &&
                                catalog_->allows(id, b.transported.phase) &&
                                !(same(b.transported, b.counter) && id == *b.counterSpecies),
                        "Primary diffusion species/binding is invalid or duplicates its counter.");
                }
                text << ':' << b.identity.size() << ':' << b.identity << ':' << b.revision << ':' << b.schemaFingerprint
                     << ':' << int(b.energyConvention) << ':' << int(b.transported.phase) << ':'
                     << b.transported.population.size() << ':' << b.transported.population << ':'
                     << int(b.counter.phase) << ':' << b.counter.population.size() << ':' << b.counter.population << ':'
                     << *b.counterSpecies;
                text << ':' << d.primary_species.size();
                for (const auto id : d.primary_species)
                    text << ':' << id;
            }
            if (options_.fourier)
            {
                const auto& h = *options_.fourier;
                require(!h.identity.empty() && h.revision > 0 && h.schema_fingerprint == catalog_->fingerprint() &&
                            h.conductance,
                    "Fourier contact requires explicit immutable conductance metadata.");
                text << ':' << h.identity.size() << ':' << h.identity << ':' << h.revision << ':'
                     << h.schema_fingerprint;
            }
            if (topology_ == FaceTopology::ClosedAzimuthalFourier)
            {
                using Cylinder = Mesh::Cylindrical;
                const auto* cylinder = std::get_if<Mesh::CylindricalPtr>(&mesh_->variant());
                require(cylinder && (*cylinder)->is_theta_periodic() && options_.fourier && !options_.diffusion &&
                            thermal_mode_ == PhaseThermalMode::Equilibrium &&
                            !(*cylinder)->indexer().periodic_dimensions[Cylinder::R] &&
                            !(*cylinder)->indexer().periodic_dimensions[Cylinder::AXIAL],
                    "Azimuthal seam contact requires a native closed cylinder and a Fourier-only equilibrium stage.");
                local_seam_faces = validate_cylindrical_seam(*mesh_, **cylinder);
                const auto& dimensions = (*cylinder)->num_cells_per_dimension();
                expected_seam_faces = static_cast<std::size_t>(dimensions[Cylinder::R]) * dimensions[Cylinder::AXIAL];
            }
            else
                require_nonperiodic_native_topology(*mesh_);
            const bool composite = uses_composite_fourier(*mesh_, options_);
            if (composite)
                require(low_mach_detail::closed_affine_composite(*std::get<Mesh::MultiRegionPtr>(mesh_->variant())),
                    "Composite Fourier contact requires closed affine regions and complete planar joins.");
            // The two-sided gradient stencil introduces extra imports and an export,
            // including on ranks with no incident faces.
            text << ':' << static_cast<int>(topology_) << ':' << composite;
            signature = text.str();
            owned_cells_ = mesh_->owned_cell_map();
            overlap_cells_ = mesh_->overlap_cell_map();
            owned_faces_ = mesh_->owned_face_map();
            overlap_faces_ = mesh_->overlap_face_map();
            require(!owned_cells_.is_null() && !overlap_cells_.is_null() && !owned_faces_.is_null() &&
                        !overlap_faces_.is_null(),
                "Face adapter requires native field maps.");
        });
    collective_detail::require_uniform_text(*mesh_, signature,
        {.size_check = "Face law metadata size", .too_large = "Face law metadata is too large.",
            .length = "Face law metadata length", .buffers = "Face law metadata buffers",
            .mismatch = "Face law identities/schema/bindings must agree on every rank."});
    if (topology_ == FaceTopology::ClosedAzimuthalFourier)
    {
        std::size_t global_seam_faces = 0;
        Teuchos::reduceAll(*owned_faces_->getComm(), Teuchos::REDUCE_SUM, 1, &local_seam_faces, &global_seam_faces);
        const bool unique = owned_faces_->isOneToOne();
        collective_detail::collective_local_validation(*mesh_, "Cylindrical Fourier seam coverage",
            [&]
            {
                require(global_seam_faces == expected_seam_faces && unique,
                    "Cylindrical Fourier contact does not have unique global coverage of the azimuthal seam.");
            });
    }
    // Import construction and import calls are collective library seams, never inside a pure-local fence.
    cell_import_ = std::make_unique<Pack::import_type>(owned_cells_, overlap_cells_);
    face_import_ = std::make_unique<Pack::import_type>(owned_faces_, overlap_faces_);
}

Receipt LowMachFaceTransportAdapter::preview(
    const Flow::SourceStageContext& context, std::span<const CellSpeciesState> post_chemistry) const
{
    return preview(context, post_chemistry, context.thermodynamic_trial.cells);
}

Receipt LowMachFaceTransportAdapter::preview(const Flow::SourceStageContext& context,
    std::span<const CellSpeciesState> post_chemistry, std::span<const Flow::CellState> prepared_caloric_guesses) const
{
    return preview_impl(context, post_chemistry, prepared_caloric_guesses, {}, false);
}
Receipt LowMachFaceTransportAdapter::preview(const Flow::SourceStageContext& context,
    std::span<const CellSpeciesState> post_chemistry, std::span<const Flow::CellState> prepared_caloric_guesses,
    std::span<const std::vector<std::array<long double, 2>>> owner_parts) const
{
    return preview_impl(context, post_chemistry, prepared_caloric_guesses, owner_parts, true);
}

struct LowMachFaceTransportAdapter::Preview
{
    enum ContactColumn : std::size_t
    {
        implicit_conductance = 3,
        contact_columns
    };
    enum CorrectionColumn : std::size_t
    {
        skew_contributor,
        skew_heat,
        skew_heat_remainder,
        skew_decrease,
        skew_increase,
        side_columns
    };

    struct CellSampleColumns
    {
        explicit CellSampleColumns(std::size_t species_count)
            : temperature(2 * species_count), pressure(temperature + 1), volume(pressure + 1), density(volume + 1),
              counter_amount(density + 1), bulk_volume(counter_amount + 1), temperature_resolution(bulk_volume + 1)
        {
        }

        std::size_t count(bool fourier) const { return temperature_resolution + fourier; }
        std::size_t temperature, pressure, volume, density, counter_amount, bulk_volume, temperature_resolution;
    };

    struct FacePacketColumns
    {
        explicit FacePacketColumns(std::size_t species_count)
            : owner_enthalpy(1 + species_count), neighbor_enthalpy(1 + 2 * species_count),
              owner_counter_enthalpy(1 + 3 * species_count), neighbor_counter_enthalpy(owner_counter_enthalpy + 1),
              heat(neighbor_counter_enthalpy + 1), heat_decrease(heat + 1), heat_increase(heat + 2),
              conductance(heat + 3), thermal_scale(heat + 4), scale_exponent(heat + 5)
        {
        }

        std::size_t count(bool fourier) const { return fourier ? scale_exponent + 1 : heat_decrease; }
        std::size_t owner_enthalpy, neighbor_enthalpy, owner_counter_enthalpy, neighbor_counter_enthalpy;
        std::size_t heat, heat_decrease, heat_increase, conductance, thermal_scale, scale_exponent;
    };

    Preview(const LowMachFaceTransportAdapter& producer, const Flow::SourceStageContext& stage,
        std::span<const CellSpeciesState> donors, std::span<const Flow::CellState> caloric_guesses,
        std::span<const std::vector<std::array<long double, 2>>> predecessor_parts, bool use_raw_authority)
        : adapter(producer), context(stage), post_chemistry(donors), prepared_caloric_guesses(caloric_guesses),
          owner_parts(predecessor_parts), raw_authority(use_raw_authority), ns(adapter.catalog_->species().size()),
          np(adapter.compartments_.size()), physical(adapter.options_.physical_phase), sample_columns(ns),
          packet_columns(ns), composite_fourier(uses_composite_fourier(*adapter.mesh_, adapter.options_))
    {
    }

    const LowMachFaceTransportAdapter& adapter;
    const Flow::SourceStageContext& context;
    const std::span<const CellSpeciesState> post_chemistry;
    const std::span<const Flow::CellState> prepared_caloric_guesses;
    const std::span<const std::vector<std::array<long double, 2>>> owner_parts;
    const bool raw_authority;
    const std::size_t ns, np, physical;
    const CellSampleColumns sample_columns;
    const FacePacketColumns packet_columns;
    const bool composite_fourier;
    std::unique_ptr<MV> owned_samples, overlap_samples, owned_packets, overlap_packets;
    std::unique_ptr<MV> owned_contacts, overlap_contacts, owned_corrections, overlap_corrections;
    std::vector<double> selected_capillary_slope;
    Receipt result;

    void validate_inputs() const;
    void allocate_buffers();
    void pack_owned_cells();
    void validate_cell_inventory(const CellSpeciesState& state) const;
    void pack_cell_sample(std::size_t c, const HostView& samples);

    struct CapillarySample
    {
        double volume, mass, enthalpy_temperature;
    };
    bool active_capillary(std::size_t phase) const;
    const SurfaceTensionLaw* surface_tension(std::size_t phase) const;
    void validate_sectional_stock(std::size_t c, std::size_t phase, std::span<const double> amounts) const;
    CapillarySample capillary_sample(
        std::size_t cell, std::size_t phase, std::span<const double> amounts, double temperature) const;
    std::pair<SideSample, double> sample_side(LO cell, const ConstHostView& samples) const;
    void evaluate_owned_faces();
    void pack_diffusion(LO row, const FaceContext& law, const DiffusionLaw& diffusion, const HostView& packets);
    void pack_fourier(LO row, const FaceContext& law, const FourierLaw& fourier, LO face, LO owner, double radius_a,
        double radius_b, const HostView& packets, const HostView& contacts);
    void pack_composite_contact(
        LO row, const FaceContext& law, double conductance, LO face, LO owner, const HostView& contacts);
    void pack_composite_corrections();
    void complete_composite_packets();

    void decode_incident_faces();
    void linearize_fourier_contacts();
    void reserve_diffusion_donors();
    void assemble_sources();
    void append_diffusion_side(const CanonicalDiffusionFace& raw, const SpeciesDiffusionFaceLedger& event,
        const SpeciesDiffusionBinding& binding, std::optional<std::size_t> c, double sign,
        std::span<std::vector<Sum>> gross);
    void append_fourier_side(const FourierFaceLedger& face, std::optional<std::size_t> c, double sign,
        std::span<std::vector<Sum>> gross, std::span<std::vector<Flow::FourierFaceResolution>> resolution);
};

void LowMachFaceTransportAdapter::Preview::validate_inputs() const
{
    const auto& mesh = *adapter.mesh_;
    require(&context.mesh == adapter.mesh_.get() && context.transport.new_geometry_epoch == mesh.geometry_epoch() &&
                context.transport.schema_fingerprint == adapter.catalog_->fingerprint() &&
                context.transport.time_step > 0 && std::isfinite(context.transport.time_step) &&
                std::isfinite(context.transport.accepted_time) &&
                std::isfinite(context.transport.accepted_time + context.transport.time_step) &&
                context.transport.accepted_time + context.transport.time_step > context.transport.accepted_time &&
                !context.transport.stage.provider_identity.empty() && context.transport.stage.provider_revision > 0 &&
                context.transport.new_control_volumes.size() == mesh.num_owned_cells() &&
                context.thermodynamic_trial.cells.size() == mesh.num_owned_cells() &&
                prepared_caloric_guesses.size() == mesh.num_owned_cells() &&
                post_chemistry.size() == mesh.num_owned_cells(),
        "Face stage is stale, foreign or malformed.");
    const auto resolution = context.conditioned_temperature_resolution_K;
    require(resolution.empty() || resolution.size() == post_chemistry.size(),
        "Fourier temperature resolution must follow the owned cell layout.");
    if (raw_authority)
    {
        require(owner_parts.size() == post_chemistry.size(), "Raw face predecessor owned rows differ.");
        for (std::size_t c = 0; c < post_chemistry.size(); ++c)
            validate_raw_inventory(*adapter.catalog_, post_chemistry[c], owner_parts[c]);
    }
    require(mesh.owned_cell_map().getRawPtr() == adapter.owned_cells_.getRawPtr() &&
                mesh.overlap_cell_map().getRawPtr() == adapter.overlap_cells_.getRawPtr() &&
                mesh.owned_face_map().getRawPtr() == adapter.owned_faces_.getRawPtr() &&
                mesh.overlap_face_map().getRawPtr() == adapter.overlap_faces_.getRawPtr(),
        "Face stage field maps changed.");
    if (adapter.topology_ == FaceTopology::ClosedAzimuthalFourier)
        require(context.transport.old_geometry_epoch == context.transport.new_geometry_epoch,
            "Azimuthal seam Fourier contact requires fixed geometry.");
    else
        require_nonperiodic_native_topology(mesh);
}

void LowMachFaceTransportAdapter::Preview::allocate_buffers()
{
    const bool fourier = adapter.options_.fourier.has_value();
    owned_samples = std::make_unique<MV>(adapter.owned_cells_, sample_columns.count(fourier), true);
    overlap_samples = std::make_unique<MV>(adapter.overlap_cells_, sample_columns.count(fourier), true);
    owned_packets = std::make_unique<MV>(adapter.owned_faces_, packet_columns.count(fourier), true);
    overlap_packets = std::make_unique<MV>(adapter.overlap_faces_, packet_columns.count(fourier), true);
    if (composite_fourier)
    {
        owned_contacts = std::make_unique<MV>(adapter.owned_faces_, contact_columns, true);
        overlap_contacts = std::make_unique<MV>(adapter.overlap_faces_, contact_columns, true);
        owned_corrections = std::make_unique<MV>(adapter.owned_faces_, 2 * side_columns, true);
        overlap_corrections = std::make_unique<MV>(adapter.overlap_faces_, 2 * side_columns, true);
    }
    if (active_capillary(physical) && fourier)
        selected_capillary_slope.resize(post_chemistry.size());
}

void LowMachFaceTransportAdapter::Preview::pack_owned_cells()
{
    const auto samples = owned_samples->getLocalViewHost(Tpetra::Access::ReadWrite);
    for (std::size_t c = 0; c < post_chemistry.size(); ++c)
    {
        validate_cell_inventory(post_chemistry[c]);
        pack_cell_sample(c, samples);
    }
}

void LowMachFaceTransportAdapter::Preview::validate_cell_inventory(const CellSpeciesState& state) const
{
    const auto& catalog = *adapter.catalog_;
    state.validate(catalog);
    const auto bound = [this](std::size_t s, const DiffusionCompartment& role)
    {
        return std::ranges::any_of(adapter.compartments_, [s, &role](const auto& physical_roles)
            { return !physical_roles.empty() && same(physical_roles[s], role); });
    };
    for (std::size_t s = 0; s < ns; ++s)
    {
        const auto id = catalog.species()[s].id;
        for (std::size_t phase = 0; phase < 4; ++phase)
        {
            const DiffusionCompartment role{static_cast<SpeciesPhase>(phase), {}};
            require(state.amount(catalog, id, role.phase) == 0 || bound(s, role),
                "A positive chemical inventory is absent from the physical phase binding.");
        }
        for (const auto& population : state.dispersedPopulations)
        {
            const DiffusionCompartment role{SpeciesPhase::Dispersed, population.id};
            require(population.amounts[s] == 0 || bound(s, role),
                "A positive dispersed inventory is absent from the physical phase binding.");
        }
    }
}

void LowMachFaceTransportAdapter::Preview::pack_cell_sample(std::size_t c, const HostView& samples)
{
    const auto& catalog = *adapter.catalog_;
    const auto& mesh = *adapter.mesh_;
    const auto resolution = context.conditioned_temperature_resolution_K;
    const auto cell = static_cast<LO>(c);
    require(context.transport.new_control_volumes[c] == mesh.cell_volume(cell),
        "Face stage uses current trial volumes, never accepted-old or advected phase volumes.");
    const auto& phases = prepared_caloric_guesses[c].phases;
    const auto& original_phases = context.thermodynamic_trial.cells[c].phases;
    require(phases.size() == np && original_phases.size() == np && phases[physical].thermodynamics &&
                phases[physical].thermodynamics.get() == original_phases[physical].thermodynamics.get() &&
                phases[physical].thermodynamics->catalog().fingerprint() == catalog.fingerprint(),
        "Face stage physical EOS/schema binding is invalid.");
    if (adapter.options_.diffusion)
        require(phases[physical].thermodynamics->energy_convention() ==
                    adapter.options_.diffusion->binding.energyConvention,
            "Diffusion h and phase energy conventions differ.");
    const auto row = adapter.owned_cells_->getLocalElement(mesh.cell_global_id(cell));
    require(row != Teuchos::OrdinalTraits<LO>::invalid(), "Face stage owned cell map is inconsistent.");
    std::vector<double> amounts(ns), x(ns);
    Sum total, mass;
    for (std::size_t s = 0; s < ns; ++s)
    {
        const auto& role = adapter.compartments_[physical][s];
        amounts[s] = post_chemistry[c].amount(catalog, catalog.species()[s].id, role.phase, role.population);
        total += amounts[s];
        append_product(mass, amounts[s], catalog.species()[s].molarMass);
        samples(row, s) = amounts[s];
    }
    validate_sectional_stock(c, physical, amounts);
    double phase_volume = 0, phase_density = 0, temperature = 0;
    const double pressure = phases[physical].absolute_pressure;
    require(std::isfinite(pressure), "Face candidate phase pressure is nonfinite.");
    if (total.value() > 0)
    {
        temperature = phases[physical].temperature;
        require(std::isfinite(temperature) && temperature > 0 && pressure > 0,
            "Occupied post-chemistry phase requires a supplied valid thermal guess.");
        if (const auto* law = surface_tension(physical))
            require(temperature >= law->minimum_temperature_K && temperature <= law->maximum_temperature_K,
                "Occupied face phase is outside its surface-tension temperature domain.");
        if (active_capillary(physical))
        {
            const auto sample = capillary_sample(c, physical, amounts, temperature);
            phase_volume = sample.volume;
            phase_density = sample.mass / phase_volume;
            if (!selected_capillary_slope.empty())
                selected_capillary_slope[c] = sample.enthalpy_temperature;
        }
        else
        {
            for (std::size_t s = 0; s < ns; ++s)
                x[s] = narrow(amounts[s] / total.value());
            const auto point = phases[physical].thermodynamics->evaluate(temperature, pressure, x);
            phase_density = point.density;
            phase_volume = narrow(mass.value() / phase_density);
        }
        require(std::isfinite(phase_volume) && phase_volume > 0 && std::isfinite(phase_density) && phase_density > 0,
            "Post-chemistry EOS phase volume or density is invalid.");
    }
    for (std::size_t s = 0; s < ns; ++s)
    {
        double concentration = 0;
        if (adapter.options_.diffusion && phase_volume > 0)
        {
            const auto& role = adapter.options_.diffusion->binding.transported;
            // Only selected species need this compartment; other species can forbid it.
            if (std::ranges::find(adapter.options_.diffusion->primary_species, catalog.species()[s].id) !=
                adapter.options_.diffusion->primary_species.end())
                concentration =
                    product({post_chemistry[c].amount(catalog, catalog.species()[s].id, role.phase, role.population)},
                        phase_volume);
        }
        samples(row, ns + s) = concentration;
    }
    samples(row, sample_columns.temperature) = temperature;
    if (adapter.options_.fourier && !resolution.empty())
    {
        require(resolution[c].size() == np, "Fourier temperature resolution phase layout differs.");
        const double radius = resolution[c][physical];
        require(std::isfinite(radius) && radius >= 0., "Invalid conditioned temperature radius.");
        // A newly prepared temperature has no previous conditioned-root provenance.
        if (temperature > 0. && temperature == original_phases[physical].temperature)
            samples(row, sample_columns.temperature_resolution) = radius;
    }
    samples(row, sample_columns.pressure) = pressure;
    samples(row, sample_columns.volume) = phase_volume;
    samples(row, sample_columns.density) = phase_density;
    double counter = 0;
    if (adapter.options_.diffusion)
    {
        const auto& b = adapter.options_.diffusion->binding;
        counter = post_chemistry[c].amount(catalog, *b.counterSpecies, b.counter.phase, b.counter.population);
    }
    samples(row, sample_columns.counter_amount) = counter;
    samples(row, sample_columns.bulk_volume) = context.transport.new_control_volumes[c];
}

bool LowMachFaceTransportAdapter::Preview::active_capillary(std::size_t phase) const
{
    return !adapter.capillary_.empty() && adapter.capillary_[phase].active();
}

const SurfaceTensionLaw* LowMachFaceTransportAdapter::Preview::surface_tension(std::size_t phase) const
{
    return adapter.capillary_.empty() ? nullptr : adapter.capillary_[phase].law.get();
}

void LowMachFaceTransportAdapter::Preview::validate_sectional_stock(
    std::size_t c, std::size_t phase, std::span<const double> amounts) const
{
    if (adapter.capillary_.empty() || !adapter.capillary_[phase].sectional)
        return;
    const auto& stock = context.transport.cells.at(c).phases.at(phase);
    const auto& gas = *prepared_caloric_guesses[c].phases[phase].thermodynamics;
    const bool occupied = std::ranges::any_of(amounts, [](double n) { return n > 0; });
    require(stock.population_number && std::isfinite(*stock.population_number) && *stock.population_number >= 0 &&
                (*stock.population_number > 0) == occupied && stock.eqmom_shape &&
                std::ranges::equal(stock.moles, amounts) && gas.kind() == EOSKind::Gas,
        "Sectional face transport requires matching transported gas material, count and compact shape.");
}

LowMachFaceTransportAdapter::Preview::CapillarySample LowMachFaceTransportAdapter::Preview::capillary_sample(
    std::size_t c, std::size_t phase, std::span<const double> amounts, double temperature) const
{
    const auto& binding = adapter.capillary_[phase];
    const auto& cell = prepared_caloric_guesses[c];
    const auto& state = cell.phases[phase];
    if (binding.sectional)
    {
        const auto& stock = context.transport.cells.at(c).phases.at(phase);
        const auto result = eqmom_native_detail::sample_capillary_stock(*binding.sectional, *stock.population_number,
            stock.moles, *stock.eqmom_shape, *state.thermodynamics, *binding.law, temperature, state.absolute_pressure,
            adapter.sectional_branch_, adapter.sectional_domain_, adapter.capillary_energy_basis_);
        return {result.total_volume_m3, result.total_mass_kg, result.dcarrier_enthalpy_dT};
    }
    const auto& family = *binding.discrete;
    const auto result = solve_qbmm_capillary_family(family,
        {family.population(), family.catalog().fingerprint(), amounts, cell.phase_numbers.at(phase).value(),
            cell.qbmm_shape.at(phase).value(), family.fingerprint()},
        *state.thermodynamics, *binding.law, temperature, state.absolute_pressure, {}, adapter.capillary_energy_basis_);
    return {result.total_volume_m3, result.total_mass_kg, result.dcarrier_enthalpy_dT};
}

std::pair<SideSample, double> LowMachFaceTransportAdapter::Preview::sample_side(
    LO cell, const ConstHostView& samples) const
{
    const auto row = adapter.overlap_cells_->getLocalElement(adapter.mesh_->cell_global_id(cell));
    require(row != Teuchos::OrdinalTraits<LO>::invalid(), "Interior face requires its one-layer cell halo.");
    SideSample side;
    side.physical_moles.resize(ns);
    side.mole_fractions.resize(ns);
    side.concentrations.resize(ns);
    Sum amount;
    for (std::size_t s = 0; s < ns; ++s)
    {
        side.physical_moles[s] = samples(row, s);
        side.concentrations[s] = samples(row, ns + s);
        amount += side.physical_moles[s];
    }
    if (amount.value() > 0)
        for (std::size_t s = 0; s < ns; ++s)
            side.mole_fractions[s] = narrow(side.physical_moles[s] / amount.value());
    side.temperature = samples(row, sample_columns.temperature);
    side.absolute_pressure = samples(row, sample_columns.pressure);
    side.phase_volume = samples(row, sample_columns.volume);
    side.density = samples(row, sample_columns.density);
    side.counter_moles = samples(row, sample_columns.counter_amount);
    side.bulk_volume = samples(row, sample_columns.bulk_volume);
    const double radius = adapter.options_.fourier ? samples(row, sample_columns.temperature_resolution) : 0.;
    return std::pair{std::move(side), radius};
}

void LowMachFaceTransportAdapter::Preview::evaluate_owned_faces()
{
    const auto& mesh = *adapter.mesh_;
    const auto samples = overlap_samples->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto packets = owned_packets->getLocalViewHost(Tpetra::Access::ReadWrite);
    const auto contacts = composite_fourier ? owned_contacts->getLocalViewHost(Tpetra::Access::ReadWrite) : HostView{};
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (!mesh.is_owned_face(face))
            continue;
        const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
        require(owner != Mesh::invalid_local_id(), "Canonical face owner cell is absent.");
        if (mesh.is_geometry_exterior_face(face))
        {
            require(mesh.opposite_or_periodic_neighbor_cell(face, owner) == Mesh::invalid_local_id(),
                "This no-flux-boundary draft rejects periodic face pairs.");
            continue;
        }
        require(neighbor != Mesh::invalid_local_id() && mesh.is_owned_cell(owner),
            "Canonical event owner must own the source-oriented owner cell.");
        const auto [a, radius_a] = sample_side(owner, samples);
        const auto [b, radius_b] = sample_side(neighbor, samples);
        const auto center = mesh.face_centroid(face), normal = mesh.face_normal(face);
        const FaceContext law{.algebraic_identity = mesh.face_global_id(face),
            .geometry_identity = mesh.face_geometry_global_id(face),
            .area = mesh.face_area(face),
            .center_distance = mesh.face_cell_center_distance(face),
            .accepted_time = context.transport.accepted_time,
            .time_step = context.transport.time_step,
            .center = {center.x, center.y, center.z},
            .normal = {normal.x, normal.y, normal.z},
            .owner = a,
            .neighbor = b};
        require(std::ranges::all_of(law.center, [](double x) { return std::isfinite(x); }) &&
                    std::ranges::all_of(law.normal, [](double x) { return std::isfinite(x); }) &&
                    std::isfinite(law.area) && law.area > 0 && std::isfinite(law.center_distance) &&
                    law.center_distance > 0,
            "Face law geometry is invalid.");
        const auto row = adapter.owned_faces_->getLocalElement(law.algebraic_identity);
        require(row != Teuchos::OrdinalTraits<LO>::invalid(), "Canonical face owned map is inconsistent.");
        packets(row, 0) = 1.; // Numerical active flag only, never an encoded entity ID.
        if (adapter.require_occupied_liquid_ && (a.phase_volume == 0 || b.phase_volume == 0))
            continue;
        if (adapter.options_.diffusion)
            pack_diffusion(row, law, *adapter.options_.diffusion, packets);
        if (adapter.options_.fourier)
            pack_fourier(row, law, *adapter.options_.fourier, face, owner, radius_a, radius_b, packets, contacts);
    }
}

void LowMachFaceTransportAdapter::Preview::pack_diffusion(
    LO row, const FaceContext& law, const DiffusionLaw& diffusion, const HostView& packets)
{
    const auto& catalog = *adapter.catalog_;
    const auto& a = law.owner;
    const auto& b = law.neighbor;
    const auto conductance = diffusion.molar_conductance(law);
    require(conductance.size() == ns, "Molar conductance must use catalog order.");
    std::vector<double> flux(ns);
    Sum primary_mass;
    for (std::size_t s = 0; s < ns; ++s)
    {
        const bool selected =
            std::ranges::find(diffusion.primary_species, catalog.species()[s].id) != diffusion.primary_species.end();
        require(std::isfinite(conductance[s]) && conductance[s] >= 0 && (selected || conductance[s] == 0),
            "Molar conductance is invalid or selects an undeclared species.");
        require(conductance[s] == 0 || (a.phase_volume > 0 && b.phase_volume > 0),
            "Finite same-carrier diffusion contact requires both physical carrier phases.");
        flux[s] = product({law.time_step, conductance[s], a.concentrations[s] - b.concentrations[s]});
        packets(row, 1 + s) = flux[s];
        append_product(primary_mass, flux[s], catalog.species()[s].molarMass);
        if (flux[s] != 0)
        {
            const double h = diffusion.partial_molar_enthalpy(
                catalog.species()[s].id, diffusion.binding.transported, flux[s] > 0 ? a : b);
            require(std::isfinite(h), "Supplied donor partial-molar enthalpy is nonfinite.");
            packets(row, (flux[s] > 0 ? packet_columns.owner_enthalpy : packet_columns.neighbor_enthalpy) + s) = h;
        }
    }
    const auto counter = catalog.index(*diffusion.binding.counterSpecies);
    const double n = detail::binary64::product({-primary_mass.value()}, catalog.species()[counter].molarMass);
    if (n != 0)
    {
        const double h = diffusion.partial_molar_enthalpy(
            *diffusion.binding.counterSpecies, diffusion.binding.counter, n > 0 ? a : b);
        require(std::isfinite(h), "Supplied finite-counter partial-molar enthalpy is nonfinite.");
        packets(row, n > 0 ? packet_columns.owner_counter_enthalpy : packet_columns.neighbor_counter_enthalpy) = h;
    }
}

void LowMachFaceTransportAdapter::Preview::pack_fourier(LO row, const FaceContext& law, const FourierLaw& fourier,
    LO face, LO owner, double radius_a, double radius_b, const HostView& packets, const HostView& contacts)
{
    const auto& a = law.owner;
    const auto& b = law.neighbor;
    const double g = fourier.conductance(law);
    require(std::isfinite(g) && g >= 0 && (g == 0 || (a.phase_volume > 0 && b.phase_volume > 0)),
        "Fourier contact requires finite nonnegative conductance and two occupied selected phases.");
    // Use the supplied law before the skew split changes the implicit coefficient.
    const auto [scale, exponent] =
        fourier_thermal_detail::HeatScale::contact(g, law.time_step, a.temperature, b.temperature);
    packets(row, packet_columns.thermal_scale) = scale;
    packets(row, packet_columns.scale_exponent) = exponent;
    if (composite_fourier)
        return pack_composite_contact(row, law, g, face, owner, contacts);
    packets(row, packet_columns.conductance) = g;
    const double q = product({law.time_step, g, a.temperature - b.temperature});
    packets(row, packet_columns.heat) = q;
    if (g > 0)
    {
        const auto [decrease, increase] = source_stage_detail::fourier_temperature_bounds(
            a.temperature, b.temperature, g, radius_a, radius_b, law.time_step);
        packets(row, packet_columns.heat_decrease) = decrease;
        packets(row, packet_columns.heat_increase) = increase;
    }
}

void LowMachFaceTransportAdapter::Preview::pack_composite_contact(
    LO row, const FaceContext& law, double conductance, LO face, LO owner, const HostView& contacts)
{
    if (conductance == 0)
        return;
    const auto& mesh = *adapter.mesh_;
    const auto d = mesh.cell_center_vector(face, owner);
    const auto area = mesh.face_area_vector_outward(face, owner);
    const double alignment = area.dot(d) / law.area / law.center_distance;
    require(std::isfinite(alignment) && alignment > 0, "Composite Fourier contact has invalid oriented separation.");
    if (area.cross(d) == Vec3{})
    {
        contacts(row, implicit_conductance) = conductance;
        return;
    }
    const double implicit = product({conductance, alignment});
    const auto tangential = FVM::detail::non_orthogonal_area_vector(area, d);
    contacts(row, implicit_conductance) = implicit;
    for (std::size_t axis = 0; axis < 3; ++axis)
        contacts(row, axis) = product({-.5, conductance, law.center_distance, tangential.component(axis)}, law.area);
}

void LowMachFaceTransportAdapter::Preview::pack_composite_corrections()
{
    const auto& mesh = *adapter.mesh_;
    const auto contacts = overlap_contacts->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto cell_samples = overlap_samples->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto corrections = overlap_corrections->getLocalViewHost(Tpetra::Access::ReadWrite);
    const auto temperature = [&](LO row) { return cell_samples(row, sample_columns.temperature); };
    const auto radius = [&](LO row) { return cell_samples(row, sample_columns.temperature_resolution); };
    const double dt = context.transport.time_step;
    struct Sample
    {
        LO face, row, other;
        Vec3 basis;
    };
    std::vector<Sample> samples;
    for (std::size_t c = 0; c < post_chemistry.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto cell_row = adapter.overlap_cells_->getLocalElement(mesh.cell_global_id(cell));
        require(cell_row != Teuchos::OrdinalTraits<LO>::invalid(), "Composite Fourier contact lacks its owned cell.");
        std::array<std::array<real_t, 3>, 3> normal{};
        samples.clear();
        FVM::detail::visit_gradient_geometry_samples(
            mesh, cell,
            [&](const auto& sample)
            {
                const auto row = adapter.overlap_faces_->getLocalElement(mesh.face_global_id(sample.face_lid));
                require(row != Teuchos::OrdinalTraits<LO>::invalid(), "Composite Fourier contact lacks its face halo.");
                if (contacts(row, implicit_conductance) == 0)
                    return;
                const auto other = adapter.overlap_cells_->getLocalElement(mesh.cell_global_id(sample.other_lid));
                require(other != Teuchos::OrdinalTraits<LO>::invalid() && temperature(cell_row) > 0 &&
                            temperature(other) > 0,
                    "Conducting composite Fourier contacts require occupied one-layer halo donors.");
                samples.push_back({sample.face_lid, row, other, sample.direction});
                for (std::size_t i = 0; i < 3; ++i)
                    for (std::size_t j = 0; j < 3; ++j)
                        normal[i][j] += sample.direction.component(i) * sample.direction.component(j);
            },
            false);
        for (auto& sample : samples)
        {
            auto local_normal = normal;
            sample.basis = FVM::detail::solve_3x3(local_normal, sample.basis);
        }
        for (const auto& contact : samples)
        {
            const Vec3 coefficient{contacts(contact.row, 0), contacts(contact.row, 1), contacts(contact.row, 2)};
            if (coefficient.x == 0 && coefficient.y == 0 && coefficient.z == 0)
                continue;
            Sum skew, decrease, increase;
            for (const auto& sample : samples)
            {
                const double weight = coefficient.dot(sample.basis);
                skew.append(product_terms({dt, weight, temperature(sample.other) - temperature(cell_row)}));
                const auto bounds = source_stage_detail::fourier_temperature_bounds(temperature(sample.other),
                    temperature(cell_row), std::abs(weight), radius(sample.other), radius(cell_row), dt);
                decrease += bounds[weight < 0 ? 1 : 0];
                increase += bounds[weight < 0 ? 0 : 1];
            }
            const auto [high, remainder] = skew.components();
            const std::size_t side = mesh.owner_cell(contact.face) == cell ? 0 : side_columns;
            corrections(contact.row, side + skew_contributor) = 1.;
            corrections(contact.row, side + skew_heat) = narrow(high);
            corrections(contact.row, side + skew_heat_remainder) = narrow(remainder);
            corrections(contact.row, side + skew_decrease) = outward_bound(decrease);
            corrections(contact.row, side + skew_increase) = outward_bound(increase);
        }
    }
}

void LowMachFaceTransportAdapter::Preview::complete_composite_packets()
{
    const auto& mesh = *adapter.mesh_;
    const auto contacts = owned_contacts->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto corrections = owned_corrections->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto samples = overlap_samples->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto packets = owned_packets->getLocalViewHost(Tpetra::Access::ReadWrite);
    const auto temperature = [&](LO row) { return samples(row, sample_columns.temperature); };
    const auto radius = [&](LO row) { return samples(row, sample_columns.temperature_resolution); };
    const double dt = context.transport.time_step;
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (!mesh.is_owned_face(face))
            continue;
        const auto row = adapter.owned_faces_->getLocalElement(mesh.face_global_id(face));
        require(row != Teuchos::OrdinalTraits<LO>::invalid(), "Composite Fourier contact lacks its owned face.");
        const double conductance = contacts(row, implicit_conductance);
        if (conductance == 0)
            continue;
        const auto a = adapter.overlap_cells_->getLocalElement(mesh.cell_global_id(mesh.owner_cell(face)));
        const auto b = adapter.overlap_cells_->getLocalElement(mesh.cell_global_id(mesh.neighbor_cell(face)));
        auto heat = product_terms({dt, conductance, temperature(a) - temperature(b)});
        const auto two_point = source_stage_detail::fourier_temperature_bounds(
            temperature(a), temperature(b), conductance, radius(a), radius(b), dt);
        Sum decrease, increase;
        decrease += two_point[0];
        increase += two_point[1];
        const bool has_skew = contacts(row, 0) != 0 || contacts(row, 1) != 0 || contacts(row, 2) != 0;
        for (std::size_t side : {std::size_t{0}, std::size_t{side_columns}})
        {
            require(corrections(row, side + skew_contributor) == has_skew,
                "Composite Fourier contact requires exactly one gradient contribution from each adjacent cell.");
            heat += corrections(row, side + skew_heat);
            heat += corrections(row, side + skew_heat_remainder);
            decrease += corrections(row, side + skew_decrease);
            increase += corrections(row, side + skew_increase);
        }
        packets(row, packet_columns.conductance) = conductance;
        packets(row, packet_columns.heat) = narrow(heat.value());
        packets(row, packet_columns.heat_decrease) = outward_bound(decrease);
        packets(row, packet_columns.heat_increase) = outward_bound(increase);
    }
}

void LowMachFaceTransportAdapter::Preview::decode_incident_faces()
{
    const auto& mesh = *adapter.mesh_;
    const auto packets = overlap_packets->getLocalViewHost(Tpetra::Access::ReadOnly);
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (mesh.is_geometry_exterior_face(face))
            continue;
        const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
        const bool own_a = owner != Mesh::invalid_local_id() && mesh.is_owned_cell(owner);
        const bool own_b = neighbor != Mesh::invalid_local_id() && mesh.is_owned_cell(neighbor);
        if (!own_a && !own_b)
            continue; // Outer halo geometry is not an owned physical event.
        require(owner != Mesh::invalid_local_id() && neighbor != Mesh::invalid_local_id(),
            "Owned incident face lacks its one-layer donor halo.");
        const auto row = adapter.overlap_faces_->getLocalElement(mesh.face_global_id(face));
        require(row != Teuchos::OrdinalTraits<LO>::invalid() && packets(row, 0) == 1.,
            "Canonical face packet was not imported from its event owner.");
        const auto a = own_a ? std::optional<std::size_t>(owner) : std::nullopt;
        const auto b = own_b ? std::optional<std::size_t>(neighbor) : std::nullopt;
        if (adapter.options_.diffusion)
        {
            CanonicalDiffusionFace packet;
            packet.identity = integer_identity(mesh.face_geometry_global_id(face));
            packet.owner = a;
            packet.neighbor = b;
            packet.moles.resize(ns);
            packet.ownerMolarEnthalpy.resize(ns);
            packet.neighborMolarEnthalpy.resize(ns);
            for (std::size_t s = 0; s < ns; ++s)
            {
                packet.moles[s] = packets(row, 1 + s);
                packet.ownerMolarEnthalpy[s] = packets(row, packet_columns.owner_enthalpy + s);
                packet.neighborMolarEnthalpy[s] = packets(row, packet_columns.neighbor_enthalpy + s);
            }
            packet.ownerCounterMolarEnthalpy = packets(row, packet_columns.owner_counter_enthalpy);
            packet.neighborCounterMolarEnthalpy = packets(row, packet_columns.neighbor_counter_enthalpy);
            // Both velocities remain identically zero: declared barycentric zero-mass convention.
            result.raw_diffusion_faces.push_back(std::move(packet));
        }
        if (adapter.options_.fourier)
            result.fourier_faces.push_back({mesh.face_geometry_global_id(face), a, b, packets(row, packet_columns.heat),
                packets(row, packet_columns.heat_decrease), packets(row, packet_columns.heat_increase),
                packets(row, packet_columns.conductance), mesh.cell_global_id(owner), mesh.cell_global_id(neighbor),
                packets(row, packet_columns.thermal_scale),
                static_cast<int>(packets(row, packet_columns.scale_exponent))});
    }
}

void LowMachFaceTransportAdapter::Preview::linearize_fourier_contacts()
{
    const auto& catalog = *adapter.catalog_;
    if (!adapter.options_.fourier || !adapter.thermal_mode_)
        return;
    auto& rows = result.fourier_thermal.emplace(post_chemistry.size());
    for (const auto& face : result.fourier_faces)
        if (face.conductance > 0)
            for (const auto& cell : {face.owner, face.neighbor})
                if (cell)
                    rows[*cell].temperature = prepared_caloric_guesses[*cell].phases[physical].temperature;
    for (std::size_t c = 0; c < rows.size(); ++c)
    {
        auto& row = rows[c];
        if (row.temperature == 0)
            continue;
        SimpleFluid::detail::CompensatedSum<double> capacity;
        std::vector<double> x(ns);
        for (std::size_t a = 0; a < np; ++a)
        {
            if (*adapter.thermal_mode_ == PhaseThermalMode::SeparatePhaseTemperatures && a != physical)
                continue;
            const auto& phase = prepared_caloric_guesses[c].phases[a];
            const auto& original = context.thermodynamic_trial.cells[c].phases[a];
            require(phase.thermodynamics && phase.thermodynamics.get() == original.thermodynamics.get(),
                "Fourier phase EOS differs from its controller binding.");
            SimpleFluid::detail::CompensatedSum<double> total, mass;
            for (std::size_t s = 0; s < ns; ++s)
            {
                if (adapter.compartments_[a].empty())
                    x[s] = context.transport.cells[c].phases[a].moles[s];
                else
                {
                    const auto& role = adapter.compartments_[a][s];
                    x[s] = post_chemistry[c].amount(catalog, catalog.species()[s].id, role.phase, role.population);
                }
                total += x[s];
                mass += x[s] * catalog.species()[s].molarMass;
            }
            if (a != physical)
                validate_sectional_stock(c, a, x);
            const auto& bounds = phase.thermodynamics->bounds();
            const double moles = total.value();
            if (moles > 0 || std::ranges::any_of(phase.moles, [](double n) { return n > 0; }))
            {
                row.minimum_temperature = std::max(row.minimum_temperature, bounds.minimum_temperature);
                row.maximum_temperature = std::min(row.maximum_temperature, bounds.maximum_temperature);
            }
            if (moles == 0)
                continue;
            if (const auto* law = surface_tension(a))
            {
                row.minimum_temperature = std::max(row.minimum_temperature, law->minimum_temperature_K);
                row.maximum_temperature = std::min(row.maximum_temperature, law->maximum_temperature_K);
            }
            if (active_capillary(a))
            {
                const double temperature = adapter.capillary_[a].sectional ? row.temperature : phase.temperature;
                const double derivative = a == physical ? selected_capillary_slope[c]
                                                        : capillary_sample(c, a, x, temperature).enthalpy_temperature;
                capacity += derivative;
                continue;
            }
            // The block can encounter a phase that the Fourier law itself did not sample.
            // An unavailable predictor tangent leaves the normal caloric recovery in charge.
            if (!(std::isfinite(moles) && std::isfinite(mass.value()) && mass.value() > 0 &&
                    phase.temperature >= bounds.minimum_temperature &&
                    phase.temperature <= bounds.maximum_temperature &&
                    phase.absolute_pressure >= bounds.minimum_pressure &&
                    phase.absolute_pressure <= bounds.maximum_pressure))
            {
                capacity = {};
                break;
            }
            for (auto& value : x)
                value /= moles;
            const auto point = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, x);
            const double enthalpy_temperature = std::fma(-phase.absolute_pressure / point.density,
                point.density_temperature / point.density, point.internal_energy_temperature);
            const double derivative = mass.value() * enthalpy_temperature;
            if (!(derivative > 0 && std::isfinite(derivative)))
            {
                capacity = {};
                break;
            }
            capacity += derivative;
        }
        row.capacity = capacity.value();
    }
}

void LowMachFaceTransportAdapter::Preview::reserve_diffusion_donors()
{
    std::ranges::sort(result.raw_diffusion_faces, {}, &CanonicalDiffusionFace::identity);
    if (adapter.options_.diffusion)
        result.diffusion = raw_authority
                               ? preview_species_diffusion(*adapter.catalog_, post_chemistry,
                                     adapter.options_.diffusion->binding, result.raw_diffusion_faces, owner_parts)
                               : preview_species_diffusion(*adapter.catalog_, post_chemistry,
                                     adapter.options_.diffusion->binding, result.raw_diffusion_faces);
    else
    {
        result.diffusion.state.assign(post_chemistry.begin(), post_chemistry.end());
        result.diffusion.cells.resize(post_chemistry.size());
        for (std::size_t c = 0; c < post_chemistry.size(); ++c)
            result.diffusion.cells[c].change = zero_like(post_chemistry[c]);
    }
}

void LowMachFaceTransportAdapter::Preview::assemble_sources()
{
    result.cells.resize(post_chemistry.size());
    result.rounded.sources.resize(post_chemistry.size());
    result.rounded.gross_events.assign(post_chemistry.size(), std::vector<double>(2 * ns + 6));
    std::vector<std::vector<Sum>> gross(post_chemistry.size(), std::vector<Sum>(2 * ns + 6));
    std::vector<std::vector<Flow::FourierFaceResolution>> fourier_resolution;
    if (adapter.options_.fourier)
    {
        fourier_resolution.resize(post_chemistry.size());
        result.rounded.fourier_gross_resolution.resize(post_chemistry.size());
    }
    for (std::size_t i = 0; i < result.raw_diffusion_faces.size(); ++i)
    {
        const auto& raw = result.raw_diffusion_faces[i];
        require(i < result.diffusion.faces.size() && result.diffusion.faces[i].identity == raw.identity,
            "Canonical diffusion receipt is absent.");
        const auto& event = result.diffusion.faces[i];
        const auto& binding = adapter.options_.diffusion->binding;
        append_diffusion_side(raw, event, binding, event.owner, -1, gross);
        append_diffusion_side(raw, event, binding, event.neighbor, 1, gross);
    }
    std::ranges::sort(result.fourier_faces, {}, &FourierFaceLedger::geometry_identity);
    for (const auto& face : result.fourier_faces)
    {
        append_fourier_side(face, face.owner, -1, gross, fourier_resolution);
        append_fourier_side(face, face.neighbor, 1, gross, fourier_resolution);
    }
    for (std::size_t c = 0; c < post_chemistry.size(); ++c)
    {
        auto& source = result.rounded.sources[c];
        source.species_moles.assign(np, std::vector<double>(ns));
        source.internal_energy.assign(np, 0.);
        std::vector<Sum> material(ns);
        Sum energy;
        for (const auto& term : result.cells[c].material)
            material[adapter.catalog_->index(term.species)] += term.moles;
        for (const auto& term : result.cells[c].diffusion_energy)
            append_product(energy, term.moles, term.molar_enthalpy);
        for (const auto q : result.cells[c].fourier_energy)
            energy += q;
        for (std::size_t s = 0; s < ns; ++s)
            source.species_moles[physical][s] = narrow(material[s].value());
        source.internal_energy[physical] = narrow(energy.value());
        // source.momentum remains exactly zero; no rounding-based donor velocity cancellation.
        for (std::size_t i = 0; i < gross[c].size(); ++i)
            result.rounded.gross_events[c][i] = narrow(gross[c][i].value());
        if (adapter.options_.fourier)
            result.rounded.fourier_gross_resolution[c].push_back(
                Flow::FourierGrossResolution{2 * ns + 4, std::move(fourier_resolution[c])});
    }
}

void LowMachFaceTransportAdapter::Preview::append_diffusion_side(const CanonicalDiffusionFace& raw,
    const SpeciesDiffusionFaceLedger& event, const SpeciesDiffusionBinding& binding, std::optional<std::size_t> c,
    double sign, std::span<std::vector<Sum>> gross)
{
    if (!c)
        return;
    auto& receipt = result.cells[*c];
    auto& cell_gross = gross[*c];
    const auto add_material =
        [&receipt, &cell_gross](SpeciesId id, const DiffusionCompartment& compartment, double value, std::size_t offset)
    {
        receipt.material.push_back({id, compartment, value});
        cell_gross[offset + (value < 0 ? 1 : 0)] += std::abs(value);
    };
    for (std::size_t s = 0; s < ns; ++s)
        if (raw.moles[s] != 0)
        {
            add_material(adapter.catalog_->species()[s].id, binding.transported, sign * raw.moles[s], 2 * s);
            receipt.diffusion_energy.push_back(
                {sign * raw.moles[s], raw.moles[s] > 0 ? raw.ownerMolarEnthalpy[s] : raw.neighborMolarEnthalpy[s]});
        }
    if (event.counterMoles != 0)
    {
        add_material(*binding.counterSpecies, binding.counter, sign * event.counterMoles, 2 * ns);
        receipt.diffusion_energy.push_back({sign * event.counterMoles,
            event.counterMoles > 0 ? raw.ownerCounterMolarEnthalpy : raw.neighborCounterMolarEnthalpy});
    }
    const double q = sign * event.enthalpy;
    cell_gross[2 * ns + 2 + (q < 0 ? 1 : 0)] += std::abs(q);
}

void LowMachFaceTransportAdapter::Preview::append_fourier_side(const FourierFaceLedger& face,
    std::optional<std::size_t> c, double sign, std::span<std::vector<Sum>> gross,
    std::span<std::vector<Flow::FourierFaceResolution>> resolution)
{
    if (!c)
        return;
    const double q = sign * face.energy;
    result.cells[*c].fourier_energy.push_back(q);
    const size_t direction = q < 0 ? 1 : 0;
    const double magnitude = std::abs(q);
    gross[*c][2 * ns + 4 + direction] += magnitude;
    resolution[*c].push_back({face.geometry_identity, q, sign > 0 ? face.decrease : face.increase,
        sign > 0 ? face.increase : face.decrease, face.thermal_scale, face.thermal_scale_exponent});
}

Receipt LowMachFaceTransportAdapter::preview_impl(const Flow::SourceStageContext& context,
    std::span<const CellSpeciesState> post_chemistry, std::span<const Flow::CellState> prepared_caloric_guesses,
    std::span<const std::vector<std::array<long double, 2>>> owner_parts, bool raw_authority) const
{
    height_timing_detail::Timer timer(&LowMachHeightTiming::fourier_seconds, options_.fourier.has_value());
    collective_detail::require_uniform_value(*mesh_, int(raw_authority), "Face raw predecessor authority");
    Preview preview(*this, context, post_chemistry, prepared_caloric_guesses, owner_parts, raw_authority);
    std::optional<Mesh::MultiRegion::ExecutionView> execution;

    // Fence each local stage before entering the next collective import.
    collective_detail::collective_local_validation(*mesh_, "Face stage state and halo packing",
        [this, &preview, &context, &execution]
        {
            if (const auto* composite = std::get_if<Mesh::MultiRegionPtr>(&mesh_->variant()))
                execution.emplace(composite->get());
            preview.validate_inputs();
            preview.result.producer_ = this;
            preview.result.stamp = stamp(context);
            preview.result.physical_phase = preview.physical;
            preview.allocate_buffers();
            preview.pack_owned_cells();
        });
    preview.overlap_samples->doImport(*preview.owned_samples, *cell_import_, Tpetra::REPLACE);

    collective_detail::collective_local_validation(
        *mesh_, "Face canonical owner law evaluation", [&preview] { preview.evaluate_owned_faces(); });
    if (preview.composite_fourier)
    {
        preview.overlap_contacts->doImport(*preview.owned_contacts, *face_import_, Tpetra::REPLACE);
        collective_detail::collective_local_validation(
            *mesh_, "Composite Fourier gradient reconstruction", [&preview] { preview.pack_composite_corrections(); });
        // Each adjacent cell supplies one directional contribution using its own one-layer halo.
        // Distinct owner and neighbor slots retain the same arithmetic across a partition cut.
        preview.owned_corrections->doExport(*preview.overlap_corrections, *face_import_, Tpetra::ADD);
        collective_detail::collective_local_validation(
            *mesh_, "Composite Fourier canonical packet", [&preview] { preview.complete_composite_packets(); });
    }
    preview.overlap_packets->doImport(*preview.owned_packets, *face_import_, Tpetra::REPLACE);

    collective_detail::collective_local_validation(*mesh_, "Face owned donor reservation and source assembly",
        [&preview]
        {
            preview.decode_incident_faces();
            preview.linearize_fourier_contacts();
            // Reserve every incident diffusion demand against the same predecessor before assembling credits.
            preview.reserve_diffusion_donors();
            preview.assemble_sources();
        });
    return std::move(preview.result);
}

void LowMachFaceTransportAdapter::validate_receipt(
    const Receipt& receipt, const Flow::SourceStageContext& context) const
{
    collective_detail::collective_local_validation(*mesh_, "Face stage receipt replay identity",
        [&]
        {
            require(receipt.producer_ == this && receipt.physical_phase == options_.physical_phase &&
                        receipt.stamp == stamp(context) && &context.mesh == mesh_.get() &&
                        context.transport.new_geometry_epoch == mesh_->geometry_epoch(),
                "Face receipt belongs to another producer, physical phase, stage, geometry or provider invocation.");
        });
}
} // namespace SimpleFluid::Reacting::low_mach_faces
