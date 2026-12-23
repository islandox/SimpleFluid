#include "solvers/details/LowMachEqmomRestart.hh"

#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachEqmomPlanarMotion.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_restart_detail
{
namespace
{
using LO = EqmomMesh::local_ordinal_type;
using Bytes = std::vector<std::byte>;
using MotionAccess = eqmom_solver_detail::EqmomPlanarMotionAccess;

constexpr std::uint64_t magic = 0x0000004d4f4d5145ULL;
constexpr std::uint64_t version = 13;
constexpr std::size_t word_size = sizeof(std::uint64_t);
constexpr std::uint64_t fnv_basis = 14695981039346656037ULL;
constexpr std::uint64_t fnv_prime = 1099511628211ULL;
static_assert(std::numeric_limits<unsigned char>::digits == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53 && sizeof(double) == word_size);


SIMPLEFLUID_SOLVERS_LOCAL std::size_t add_size(std::size_t a, std::size_t b)
{
    require(a <= std::numeric_limits<std::size_t>::max() - b, "EQMOM v13 length overflows.");
    return a + b;
}

SIMPLEFLUID_SOLVERS_LOCAL std::size_t multiply_size(std::size_t a, std::size_t b)
{
    require(!b || a <= std::numeric_limits<std::size_t>::max() / b, "EQMOM v13 row extent overflows.");
    return a * b;
}

class SIMPLEFLUID_SOLVERS_LOCAL Writer
{
public:
    Bytes bytes;

    void word(std::uint64_t value)
    {
        for (std::size_t shift = 0; shift < word_size; ++shift)
            bytes.push_back(static_cast<std::byte>((value >> (8 * shift)) & 0xff));
    }

    void number(double value)
    {
        require(std::isfinite(value), "EQMOM v13 contains a nonfinite numeric field.");
        word(std::bit_cast<std::uint64_t>(value));
    }

    void optional_number(std::optional<double> value)
    {
        word(value.has_value());
        if (value)
            number(*value);
    }

    void blob(std::span<const std::byte> data)
    {
        word(data.size());
        bytes.insert(bytes.end(), data.begin(), data.end());
    }

    void text(std::string_view value) { blob(std::as_bytes(std::span(value.data(), value.size()))); }

    void vector(const EqmomVector& v)
    {
        number(v.x);
        number(v.y);
        number(v.z);
    }
};

class SIMPLEFLUID_SOLVERS_LOCAL Reader
{
public:
    explicit Reader(std::span<const std::byte> bytes) : remaining(bytes) {}

    [[nodiscard]] std::uint64_t word()
    {
        require(remaining.size() >= word_size, "Truncated EQMOM v13 word.");
        std::uint64_t result = 0;
        for (std::size_t i = 0; i < word_size; ++i)
            result |= std::to_integer<std::uint64_t>(remaining[i]) << (8 * i);
        remaining = remaining.subspan(word_size);
        return result;
    }

    [[nodiscard]] bool flag()
    {
        const auto value = word();
        require(value <= 1, "Invalid EQMOM v13 flag.");
        return value != 0;
    }

    [[nodiscard]] double number()
    {
        const double value = std::bit_cast<double>(word());
        require(std::isfinite(value), "EQMOM v13 contains a nonfinite numeric field.");
        return value;
    }

    [[nodiscard]] EqmomVector vector() { return {number(), number(), number()}; }

    void expect_word(std::uint64_t expected, const char* message) { require(word() == expected, message); }

    void expect_blob(std::span<const std::byte> expected, const char* message)
    {
        expect_word(expected.size(), message);
        require(remaining.size() >= expected.size() && std::ranges::equal(remaining.first(expected.size()), expected),
            message);
        remaining = remaining.subspan(expected.size());
    }

    std::span<const std::byte> remaining;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Hash
{
    std::uint64_t value = fnv_basis;

    void byte(std::byte b)
    {
        value ^= std::to_integer<std::uint8_t>(b);
        value *= fnv_prime;
    }

    void word(std::uint64_t n)
    {
        for (std::size_t i = 0; i < word_size; ++i)
            byte(static_cast<std::byte>((n >> (8 * i)) & 0xff));
    }

    void number(double n)
    {
        require(std::isfinite(n), "Nonfinite EQMOM mesh geometry.");
        word(std::bit_cast<std::uint64_t>(n));
    }

    void vector(const EqmomVector& v)
    {
        number(v.x);
        number(v.y);
        number(v.z);
    }
};

SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t checksum(std::span<const std::byte> bytes)
{
    Hash result;
    for (const auto byte : bytes)
        result.byte(byte);
    return result.value;
}

SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t payload_tag(const EqmomRestartBinding& config, bool planar, bool capillary)
{
    // The low three bits are stable v13 codes independent of the solver enum order.
    enum class Scheme : std::uint64_t
    {
        FixedImplicit = 0,
        FixedKinetic = 1,
        FixedLinear = 2,
        FixedTvdMc = 3,
        PlanarImplicit = 4,
        PlanarLinear = 5,
        PlanarTvdMc = 6,
        PlanarKinetic = 7
    };
    enum class Flag : std::uint64_t
    {
        Capillary = 0x8,
        SuppliedDrift = 0x10,
        IntactBubbles = 0x20
    };
    Scheme scheme;
    switch (config.scheme)
    {
        case EqmomTransportScheme::NativeImplicit:
            scheme = planar ? Scheme::PlanarImplicit : Scheme::FixedImplicit;
            break;
        case EqmomTransportScheme::KineticEuler:
            scheme = planar ? Scheme::PlanarKinetic : Scheme::FixedKinetic;
            break;
        case EqmomTransportScheme::RealizableLinearSSPRK2:
            scheme = planar ? Scheme::PlanarLinear : Scheme::FixedLinear;
            break;
        case EqmomTransportScheme::TvdMc:
            scheme = planar ? Scheme::PlanarTvdMc : Scheme::FixedTvdMc;
            break;
        default:
            throw std::invalid_argument("Unknown EQMOM v13 transport scheme.");
    }
    const bool intact = config.escape_policy == EqmomEscapePolicy::IntactBubbles;
    require(config.escape_policy == EqmomEscapePolicy::CapillaryFree ||
                (intact && planar && config.scheme != EqmomTransportScheme::NativeImplicit &&
                    (config.scheme == EqmomTransportScheme::KineticEuler || config.use_supplied_drift)),
        "Invalid EQMOM v13 escape policy, transport scheme or motion binding.");
    // Preserve the original tag for every default v13 continuation.
    auto tag = std::to_underlying(scheme);
    if (capillary)
        tag |= std::to_underlying(Flag::Capillary);
    if (config.use_supplied_drift)
        tag |= std::to_underlying(Flag::SuppliedDrift);
    if (intact)
        tag |= std::to_underlying(Flag::IntactBubbles);
    return tag;
}

SIMPLEFLUID_SOLVERS_LOCAL Bytes provider_binding(
    const EqmomSolverBinding& binding, const EqmomRestartBinding& restart, const EqmomPlanarMotion* motion)
{
    require(binding.schema && binding.gas && binding.gas->kind() == EOSKind::Gas &&
                binding.schema->catalog_fingerprint() == binding.gas->catalog().fingerprint(),
        "EQMOM v13 requires the configured family gas catalog.");
    require(!restart.eos_identity.empty() && !restart.transport_identity.empty() && restart.eos_revision > 0 &&
                restart.transport_revision > 0 && restart.time_step_s > 0 && std::isfinite(restart.time_step_s),
        "EQMOM v13 requires EOS and transport identities, revisions, and a positive timestep.");
    Writer output;
    output.word(payload_tag(restart, motion != nullptr, static_cast<bool>(binding.surface_tension)));
    output.number(restart.time_step_s);
    output.text(restart.eos_identity);
    output.word(restart.eos_revision);
    output.text(restart.transport_identity);
    output.word(restart.transport_revision);

    const auto& gas = *binding.gas;
    const auto& bounds = gas.bounds();
    output.word(gas.catalog().fingerprint());
    output.word(static_cast<std::uint64_t>(gas.energy_convention()));
    output.word(static_cast<std::uint64_t>(gas.enthalpy_pressure_dependence()));
    output.number(bounds.minimum_temperature);
    output.number(bounds.maximum_temperature);
    output.number(bounds.minimum_pressure);
    output.number(bounds.maximum_pressure);
    const auto ideal = gas.builtin_ideal_gas_identity();
    output.word(ideal.has_value());
    if (ideal)
    {
        output.number(ideal->gas_constant);
        output.word(ideal->has_supplied_transport);
        output.word(ideal->caloric.size());
        for (const auto& species : ideal->caloric)
        {
            output.number(species.molar_heat_capacity_v);
            output.number(species.reference_temperature);
            output.number(species.reference_internal_energy);
        }
    }

    if (binding.surface_tension)
        output.text(surface_tension_law_signature(*binding.surface_tension));
    output.word(binding.domain.small_size_continuation_certified);
    output.word(binding.domain.unbounded_tail_certified);
    output.word(binding.branch.internal_pressure_interval.has_value());
    if (const auto interval = binding.branch.internal_pressure_interval)
    {
        require(interval->lower > 0 && interval->lower <= interval->upper, "Invalid EQMOM v13 branch interval.");
        output.number(interval->lower);
        output.number(interval->upper);
    }
    output.optional_number(binding.branch.pressure_seed_pa);

    if (motion)
    {
        require(!restart.motion_identity.empty() && restart.motion_revision > 0,
            "Planar EQMOM v13 requires a motion identity and positive revision.");
        output.text(restart.motion_identity);
        output.word(restart.motion_revision);
        output.text(motion->mesh_family());
        const auto& options = motion->options();
        output.word(static_cast<std::uint64_t>(options.axis));
        output.optional_number(options.deformation_start_elevation);
        output.optional_number(options.maximum_level_change);
        output.optional_number(options.quality_limits.maximum_growth_ratio);
        output.optional_number(options.quality_limits.maximum_non_orthogonality_degrees);
        output.optional_number(options.quality_limits.maximum_skewness);
        output.optional_number(options.quality_limits.maximum_aspect_ratio);
        output.number(options.gcl_absolute_tolerance);
        output.number(options.gcl_relative_tolerance);
        for (const auto& edges : motion->reference_geometry_edges())
        {
            output.word(edges.size());
            for (const double edge : edges)
                output.number(edge);
        }
    }
    return std::move(output.bytes);
}

SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t partition_fingerprint(const EqmomMesh& mesh)
{
    Hash result;
    const auto comm = mesh.owned_cell_map()->getComm();
    result.word(comm->getSize());
    result.word(comm->getRank());
    result.word(mesh.variant().index());
    for (const auto& map : {mesh.owned_cell_map(), mesh.overlap_cell_map(), mesh.owned_face_map(),
             mesh.overlap_face_map(), mesh.boundary_face_map()})
    {
        result.word(map->getGlobalNumElements());
        result.word(map->getIndexBase());
        const auto ids = map->getLocalElementList();
        result.word(ids.size());
        for (const auto id : ids)
            result.word(id);
    }
    for (std::size_t c = 0; c < mesh.num_local_cells(); ++c)
    {
        const auto id = static_cast<LO>(c);
        result.word(mesh.cell_global_id(id));
        result.word(mesh.cell_geometry_global_id(id));
        const auto faces = mesh.faces(id);
        result.word(faces.size());
        for (const LO face : faces)
            result.word(face);
    }
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        result.word(mesh.face_global_id(face));
        result.word(mesh.face_geometry_global_id(face));
        result.word(mesh.owner_cell(face));
        result.word(mesh.neighbor_cell(face));
        result.word(mesh.is_boundary_face(face));
        result.word(mesh.is_geometry_exterior_face(face));
        if (mesh.is_boundary_face(face))
            result.word(mesh.boundary_id(face));
    }
    return result.value;
}

SIMPLEFLUID_SOLVERS_LOCAL std::uint64_t geometry_fingerprint(const EqmomMesh& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    Hash result;
    mesh.visit(
        [&](const auto& native)
        {
            if constexpr (requires {
                              native.cell_edges()[0];
                              native.indexer().periodic_dimensions[0];
                          })
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    result.word(native.indexer().periodic_dimensions[axis]);
                    const auto& edges = native.cell_edges()[axis];
                    result.word(edges.size());
                    for (const double edge : edges)
                        result.number(edge);
                }
            else if constexpr (requires {
                                   native.xy_nodes();
                                   native.xy_cell_nodes();
                                   native.z_edges();
                               })
            {
                result.word(native.indexer().axial_periodic);
                result.word(native.xy_nodes().size());
                for (const auto& node : native.xy_nodes())
                    result.vector(node);
                result.word(native.xy_cell_nodes().size());
                for (const auto& nodes : native.xy_cell_nodes())
                {
                    result.word(nodes.size());
                    for (const auto node : nodes)
                        result.word(node);
                }
                result.word(native.z_edges().size());
                for (const double edge : native.z_edges())
                    result.number(edge);
            }
        });
    for (std::size_t c = 0; c < mesh.num_local_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        result.number(mesh.cell_volume(cell));
        result.vector(mesh.cell_centroid(cell));
        mesh.visit_cell_faces(cell,
            [&](LO, auto native_face, auto, const auto& native)
            {
                if constexpr (requires { native.face_nodes(native_face); })
                {
                    const auto& nodes = native.face_nodes(native_face);
                    result.word(nodes.size());
                    for (const auto node : nodes)
                    {
                        result.word(native.node_local_id(node));
                        result.vector(native.node_coordinates(node));
                    }
                }
            });
    }
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        result.vector(mesh.face_centroid(face));
        result.vector(mesh.face_area_vector(face));
        result.number(mesh.face_area(face));
    }
    return result.value;
}

SIMPLEFLUID_SOLVERS_LOCAL void require_uniform_bytes(
    const EqmomMesh& mesh, std::span<const std::byte> local, const char* context)
{
    int count = 0;
    std::vector<unsigned char> root;
    collective_detail::collective_local_validation(mesh, context,
        [&]
        {
            count = eqmom_transport_detail::checked_eqmom_count(local.size());
            root.reserve(local.size());
            for (const auto byte : local)
                root.push_back(std::to_integer<unsigned char>(byte));
        });
    collective_detail::require_uniform_value(mesh, count, context);
    if (count > 0)
        Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, count, root.data());
    collective_detail::collective_local_validation(mesh, context,
        [&]
        {
            require(
                std::ranges::equal(root, local, [](auto a, auto b) { return a == std::to_integer<unsigned char>(b); }),
                context);
        });
}

struct SIMPLEFLUID_SOLVERS_LOCAL ArchiveLayout
{
    std::size_t cells, species, extra, segments;

    std::size_t minimum_row_words() const
    {
        // Number, energy, W, velocity, drift flag, seed and carrier pressure.
        const auto tags = segments > 1 ? 2 : 0;
        return add_size(add_size(species, extra), 9 + tags);
    }
};

SIMPLEFLUID_SOLVERS_LOCAL ArchiveLayout layout_for(const EqmomMesh& mesh, const EqmomPopulationSchema& schema)
{
    return {mesh.num_owned_cells(), schema.catalog().species().size(), schema.extra_scalar_count(),
        schema.segments().size()};
}

SIMPLEFLUID_SOLVERS_LOCAL void write_cell(Writer& writer, const EqmomSolverCell& cell, const ArchiveLayout& layout)
{
    require(cell.species_moles.size() == layout.species && cell.shape.extra_scalars.size() == layout.extra,
        "Invalid native EQMOM v13 cell width.");
    for (const double n : cell.species_moles)
        writer.number(n);
    writer.number(cell.number);
    writer.number(cell.internal_energy_J);
    for (const double extra : cell.shape.extra_scalars)
        writer.number(extra);
    if (layout.segments > 1)
    {
        writer.word(cell.shape.omitted_count_segment);
        writer.word(cell.shape.omitted_mass_moment_segment);
    }
    writer.number(cell.advected_material_volume_m3);
    writer.vector(cell.velocity);
    writer.word(cell.drift_velocity.has_value());
    if (cell.drift_velocity)
        writer.vector(*cell.drift_velocity);
    writer.number(cell.temperature_seed_K);
    writer.number(cell.carrier_pressure_pa);
}

SIMPLEFLUID_SOLVERS_LOCAL void read_cell(Reader& reader, const ArchiveLayout& layout, EqmomSolverCell* cell)
{
    // The first pass validates exactly the same fields without retaining per-cell storage.
    const auto fill = [&](std::size_t n, std::vector<double>* destination)
    {
        if (destination)
            destination->resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double value = reader.number();
            require(value >= 0, "Negative EQMOM v13 species or shape stock.");
            if (destination)
                (*destination)[i] = value;
        }
    };
    fill(layout.species, cell ? &cell->species_moles : nullptr);
    const double number = reader.number(), energy = reader.number();
    fill(layout.extra, cell ? &cell->shape.extra_scalars : nullptr);
    std::uint64_t omitted_count = 0, omitted_mass = 0;
    if (layout.segments > 1)
    {
        omitted_count = reader.word();
        omitted_mass = reader.word();
        require(omitted_count < layout.segments && omitted_mass < layout.segments &&
                    omitted_count <= std::numeric_limits<std::uint32_t>::max() &&
                    omitted_mass <= std::numeric_limits<std::uint32_t>::max(),
            "Invalid EQMOM v13 omitted-segment tag.");
    }
    const double work_volume = reader.number();
    const EqmomVector velocity = reader.vector();
    const auto drift = reader.flag() ? std::optional{reader.vector()} : std::nullopt;
    const double seed = reader.number(), pressure = reader.number();
    require(number >= 0 && work_volume >= 0 && seed >= 0 && pressure > 0,
        "Invalid EQMOM v13 native stock, temperature seed, or pressure.");
    if (!cell)
        return;
    cell->number = number;
    cell->internal_energy_J = energy;
    cell->shape.omitted_count_segment = static_cast<std::uint32_t>(omitted_count);
    cell->shape.omitted_mass_moment_segment = static_cast<std::uint32_t>(omitted_mass);
    cell->advected_material_volume_m3 = work_volume;
    cell->velocity = velocity;
    cell->drift_velocity = drift;
    cell->temperature_seed_K = seed;
    cell->carrier_pressure_pa = pressure;
}

struct SIMPLEFLUID_SOLVERS_LOCAL ArchiveFrame
{
    double time, surface = 0;
    std::uint64_t step, epoch, geometry;
    std::span<const std::byte> cells;
};

SIMPLEFLUID_SOLVERS_LOCAL ArchiveFrame preflight(const EqmomMesh& mesh, std::span<const std::byte> payload,
    const EqmomPopulationSchema& schema, const EqmomRestartBinding& restart, const Bytes& binding,
    const EqmomPlanarMotion* motion, bool capillary)
{
    require(payload.size() >= 5 * word_size, "Truncated EQMOM v13 archive.");
    const auto data = payload.first(payload.size() - word_size);
    Reader trailer(payload.last(word_size));
    trailer.expect_word(checksum(data), "EQMOM v13 checksum mismatch.");

    Reader reader(data);
    reader.expect_word(magic, "Wrong EQMOM v13 archive magic.");
    const auto revision = reader.word();
    require(revision != 12,
        "EQMOM restart v12 is incompatible with the rev 2 population schema. A v13 archive is required.");
    require(revision == version, "Unsupported EQMOM restart version.");
    reader.expect_word(payload_tag(restart, motion != nullptr, capillary), "Incompatible EQMOM v13 payload tag.");
    reader.expect_blob(schema.canonical_bytes(), "EQMOM v13 canonical population schema differs.");
    reader.expect_blob(binding, "EQMOM v13 physical provider or motion binding differs.");
    reader.expect_word(partition_fingerprint(mesh), "EQMOM v13 partition or topology differs.");

    ArchiveFrame frame{};
    frame.geometry = reader.word();
    frame.epoch = reader.word();
    frame.time = reader.number();
    frame.step = reader.word();
    if (motion)
        frame.surface = reader.number();
    const auto layout = layout_for(mesh, schema);
    reader.expect_word(layout.cells, "EQMOM v13 owned-cell count differs.");
    require(frame.time >= 0, "Invalid EQMOM v13 time.");
    const auto min_row = layout.minimum_row_words();
    const auto min_bytes = multiply_size(multiply_size(layout.cells, min_row), word_size);
    const auto max_bytes = multiply_size(multiply_size(layout.cells, add_size(min_row, 3)), word_size);
    require(reader.remaining.size() >= min_bytes && reader.remaining.size() <= max_bytes,
        "Invalid EQMOM v13 cell data length.");

    frame.cells = reader.remaining;
    for (std::size_t c = 0; c < layout.cells; ++c)
        read_cell(reader, layout, nullptr);
    require(reader.remaining.empty(), "Trailing bytes in EQMOM v13 cell data.");
    return frame;
}

SIMPLEFLUID_SOLVERS_LOCAL void validate_caloric(const EqmomSolverState& state, const EqmomRestartBinding& restart)
{
    const auto local = eqmom_solver_detail::private_state(state);
    for (const auto& cell : local.cells)
    {
        require(!restart.use_supplied_drift || cell.drift_velocity.has_value(),
            "EQMOM v13 prescribed family drift is absent on an owned cell.");
        (void) eqmom_transport_detail::recover_eqmom_cell(local, cell);
    }
}

SIMPLEFLUID_SOLVERS_LOCAL void agree_on_frame(
    const EqmomMesh& mesh, double time, std::uint64_t step, std::uint64_t epoch, std::optional<double> surface)
{
    collective_detail::require_uniform_value(mesh, std::bit_cast<unsigned long long>(time), "EQMOM v13 time");
    collective_detail::require_uniform_value(mesh, static_cast<unsigned long long>(step), "EQMOM v13 step");
    collective_detail::require_uniform_value(mesh, static_cast<unsigned long long>(epoch), "EQMOM v13 geometry frame");
    if (surface)
        collective_detail::require_uniform_value(
            mesh, std::bit_cast<unsigned long long>(*surface), "EQMOM v13 accepted surface");
}
} // namespace

std::vector<std::byte> serialize(const EqmomMesh& mesh, const EqmomSolverState& state,
    const EqmomRestartBinding& restart, const EqmomPlanarMotion* motion)
{
    collective_detail::require_uniform_value(mesh, static_cast<int>(motion != nullptr), "EQMOM v13 planar mode");
    Bytes providers;
    double surface = 0;
    std::uint64_t epoch = 0;
    collective_detail::collective_local_validation(mesh, "EQMOM v13 serialization binding",
        [&]
        {
            require(!motion || (motion->mesh_ptr().get() == &mesh && !motion->has_active_trial()),
                "EQMOM v13 serialization requires idle planar motion on the supplied mesh.");
            require(std::isfinite(state.time_s) && state.time_s >= 0 && state.cells.size() == mesh.num_owned_cells(),
                "Invalid EQMOM v13 accepted clock or owned cells.");
            providers = provider_binding(state.binding, restart, motion);
            epoch = mesh.geometry_epoch();
            if (motion)
                surface = MotionAccess::accepted_surface(*motion);
        });
    if (motion)
        (void) motion->snapshot();
    const auto schema = state.binding.schema->canonical_bytes();
    require_uniform_bytes(mesh, schema, "EQMOM v13 population schemas disagree across ranks");
    require_uniform_bytes(mesh, providers, "EQMOM v13 provider bindings disagree across ranks");
    agree_on_frame(mesh, state.time_s, state.step, epoch, motion ? std::optional{surface} : std::nullopt);

    Writer writer;
    collective_detail::collective_local_validation(mesh, "EQMOM v13 accepted archive",
        [&]
        {
            validate_caloric(state, restart);
            writer.word(magic);
            writer.word(version);
            writer.word(payload_tag(restart, motion != nullptr, static_cast<bool>(state.binding.surface_tension)));
            writer.blob(schema);
            writer.blob(providers);
            writer.word(partition_fingerprint(mesh));
            writer.word(geometry_fingerprint(mesh));
            writer.word(epoch);
            writer.number(state.time_s);
            writer.word(state.step);
            if (motion)
                writer.number(surface);
            const auto layout = layout_for(mesh, *state.binding.schema);
            writer.word(layout.cells);
            const auto maximum_row = add_size(layout.minimum_row_words(), 3);
            const auto capacity = add_size(writer.bytes.size(),
                add_size(multiply_size(multiply_size(layout.cells, maximum_row), word_size), word_size));
            writer.bytes.reserve(capacity);
            for (const auto& cell : state.cells)
                write_cell(writer, cell, layout);
            writer.word(checksum(writer.bytes));
        });
    return std::move(writer.bytes);
}

void restore(const EqmomMesh& mesh, std::span<const std::byte> payload, EqmomSolverState& receiver,
    const EqmomRestartBinding& restart, EqmomPlanarMotion* motion)
{
    collective_detail::require_uniform_value(mesh, static_cast<int>(motion != nullptr), "EQMOM v13 planar mode");
    Bytes providers;
    ArchiveFrame frame{};
    double current_surface = 0;
    collective_detail::collective_local_validation(mesh, "EQMOM v13 restore preflight",
        [&]
        {
            require(!motion || (motion->mesh_ptr().get() == &mesh && !motion->has_active_trial()),
                "EQMOM v13 restoration requires idle planar motion on the supplied mesh.");
            providers = provider_binding(receiver.binding, restart, motion);
            frame = preflight(mesh, payload, *receiver.binding.schema, restart, providers, motion,
                static_cast<bool>(receiver.binding.surface_tension));
            if (motion)
                current_surface = MotionAccess::accepted_surface(*motion);
        });
    require_uniform_bytes(
        mesh, receiver.binding.schema->canonical_bytes(), "EQMOM v13 population schemas disagree across ranks");
    require_uniform_bytes(mesh, providers, "EQMOM v13 provider bindings disagree across ranks");
    agree_on_frame(mesh, frame.time, frame.step, frame.epoch, motion ? std::optional{frame.surface} : std::nullopt);
    if (motion)
    {
        collective_detail::require_uniform_value(
            mesh, std::bit_cast<unsigned long long>(current_surface), "EQMOM v13 current surface");
        (void) motion->snapshot();
    }

    EqmomSolverState candidate;
    const bool stage_geometry = motion && current_surface != frame.surface;
    collective_detail::collective_local_validation(mesh, "EQMOM v13 candidate material",
        [&]
        {
            if (!stage_geometry)
                require(geometry_fingerprint(mesh) == frame.geometry, "EQMOM v13 geometry differs.");
            candidate.binding = receiver.binding;
            candidate.time_s = frame.time;
            candidate.step = frame.step;
            const auto layout = layout_for(mesh, *receiver.binding.schema);
            candidate.cells.resize(layout.cells);
            Reader reader(frame.cells);
            for (auto& cell : candidate.cells)
                read_cell(reader, layout, &cell);
            validate_caloric(candidate, restart);
        });

    if (stage_geometry)
    {
        std::optional<decltype(MotionAccess::capture(*motion))> accepted;
        collective_detail::collective_local_validation(
            mesh, "EQMOM v13 accepted motion checkpoint", [&] { accepted.emplace(MotionAccess::capture(*motion)); });
        try
        {
            MotionAccess::stage_restart(*motion, frame.surface);
            collective_detail::collective_local_validation(mesh, "EQMOM v13 target geometry",
                [&]
                {
                    require(geometry_fingerprint(mesh) == frame.geometry,
                        "EQMOM v13 staged geometry differs from the archived frame.");
                });
            motion->accept_trial();
        }
        catch (...)
        {
            MotionAccess::rollback(*motion, *accepted);
            throw;
        }
    }
    // Once the geometry is accepted, publication must not allocate or fail.
    static_assert(std::is_nothrow_move_assignable_v<EqmomSolverState>);
    receiver = std::move(candidate);
}
} // namespace SimpleFluid::Reacting::eqmom_restart_detail
