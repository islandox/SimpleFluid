/** @file LowMachCoupledRestartIo.hh
 * @brief Shared little-endian serialization and hashing helpers for Phase 6 coupled v14 restart.
 */
#pragma once

#include "dataclass/BoundaryConditions.hh"
#include "dataclass/LinearSolverOptions.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace SimpleFluid::Reacting::coupled_restart_io
{
using Mesh = LowMachMixtureSolver::Mesh;
using LO = LowMachMixtureSolver::Pack::local_ordinal_type;
using Vector = LowMachMixtureSolver::Vector;
using Bytes = std::vector<std::byte>;

inline constexpr std::uint64_t coupled_magic = 0x545352434d4c5334ULL; // "4SLMCRST"
inline constexpr std::uint64_t coupled_version = 14;
// Distinct from every legacy capability mask, which occupied this word in the initial v14 layout.
inline constexpr std::uint64_t coupled_schema = 0x534c4d4356303032ULL;
inline constexpr std::size_t word_size = sizeof(std::uint64_t);
inline constexpr std::uint64_t fnv_basis = 14695981039346656037ULL;
inline constexpr std::uint64_t fnv_prime = 1099511628211ULL;

static_assert(std::numeric_limits<unsigned char>::digits == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53 && sizeof(double) == word_size);

using ::SimpleFluid::require;

struct SIMPLEFLUID_SOLVERS_LOCAL Hash
{
    std::uint64_t value = fnv_basis;

    void byte(std::byte b) noexcept
    {
        value ^= std::to_integer<std::uint8_t>(b);
        value *= fnv_prime;
    }

    void word(std::uint64_t w) noexcept
    {
        for (std::size_t i = 0; i < word_size; ++i)
            byte(static_cast<std::byte>((w >> (8 * i)) & 0xff));
    }

    void number(double v)
    {
        require(std::isfinite(v), "Coupled v14 restart contains a nonfinite floating-point value.");
        word(std::bit_cast<std::uint64_t>(v));
    }

    void vector(const Vector& v)
    {
        number(v.x);
        number(v.y);
        number(v.z);
    }

    void text(std::string_view sv)
    {
        word(sv.size());
        for (const char ch : sv)
            byte(static_cast<std::byte>(static_cast<unsigned char>(ch)));
    }
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline std::uint64_t checksum(std::span<const std::byte> data) noexcept
{
    Hash h;
    for (const auto b : data)
        h.byte(b);
    return h.value;
}

class SIMPLEFLUID_SOLVERS_LOCAL Writer
{
public:
    Bytes bytes;

    void word(std::uint64_t value)
    {
        for (std::size_t i = 0; i < word_size; ++i)
            bytes.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
    }

    void signed_int(int value) { word(static_cast<std::uint64_t>(static_cast<std::int64_t>(value))); }
    void flag(bool value) { word(value ? 1ULL : 0ULL); }

    void number(double value)
    {
        require(std::isfinite(value), "Coupled v14 restart contains a nonfinite numeric value.");
        word(std::bit_cast<std::uint64_t>(value));
    }

    void number_allow_nan(double value) { word(std::bit_cast<std::uint64_t>(value)); }

    void optional_number(const std::optional<double>& value)
    {
        flag(value.has_value());
        if (value)
            number(*value);
    }

    void blob(std::span<const std::byte> data)
    {
        word(data.size());
        bytes.insert(bytes.end(), data.begin(), data.end());
    }

    void text(std::string_view value) { blob(std::as_bytes(std::span(value.data(), value.size()))); }

    void vector(const Vector& v)
    {
        number(v.x);
        number(v.y);
        number(v.z);
    }

    void double_vector(std::span<const double> values)
    {
        word(values.size());
        for (const double v : values)
            number(v);
    }

    void text_vector(std::span<const std::string> values)
    {
        word(values.size());
        for (const auto& s : values)
            text(s);
    }

    void string_double_map(const std::map<std::string, double>& m)
    {
        word(m.size());
        for (const auto& [k, v] : m)
        {
            text(k);
            number(v);
        }
    }

    void compensated_sum_double(const detail::CompensatedSum<double>& sum)
    {
        const auto c = sum.components();
        number(c[0]);
        number(c[1]);
    }

    void compensated_sum_long_double(const detail::CompensatedSum<long double>& sum)
    {
        const auto c = sum.components();
        const double s_hi = static_cast<double>(c[0]);
        const double s_lo = static_cast<double>(c[0] - static_cast<long double>(s_hi));
        const double k_hi = static_cast<double>(c[1]);
        const double k_lo = static_cast<double>(c[1] - static_cast<long double>(k_hi));
        number(s_hi);
        number(s_lo);
        number(k_hi);
        number(k_lo);
    }

    void bc_map(const BoundaryConditionMap& map)
    {
        std::vector<std::string> keys;
        keys.reserve(map.size());
        for (const auto& [k, _] : map)
            keys.push_back(k);
        std::ranges::sort(keys);
        word(keys.size());
        for (const auto& k : keys)
        {
            const auto& bc = map.at(k);
            text(k);
            word(static_cast<std::uint64_t>(bc.type));
            number(bc.value);
            number(bc.robin_coefficient);
        }
    }

    void linear_solver_options(const LinearSolverOptions& opts)
    {
        word(static_cast<std::uint64_t>(opts.backend));
        word(static_cast<std::uint64_t>(opts.preconditioner));
        signed_int(opts.max_iterations);
        number(opts.tolerance);
        number(opts.absolute_tolerance);
        signed_int(opts.verbosity);
        flag(opts.reuse_preconditioner);
        signed_int(opts.max_batch_width);
        word(static_cast<std::uint64_t>(opts.multi_rhs_policy));
    }

    void linear_solve_summary(const LinearSolveSummary& s)
    {
        flag(s.converged);
        signed_int(s.solves);
        signed_int(s.iterations);
        number(s.achieved_tolerance);
    }

    void linear_solve_stats(const LinearSolveStatistics& s)
    {
        flag(s.converged);
        signed_int(s.iterations);
        number(s.achieved_tolerance);
        number(s.rhs_norm);
    }
};

class SIMPLEFLUID_SOLVERS_LOCAL Reader
{
public:
    explicit Reader(std::span<const std::byte> bytes) : remaining(bytes) {}

    [[nodiscard]] std::uint64_t word()
    {
        require(remaining.size() >= word_size, "Truncated coupled v14 restart word.");
        std::uint64_t result = 0;
        for (std::size_t i = 0; i < word_size; ++i)
            result |= std::to_integer<std::uint64_t>(remaining[i]) << (8 * i);
        remaining = remaining.subspan(word_size);
        return result;
    }

    [[nodiscard]] int signed_int()
    {
        const auto w = static_cast<std::int64_t>(word());
        require(w >= std::numeric_limits<int>::min() && w <= std::numeric_limits<int>::max(),
            "Coupled v14 restart integer field out of range.");
        return static_cast<int>(w);
    }

    [[nodiscard]] std::size_t bounded_count(std::size_t max_bytes_per_elem = word_size)
    {
        const std::uint64_t n = word();
        require(max_bytes_per_elem == 0 || n <= remaining.size() / max_bytes_per_elem,
            "Coupled v14 restart array count exceeds remaining payload.");
        return static_cast<std::size_t>(n);
    }

    [[nodiscard]] bool flag()
    {
        const std::uint64_t w = word();
        require(w <= 1, "Invalid boolean flag in coupled v14 restart.");
        return w != 0;
    }

    [[nodiscard]] double number()
    {
        const double value = std::bit_cast<double>(word());
        require(std::isfinite(value), "Coupled v14 restart contains a nonfinite numeric value.");
        return value;
    }

    [[nodiscard]] double number_allow_nan() { return std::bit_cast<double>(word()); }

    [[nodiscard]] std::optional<double> optional_number()
    {
        if (!flag())
            return std::nullopt;
        return number();
    }

    [[nodiscard]] std::span<const std::byte> blob()
    {
        const std::size_t n = bounded_count(1);
        const auto out = remaining.first(n);
        remaining = remaining.subspan(n);
        return out;
    }

    [[nodiscard]] std::string text()
    {
        const auto b = blob();
        std::string s(b.size(), '\0');
        for (std::size_t i = 0; i < b.size(); ++i)
            s[i] = static_cast<char>(std::to_integer<unsigned char>(b[i]));
        return s;
    }

    [[nodiscard]] Vector vector() { return {number(), number(), number()}; }

    [[nodiscard]] std::vector<double> double_vector()
    {
        const std::size_t n = bounded_count(word_size);
        std::vector<double> out(n);
        for (double& v : out)
            v = number();
        return out;
    }

    [[nodiscard]] std::map<std::string, double> string_double_map()
    {
        const std::size_t n = word();
        require(n <= remaining.size() / (2 * word_size), "Coupled v14 restart map exceeds remaining payload.");
        std::map<std::string, double> out;
        for (std::size_t i = 0; i < n; ++i)
        {
            auto k = text();
            const double v = number();
            out.emplace(std::move(k), v);
        }
        return out;
    }

    [[nodiscard]] detail::CompensatedSum<double> compensated_sum_double()
    {
        const double s = number();
        const double k = number();
        return detail::CompensatedSum<double>::from_components(s, k);
    }

    [[nodiscard]] detail::CompensatedSum<long double> compensated_sum_long_double()
    {
        const double s_hi = number();
        const double s_lo = number();
        const double k_hi = number();
        const double k_lo = number();
        return detail::CompensatedSum<long double>::from_components(
            static_cast<long double>(s_hi) + static_cast<long double>(s_lo),
            static_cast<long double>(k_hi) + static_cast<long double>(k_lo));
    }

    [[nodiscard]] LinearSolveSummary linear_solve_summary()
    {
        LinearSolveSummary s{};
        s.converged = flag();
        s.solves = signed_int();
        s.iterations = signed_int();
        s.achieved_tolerance = number();
        return s;
    }

    [[nodiscard]] LinearSolveStatistics linear_solve_stats()
    {
        LinearSolveStatistics s{};
        s.converged = flag();
        s.iterations = signed_int();
        s.achieved_tolerance = number();
        s.rhs_norm = number();
        return s;
    }

    void expect_word(std::uint64_t expected, const char* message) { require(word() == expected, message); }

    void expect_blob(std::span<const std::byte> expected, const char* message)
    {
        const auto actual = blob();
        require(std::ranges::equal(actual, expected), message);
    }

    std::span<const std::byte> remaining;
};

SIMPLEFLUID_SOLVERS_LOCAL inline void require_uniform_bytes(
    const Mesh& mesh, std::span<const std::byte> local, const char* context)
{
    int count = 0;
    std::vector<unsigned char> root;
    collective_detail::collective_local_validation(mesh, context,
        [&]
        {
            require(local.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()), context);
            count = static_cast<int>(local.size());
            root.reserve(local.size());
            for (const auto b : local)
                root.push_back(std::to_integer<unsigned char>(b));
        });
    collective_detail::require_uniform_value(mesh, count, context);
    if (count > 0)
        Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, count, root.data());
    collective_detail::collective_local_validation(mesh, context,
        [&]
        {
            require(std::ranges::equal(root, local,
                        [](unsigned char a, std::byte b) { return a == std::to_integer<unsigned char>(b); }),
                context);
        });
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline std::uint64_t partition_fingerprint(const Mesh& mesh)
{
    Hash hash;
    const auto comm = mesh.owned_cell_map()->getComm();
    hash.word(static_cast<std::uint64_t>(comm->getSize()));
    hash.word(static_cast<std::uint64_t>(comm->getRank()));
    hash.word(mesh.variant().index());
    for (const auto& map : {mesh.owned_cell_map(), mesh.overlap_cell_map(), mesh.owned_face_map(),
             mesh.overlap_face_map(), mesh.boundary_face_map()})
    {
        hash.word(map->getGlobalNumElements());
        hash.word(static_cast<std::uint64_t>(map->getIndexBase()));
        const auto ids = map->getLocalElementList();
        hash.word(ids.size());
        for (const auto id : ids)
            hash.word(static_cast<std::uint64_t>(id));
    }
    for (std::size_t c = 0; c < mesh.num_local_cells(); ++c)
    {
        const auto id = static_cast<LO>(c);
        hash.word(static_cast<std::uint64_t>(mesh.cell_global_id(id)));
        hash.word(static_cast<std::uint64_t>(mesh.cell_geometry_global_id(id)));
        const auto faces = mesh.faces(id);
        hash.word(faces.size());
        for (const LO face : faces)
            hash.word(static_cast<std::uint64_t>(face));
    }
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        hash.word(static_cast<std::uint64_t>(mesh.face_global_id(face)));
        hash.word(static_cast<std::uint64_t>(mesh.face_geometry_global_id(face)));
        hash.word(static_cast<std::uint64_t>(mesh.owner_cell(face)));
        hash.word(static_cast<std::uint64_t>(mesh.neighbor_cell(face)));
        hash.word(mesh.is_boundary_face(face));
        hash.word(mesh.is_geometry_exterior_face(face));
        if (mesh.is_boundary_face(face))
            hash.word(static_cast<std::uint64_t>(mesh.boundary_id(face)));
    }
    return hash.value;
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline std::uint64_t geometry_fingerprint(const Mesh& mesh, bool planar)
{
    const auto lease = mesh.visit(
        [](const auto& native) -> std::optional<GeometryExecutionGuard::ReadLease>
        {
            if constexpr (requires { native.acquire_geometry_read(); })
                return native.acquire_geometry_read();
            return {};
        });
    (void) lease;
    Hash hash;
    mesh.visit(
        [&](const auto& native)
        {
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(native)>, Mesh::MultiRegion>)
            {
                // Moving composites first enter v14 with this operator. Bind the complete
                // frozen catalog even on an empty partition. Keep existing fixed images portable.
                if (planar)
                {
                    hash.text(native.configuration_signature());
                    for (const double edge : native.axial_edges())
                        hash.number(edge);
                }
            }
            else if constexpr (requires {
                              native.cell_edges()[0];
                              native.indexer().periodic_dimensions[0];
                          })
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    hash.word(native.indexer().periodic_dimensions[axis]);
                    const auto& edges = native.cell_edges()[axis];
                    hash.word(edges.size());
                    for (const double edge : edges)
                        hash.number(edge);
                }
            }
            else if constexpr (requires {
                                   native.xy_nodes();
                                   native.xy_cell_nodes();
                                   native.z_edges();
                               })
            {
                hash.word(native.indexer().axial_periodic);
                hash.word(native.xy_nodes().size());
                for (const auto& node : native.xy_nodes())
                    hash.vector(node);
                hash.word(native.xy_cell_nodes().size());
                for (const auto& nodes : native.xy_cell_nodes())
                {
                    hash.word(nodes.size());
                    for (const auto node : nodes)
                        hash.word(static_cast<std::uint64_t>(node));
                }
                hash.word(native.z_edges().size());
                for (const double edge : native.z_edges())
                    hash.number(edge);
            }
        });
    for (std::size_t c = 0; c < mesh.num_local_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        hash.number(mesh.cell_volume(cell));
        hash.vector(mesh.cell_centroid(cell));
    }
    for (std::size_t f = 0; f < mesh.num_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        hash.vector(mesh.face_centroid(face));
        hash.vector(mesh.face_area_vector(face));
        hash.number(mesh.face_area(face));
    }
    return hash.value;
}
} // namespace SimpleFluid::Reacting::coupled_restart_io
