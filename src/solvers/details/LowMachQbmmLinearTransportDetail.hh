/** @file LowMachQbmmLinearTransportDetail.hh
 *  @brief Private state and provider interfaces for realizable linear transport.
 */
#pragma once

#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachLinearPacketMarker.hh"
#include "solvers/details/LowMachQbmmLinearTransport.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
{
using qbmm_explicit_detail::Accumulator;
using qbmm_explicit_detail::CellInterval;
using qbmm_explicit_detail::dimensions;
using qbmm_explicit_detail::eps;
using qbmm_explicit_detail::FaceInterval;
using qbmm_explicit_detail::FaceOffsetFit;
using qbmm_explicit_detail::Import;
using qbmm_explicit_detail::LO;
using qbmm_explicit_detail::Map;
using qbmm_explicit_detail::Mesh;
using qbmm_explicit_detail::MultiVector;
using qbmm_explicit_detail::Overlap;
using qbmm_explicit_detail::StageThermal;
using Block = std::vector<double>;
using Vec3 = Mesh::Vec3;

struct SIMPLEFLUID_SOLVERS_LOCAL FaceStencil
{
    LO face;
    size_t side;
    std::vector<double> weights;
    size_t neighbor;
    std::vector<double> center_weights;
    Vec3 offset;
};

struct SIMPLEFLUID_SOLVERS_LOCAL CellStencil
{
    double volume = 0.;
    std::vector<Accumulator> outgoing_rates;
    struct Neighbor
    {
        LO cell;
        double volume;
        Vec3 displacement;
    };
    std::vector<Neighbor> neighbors;
    std::vector<FaceStencil> traces;
};

struct SIMPLEFLUID_SOLVERS_LOCAL FaceRates
{
    using View = decltype(std::declval<const Overlap&>().read());

    const Flow::Traits::scalar_face_type& absolute;
    std::optional<View> relative, supplied;

    double carrier(LO face) const { return relative ? (*relative)(face, 0) : absolute.local_value(face); }
    size_t rate_count() const { return supplied ? supplied->extent(1) / 2 : 1; }
    size_t rate_index(size_t family) const { return supplied ? family : 0; }
    double rate(LO face, size_t family) const { return supplied ? (*supplied)(face, 2 * family) : carrier(face); }
    double slip(LO face, size_t family) const { return supplied ? (*supplied)(face, 2 * family + 1) : 0.; }
    double outward(const FaceStencil& face, size_t family) const
    {
        const double phi = rate(face.face, family);
        return face.side == 0 ? phi : -phi;
    }
};

class SIMPLEFLUID_SOLVERS_LOCAL StageGeometry
{
    // Planar motion changes volumes and offsets affinely. Use the same
    // stage geometry for both trace policies, including non-donor traces.
    const Mesh& mesh;
    const PlanarTransportGeometry* planar;
    bool from_old;
    double fraction;

    double interpolate(double old_value, double new_value) const;

    Vec3 interpolate(const Vec3& old_offset, const Vec3& new_offset) const;

public:
    StageGeometry(const Mesh& mesh_, const PlanarTransportGeometry* planar_, double dt, double remaining);

    double volume(LO cell) const;

    Vec3 face_area_vector(LO face) const;

    Vec3 cell_displacement(LO face, LO cell, LO neighbor, const Vec3& center, bool tvd_mc) const;

    Vec3 face_offset(LO face, LO cell, const Vec3& center, bool tvd_mc) const;
};

struct SIMPLEFLUID_SOLVERS_LOCAL TraceColumns
{
    size_t block;
    bool supplied_slip;
    size_t density() const { return block; }
    // Active families send their solved stage derivative instead of a uniform EOS density.
    size_t capillary_theta() const { return density(); }
    size_t caloric() const { return block + 1; }
    size_t marker() const { return block + 2; }
    size_t volume() const { return block + 3; }
    size_t carrier() const { return block + 4; }
    size_t drift() const { return carrier() + dimensions; }
    size_t width() const { return supplied_slip ? drift() + dimensions : drift(); }
};

struct SIMPLEFLUID_SOLVERS_LOCAL DensityBounds
{
    struct Stock
    {
        double amount, volume;

        bool operator<(const Stock& other) const;
    };
    struct Channel
    {
        size_t column;
        Stock minimum, maximum;
    };
    std::vector<Channel> channels;

    void assign(const CellStencil& stencil, const Block& center, std::span<const Block> neighbors);

    void check(const Block& stock, double volume) const;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EnergyStock
{
    double energy;
    double mass;
    double mass_correction;

    static EnergyStock from(const QbmmPopulationSchema& family, const Block& block);
    void scale(int energy_shift, int mass_shift);
};

struct SIMPLEFLUID_SOLVERS_LOCAL CapillaryPacket
{
    double volume = 0., theta = 0., caloric = 0.;
    bool loses_precision = false;
};

struct SIMPLEFLUID_SOLVERS_LOCAL LimitedTrace
{
    Block block;
    std::optional<StageThermal> thermal;
    CapillaryPacket capillary;
    bool returned = false;
};

struct SIMPLEFLUID_SOLVERS_LOCAL TraceScratch
{
    Block center, transfer, remainder;
    std::vector<Block> neighbors;
    std::vector<LimitedTrace> traces;
    std::vector<Block> increments, slopes, jumps;
    std::vector<Accumulator> retained;
    DensityBounds bounds;
    std::vector<EnergyStock> energy;
    std::vector<Vec3> occupied_displacements;
    std::vector<double> energy_jumps;
    std::vector<double> energy_weights, mc;
    PhaseThermalState thermal;
    Flow::CellState capillary_cell;
    std::vector<double> composition;
    FaceOffsetFit energy_fit;

    void resize(size_t width, const std::vector<CellStencil>& stencils, bool tvd_mc);
};

struct SIMPLEFLUID_SOLVERS_LOCAL StepTransfer
{
    Accumulator net, gross;

    void add(double amount, double sign)
    {
        net += amount * sign;
        gross += std::abs(amount) * std::abs(sign);
    }
};

struct SIMPLEFLUID_SOLVERS_LOCAL TransportInputs
{
    const Mesh& mesh;
    const Flow::Options& options;
    const Flow::State& accepted;
    const Flow::State& guess;
    const Flow::Pack::comm_type& comm;
    const PlanarTransportGeometry* planar;
    size_t nc, nf, np;
    double dt, cap;
    int max_substeps;
    TraceLimiter limiter;
    QbmmModelOptions::LinearSlopeLimiter slope_limiter;
    QbmmModelOptions::Velocity velocity;
    bool tvd_mc, supplied_slip;

    bool moving_slip() const { return planar && supplied_slip; }
};

struct SIMPLEFLUID_SOLVERS_LOCAL TransportLayout
{
    std::vector<size_t> phases{};
    TraceColumns columns;
};

struct SIMPLEFLUID_SOLVERS_LOCAL StencilWorkspace
{
    FaceRates flux;
    std::vector<CellStencil> cells, end_cells;
    std::vector<Vec3> displacements;
    FaceOffsetFit fit;
    size_t active_rates = 0;

    explicit StencilWorkspace(const Flow::Traits::scalar_face_type& carrier_flux)
        : flux{carrier_flux, std::nullopt, std::nullopt}
    {
    }
};

struct SIMPLEFLUID_SOLVERS_LOCAL StageWorkspace
{
    std::vector<FaceInterval> faces;
    std::vector<CellInterval> volumes;
    Accumulator caloric, energy;
    TraceScratch trace_scratch;
    Block before, after, second_euler;
    std::vector<StepTransfer> stage_transfer, step;
    unsigned long long returned_packets = 0;
};

struct SIMPLEFLUID_SOLVERS_LOCAL ExchangeBuffers
{
    // Every Overlap borrows the corresponding importer for the full corrector.
    const Import cell_import, face_import;
    std::optional<Overlap> stocks, packets, relative_carrier, drifts;
    std::array<std::optional<Overlap>, 2> supplied_rates;
    std::optional<MultiVector> donor_traces, canonical_traces;

    ExchangeBuffers(const Teuchos::RCP<const Map>& owned_cells, const Teuchos::RCP<const Map>& overlap_cells,
        const Teuchos::RCP<const Map>& owned_faces, const Teuchos::RCP<const Map>& overlap_faces)
        : cell_import(owned_cells, overlap_cells), face_import(owned_faces, overlap_faces)
    {
    }
};

using StockView = decltype(std::declval<const Overlap&>().read());
using DonorTraceView = decltype(std::declval<MultiVector&>().getLocalViewHost(Tpetra::Access::ReadWrite));

template<class Function> void validate(const Mesh& mesh, const char* context, Function&& operation)
{
    collective_detail::collective_local_validation(mesh, context, operation);
}

SIMPLEFLUID_SOLVERS_LOCAL inline double fused(double a, double b, double c)
{
#if defined(__GNUC__) && defined(__FMA__)
    return __builtin_fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

SIMPLEFLUID_SOLVERS_LOCAL inline bool product_has_range(double product, double a, double b)
{
    // The residual of two 53-bit significands can be much smaller than the
    // rounded product. Leave enough binary64 range for that residual too.
    constexpr double minimum = 0x1p-968;
    return (std::abs(product) >= minimum && std::isfinite(product)) || a == 0. || b == 0.;
}

// The fused residual distinguishes products that round to the same value.
SIMPLEFLUID_SOLVERS_LOCAL inline double product_difference(
    double a, double b, double c, double d, double left, double right)
{
    const double difference = left - right;
    if (a == c && b == d)
        return 0.;
    if (std::abs(difference) > std::max(std::abs(left), std::abs(right)) * (8 * eps))
        return difference;
    return fused(a, b, -right) + fused(-c, d, right);
}

template<class View> void read_block(const View& view, LO row, size_t first, Block& block)
{
    for (size_t q = 0; q < block.size(); ++q)
        block[q] = view(row, first + q);
}

SIMPLEFLUID_SOLVERS_LOCAL void initialize_stencils(const TransportInputs& inputs, const TransportLayout& layout,
    ExchangeBuffers& buffers, StencilWorkspace& stencils, TraceScratch& scratch);
SIMPLEFLUID_SOLVERS_LOCAL void prepare_face_rates(const TransportInputs& inputs, const TransportLayout& layout,
    const Teuchos::RCP<const Map>& owned_faces, const Teuchos::RCP<const Map>& overlap_faces, ExchangeBuffers& buffers,
    FaceRates& transport_flux);
SIMPLEFLUID_SOLVERS_LOCAL double substep_limit(const TransportInputs& inputs, const StencilWorkspace& stencils);
SIMPLEFLUID_SOLVERS_LOCAL double limit_substep(const TransportInputs& inputs, const TransportLayout& layout,
    ExchangeBuffers& buffers, StencilWorkspace& stencils, FaceRates& end_flux, double remaining, double h,
    TransportResult& result);
SIMPLEFLUID_SOLVERS_LOCAL void rebuild_stencils(const TransportInputs& inputs, const StageGeometry& geometry,
    const FaceRates& flux, StencilWorkspace& workspace, std::vector<CellStencil>& cells);

SIMPLEFLUID_SOLVERS_LOCAL void store_block(Flow::CellState& stock, size_t phase, const Block& block);
SIMPLEFLUID_SOLVERS_LOCAL std::span<const double> moles(const Block& block);
SIMPLEFLUID_SOLVERS_LOCAL double material_mass(const QbmmPopulationSchema& family, std::span<const double> moles);
SIMPLEFLUID_SOLVERS_LOCAL void check_realizable(const QbmmPopulationSchema& family, Block& block, const char* context);
SIMPLEFLUID_SOLVERS_LOCAL void withdrawal(
    const QbmmPopulationSchema& family, const Block& trace, double h, double outward, double volume, Block& transfer);
SIMPLEFLUID_SOLVERS_LOCAL void stage_traces(const Flow::Options& options, const Flow::State& accepted,
    const Flow::State& guess, const std::vector<size_t>& phases, const std::vector<CellStencil>& stencils,
    const FaceRates& flux, const TraceColumns& columns, const StockView& stocks, const DonorTraceView& traces, double h,
    double dt, TraceLimiter limiter, bool tvd_mc, TraceScratch& scratch);

SIMPLEFLUID_SOLVERS_LOCAL void run_ssprk2(const TransportInputs& inputs, const TransportLayout& layout,
    Flow::State& candidate, ExchangeBuffers& buffers, StencilWorkspace& stencils, StageWorkspace& work,
    TransportResult& result);
SIMPLEFLUID_SOLVERS_LOCAL double maximum(const Flow::Pack::comm_type& comm, double value);
} // namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
