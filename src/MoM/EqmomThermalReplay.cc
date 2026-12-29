#include "MoM/EqmomThermalReplay.hh"

#include "MoM/EqmomJoinTransfers.hh"
#include "MoM/details/EqmomCaloricRangeError.hh"
#include "MoM/details/EqmomOverlap.hh"
#include "MoM/details/EqmomSourceReceipts.hh"
#include "MoM/details/EqmomThermalClosures.hh"
#include "MoM/details/QbmmCapillaryGasSamples.hh"
#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"

#include "materials/PartialMolarEnthalpy.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"
#include "utils/details/FloatingPointMode.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <typeinfo>
#include <unistd.h>

namespace SimpleFluid::Reacting
{
// One writer per candidate window, then only immutable reads. Unlink
// the temporary file before writing any data. Different pressure probes
// can read the same stage without sharing a file position.
class eqmom_thermal_detail::FilmArchive
{
public:
    FilmArchive()
    {
        auto name = (std::filesystem::temp_directory_path() / "simplefluid-eqmom-XXXXXX").string();
        file = ::mkstemp(name.data());
        if (file < 0)
            throw std::system_error(errno, std::generic_category(), "Opening EQMOM film replay storage");
        if (::unlink(name.c_str()) != 0)
        {
            const int error = errno;
            ::close(file);
            throw std::system_error(error, std::generic_category(), "Unlinking EQMOM film replay storage");
        }
    }
    ~FilmArchive() { ::close(file); }
    FilmArchive(const FilmArchive&) = delete;
    FilmArchive& operator=(const FilmArchive&) = delete;

    off_t append(std::span<const std::byte> data)
    {
        const auto start = end;
        if (data.size() > static_cast<std::size_t>(std::numeric_limits<off_t>::max() - end))
            throw std::length_error("EQMOM film replay storage overflow.");
        while (!data.empty())
        {
            const auto n = ::pwrite(file, data.data(), data.size(), end);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::system_error(n < 0 ? errno : EIO, std::generic_category(), "Writing EQMOM film replay");
            data = data.subspan(n);
            end += n;
        }
        return start;
    }
    void read(off_t offset, std::span<std::byte> data) const
    {
        while (!data.empty())
        {
            const auto n = ::pread(file, data.data(), data.size(), offset);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::system_error(n < 0 ? errno : EIO, std::generic_category(), "Reading EQMOM film replay");
            data = data.subspan(n);
            offset += n;
        }
    }

private:
    int file;
    off_t end = 0;
};

namespace
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using qbmm_capillary_detail::observe_rounding;
using Sum = detail::CompensatedSum<double>;
constexpr double roundoff = 4096 * std::numeric_limits<double>::epsilon();
// The E2 signed moment check admits integration error on the individual segment scale.
constexpr double moment_tolerance = 2e-9;

// Native stages keep the ordered, independent inputs of the binary and
// grouped-film maps. No thermodynamic provider or event law is retained.
// The immutable record's shared owner carries the tape, preserving both
// the public record layout and the lifetime of a copied replay handle.
struct NativeReplay
{
    struct Node
    {
        double kg;
        std::size_t segment;
    };
    // Coalescences reference the union of the two Euler rules. A
    // breakup references its parent and its first daughter instead.
    // An arbitrary kernel requires one independent weight per event.
    struct Indices
    {
        std::uint32_t first, second;
    };
    struct Resize
    {
        double count, donor, product;
        std::size_t segment;
    };
    std::vector<Node> nodes;
    std::vector<Indices> pairs;
    std::vector<double> counts;
    std::vector<Resize> film;
    static constexpr std::size_t daughter = std::numeric_limits<std::size_t>::max();
    std::shared_ptr<const eqmom_thermal_detail::FilmArchive> archive;
    off_t offset = 0;
    std::size_t stored = 0;

    void store(eqmom_thermal_detail::ReplayWindow& window)
    {
        if (film.empty())
            return;
        constexpr std::size_t resident_limit = 256 * 1024;
        const auto data = std::as_bytes(std::span(film));
        if (!window.archive && data.size() <= resident_limit - window.resident_bytes)
        {
            window.resident_bytes += data.size();
            return;
        }
        if (!window.archive)
            window.archive = std::make_shared<eqmom_thermal_detail::FilmArchive>();
        offset = window.archive->append(data);
        stored = film.size();
        archive = window.archive;
        std::vector<Resize>().swap(film);
    }

    template<class Emit> void collisions(Emit emit) const
    {
        using enum EqmomAllocationKind;
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto [x, r] = nodes[pairs[i].first];
            const auto [y, s] = nodes[pairs[i].second];
            if (s == daughter)
                emit(EqmomFrozenAllocationReceipt{Breakup, counts[i], r, {}, x, 0., y, x - y});
            else
                emit(EqmomFrozenAllocationReceipt{Coalescence, counts[i], r, s, x, y, x + y});
        }
    }

    template<class Emit>
    void expand(const EqmomPopulationSchema& schema, const EqmomSubstepReplayRecord& record, Emit emit) const
    {
        using enum EqmomAllocationKind;
        std::optional<eqmom_source_detail::EqmomOverlap> routing;
        if (schema.has_overlap())
            routing.emplace(schema);
        if (film.empty() && !archive)
        {
            collisions(
                [&](const EqmomFrozenAllocationReceipt& a)
                {
                    emit(a);
                    // Destinations were split at the full Euler count, then
                    // multiplied by 1/2. The source certified exact halving.
                    if (routing)
                        for (double kg : {a.product_mass_kg, a.second_product_mass_kg})
                            if (kg > 0.)
                                routing->product(kg, 2. * a.count)
                                    .for_each(
                                        [&](std::size_t target, double count)
                                        {
                                            emit(EqmomFrozenAllocationReceipt{
                                                ProductDestination, .5 * count, {}, target, 0., 0., kg});
                                        });
                });
            return;
        }
        const auto species = schema.catalog().index(record.dissolved_film->species);
        routing->retention = record.dissolved_film->retention;
        std::vector<Resize> buffer(stored);
        if (archive)
            archive->read(offset, std::as_writable_bytes(std::span(buffer)));
        EqmomFrozenAllocationReceipt observation{Film};
        observation.counterpart = EqmomPhaseExchange::Dissolved;
        observation.family_mole_change.resize(schema.catalog().species().size());
        for (const auto& [n, x, y, r] : archive ? buffer : film)
        {
            observation.count = n;
            observation.donor_segment = r;
            const auto transfer = [&](EqmomAllocationKind kind, double from, double to)
            {
                if (from > 0.)
                {
                    observation.kind = kind;
                    observation.donor_mass_kg = from;
                    observation.product_mass_kg = to;
                    observation.family_mole_change[species] =
                        eqmom_source_detail::film_node_moles(schema, species, n, to - from);
                    emit(observation);
                }
                else
                    emit(EqmomFrozenAllocationReceipt{kind, n, r, {}, from, 0., to});
            };
            transfer(Film, x, y);
            const auto route = routing->route(r, x, y, n);
            // A stationary minimum is retained without a resize. An encoded
            // zero-length film leg at the minimum precedes its paired exit.
            if (route.outlet == eqmom_source_detail::OverlapOutlet::Lower ||
                (x == y && y == schema.segments().front().lower_mass_kg))
                transfer(LowerOutlet, y, 0.);
            else
                route.for_each([&](std::size_t target, double count)
                    { emit(EqmomFrozenAllocationReceipt{FilmDestination, count, r, target, x, 0., y}); });
        }
    }
};

bool same_packet(const EqmomFrozenAllocationReceipt& a, const EqmomFrozenAllocationReceipt& b)
{
    return a.kind == b.kind && a.count == b.count && a.donor_segment == b.donor_segment &&
           a.second_donor_segment == b.second_donor_segment && a.donor_mass_kg == b.donor_mass_kg &&
           a.second_donor_mass_kg == b.second_donor_mass_kg && a.product_mass_kg == b.product_mass_kg &&
           a.second_product_mass_kg == b.second_product_mass_kg && a.family_mole_change == b.family_mole_change &&
           (!a.counterpart
                   ? !b.counterpart
                   : b.counterpart && std::get_if<EqmomPhaseExchange>(&*a.counterpart) &&
                         std::get_if<EqmomPhaseExchange>(&*b.counterpart) &&
                         std::get<EqmomPhaseExchange>(*a.counterpart) == std::get<EqmomPhaseExchange>(*b.counterpart));
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}

bool close(double a, double b, double tolerance = roundoff, double scale = 0)
{
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= tolerance * std::max({std::abs(a), std::abs(b), scale});
}

void add_product(Sum& sum, double a, double b)
{
    const double value = a * b;
    require(std::isfinite(value), "Nonfinite EQMOM replay product.");
    sum += value;
    sum += std::fma(a, b, -value);
}

void match_stocks(std::span<const double> expected, std::span<const double> actual, const char* message)
{
    require(std::ranges::equal(expected, actual, [](double a, double b) { return close(a, b); }), message);
}

void validate_bounds(const ThermodynamicBounds& bounds)
{
    require(positive(bounds.minimum_temperature) && positive(bounds.maximum_temperature) &&
                bounds.minimum_temperature < bounds.maximum_temperature && positive(bounds.minimum_pressure) &&
                positive(bounds.maximum_pressure) && bounds.minimum_pressure < bounds.maximum_pressure,
        "Invalid EQMOM partial-molar enthalpy bounds.");
}

void validate_enthalpy(const PartialMolarEnthalpyLaw& law, std::uint64_t fingerprint)
{
    validate_bounds(law.bounds);
    require(!law.metadata.identity.empty() && law.metadata.revision > 0 &&
                law.metadata.schema_fingerprint == fingerprint && law.evaluate,
        "Invalid EQMOM partial-molar enthalpy binding.");
}

void validate_mole_fractions(std::span<const double> values, std::size_t count)
{
    require(values.size() == count && std::ranges::all_of(values, nonnegative), "Invalid EQMOM replay mole fractions.");
    Sum sum;
    for (const double value : values)
        sum += value;
    require(close(sum.value(), 1), "EQMOM replay mole fractions must sum to one.");
}

void validate_eos(const EqmomThermalReplayConfig& config, const MixtureThermodynamics& eos)
{
    require(eos.catalog().fingerprint() == config.schema.catalog_fingerprint() &&
                eos.energy_convention() == config.gas.energy_convention(),
        "EQMOM replay phases require one catalog and formation energy convention.");
}

SpeciesPhase species_phase(EqmomPhaseExchange counterpart)
{
    if (counterpart == EqmomPhaseExchange::Dissolved)
        return SpeciesPhase::Dissolved;
    if (counterpart == EqmomPhaseExchange::BulkGas)
        return SpeciesPhase::Resolved;
    throw std::invalid_argument("Unknown EQMOM phase counterpart.");
}

const EqmomThermalCounterpartBinding& phase_binding(
    const EqmomThermalReplayConfig& config, EqmomPhaseExchange counterpart)
{
    const auto match =
        std::ranges::find(config.counterparts, counterpart, &EqmomThermalCounterpartBinding::counterpart);
    require(match != config.counterparts.end(), "EQMOM frozen material packet has no equilibrium phase binding.");
    return *match;
}

const EqmomThermalReservoirBinding& reservoir_binding(
    const EqmomThermalReplayConfig& config, const EqmomReservoirExchange& reservoir)
{
    const auto match =
        std::ranges::find(config.reservoirs, reservoir.identity, &EqmomThermalReservoirBinding::identity);
    require(match != config.reservoirs.end(), "EQMOM frozen material packet has no declared reservoir binding.");
    return *match;
}

void validate_config(const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input)
{
    validate_qbmm_capillary_energy_basis(config.basis);
    validate_eos(config, config.gas);
    const auto fingerprint = config.schema.catalog_fingerprint();
    const auto size = config.schema.catalog().species().size();
    require(config.gas.kind() == EOSKind::Gas && positive(config.euler_relative_tolerance) &&
                config.euler_relative_tolerance < 1,
        "Invalid EQMOM replay gas EOS or enthalpy tolerance.");
    validate_enthalpy(config.gas_enthalpy, fingerprint);
    for (const auto& phase : input.other_phases)
    {
        require(phase.thermodynamics && phase.moles.size() == size && std::ranges::all_of(phase.moles, nonnegative),
            "Invalid ordinary phase stock in EQMOM replay.");
        validate_eos(config, *phase.thermodynamics);
    }
    for (std::size_t i = 0; i < config.counterparts.size(); ++i)
    {
        const auto& b = config.counterparts[i];
        const auto phase = species_phase(b.counterpart);
        require(b.phase_index < input.other_phases.size() &&
                    std::ranges::none_of(
                        config.counterparts.first(i), [&](const auto& before)
                        { return before.counterpart == b.counterpart || before.phase_index == b.phase_index; }),
            "EQMOM replay phase counterparts must uniquely identify ordinary cell phases.");
        const auto kind = phase == SpeciesPhase::Dissolved ? EOSKind::Liquid : EOSKind::Gas;
        require(input.other_phases[b.phase_index].thermodynamics->kind() == kind,
            "EQMOM replay counterpart EOS does not match the declared phase.");
        if (b.enthalpy)
            validate_enthalpy(*b.enthalpy, fingerprint);
    }
    for (std::size_t i = 0; i < config.reservoirs.size(); ++i)
    {
        const auto& b = config.reservoirs[i];
        const auto previous = config.reservoirs.first(i);
        require(!b.identity.empty() &&
                    std::ranges::find(previous, b.identity, &EqmomThermalReservoirBinding::identity) == previous.end(),
            "EQMOM replay requires unique named reservoir bindings.");
        if (b.donor_eos || b.donor_enthalpy || !b.donor_mole_fractions.empty() || b.donor_temperature_K)
        {
            require(b.donor_eos && b.donor_enthalpy && (!b.donor_temperature_K || positive(*b.donor_temperature_K)),
                "Incomplete EQMOM external donor thermodynamic binding.");
            validate_eos(config, *b.donor_eos);
            validate_enthalpy(*b.donor_enthalpy, fingerprint);
            validate_mole_fractions(b.donor_mole_fractions, size);
        }
    }
}

std::vector<double> gas_mole_fractions(const EqmomPopulationSchema& schema)
{
    const auto& species = schema.catalog().species();
    std::vector<double> fractions(species.size());
    Sum amount;
    for (std::size_t s = 0; s < species.size(); ++s)
    {
        const double fraction = schema.mass_fractions()[s];
        fractions[s] = (fraction / species[s].molarMass) * schema.mixture_molar_mass_kg_per_mol();
        require(!(fraction > 0) || positive(fractions[s]), "Unrepresentable EQMOM replay gas mole fraction.");
        amount += fractions[s];
    }
    require(positive(amount.value()), "Unrepresentable EQMOM replay gas composition.");
    for (double& value : fractions)
        value /= amount.value();
    return fractions;
}

struct OrdinaryComposition
{
    std::vector<double> fractions;
    double molar_mass;
};

OrdinaryComposition ordinary_composition(const SpeciesCatalog& catalog, std::span<const double> moles)
{
    Sum count, mass;
    for (std::size_t s = 0; s < moles.size(); ++s)
    {
        count += moles[s];
        add_product(mass, moles[s], catalog.species()[s].molarMass);
    }
    require(positive(count.value()) && positive(mass.value()), "EQMOM replay donor has no material stock.");
    OrdinaryComposition result{{}, mass.value() / count.value()};
    for (double value : moles)
        result.fractions.push_back(value / count.value());
    return result;
}

double molar_mass(const SpeciesCatalog& catalog, std::span<const double> fractions)
{
    Sum result;
    for (std::size_t i = 0; i < fractions.size(); ++i)
        add_product(result, fractions[i], catalog.species()[i].molarMass);
    return result.value();
}

PartialMolarEnthalpyPoint intrinsic_enthalpy(const PartialMolarEnthalpyLaw& law, const MixtureThermodynamicPoint& eos,
    std::span<const double> fractions, double mixture_molar_mass, double temperature, double pressure, double tolerance,
    int* rounding)
{
    const auto& bounds = law.bounds;
    if (temperature < bounds.minimum_temperature || temperature > bounds.maximum_temperature ||
        pressure < bounds.minimum_pressure || pressure > bounds.maximum_pressure)
        throw EqmomCaloricRangeError("EQMOM allocation lies outside its partial-molar enthalpy domain.");
    auto point = law.evaluate(temperature, pressure, fractions);
    observe_rounding(rounding);
    require(point.value.size() == fractions.size() && point.temperature.size() == fractions.size() &&
                point.pressure.size() == fractions.size(),
        "EQMOM partial-molar enthalpy arrays must have catalog size.");

    Sum enthalpy, thermal, pressure_partial, magnitude;
    for (std::size_t i = 0; i < fractions.size(); ++i)
    {
        add_product(enthalpy, fractions[i], point.value[i]);
        add_product(thermal, fractions[i], point.temperature[i]);
        add_product(pressure_partial, fractions[i], point.pressure[i]);
        magnitude += fractions[i] * std::abs(point.value[i]);
    }
    const double molar_volume = mixture_molar_mass / eos.density;
    const double work = pressure * molar_volume;
    const double h = std::fma(mixture_molar_mass, eos.internal_energy, work);
    const double hT =
        std::fma(-work, eos.density_temperature / eos.density, mixture_molar_mass * eos.internal_energy_temperature);
    const double hp = std::fma(-work, eos.density_pressure / eos.density,
        std::fma(mixture_molar_mass, eos.internal_energy_pressure, molar_volume));

    const double sensible =
        std::max(std::abs(work), std::abs(temperature * (mixture_molar_mass * eos.internal_energy_temperature)));
    const double euler_roundoff =
        64 * std::numeric_limits<double>::epsilon() * std::max(std::abs(h), magnitude.value());
    require(std::isfinite(h) && std::isfinite(sensible) && std::isfinite(euler_roundoff) &&
                std::abs(enthalpy.value() - h) <= std::fma(tolerance, sensible, euler_roundoff) &&
                close(thermal.value(), hT, tolerance) && close(pressure_partial.value(), hp, tolerance, molar_volume),
        "EQMOM intrinsic partial-molar enthalpy violates the Euler identity or its fixed-composition partials.");
    return point;
}

struct Energy
{
    double value, tangent;
};

struct FilmEnthalpyPacket
{
    std::size_t species;
    double count, signed_kg_per_bubble, molar_mass;
};

Energy carried_energy(
    const FilmEnthalpyPacket& packet, std::span<const double> enthalpy, std::span<const double> tangent)
{
    const auto scale = [&](double partial)
    {
        require(std::isfinite(partial), "Nonfinite EQMOM film enthalpy or total pressure tangent.");
        int exponent;
        const auto product = detail::binary64::normalized_ratio(
            {packet.count, packet.signed_kg_per_bubble, partial}, {packet.molar_mass}, exponent);
        return std::scalbn(product.value(), exponent);
    };
    const Energy result{scale(enthalpy[packet.species]), scale(tangent[packet.species])};
    require(std::isfinite(result.value) && std::isfinite(result.tangent),
        "EQMOM carried film energy or total pressure tangent is unrepresentable.");
    return result;
}

Energy carried_energy(
    std::span<const double> signed_moles, std::span<const double> enthalpy, std::span<const double> tangent)
{
    Sum energy, derivative;
    for (std::size_t i = 0; i < signed_moles.size(); ++i)
    {
        add_product(energy, signed_moles[i], enthalpy[i]);
        add_product(derivative, signed_moles[i], tangent[i]);
    }
    require(std::isfinite(energy.value()) && std::isfinite(derivative.value()),
        "EQMOM carried energy or total pressure tangent is unrepresentable.");
    return {energy.value(), derivative.value()};
}

struct DonorEnthalpy
{
    std::vector<double> value, tangent;
};

DonorEnthalpy ordinary_enthalpy(const EqmomThermalReplayConfig& config, const MixtureThermodynamics& eos,
    const PartialMolarEnthalpyLaw& law, std::span<const double> fractions, double molar_mass, double temperature,
    double pressure, double temperature_tangent, int* rounding)
{
    const auto state = eos.evaluate(temperature, pressure, fractions);
    observe_rounding(rounding);
    auto point = intrinsic_enthalpy(
        law, state, fractions, molar_mass, temperature, pressure, config.euler_relative_tolerance, rounding);
    for (std::size_t i = 0; i < point.pressure.size(); ++i)
        point.pressure[i] = std::fma(point.temperature[i], temperature_tangent, point.pressure[i]);
    return {std::move(point.value), std::move(point.pressure)};
}

enum class GasPointUse
{
    Admission,
    CarriedEnergy,
    Diagnostics
};

std::string_view stage_name(EqmomReplayStage stage)
{
    using enum EqmomReplayStage;
    switch (stage)
    {
        case Unsplit:
            return "Unsplit";
        case FirstCollision:
            return "FirstCollision";
        case FilmAndBirths:
            return "FilmAndBirths";
        case LastCollision:
            return "LastCollision";
    }
    return "unknown";
}

std::string_view allocation_name(EqmomAllocationKind kind)
{
    using enum EqmomAllocationKind;
    switch (kind)
    {
        case Birth:
            return "Birth";
        case Growth:
            return "Growth";
        case Film:
            return "Film";
        case Coalescence:
            return "Coalescence";
        case Breakup:
            return "Breakup";
        case Disappearance:
            return "Disappearance";
        case LowerOutlet:
            return "LowerOutlet";
        case UpperOutlet:
            return "UpperOutlet";
        case FilmDestination:
            return "FilmDestination";
        case ProductDestination:
            return "ProductDestination";
    }
    return "unknown";
}

struct GasPointContext
{
    std::size_t ordinal;
    std::string_view role;
    const EqmomFrozenAllocationReceipt* allocation = nullptr;
};

struct Anchor
{
    const EqmomThermalReplayConfig& config;
    const EqmomCapillaryEquilibriumState& cell;
    std::span<const double> gas_fractions;
    double pressure;
    const EqmomSubstepReplayRecord& record;
    std::size_t record_index;
    mutable int rounding = detail::floating_point_mode();

    Anchor(const EqmomThermalReplayConfig& config, const EqmomCapillaryEquilibriumState& cell,
        std::span<const double> fractions, double pressure, const EqmomSubstepReplayRecord& record,
        std::size_t record_index)
        : config(config), cell(cell), gas_fractions(fractions), pressure(pressure), record(record),
          record_index(record_index)
    {
    }

    EqmomGasReplayPoint gas_point(double mass, double count, GasPointUse use, GasPointContext context) const
    {
        return with_point_context(mass, count, context,
            [&]
            {
                EqmomGasReplayPoint result;
                if (const auto* point = cached_gas_point(mass, count))
                {
                    // Only count varies between allocations at the same mass.
                    result.node = point->node;
                    result.node.count = count;
                    result.internal_pressure_tangent = point->internal_pressure_tangent;
                    result.molar_enthalpy = point->molar_enthalpy;
                    result.enthalpy_pressure_tangent = point->enthalpy_pressure_tangent;
                    if (use == GasPointUse::Diagnostics)
                    {
                        result.enthalpy_temperature = point->enthalpy_temperature;
                        result.enthalpy_pressure = point->enthalpy_pressure;
                    }
                }
                else
                    solve_gas_point(mass, count, use, result);
                return result;
            });
    }

    void admit_gas_point(double mass, double count, GasPointContext context) const
    {
        with_point_context(mass, count, context,
            [&]
            {
                if (!cached_gas_point(mass, count))
                {
                    EqmomGasReplayPoint fresh;
                    solve_gas_point(mass, count, GasPointUse::Admission, fresh);
                }
            });
    }

private:
    template<class Evaluate>
    auto with_point_context(double mass, double count, GasPointContext context, Evaluate evaluate) const
        -> decltype(evaluate())
    {
        const auto message = [&](const std::exception& error)
        {
            std::ostringstream out;
            out.precision(std::numeric_limits<double>::max_digits10);
            out << "EQMOM capillary admission failed at stage " << stage_name(record.stage) << ", step "
                << record.step_id << ", substep " << record.substep_id << " (record " << record_index << "), ordinal "
                << context.ordinal << ", "
                << (context.allocation ? allocation_name(context.allocation->kind) : "interface") << ' ' << context.role
                << " mass_kg=" << mass;
            if (const auto* a = context.allocation)
                out << ", donor_kg=[" << a->donor_mass_kg << ", " << a->second_donor_mass_kg << "], product_kg=["
                    << a->product_mass_kg << ", " << a->second_product_mass_kg << ']';
            out << ", count=" << count << ", T_K=" << cell.temperature_K << ", p_l_Pa=" << pressure << ". "
                << error.what();
            return out.str();
        };
        try
        {
            return evaluate();
        }
        catch (const EqmomCaloricRangeError& error)
        {
            throw EqmomCaloricRangeError(message(error));
        }
        catch (const std::domain_error& error)
        {
            if (typeid(error) != typeid(std::domain_error))
                throw;
            throw std::domain_error(message(error));
        }
        catch (const std::invalid_argument& error)
        {
            if (typeid(error) != typeid(std::invalid_argument))
                throw;
            throw std::invalid_argument(message(error));
        }
        catch (const std::runtime_error& error)
        {
            if (typeid(error) != typeid(std::runtime_error))
                throw;
            throw std::runtime_error(message(error));
        }
    }

    struct Entry
    {
        std::uint64_t mass_bits = 0;
        std::optional<EqmomGasReplayPoint> point;
    };
    struct Bucket
    {
        std::array<Entry, 2> entries;
        std::size_t next = 0;
    };

    // Two ways keep a repeated collision donor resident across a product miss.
    // Occupied slots retain capacity for the total pressure tangent.
    mutable std::array<Bucket, 16> cache;
    mutable qbmm_capillary_detail::CapillaryGasSamples gas_samples{config.gas, gas_fractions, cell.temperature_K};

    const EqmomGasReplayPoint* cached_gas_point(double mass, double count) const
    {
        require(positive(mass) && positive(count), "QBMM capillary atom needs positive finite mass and count.");
        observe_rounding(&rounding);
        if (rounding < 0)
            return nullptr;

        const auto bits = std::bit_cast<std::uint64_t>(mass);
        auto hash = bits ^ (bits >> 33);
        hash *= 0xff51afd7ed558ccdULL;
        hash ^= hash >> 33;
        auto& bucket = cache[hash % cache.size()];
        auto slot = bucket.next;
        for (std::size_t i = 0; i < bucket.entries.size(); ++i)
            if (bucket.entries[i].mass_bits == bits)
            {
                slot = i;
                break;
            }
        bucket.next = 1 - slot;
        auto& entry = bucket.entries[slot];
        if (entry.mass_bits != bits)
        {
            entry.mass_bits = 0;
            if (!entry.point)
                entry.point.emplace();
            solve_gas_point(mass, count, GasPointUse::Diagnostics, *entry.point);
            if (rounding >= 0)
                entry.mass_bits = bits;
        }
        return &*entry.point;
    }

    void solve_gas_point(double mass, double count, GasPointUse use, EqmomGasReplayPoint& result) const
    {
        const auto temperature = cell.temperature_K;
        const auto temperature_prime = cell.dtemperature_dp_l;
        result.node =
            gas_samples.solve(config.surface_tension, mass, count, pressure, config.branch, config.basis, &rounding);
        auto partials = intrinsic_enthalpy(config.gas_enthalpy, result.node.point, gas_fractions,
            config.schema.mixture_molar_mass_kg_per_mol(), temperature, result.node.absolute_pressure_pa,
            config.euler_relative_tolerance, &rounding);
        result.internal_pressure_tangent = std::fma(result.node.dp_a_dT, temperature_prime, result.node.dp_a_dp_l);
        require(std::isfinite(result.internal_pressure_tangent), "EQMOM internal pressure tangent is unrepresentable.");
        if (use == GasPointUse::Diagnostics)
            result.enthalpy_pressure_tangent.resize(partials.value.size());
        for (std::size_t i = 0; i < partials.value.size(); ++i)
        {
            const double tangent = std::fma(
                partials.temperature[i], temperature_prime, partials.pressure[i] * result.internal_pressure_tangent);
            require(std::isfinite(tangent), "EQMOM intrinsic enthalpy tangent is unrepresentable.");
            if (use == GasPointUse::Diagnostics)
                result.enthalpy_pressure_tangent[i] = tangent;
            else if (use == GasPointUse::CarriedEnergy)
                partials.pressure[i] = tangent;
        }
        if (use == GasPointUse::Diagnostics)
        {
            result.molar_enthalpy = std::move(partials.value);
            result.enthalpy_temperature = std::move(partials.temperature);
            result.enthalpy_pressure = std::move(partials.pressure);
        }
        else if (use == GasPointUse::CarriedEnergy)
        {
            result.molar_enthalpy = std::move(partials.value);
            result.enthalpy_pressure_tangent = std::move(partials.pressure);
        }
        observe_rounding(&rounding);
    }
};

struct StageMaterial
{
    std::vector<Sum> family;
    std::vector<std::vector<Sum>> phases, ordinary_withdrawals;
    Sum coalesced, broken, created, removed;
    Sum shared_film, shared_lower_outlet;
    std::map<double, Sum> outside_products, terminal_counts;

    // The ordinary stocks and the equilibrium anchor stay fixed until this stage is complete.
    const EqmomThermalCounterpartBinding* last_donor = nullptr;
    int donor_rounding = -1;
    DonorEnthalpy enthalpy;

    StageMaterial(std::size_t species, std::size_t ordinary)
        : family(species), phases(ordinary, std::vector<Sum>(species)), ordinary_withdrawals(phases)
    {
    }
};

bool film_lower_exit(const EqmomPopulationSchema& schema, double donor, double product)
{
    const double minimum = schema.segments().front().lower_mass_kg;
    return product < minimum || (schema.has_overlap() && product == minimum && product < donor);
}

void validate_film_packet(const EqmomPopulationSchema& schema, const EqmomFrozenAllocationReceipt& a,
    std::size_t species, double signed_kg_per_bubble)
{
    const auto* phase = a.counterpart ? std::get_if<EqmomPhaseExchange>(&*a.counterpart) : nullptr;
    require(phase && *phase == EqmomPhaseExchange::Dissolved, "EQMOM grouped film exchange has a foreign counterpart.");
    const auto& moles = a.family_mole_change;
    require(moles.size() == schema.catalog().species().size(), "EQMOM grouped film observation has the wrong layout.");
    const double expected = eqmom_source_detail::film_node_moles(schema, species, a.count, signed_kg_per_bubble);
    for (std::size_t s = 0; s < moles.size(); ++s)
        require(moles[s] == (s == species ? expected : 0.),
            "EQMOM grouped film observation disagrees with its physical allocation.");
}

std::size_t book_grouped_film(const EqmomThermalReplayConfig& config, const EqmomDissolvedFilmReceipt& film,
    std::span<const EqmomFrozenAllocationReceipt> allocations, std::span<const double> family, double number,
    StageMaterial& changes)
{
    using enum EqmomAllocationKind;
    const auto& schema = config.schema;
    const auto species = schema.catalog().index(film.species);
    require(film.includes_lower_outlet &&
                (schema.has_overlap() ||
                    schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum) &&
                schema.catalog().allows(film.species, SpeciesPhase::Dissolved),
        "Invalid EQMOM grouped film provenance.");
    for (std::size_t s = 0; s < family.size(); ++s)
        require((schema.mass_fractions()[s] > 0) == (s == species),
            "EQMOM grouped film exchange requires a pure transferred species.");
    const auto phase = phase_binding(config, EqmomPhaseExchange::Dissolved).phase_index;
    const double lower = schema.segments().front().lower_mass_kg;
    eqmom_source_detail::FilmMaterial material;
    Sum terminal_count, original_debit;
    for (std::size_t i = 0; i < allocations.size(); ++i)
    {
        const auto& allocation = allocations[i];
        require(allocation.kind != LowerOutlet, "EQMOM grouped lower outlet has no matching film allocation.");
        if (allocation.kind != Film)
            continue;
        const double donor = allocation.donor_mass_kg, product = allocation.product_mass_kg;
        require(positive(allocation.count) && positive(donor) && nonnegative(product),
            "Invalid EQMOM grouped film allocation.");
        validate_film_packet(schema, allocation, species, product - donor);
        // Hard cuts own the minimum and a stationary donor can lie on it.
        // Only an explicit paired terminal distinguishes those exits.
        const bool paired = product == lower && i + 1 < allocations.size() && allocations[i + 1].kind == LowerOutlet;
        if (paired || film_lower_exit(schema, donor, product))
        {
            require(++i < allocations.size(), "EQMOM grouped film allocation lacks a lower outlet.");
            const auto& terminal = allocations[i];
            require(terminal.kind == LowerOutlet && terminal.count == allocation.count &&
                        terminal.donor_mass_kg == product && terminal.donor_segment == allocation.donor_segment,
                "EQMOM grouped film and lower outlet do not have identical terminal geometry and count.");
            if (product > 0)
                validate_film_packet(schema, terminal, species, -product);
            else
                require(!terminal.counterpart && terminal.family_mole_change.empty(),
                    "EQMOM zero-mass grouped lower outlet must carry only its count.");
            material.add_lower_exit(allocation.count, donor);
            if (paired && !film_lower_exit(schema, donor, product))
                changes.outside_products[product] += allocation.count;
            terminal_count += terminal.count;
        }
        else
        {
            material.add(allocation.count, donor, product, lower, schema.has_overlap());
            if (!schema.owning_segment(product))
            {
                const double scaled = eqmom_source_detail::scaled_material(schema, allocation.count, donor);
                original_debit += schema.species_moles(scaled)[species];
            }
        }
    }
    const auto groups = material.groups(schema, species);
    require(*film.grouped_material == groups, "EQMOM grouped film receipt disagrees with its physical allocations.");
    Sum net;
    for (const auto& group : groups)
    {
        const double moles = group.family_moles;
        net += moles;
        if (moles < 0)
            original_debit += -moles;
    }
    if (film.exhausted_original_stock)
    {
        require(close(terminal_count.value(), number, moment_tolerance) && close(net.value(), -family[species]),
            "EQMOM grouped film and outlets do not account for the exhausted original stock.");
        net = {};
        net += -family[species];
    }
    else
    {
        Sum available;
        available += family[species];
        for (const double part : original_debit.components())
            available += -part;
        require(nonnegative(available.value()), "EQMOM grouped film overdraws the original family donor.");
    }
    changes.family[species].append(net);
    for (const double part : net.components())
        changes.phases[phase][species] += -part;
    if (net.value() > 0)
        changes.ordinary_withdrawals[phase][species].append(net);
    return species;
}

struct ExternalEnergy
{
    Sum value, tangent;

    void add(Energy contribution)
    {
        value += contribution.value;
        tangent += contribution.tangent;
    }
};

void validate_segment(
    const EqmomPopulationSchema& schema, std::optional<std::size_t> segment, double mass, bool original)
{
    require(segment && *segment < schema.segments().size() && positive(mass),
        "Invalid EQMOM frozen donor segment or mass.");
    if (original)
        require(schema.segment_supports_mass(*segment, mass), "EQMOM frozen donor mass is outside its segment.");
}

void validate_unused(double mass)
{
    require(nonnegative(mass) && !(mass > 0), "Unexpected EQMOM frozen allocation mass.");
}

double validate_allocation(
    const EqmomPopulationSchema& schema, const EqmomFrozenAllocationReceipt& a, StageMaterial& changes)
{
    using enum EqmomAllocationKind;
    require(positive(a.count), "EQMOM frozen allocation count must be positive and finite.");
    const auto single_parent = [&](bool original)
    {
        validate_segment(schema, a.donor_segment, a.donor_mass_kg, original);
        require(!a.second_donor_segment, "Unexpected second EQMOM frozen donor.");
        validate_unused(a.second_donor_mass_kg);
    };
    switch (a.kind)
    {
        case Birth:
            require(!a.donor_segment && !a.second_donor_segment && schema.owning_segment(a.product_mass_kg),
                "Invalid EQMOM frozen birth support or donor.");
            validate_unused(a.donor_mass_kg);
            validate_unused(a.second_donor_mass_kg);
            validate_unused(a.second_product_mass_kg);
            changes.created += a.count;
            return a.product_mass_kg;
        case Growth:
        case Film:
            // Growth legs carry the segment of the original trajectory, including after a previous crossing.
            single_parent(a.kind == Film);
            require(nonnegative(a.product_mass_kg), "Invalid EQMOM frozen resize product.");
            validate_unused(a.second_product_mass_kg);
            return a.product_mass_kg - a.donor_mass_kg;
        case Coalescence:
            validate_segment(schema, a.donor_segment, a.donor_mass_kg, true);
            validate_segment(schema, a.second_donor_segment, a.second_donor_mass_kg, true);
            validate_unused(a.second_product_mass_kg);
            require(positive(a.product_mass_kg) && close(a.donor_mass_kg + a.second_donor_mass_kg, a.product_mass_kg),
                "EQMOM frozen coalescence mass must balance.");
            changes.coalesced += a.count;
            break;
        case Breakup:
            single_parent(true);
            require(positive(a.product_mass_kg) && positive(a.second_product_mass_kg) &&
                        close(a.product_mass_kg + a.second_product_mass_kg, a.donor_mass_kg),
                "EQMOM frozen breakup mass must balance.");
            changes.broken += a.count;
            break;
        case Disappearance:
            single_parent(true);
            validate_unused(a.product_mass_kg);
            validate_unused(a.second_product_mass_kg);
            changes.removed += a.count;
            return -a.donor_mass_kg;
        case LowerOutlet:
        case UpperOutlet:
            require(a.donor_segment && *a.donor_segment < schema.segments().size() && !a.second_donor_segment &&
                        nonnegative(a.donor_mass_kg),
                "Invalid EQMOM terminal material anchor.");
            validate_unused(a.second_donor_mass_kg);
            validate_unused(a.product_mass_kg);
            validate_unused(a.second_product_mass_kg);
            if (a.kind == LowerOutlet)
                require(a.donor_mass_kg <= schema.segments().front().lower_mass_kg,
                    "EQMOM lower outlet anchor is above the family boundary.");
            else
                require(a.donor_mass_kg >= schema.segments().back().upper_mass_kg,
                    "EQMOM upper outlet anchor is below the family boundary.");
            changes.removed += a.count;
            changes.terminal_counts[a.donor_mass_kg] += a.count;
            return -a.donor_mass_kg;
        default:
            throw std::invalid_argument("Unknown EQMOM frozen allocation kind.");
    }
    require(!a.counterpart && a.family_mole_change.empty(), "EQMOM collisions and breakups preserve family material.");
    return 0;
}

void replay_allocation(const EqmomPopulationSchema& schema, const Anchor& anchor,
    const EqmomFrozenAllocationReceipt& allocation, std::size_t substep, std::size_t ordinal, StageMaterial& changes,
    ExternalEnergy& external, EqmomThermalReplayEvaluation& result, const EqmomDissolvedFilmReceipt* dissolved_film,
    std::optional<std::size_t> grouped_film_species, bool diagnostics)
{
    const auto& config = anchor.config;
    const double mass_change = validate_allocation(schema, allocation, changes);
    EqmomMaterialReplayReceipt receipt{
        substep, ordinal, allocation.kind, diagnostics ? allocation.counterpart : std::nullopt};
    std::optional<EqmomGasReplayPoint> material_donor;
    for (const double mass : {allocation.donor_mass_kg, allocation.second_donor_mass_kg})
        if (mass > 0)
        {
            // A hard-cut film can transfer a small negative mole packet even
            // when the rounded product and donor masses coincide.
            const GasPointContext context{ordinal, "donor", &allocation};
            if (diagnostics)
                receipt.donors.push_back(anchor.gas_point(mass, allocation.count, GasPointUse::Diagnostics, context));
            else if (allocation.counterpart && mass_change <= 0 && !material_donor)
                material_donor.emplace(anchor.gas_point(mass, allocation.count, GasPointUse::CarriedEnergy, context));
            else
                anchor.admit_gas_point(mass, allocation.count, context);
        }
    for (const double mass : {allocation.product_mass_kg, allocation.second_product_mass_kg})
        if (mass > 0)
        {
            const GasPointContext context{ordinal, "product", &allocation};
            if (diagnostics)
                receipt.products.push_back(anchor.gas_point(mass, allocation.count, GasPointUse::Diagnostics, context));
            else
                anchor.admit_gas_point(mass, allocation.count, context);
            if (!schema.owning_segment(mass) || (allocation.kind == EqmomAllocationKind::Film &&
                                                    film_lower_exit(schema, allocation.donor_mass_kg, mass)))
                changes.outside_products[mass] += allocation.count;
        }

    const auto& moles = allocation.family_mole_change;
    if (!allocation.counterpart)
    {
        require(moles.empty() && !(std::abs(mass_change) > 0), "EQMOM frozen material change must name a counterpart.");
        if (diagnostics)
            result.materials.push_back(std::move(receipt));
        return;
    }

    const auto* phase = std::get_if<EqmomPhaseExchange>(&*allocation.counterpart);
    const auto* reservoir = std::get_if<EqmomReservoirExchange>(&*allocation.counterpart);
    const EqmomThermalCounterpartBinding* bound_phase = phase ? &phase_binding(config, *phase) : nullptr;
    const EqmomThermalReservoirBinding* bound_reservoir = reservoir ? &reservoir_binding(config, *reservoir) : nullptr;
    const bool shared_film = dissolved_film && allocation.kind == EqmomAllocationKind::Film;
    // A conditional discrete film can share the dissolved donor while its
    // hard-cut terminal material goes to a separate compartment.
    const bool shared_outlet = dissolved_film && allocation.kind == EqmomAllocationKind::LowerOutlet &&
                               (dissolved_film->includes_lower_outlet || dissolved_film->exhausted_original_stock ||
                                   (phase && *phase == EqmomPhaseExchange::Dissolved));
    const bool grouped = grouped_film_species && (shared_film || shared_outlet);
    std::optional<FilmEnthalpyPacket> film_packet;
    double signed_mass = mass_change;
    if (grouped)
    {
        // Geometry supplies the energy even when the observational packet rounds to zero moles.
        const auto species = *grouped_film_species;
        film_packet =
            FilmEnthalpyPacket{species, allocation.count, mass_change, schema.catalog().species()[species].molarMass};
    }
    else
    {
        signed_mass = schema.scaled_mass_change(moles);
        const double expected = eqmom_source_detail::scaled_material(schema, allocation.count, mass_change);
        const double film_scale =
            allocation.kind == EqmomAllocationKind::Film
                ? eqmom_source_detail::scaled_material(schema, allocation.count, allocation.donor_mass_kg)
                : 0;
        require(close(signed_mass, expected, roundoff, film_scale),
            "EQMOM frozen species packet disagrees with its mass change.");
        require((mass_change > 0 && signed_mass > 0) || (mass_change < 0 && signed_mass < 0) ||
                    (allocation.kind == EqmomAllocationKind::Film && !(std::abs(mass_change) > 0)),
            "EQMOM frozen material packet sign disagrees with its allocation.");
        if (shared_film || shared_outlet)
        {
            require(phase && *phase == EqmomPhaseExchange::Dissolved,
                "EQMOM joint film exchange has a foreign counterpart.");
            const auto s = schema.catalog().index(dissolved_film->species);
            auto& net = shared_film ? changes.shared_film : changes.shared_lower_outlet;
            net += moles[s];
        }
        for (std::size_t s = 0; s < moles.size(); ++s)
        {
            changes.family[s] += moles[s];
            if (bound_phase)
            {
                require(!(std::abs(moles[s]) > 0) ||
                            schema.catalog().allows(schema.catalog().species()[s].id, species_phase(*phase)),
                    "EQMOM frozen packet species is excluded from its phase counterpart.");
                changes.phases[bound_phase->phase_index][s] += -moles[s];
                if (moles[s] > 0 && !(shared_film && schema.catalog().species()[s].id == dissolved_film->species))
                    changes.ordinary_withdrawals[bound_phase->phase_index][s] += moles[s];
            }
        }
    }
    if (diagnostics)
        receipt.family_mole_change = moles;

    const auto* gas_donor = material_donor ? &*material_donor : nullptr;
    if (!receipt.donors.empty())
        gas_donor = &receipt.donors.front();
    Energy transfer{0, 0};
    if (signed_mass < 0)
    {
        require(gas_donor, "EQMOM frozen material loss has no gas donor anchor.");
        const auto& donor = *gas_donor;
        transfer = film_packet ? carried_energy(*film_packet, donor.molar_enthalpy, donor.enthalpy_pressure_tangent)
                               : carried_energy(moles, donor.molar_enthalpy, donor.enthalpy_pressure_tangent);
    }
    else if (signed_mass > 0)
    {
        const double temperature = anchor.cell.temperature_K;
        const double temperature_tangent = anchor.cell.dtemperature_dp_l;
        if (bound_phase)
        {
            require(bound_phase->enthalpy, "EQMOM ordinary material donor requires a partial-molar enthalpy law.");
            const int rounding = diagnostics ? -1 : detail::floating_point_mode();
            if (rounding < 0 || rounding != changes.donor_rounding || bound_phase != changes.last_donor)
            {
                const auto& donor = anchor.cell.phases.at(bound_phase->phase_index);
                const auto composition = ordinary_composition(schema.catalog(), donor.moles);
                changes.enthalpy =
                    ordinary_enthalpy(config, *donor.thermodynamics, *bound_phase->enthalpy, composition.fractions,
                        composition.molar_mass, temperature, anchor.pressure, temperature_tangent, &anchor.rounding);
                changes.last_donor = bound_phase;
                changes.donor_rounding = rounding >= 0 && rounding == detail::floating_point_mode() ? rounding : -1;
            }
            const auto& h = changes.enthalpy;
            transfer = film_packet ? carried_energy(*film_packet, h.value, h.tangent)
                                   : carried_energy(moles, h.value, h.tangent);
        }
        else
        {
            require(bound_reservoir && bound_reservoir->donor_eos && bound_reservoir->donor_enthalpy,
                "EQMOM external material donor requires complete thermodynamic binding.");
            const auto& donor = *bound_reservoir;
            for (std::size_t s = 0; s < moles.size(); ++s)
                require(!(moles[s] > 0) || donor.donor_mole_fractions[s] > 0,
                    "EQMOM frozen reservoir packet asks for species absent from the external donor.");
            const auto h = ordinary_enthalpy(config, *donor.donor_eos, *donor.donor_enthalpy,
                donor.donor_mole_fractions, molar_mass(schema.catalog(), donor.donor_mole_fractions),
                donor.donor_temperature_K.value_or(temperature), anchor.pressure,
                donor.donor_temperature_K ? 0 : temperature_tangent, &anchor.rounding);
            transfer = carried_energy(moles, h.value, h.tangent);
        }
    }
    receipt.family_energy_J = transfer.value;
    receipt.family_energy_pressure_tangent = transfer.tangent;
    receipt.counterpart_energy_J = -transfer.value;
    receipt.counterpart_energy_pressure_tangent = -transfer.tangent;
    if (bound_reservoir)
        external.add(transfer);

    if (allocation.kind == EqmomAllocationKind::Disappearance || allocation.kind == EqmomAllocationKind::LowerOutlet)
    {
        require(gas_donor, "EQMOM frozen disappearance has no gas donor anchor.");
        const auto& donor = gas_donor->node;
        const auto& family = anchor.cell.family;
        const double t_prime = anchor.cell.dtemperature_dp_l;
        const double area_prime = std::fma(donor.darea_dT, t_prime, donor.darea_dp_l);
        // At a terminal of a constructive trajectory the donor mass is the
        // surviving terminal mass. The prior legs already carry their own enthalpy.
        const double factor = (-2.0 / 3.0) * donor.count;
        const double sigma = family.surface_tension_N_per_m;
        const double sigma_prime = family.d_surface_tension_dT_N_per_m_K * t_prime;
        const double gamma = factor * (sigma * donor.area_m2);
        const double gamma_prime = factor * std::fma(sigma, area_prime, sigma_prime * donor.area_m2);
        require(std::isfinite(gamma) && std::isfinite(gamma_prime), "Nonfinite EQMOM disappearance redistribution.");
        if (diagnostics)
            result.disappearances.push_back(
                {substep, ordinal, *allocation.counterpart, donor.mass_kg, donor.count, gamma, gamma_prime});
        if (bound_reservoir)
            external.add({-gamma, -gamma_prime});
    }
    if (diagnostics)
        result.materials.push_back(std::move(receipt));
}

void replay_routed_crossings(const EqmomPopulationSchema& schema, const Anchor& anchor,
    std::span<const EqmomInterfaceReceipt> crossings, std::span<const EqmomFrozenAllocationReceipt> allocations,
    std::size_t substep, EqmomThermalReplayEvaluation& result, bool diagnostics)
{
    struct Traffic
    {
        std::array<eqmom_join_detail::TransferSum, 2> count, kg;
        eqmom_join_detail::TransferSum net_count, net_kg;
    };
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    std::vector<Traffic> traffic(crossings.size());
    for (std::size_t ordinal = 0; ordinal < allocations.size(); ++ordinal)
    {
        const auto& route = allocations[ordinal];
        if (route.kind != EqmomAllocationKind::FilmDestination)
            continue;
        const auto final = eqmom_join_detail::film_recipient(schema, route);
        const auto donor = *route.donor_segment;
        if (final == donor)
            continue;
        const bool forward = final > donor;
        for (std::size_t i = std::min(final, donor); i < std::max(final, donor); ++i)
        {
            const auto direction = forward ? 0 : 1;
            const double signed_count = forward ? route.count : -route.count;
            const double mass = overlap.crossing_mass_kg(i, route.donor_mass_kg, route.product_mass_kg);
            auto& join = traffic[i];
            join.count[direction].add({route.count});
            join.kg[direction].add({route.count, mass});
            join.net_count.add({signed_count});
            join.net_kg.add({signed_count, mass});
            const GasPointContext context{ordinal, "crossing", &route};
            if (diagnostics)
                result.interfaces.push_back({substep, i + 1, forward ? route.count : 0., forward ? 0. : route.count,
                    anchor.gas_point(mass, route.count, GasPointUse::Diagnostics, context)});
            else
                anchor.admit_gas_point(mass, route.count, context);
        }
    }
    for (std::size_t i = 0; i < traffic.size(); ++i)
    {
        const auto& join = traffic[i];
        const auto& c = crossings[i];
        const double forward_count = join.count[0].value(), backward_count = join.count[1].value();
        const double forward_kg = join.kg[0].value(), backward_kg = join.kg[1].value();
        const double gross_count = std::max(forward_count, backward_count);
        const double gross_scaled_mass =
            std::min(std::numeric_limits<double>::max(), std::max(forward_kg, backward_kg) / schema.mass_scale_kg());
        require(
            c.right_segment == i + 1 && c.boundary_mass_kg == 0 && nonnegative(c.forward_count) &&
                nonnegative(c.backward_count) && close(c.forward_count, forward_count) &&
                close(c.backward_count, backward_count) &&
                close(c.net_count, join.net_count.value(), roundoff, gross_count) && c.left_incidence.size() == 1 &&
                c.right_incidence.size() == 1 && nonnegative(c.left_incidence.front()) &&
                nonnegative(c.right_incidence.front()) && close(c.left_incidence.front(), forward_kg) &&
                close(c.right_incidence.front(), backward_kg) && c.scaled_moments[0] == c.net_count &&
                close(
                    c.scaled_moments[1], join.net_kg.value(1., schema.mass_scale_kg()), roundoff, gross_scaled_mass) &&
                std::ranges::all_of(std::span{c.scaled_moments}.subspan(2), [](double value) { return value == 0; }),
            "EQMOM frozen join traffic disagrees with its routed film allocations.");
    }
}

void replay_crossings(const EqmomPopulationSchema& schema, const Anchor& anchor,
    std::span<const EqmomInterfaceReceipt> crossings, std::span<const EqmomFrozenAllocationReceipt> allocations,
    std::size_t substep, EqmomThermalReplayEvaluation& result, bool diagnostics)
{
    require(crossings.size() == schema.segments().size() - 1, "EQMOM frozen interface layout differs.");
    if (schema.has_overlap())
    {
        replay_routed_crossings(schema, anchor, crossings, allocations, substep, result, diagnostics);
        return;
    }
    for (std::size_t i = 0; i < crossings.size(); ++i)
    {
        const auto right = i + 1;
        const auto& c = crossings[i];
        const double mass = schema.segments()[right].lower_mass_kg;
        const double gross_scale = std::max(c.forward_count, c.backward_count);
        require(c.right_segment == right && c.boundary_mass_kg == mass && nonnegative(c.forward_count) &&
                    nonnegative(c.backward_count) &&
                    close(c.net_count, c.forward_count - c.backward_count, roundoff, gross_scale) &&
                    c.left_incidence.size() == schema.moment_width(i) &&
                    c.right_incidence.size() == schema.moment_width(right),
            "Invalid EQMOM frozen crossing count or interface identity.");
        double expected = c.net_count;
        for (const double supplied : c.scaled_moments)
        {
            require(close(supplied, expected), "EQMOM frozen crossing physical moments do not match its incidence.");
            expected *= mass / schema.mass_scale_kg();
        }
        for (std::size_t k = 0; k < c.left_incidence.size(); ++k)
            require(close(c.left_incidence[k], -c.net_count), "Invalid left EQMOM crossing incidence.");
        for (std::size_t k = 0; k < c.right_incidence.size(); ++k)
            require(close(c.right_incidence[k], k ? 0 : c.net_count), "Invalid right EQMOM crossing incidence.");

        require(eqmom_source_detail::crossing_mass_balances(schema, c),
            "EQMOM frozen interface incidences do not cancel in physical kg.");
        if (gross_scale > 0)
        {
            // Both incidences share this exact physical mass, composition,
            // capillary branch and caloric provider. One solve is the common
            // thermodynamic value for both sides, hence the paired residual is zero.
            const GasPointContext context{i, "crossing"};
            if (diagnostics)
                result.interfaces.push_back({substep, right, c.forward_count, c.backward_count,
                    anchor.gas_point(mass, gross_scale, GasPointUse::Diagnostics, context)});
            else
                anchor.admit_gas_point(mass, gross_scale, context);
        }
    }
}

double count_of(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments)
{
    require(moments.moments.size() == schema.total_moment_width() && std::ranges::all_of(moments.moments, nonnegative),
        "Invalid EQMOM frozen moment block.");
    Sum count;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        count += moments.segment(schema, r)[0];
    require(nonnegative(count.value()), "Unrepresentable EQMOM frozen count.");
    return count.value();
}

bool identical_sample(const EqmomSecondaryPoint& a, const EqmomSecondaryPoint& b)
{
    return a.segment_index == b.segment_index && a.primary_component_index == b.primary_component_index &&
           a.physical_mass_kg == b.physical_mass_kg && a.local_coordinate == b.local_coordinate &&
           a.weight == b.weight && a.is_dirac == b.is_dirac;
}

EqmomQuadratureRule successor_predecessor_rule(
    const EqmomPopulationSchema& schema, std::span<const EqmomSecondaryPoint> samples)
{
    require(samples.size() <= schema.max_quadrature_points(), "EQMOM frozen sample count exceeds schema capacity.");
    EqmomQuadratureRule rule;
    rule.points.assign(samples.begin(), samples.end());
    rule.relative_moment_errors.resize(schema.segments().size());
    std::size_t offset = 0;
    rule.segment_offsets.push_back(offset);
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        while (offset < samples.size() && samples[offset].segment_index == r)
            ++offset;
        rule.segment_offsets.push_back(offset);
    }
    require(offset == samples.size(), "EQMOM frozen points must be in segment order.");
    return rule;
}

void validate_record(const EqmomPopulationSchema& schema, const EqmomSubstepReplayRecord& record,
    const EqmomSubstepReplayRecord* previous, const EqmomExpandedMoments& expected, bool final)
{
    const double end = record.start_time_s + record.duration_s;
    require(record.family_fingerprint == schema.fingerprint() && std::isfinite(record.start_time_s) &&
                positive(record.duration_s) && std::isfinite(end) && end > record.start_time_s,
        "Invalid EQMOM frozen substep provenance.");
    eqmom_join_detail::validate_chronology(record, previous, final);
    match_stocks(expected.moments, record.predecessor_moments.moments,
        "EQMOM frozen predecessor differs from the chronological material state.");
    const auto& before = record.predecessor_moments.moments;
    const auto& successor = record.successor_moments.moments;
    const auto& after = record.beta_reduction ? record.beta_reduction->physical_successor.moments : successor;
    const auto& change = record.signed_moment_change.moments;
    require(after.size() == schema.total_moment_width() && before.size() == after.size() &&
                change.size() == after.size() && successor.size() == after.size() &&
                std::ranges::all_of(after, nonnegative) && std::ranges::all_of(successor, nonnegative),
        "Invalid EQMOM frozen successor layout.");
    for (std::size_t i = 0; i < after.size(); ++i)
    {
        Sum reconstructed;
        reconstructed += before[i];
        reconstructed += change[i];
        require(close(after[i], reconstructed.value(), moment_tolerance, before[i]),
            "EQMOM frozen signed moment change does not recover the successor.");
    }
}

void validate_mapped_allocations(const EqmomPopulationSchema& schema, const EqmomSubstepReplayRecord& record,
    std::span<const EqmomFrozenAllocationReceipt> allocations)
{
    using enum EqmomAllocationKind;
    std::vector<Sum> delta(schema.total_moment_width()), magnitudes(delta.size());
    std::optional<eqmom_source_detail::EqmomOverlap> routing;
    if (schema.has_overlap())
        routing.emplace(schema);
    struct CoordinateEntry
    {
        std::uint64_t mass_bits = 0;
        std::size_t segment = std::numeric_limits<std::size_t>::max();
        double local = 0.;
    };
    std::optional<std::array<CoordinateEntry, 64>> coordinates;
    if (record.coalescence_count > 0. || record.breakup_count > 0.)
        coordinates.emplace();
    const auto local_coordinate = [&](const EqmomSegmentCoordinate& coordinate, std::size_t segment, double kg)
    {
        if (!coordinates || !coordinate.cubic())
            return coordinate.physical_mass_kg_to_local(kg);
        // A collision donor occurs once per active partner. This validation invokes
        // no providers, so the same exact mass and segment reuse the certified mapping.
        const auto bits = std::bit_cast<std::uint64_t>(kg);
        auto hash = (bits ^ (bits >> 33)) * 0xff51afd7ed558ccdULL;
        hash ^= hash >> 33;
        auto& entry = (*coordinates)[(hash ^ segment) % coordinates->size()];
        if (entry.mass_bits != bits || entry.segment != segment)
            entry = {bits, segment, coordinate.physical_mass_kg_to_local(kg)};
        return entry.local;
    };
    const auto apply = [&](std::optional<std::size_t> owner, double kg, double count)
    {
        if (owner)
        {
            const auto coordinate = routing ? routing->coordinate(*owner) : EqmomSegmentCoordinate{schema, *owner};
            const double x = local_coordinate(coordinate, *owner, kg);
            if (coordinate.cubic_beta1())
            {
                const auto packet = coordinate.native_packet(x, count);
                for (std::size_t k = 0; k < schema.moment_width(*owner); ++k)
                {
                    const auto i = schema.moment_offset(*owner) + k;
                    require(std::isfinite(packet[k]), "Unrepresentable native EQMOM replay packet.");
                    delta[i] += packet[k];
                    magnitudes[i] += std::abs(packet[k]);
                }
                return;
            }
            auto term = eqmom_coordinate_detail::ScaledMass::product({count});
            for (std::size_t k = 0; k < schema.moment_width(*owner); ++k)
            {
                const auto i = schema.moment_offset(*owner) + k;
                const double amount = term.in_units(0);
                require(std::isfinite(amount), "Unrepresentable coordinate-aware EQMOM replay moment product.");
                term.append_to(delta[i], 0);
                magnitudes[i] += std::abs(amount);
                term = term.times(x);
            }
        }
    };
    if (routing)
    {
        if (record.dissolved_film && !record.dissolved_film->retention.empty())
        {
            require(record.dissolved_film->retention.size() == schema.segments().size(),
                "Invalid EQMOM frozen film retention layout.");
            routing->retention = record.dissolved_film->retention;
        }
        using FilmBranch = std::tuple<std::size_t, std::optional<std::size_t>, double, double, double>;
        std::vector<FilmBranch> expected_film, recorded_film;
        using Terminal = std::tuple<EqmomAllocationKind, std::size_t, double>;
        std::map<Terminal, std::array<Sum, 2>> terminals;
        std::map<double, std::array<Sum, 2>> products;
        const auto last = schema.segments().size() - 1;
        for (std::size_t i = 0; i < allocations.size(); ++i)
        {
            const auto& a = allocations[i];
            const auto expect_product = [&](double kg)
            {
                if (schema.owning_segment(kg))
                    products[kg][0] += a.count;
                else
                {
                    const auto kind = kg < schema.segments().front().lower_mass_kg ? LowerOutlet : UpperOutlet;
                    terminals[{kind, *a.donor_segment, kg}][0] += a.count;
                }
            };
            switch (a.kind)
            {
                case Film: {
                    const auto donor = *a.donor_segment;
                    if (a.product_mass_kg == a.donor_mass_kg)
                    {
                        if (a.product_mass_kg == schema.segments().front().lower_mass_kg &&
                            i + 1 < allocations.size() && allocations[i + 1].kind == LowerOutlet)
                        {
                            apply(donor, a.donor_mass_kg, -a.count);
                            terminals[{LowerOutlet, donor, a.product_mass_kg}][0] += a.count;
                        }
                        break;
                    }
                    apply(donor, a.donor_mass_kg, -a.count);
                    const auto route = routing->route(donor, a.donor_mass_kg, a.product_mass_kg, a.count);
                    if (route.outlet == eqmom_source_detail::OverlapOutlet::None)
                    {
                        route.for_each([&](std::size_t final, double count)
                            { expected_film.emplace_back(donor, final, a.donor_mass_kg, a.product_mass_kg, count); });
                    }
                    else
                    {
                        const bool upper = route.outlet == eqmom_source_detail::OverlapOutlet::Upper;
                        terminals[{upper ? UpperOutlet : LowerOutlet, donor, a.product_mass_kg}][0] += a.count;
                        if (upper && donor < last)
                            expected_film.emplace_back(
                                donor, std::nullopt, a.donor_mass_kg, a.product_mass_kg, a.count);
                    }
                    break;
                }
                case FilmDestination:
                    (void) eqmom_join_detail::film_recipient(schema, a);
                    recorded_film.emplace_back(
                        *a.donor_segment, a.second_donor_segment, a.donor_mass_kg, a.product_mass_kg, a.count);
                    apply(a.second_donor_segment, a.product_mass_kg, a.count);
                    break;
                case ProductDestination:
                    require(!a.donor_segment && a.second_donor_segment && !a.counterpart &&
                                a.family_mole_change.empty() && positive(a.count) &&
                                schema.segment_supports_mass(*a.second_donor_segment, a.product_mass_kg),
                        "Invalid EQMOM frozen product destination.");
                    validate_unused(a.donor_mass_kg);
                    validate_unused(a.second_donor_mass_kg);
                    validate_unused(a.second_product_mass_kg);
                    products[a.product_mass_kg][1] += a.count;
                    apply(a.second_donor_segment, a.product_mass_kg, a.count);
                    break;
                case Birth:
                    products[a.product_mass_kg][0] += a.count;
                    break;
                case Coalescence:
                    apply(a.donor_segment, a.donor_mass_kg, -a.count);
                    apply(a.second_donor_segment, a.second_donor_mass_kg, -a.count);
                    expect_product(a.product_mass_kg);
                    break;
                case Breakup:
                    apply(a.donor_segment, a.donor_mass_kg, -a.count);
                    expect_product(a.product_mass_kg);
                    expect_product(a.second_product_mass_kg);
                    break;
                case Disappearance:
                    apply(a.donor_segment, a.donor_mass_kg, -a.count);
                    break;
                case LowerOutlet:
                case UpperOutlet:
                    terminals[{a.kind, *a.donor_segment, a.donor_mass_kg}][1] += a.count;
                    break;
                case Growth:
                    throw std::invalid_argument("EQMOM growth characteristics require hard cuts.");
            }
        }
        std::ranges::sort(expected_film);
        std::ranges::sort(recorded_film);
        require(expected_film == recorded_film, "EQMOM frozen film destinations disagree with the displacement rule.");
        for (const auto& [mass, count] : products)
            require(close(count[0].value(), count[1].value()), "EQMOM product destinations do not recover count.");
        for (const auto& [terminal, count] : terminals)
            require(close(count[0].value(), count[1].value()), "EQMOM terminal destinations do not recover count.");
    }
    else
    {
        const auto apply_owned = [&](double kg, double count) { apply(schema.owning_segment(kg), kg, count); };
        for (const auto& a : allocations)
        {
            // An owned lower endpoint enters the resize ledger before its outlet debit.
            apply_owned(a.donor_mass_kg, -a.count);
            apply_owned(a.second_donor_mass_kg, -a.count);
            apply_owned(a.product_mass_kg, a.count);
            apply_owned(a.second_product_mass_kg, a.count);
        }
    }
    for (std::size_t k = 0; k < delta.size(); ++k)
        require(
            close(delta[k].value(), record.signed_moment_change.moments[k], moment_tolerance, magnitudes[k].value()),
            "EQMOM frozen physical allocations do not reproduce the signed local moment ledger.");
}

void update_stocks(std::vector<double>& family, std::vector<PhaseThermalState>& phases, const StageMaterial& changes)
{
    const auto apply = [](double before, const Sum& delta)
    {
        Sum total;
        total += before;
        total.append(delta);
        require(nonnegative(total.value()), "EQMOM frozen material endpoint exceeds its available stock.");
        return total.value();
    };
    for (std::size_t s = 0; s < family.size(); ++s)
    {
        family[s] = apply(family[s], changes.family[s]);
        for (std::size_t r = 0; r < phases.size(); ++r)
        {
            auto& moles = phases[r].moles[s];
            Sum available;
            available += moles;
            for (const double part : changes.ordinary_withdrawals[r][s].components())
                available += -part;
            require(nonnegative(available.value()), "EQMOM frozen material overdraws an ordinary phase donor.");
            moles = apply(moles, changes.phases[r][s]);
        }
    }
}

EqmomCapillaryEquilibriumState equilibrium(const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input,
    const EqmomFrozenThermalStock& stock, std::span<const PhaseThermalState> phases, const ExternalEnergy& external,
    double pressure, std::optional<double> seed, std::span<const EqmomEquilibriumPhaseClosure> other_phase_closures,
    int* rounding = nullptr, int canonical_rule_rounding = -1)
{
    EqmomCapillaryEquilibriumInput trial{config.schema, stock.number, stock.species_moles, stock.moments, stock.rule,
        config.gas, config.surface_tension, phases, input.advected_energy_J, input.work_volume_m3};
    trial.source = [&](double t, double p)
    {
        auto source = input.source ? input.source(t, p) : EqmomEnergySource{};
        Sum energy = external.value, tangent = external.tangent;
        energy += source.energy_J;
        tangent += source.denergy_dp_l;
        source.energy_J = energy.value();
        // Earlier anchors have already been recovered at this p. Their source
        // derivatives are total in p and carry no partial in the current T.
        source.denergy_dp_l = tangent.value();
        return source;
    };
    trial.branch = config.branch;
    trial.domain = config.domain;
    trial.basis = config.basis;
    trial.temperature_bracket_K = config.temperature_bracket_K;
    trial.temperature_seed_K = seed;
    return eqmom_thermal_detail::solve_eqmom_capillary_equilibrium(
        trial, pressure, {other_phase_closures, true, canonical_rule_rounding}, rounding);
}
} // namespace

void eqmom_thermal_detail::compact_native_replay(
    const EqmomPopulationSchema& schema, std::shared_ptr<const EqmomSubstepReplayRecord>& handle, ReplayWindow& window)
{
    using enum EqmomAllocationKind;
    const auto& record = *handle;
    const bool film = record.stage == EqmomReplayStage::FilmAndBirths;
    if (record.stage == EqmomReplayStage::Unsplit || record.allocations.empty() ||
        (film && (!schema.has_overlap() || !record.dissolved_film || !record.dissolved_film->grouped_material)))
        return;
    const auto raw = std::span(record.allocations);
    const auto end = std::ranges::find(raw, Birth, &EqmomFrozenAllocationReceipt::kind);
    const auto prefix = raw.first(end - raw.begin());
    if (prefix.empty() || std::ranges::find(prefix, UpperOutlet, &EqmomFrozenAllocationReceipt::kind) != prefix.end())
        return;
    NativeReplay tape;
    const auto tail = raw.size() - prefix.size();
    const auto size = std::ranges::count_if(
        prefix, [](const auto& a) { return a.kind == Coalescence || a.kind == Breakup || a.kind == Film; });
    if (film)
        tape.film.reserve(size);
    else
    {
        if (size > std::numeric_limits<std::uint32_t>::max() / 2)
            return;
        tape.pairs.reserve(size);
        tape.counts.reserve(size);
    }
    std::map<std::pair<double, std::size_t>, std::uint32_t> indices;
    const auto node = [&](double kg, std::size_t segment)
    {
        const auto [it, inserted] = indices.try_emplace({kg, segment}, static_cast<std::uint32_t>(tape.nodes.size()));
        if (inserted)
            tape.nodes.push_back({kg, segment});
        return it->second;
    };
    // Keep uptake, shrinkage and lower exits separate for external gross
    // observers. The solver already booked each original packet in order.
    std::array<Sum, 3> counts, exchanges;
    const auto species = film ? schema.catalog().index(record.dissolved_film->species) : 0;
    for (const auto& a : prefix)
    {
        if (a.kind == Coalescence || a.kind == Breakup)
        {
            tape.pairs.push_back({node(a.donor_mass_kg, a.donor_segment.value()),
                a.kind == Coalescence ? node(a.second_donor_mass_kg, a.second_donor_segment.value())
                                      : node(a.product_mass_kg, NativeReplay::daughter)});
            tape.counts.push_back(a.count);
        }
        if (a.kind == Film)
            tape.film.push_back({a.count, a.donor_mass_kg, a.product_mass_kg, a.donor_segment.value()});
        if (film && (a.kind == Film || a.kind == LowerOutlet))
        {
            const auto dn = a.family_mole_change.empty() ? 0. : a.family_mole_change.at(species);
            const auto slot = a.kind == LowerOutlet ? 2 : a.product_mass_kg < a.donor_mass_kg;
            counts[slot] += a.count;
            exchanges[slot] += dn;
        }
    }
    // Verify the exact ordered expansion, including label splits and
    // unrounded daughter complements, before releasing any raw packet.
    auto expected = prefix.begin();
    tape.expand(schema, record,
        [&](const EqmomFrozenAllocationReceipt& a)
        {
            require(expected != prefix.end() && same_packet(*expected, a), "EQMOM native replay allocation mismatch.");
            ++expected;
        });
    require(expected == prefix.end(), "EQMOM native replay lost an allocation.");
    // Mapped moments and destination marginals depend only on frozen
    // geometry. Certify once while the full ordered stage is available.
    validate_mapped_allocations(schema, record, record.allocations);
    // Copy only the header, moments and thermal anchors. Copying the raw
    // allocations here would transiently duplicate the largest stage.
    auto compact = std::make_unique<EqmomSubstepReplayRecord>(EqmomSubstepReplayRecord{record.family_fingerprint,
        record.step_id, record.substep_id, record.start_time_s, record.duration_s, record.coalescence_count,
        record.breakup_count, record.donor_panels, record.donor_evaluations, record.predecessor_samples, {},
        record.predecessor_moments, record.successor_moments, record.signed_moment_change, record.crossings,
        record.dissolved_film, record.beta_reduction, record.stage});
    std::vector<EqmomFrozenAllocationReceipt> summary;
    for (std::size_t i = 0; i < counts.size(); ++i)
    {
        if (counts[i].value() == 0.)
            continue;
        EqmomFrozenAllocationReceipt a{i == 2 ? LowerOutlet : Film, counts[i].value()};
        a.counterpart = EqmomPhaseExchange::Dissolved;
        a.family_mole_change.resize(schema.catalog().species().size());
        a.family_mole_change[species] = exchanges[i].value();
        summary.push_back(std::move(a));
    }
    summary.insert(summary.end(), end, raw.end());
    compact->allocations = std::move(summary);
    tape.store(window);
    eqmom_join_detail::NativeReplayOwner owner{compact.get(),
        [data = std::make_shared<const NativeReplay>(std::move(tape))](const EqmomPopulationSchema& family,
            const EqmomSubstepReplayRecord& stage, const eqmom_join_detail::NativeReplayOwner::Visitor& emit,
            bool collisions_only)
        {
            if (collisions_only)
                data->collisions(emit);
            else
                data->expand(family, stage, emit);
        },
        tail};
    handle = {compact.release(), std::move(owner)};
}

EqmomThermalReplayEvaluation eqmom_thermal_detail::evaluate_eqmom_thermal_replay(const EqmomThermalReplayConfig& config,
    const EqmomCellThermalInput& input, double carrier_pressure_pa, ReplayControls controls, int* final_rounding)
{
    validate_config(config, input);
    const auto& schema = config.schema;
    require(positive(carrier_pressure_pa) &&
                close(input.predecessor.number, count_of(schema, input.predecessor.moments)) &&
                close(input.successor.number, count_of(schema, input.successor.moments)),
        "EQMOM thermal boundary stocks disagree with their frozen moments or carrier pressure.");
    (void) schema.scaled_mass(input.predecessor.species_moles);
    (void) schema.scaled_mass(input.successor.species_moles);
    auto fractions = gas_mole_fractions(schema);
    EqmomThermalReplayEvaluation result;
    ExternalEnergy external;
    std::vector<double> family(input.predecessor.species_moles.begin(), input.predecessor.species_moles.end());
    // Replay takes the other phases' native material stocks. Their energy is
    // recovered at each anchor from the explicit common cell energy and work.
    std::vector<PhaseThermalState> phases;
    phases.reserve(input.other_phases.size());
    for (const auto& phase : input.other_phases)
        phases.push_back({phase.thermodynamics, phase.moles});
    const auto* moments = &input.predecessor.moments;
    const EqmomSubstepReplayRecord* previous = nullptr;
    double number = input.predecessor.number;
    std::optional<double> seed = controls.temperature_seed_K;
    std::vector<EqmomFrozenAllocationReceipt> expanded_allocations;
    for (std::size_t j = 0; j < input.substeps.size(); ++j)
    {
        require(static_cast<bool>(input.substeps[j]), "Missing EQMOM frozen substep.");
        const auto& record = *input.substeps[j];
        validate_record(schema, record, previous, *moments, j + 1 == input.substeps.size());

        EqmomQuadratureRule intermediate_rule;
        const EqmomQuadratureRule* rule = &input.predecessor.rule;
        if (j == 0)
            require(std::ranges::equal(rule->points, record.predecessor_samples, identical_sample),
                "EQMOM replay must use the frozen predecessor samples in their original order.");
        else
        {
            intermediate_rule = successor_predecessor_rule(schema, record.predecessor_samples);
            rule = &intermediate_rule;
        }
        const EqmomFrozenThermalStock stock{number, family, record.predecessor_moments, *rule};
        const auto state = equilibrium(
            config, input, stock, phases, external, carrier_pressure_pa, seed, controls.other_phase_closures);
        seed = state.temperature_K;
        result.anchors.push_back({record.step_id, record.substep_id, state.temperature_K, state.dtemperature_dp_l,
            state.total_volume_m3, state.total_internal_energy_J});
        const Anchor anchor{config, state, fractions, carrier_pressure_pa, record, j};
        auto allocations = std::span<const EqmomFrozenAllocationReceipt>(record.allocations);
        const auto* tape = eqmom_join_detail::native_replay(input.substeps[j]);
        const bool stream_collisions =
            tape && record.stage != EqmomReplayStage::FilmAndBirths && !controls.retain_diagnostics;
        if (tape && !stream_collisions)
        {
            // Expand in the current rounding mode before any allocation
            // callbacks. Reuse the entries and their mole vectors between stages.
            std::size_t used = 0;
            const auto append = [&](const EqmomFrozenAllocationReceipt& a)
            {
                if (used == expanded_allocations.size())
                    expanded_allocations.push_back(a);
                else
                    expanded_allocations[used] = a;
                ++used;
            };
            tape->visit(schema, record, append, false);
            for (const auto& a : allocations.last(tape->tail))
                append(a);
            allocations = std::span(expanded_allocations).first(used);
        }
        const auto* dissolved_film = record.dissolved_film ? &*record.dissolved_film : nullptr;
        StageMaterial changes(family.size(), phases.size());
        std::optional<std::size_t> grouped_film_species;
        if (dissolved_film && dissolved_film->grouped_material)
            grouped_film_species = book_grouped_film(config, *dissolved_film, allocations, family, number, changes);
        for (std::size_t i = 0; i < allocations.size(); ++i)
        {
            const auto& allocation = allocations[i];
            if (schema.has_overlap() && (allocation.kind == EqmomAllocationKind::FilmDestination ||
                                            allocation.kind == EqmomAllocationKind::ProductDestination))
                continue;
            require(number > 0 || allocation.kind == EqmomAllocationKind::Birth,
                "An empty EQMOM predecessor has no original material allocation.");
            replay_allocation(schema, anchor, allocation, j, i, changes, external, result, dissolved_film,
                grouped_film_species, controls.retain_diagnostics);
        }
        if (stream_collisions)
        {
            require(number > 0, "An empty EQMOM predecessor has no original material allocation.");
            std::size_t ordinal = 0;
            tape->visit(
                schema, record, [&](const auto& a)
                { replay_allocation(schema, anchor, a, j, ordinal++, changes, external, result, nullptr, {}, false); },
                true);
        }
        if (!tape || controls.retain_diagnostics)
            validate_mapped_allocations(schema, record, allocations);
        replay_crossings(schema, anchor, record.crossings, allocations, j, result, controls.retain_diagnostics);
        for (const auto& [mass, count] : changes.outside_products)
        {
            const auto terminal = changes.terminal_counts.find(mass);
            require(terminal != changes.terminal_counts.end() && close(count.value(), terminal->second.value()),
                "EQMOM frozen product outside family support has no matching terminal allocation.");
        }
        require(close(changes.coalesced.value(), record.coalescence_count) &&
                    close(changes.broken.value(), record.breakup_count),
            "EQMOM frozen collision or breakup count differs from its allocation ledger.");
        const double next_number = count_of(schema, record.successor_moments);
        Sum balance;
        balance += number;
        balance.append(changes.created);
        balance.append(changes.broken);
        for (const auto* loss : {&changes.coalesced, &changes.removed})
            for (const double part : loss->components())
                balance += -part;
        require(close(next_number, balance.value(), moment_tolerance, std::max(number, changes.created.value())),
            "EQMOM frozen allocation count does not recover the successor.");
        if (const auto& film = record.dissolved_film; film && !grouped_film_species)
        {
            const auto s = schema.catalog().index(film->species);
            const auto phase = phase_binding(config, EqmomPhaseExchange::Dissolved).phase_index;
            Sum joint_exchange = changes.shared_film;
            if (film->includes_lower_outlet)
                joint_exchange.append(changes.shared_lower_outlet);
            if (joint_exchange.value() > 0)
                changes.ordinary_withdrawals[phase][s].append(joint_exchange);
            if (film->exhausted_original_stock)
            {
                Sum sampled = changes.shared_film;
                sampled.append(changes.shared_lower_outlet);
                require(close(changes.removed.value(), number, moment_tolerance) && close(sampled.value(), -family[s]),
                    "EQMOM frozen film and outlets do not account for the exhausted original stock.");
                Sum correction;
                correction += -family[s];
                for (const auto part : sampled.components())
                    correction += -part;
                changes.family[s].append(correction);
                for (const auto part : correction.components())
                    changes.phases[phase][s] += -part;
            }
        }
        update_stocks(family, phases, changes);
        if (const auto& reduction = record.beta_reduction)
        {
            match_stocks(reduction->species_moles, family, "EQMOM Beta reduction has foreign native stocks.");
            auto expanded = reduction->physical_successor;
            const auto inversion = invert_eqmom_moments(schema, expanded);
            EqmomCompactShapeState compact;
            require(eqmom_reduction_detail::apply(schema, next_number, reduction->species_moles, reduction->policy,
                        expanded, compact, inversion.valid() ? nullptr : &inversion) &&
                        expanded.moments == record.successor_moments.moments,
                "EQMOM frozen Beta reduction does not certify the successor.");
        }
        number = next_number;
        moments = &record.successor_moments;
        previous = &record;
    }
    match_stocks(
        moments->moments, input.successor.moments.moments, "EQMOM replay final moments do not match the successor.");
    match_stocks(
        input.successor.species_moles, family, "EQMOM replay species packets do not recover final native stock.");
    result.final = equilibrium(config, input, input.successor, phases, external, carrier_pressure_pa, seed,
        controls.other_phase_closures, final_rounding, controls.canonical_successor_rounding);
    result.external_energy_J = external.value.value();
    result.external_energy_pressure_tangent = external.tangent.value();
    return result;
}

EqmomThermalReplayEvaluation evaluate_eqmom_thermal_replay(
    const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input, double carrier_pressure_pa)
{
    return eqmom_thermal_detail::evaluate_eqmom_thermal_replay(config, input, carrier_pressure_pa, {});
}
} // namespace SimpleFluid::Reacting
