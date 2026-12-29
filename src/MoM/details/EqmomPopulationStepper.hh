#pragma once

#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/quadratures/EqmomSourceMeasure.hh"

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#define SIMPLEFLUID_HAVE_EQMOM_FROZEN_MASS_FILM_LAW 1
#define SIMPLEFLUID_HAVE_EQMOM_FILM_ENCLOSURE 1
#define SIMPLEFLUID_HAVE_EQMOM_FILM_PRESSURE_PARTIAL 1

namespace SimpleFluid::Reacting::eqmom_source_detail
{
/**
 * Opt in to reusing raw film coefficients between full and first-half source trials.
 * The evaluator must depend only on mass, regime and the supplied immutable scalar inputs.
 * Use the regular EqmomImplicitFilm callback for laws that observe any other state.
 */
class SIMPLEFLUID_EQUATIONS_LOCAL FrozenMassFilmLaw
{
public:
    template<class... Inputs>
        requires((std::is_same_v<Inputs, double> || std::is_integral_v<Inputs> || std::is_enum_v<Inputs>) && ...)
    FrozenMassFilmLaw(EqmomFilmValues (*evaluate)(double, std::uint32_t, Inputs...), Inputs... inputs)
    {
        if (!evaluate)
            throw std::invalid_argument("A frozen EQMOM film law requires an evaluator.");
        law_ = std::make_shared<const Law<Inputs...>>(evaluate, inputs...);
    }

    // Every callable retains a valid evaluator, including after binding it into a function.
    FrozenMassFilmLaw(const FrozenMassFilmLaw&) = default;
    FrozenMassFilmLaw& operator=(const FrozenMassFilmLaw&) = default;

    EqmomFilmValues operator()(const EqmomSecondaryPoint& point, std::uint32_t regime) const
    {
        return law_->evaluate(point.physical_mass_kg, regime);
    }

    struct Bounds
    {
        EqmomFilmValues low, high;
    };
    using Enclosure = std::function<std::optional<Bounds>(double, double, std::uint32_t)>;

    // A pure provider must enclose all three rounded outputs on the closed
    // kg interval or decline. It never supplies the actual film coefficients.
    [[nodiscard]] FrozenMassFilmLaw with_enclosure(Enclosure bounds) const;
    [[nodiscard]] const Enclosure* enclosure() const noexcept;

    // Optional pressure-predictor metadata at frozen donor mass and regime.
    // Keep k*A fixed in the pool linearization. The equilibrium derivative
    // is with respect to the carrier pressure, including any Laplace factor.
    struct PressurePartial
    {
        double coefficient_area_m3_per_s;
        double equilibrium_mol_per_m3_per_Pa;
        // Split film needs the original coefficients to reconstruct the
        // midpoint evaluation mass without calling the physical law again.
        std::optional<EqmomFilmValues> initial = {};
    };
    using PressureProvider = std::function<PressurePartial(double, std::uint32_t)>;
    [[nodiscard]] FrozenMassFilmLaw with_pressure_partial(PressureProvider provider) const;
    [[nodiscard]] const PressureProvider* pressure_partial() const noexcept;

    bool matches(const FrozenMassFilmLaw& other) const
    {
        return law_ == other.law_ || evaluator().matches(other.evaluator());
    }

private:
    struct Evaluator
    {
        virtual ~Evaluator() = default;
        virtual EqmomFilmValues evaluate(double mass, std::uint32_t regime) const = 0;
        virtual bool matches(const Evaluator& other) const = 0;
    };

    // Keep the original evaluator vtable and the single shared_ptr layout
    // intact for callbacks compiled against earlier headers.
    struct Bounded final : Evaluator
    {
        std::shared_ptr<const Evaluator> source;
        Enclosure bounds;
        Bounded(std::shared_ptr<const Evaluator> input, Enclosure provider)
            : source(std::move(input)), bounds(std::move(provider))
        {
        }
        EqmomFilmValues evaluate(double mass, std::uint32_t regime) const override
        {
            return source->evaluate(mass, regime);
        }
        bool matches(const Evaluator& other) const override { return source->matches(other); }
    };

    // The enclosure, when present, stays outermost. The derivative is
    // invisible to the physical coefficient and reuse identity.
    struct Differentiable final : Evaluator
    {
        std::shared_ptr<const Evaluator> source;
        PressureProvider partial;
        Differentiable(std::shared_ptr<const Evaluator> input, PressureProvider provider)
            : source(std::move(input)), partial(std::move(provider))
        {
        }
        EqmomFilmValues evaluate(double mass, std::uint32_t regime) const override
        {
            return source->evaluate(mass, regime);
        }
        bool matches(const Evaluator& other) const override { return source->matches(other); }
    };

    const std::shared_ptr<const Evaluator>& unbounded() const noexcept
    {
        const auto* bounded = dynamic_cast<const Bounded*>(law_.get());
        return bounded ? bounded->source : law_;
    }

    const Evaluator& evaluator() const
    {
        const auto& raw = unbounded();
        const auto* differentiated = dynamic_cast<const Differentiable*>(raw.get());
        return differentiated ? *differentiated->source : *raw;
    }

    template<class Value> static bool same_input(Value a, Value b)
    {
        if constexpr (std::is_same_v<Value, double>)
            return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
        else
            return a == b;
    }

    template<class... Inputs> struct Law final : Evaluator
    {
        using Function = EqmomFilmValues (*)(double, std::uint32_t, Inputs...);
        Function function;
        std::tuple<Inputs...> inputs;

        Law(Function evaluate, Inputs... values) : function(evaluate), inputs(values...) {}

        EqmomFilmValues evaluate(double mass, std::uint32_t regime) const override
        {
            return std::apply([&](auto... values) { return function(mass, regime, values...); }, inputs);
        }

        bool matches(const Evaluator& other) const override
        {
            const auto* candidate = dynamic_cast<const Law*>(&other);
            return candidate && function == candidate->function && [&]<std::size_t... I>(std::index_sequence<I...>)
            {
                return (same_input(std::get<I>(inputs), std::get<I>(candidate->inputs)) && ...);
            }(std::index_sequence_for<Inputs...>{});
        }
    };

    std::shared_ptr<const Evaluator> law_;
};

inline FrozenMassFilmLaw FrozenMassFilmLaw::with_enclosure(Enclosure bounds) const
{
    FrozenMassFilmLaw result = *this;
    if (const auto* bounded = dynamic_cast<const Bounded*>(law_.get()))
        result.law_ = bounded->source;
    if (bounds)
        result.law_ = std::make_shared<const Bounded>(result.law_, std::move(bounds));
    return result;
}

inline const FrozenMassFilmLaw::Enclosure* FrozenMassFilmLaw::enclosure() const noexcept
{
    const auto* bounded = dynamic_cast<const Bounded*>(law_.get());
    return bounded ? &bounded->bounds : nullptr;
}

inline FrozenMassFilmLaw FrozenMassFilmLaw::with_pressure_partial(PressureProvider provider) const
{
    FrozenMassFilmLaw result = *this;
    const auto& raw = unbounded();
    const auto* prior = dynamic_cast<const Differentiable*>(raw.get());
    result.law_ = prior ? prior->source : raw;
    if (provider)
        result.law_ = std::make_shared<const Differentiable>(result.law_, std::move(provider));
    if (const auto* bounds = enclosure())
        result.law_ = std::make_shared<const Bounded>(result.law_, *bounds);
    return result;
}

inline const FrozenMassFilmLaw::PressureProvider* FrozenMassFilmLaw::pressure_partial() const noexcept
{
    const auto* differentiated = dynamic_cast<const Differentiable*>(unbounded().get());
    return differentiated ? &differentiated->partial : nullptr;
}

using StageEvents = std::function<EqmomEventBatch(const CellSpeciesState&, double start_time_s, double duration_s)>;

struct LeafWatch
{
    std::vector<std::uint32_t> nodes;
    std::vector<std::string> records;
    double temperature = 0., pressure = 0., liquid_volume = 0.;
};

/** Per-cell scratch for one ALE corrector. Only a nonempty retained tree may
 * skip estimates. A provisional endpoint is never a temporal certificate.
 * The diagnostic describes the worst active comparison or a trial rejection.
 */
struct ReplayControl
{
    bool provisional = false;
    bool trace = false;
    std::size_t skipped = 0;
    std::uint32_t leaf = 0;
    std::size_t segment = 0, slot = 0;
    const char* reason = "none";
    double ratio = 0.;
    EqmomEventStatus status = EqmomEventStatus::Accepted;
    LeafWatch* watch = nullptr;
    std::string diagnostic{}, children{};
};

// Consume each accuracy-certified half-step while its raw packets are
// local. The sink belongs to the disposable window candidate.
using AcceptedStage = std::function<void(std::shared_ptr<const EqmomSubstepReplayRecord>&)>;

struct SubstepSchedule
{
    // Chronological accuracy-test intervals in the dyadic tree rooted at 1.
    // An empty list represents the unsplit root. Each leaf accepts two physical half-steps, each with one or more
    // records.
    std::vector<std::uint32_t> leaves;

    bool operator==(const SubstepSchedule&) const = default;
};

struct BoussinesqSourceReceipts
{
    struct Exchange
    {
        std::size_t species;
        double family_moles;

        bool operator==(const Exchange&) const = default;
    };

    std::vector<Exchange> exchanges;
    double lower_exit_count = 0;
    std::size_t substeps = 0, reduced_substeps = 0;
    bool dissolved_counterparts = true;
};

/** Owner-local material terms on the same accepted chronological path as thermal replay.
 * Each subtotal retains its binary64 high and correction before native endpoint rounding.
 */
struct NativeMaterialStep
{
    using Expansion = std::array<double, 2>;
    struct Inventory
    {
        Expansion change, original_debit;
    };
    std::vector<Inventory> family, dissolved, bulk_gas;
    std::vector<Expansion> external;
};
using NativeMaterialSteps = std::vector<NativeMaterialStep>;

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_once(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSourceControls& controls, const EqmomBetaReductionPolicy* beta_reduction = nullptr,
    bool reduce_resolved = false, BoussinesqSourceReceipts* receipts = nullptr, NativeMaterialSteps* material = nullptr,
    PositiveRulePolicy routed_policy = PositiveRulePolicy::KernelAdapted, PanelStatistics* panel_stats = nullptr);

/**
 * Build state-dependent laws from each full or half-step predecessor. A nonempty schedule supplies the minimum
 * partition of the same input interval. Replace it with the accepted partition only on success.
 * Trial callers leave resolved shape changes disabled. A nonnull receipt sink receives the ordered Boussinesq
 * material and count ledger in place of thermal replay records, and is updated only on success.
 * The native material sink accompanies thermal replay on the accepted path and is also updated only on success.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_window_substepped(
    const EqmomPopulationSchema& schema, const CellSpeciesState& species, const EqmomPopulationState& population,
    const EqmomEventBatch& interval, const EqmomSubstepControls& controls, const StageEvents& stage_events,
    SubstepSchedule* schedule = nullptr, const EqmomBetaReductionPolicy* beta_reduction = nullptr,
    bool reduce_resolved = false, BoussinesqSourceReceipts* receipts = nullptr, NativeMaterialSteps* material = nullptr,
    PositiveRulePolicy routed_policy = PositiveRulePolicy::KernelAdapted, PanelStatistics* panel_stats = nullptr,
    ReplayControl* replay = nullptr, const AcceptedStage& accepted = {});

// Mixed-reference stepper for explicit regression controls only.
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_substepped(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& interval,
    const EqmomSubstepControls& controls, const StageEvents& stage_events, SubstepSchedule* schedule = nullptr,
    const EqmomBetaReductionPolicy* beta_reduction = nullptr, bool reduce_resolved = false,
    BoussinesqSourceReceipts* receipts = nullptr, NativeMaterialSteps* material = nullptr,
    PositiveRulePolicy routed_policy = PositiveRulePolicy::KernelAdapted, PanelStatistics* panel_stats = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_source_detail
