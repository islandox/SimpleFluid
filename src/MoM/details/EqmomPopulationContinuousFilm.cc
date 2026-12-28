/** @file EqmomPopulationContinuousFilm.cc
 * @brief Continuous film probes, dissolved root solve, and panel certificates.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"

#include "MoM/details/EqmomSourceReceipts.hh"
#include "MoM/quadratures/details/EqmomKernelPanel.hh"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <memory_resource>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_source_detail::FilmMaterial;
using eqmom_source_detail::LegacyReason;
using eqmom_source_detail::OverlapOutlet;
using eqmom_source_detail::PositiveRulePolicy;
using enum EqmomEventStatus;

double CenteredFilmLaw::predict(const EqmomSecondaryPoint& donor, const EqmomFilmValues& initial) const
{
    require(nonnegative(initial.coefficient_m_per_s) && nonnegative(initial.transfer_area_m2) &&
                nonnegative(initial.equilibrium_mol_per_m3),
        InvalidInput, "Invalid EQMOM film predictor properties.");
    const double drive = std::fma(-volume, initial.equilibrium_mol_per_m3, dissolved);
    const double delta = (half / volume) * initial.coefficient_m_per_s * initial.transfer_area_m2 * drive;
    const double mass = std::fma(delta, molar, donor.physical_mass_kg);
    require(std::isfinite(mass), IntegrationFailure, "Unrepresentable EQMOM film predictor.");
    return mass;
}

EqmomFilmValues CenteredFilmLaw::operator()(const EqmomSecondaryPoint& donor, std::uint32_t regime) const
{
    const auto initial = law(donor, regime);
    const double mass = predict(donor, initial);
    // Do not evaluate an out-of-domain law beyond an outlet or a regime switch.
    if (mass == donor.physical_mass_kg || !schema.segment_supports_mass(donor.segment_index, mass))
        return initial;
    auto sample = donor;
    sample.physical_mass_kg = mass;
    sample.local_coordinate = EqmomSegmentCoordinate{schema, donor.segment_index}.physical_mass_kg_to_local(mass);
    return law(sample, regime);
}

static void signature_packet(const EqmomPopulationSchema&, const eqmom_source_detail::EqmomOverlap&, MomentSums&,
    std::size_t, double, const eqmom_source_detail::FilmGeometry&, double, int);

namespace
{
template<class Action> void for_each_join(std::size_t donor, std::size_t recipient, Action action)
{
    for (std::size_t join = std::min(donor, recipient); join < std::max(donor, recipient); ++join)
        action(join, donor < recipient);
}

constexpr std::uint64_t film_boundary_snap_ulps = 32;

bool within_boundary_ulps(double candidate, double boundary) noexcept
{
    if (!(std::isfinite(candidate) && std::isfinite(boundary) && candidate >= 0 && boundary >= 0))
        return false;
    const auto a = std::bit_cast<std::uint64_t>(candidate + 0.);
    const auto b = std::bit_cast<std::uint64_t>(boundary + 0.);
    return (a > b ? a - b : b - a) < film_boundary_snap_ulps;
}

double snap_film_boundary(double lower, double upper, double candidate) noexcept
{
    if (within_boundary_ulps(candidate, lower))
        return lower;
    if (within_boundary_ulps(candidate, upper))
        return upper;
    return candidate;
}

void film_cut(Cuts& cuts, double lower, double upper, double candidate)
{
    cut(cuts, lower, upper, snap_film_boundary(lower, upper, candidate));
}

struct FilmProbe
{
    double local, mass, alpha, equilibrium;
    Sum initial_drive;
};

struct FilmComponent
{
    struct Node
    {
        const FilmProbe* probe;
        double weight;
    };
    struct Panel
    {
        double lo, hi;
        std::vector<Node> nodes;
    };

    std::size_t segment, index, probe_index;
    const EqmomPrimaryComponent* component;
    std::vector<FilmProbe> probes;
    std::vector<Panel> panels;
    eqmom_source_detail::PositiveRuleCache positive_rules;
    double forward_start = 0., backward_end = 0.;
};

// The canonical predecessor quadrature remains the thermal state anchor.
// These positive restricted rules are donor atoms for the film allocations only.
enum class RetentionMode
{
    Off,
    Shadow,
    Enabled
};
RetentionMode retention_mode()
{
    const char* flag = std::getenv("SIMPLEFLUID_EQMOM_ADAPTED_RETENTION");
    if (!flag)
        return RetentionMode::Enabled;
    const std::string_view value(flag);
    return value == "1" ? RetentionMode::Enabled : value == "shadow" ? RetentionMode::Shadow : RetentionMode::Off;
}

using eqmom_source_detail::WheelerMode;
using eqmom_source_detail::WheelerTrial;

WheelerMode wheeler_mode(const EqmomImplicitFilm& film)
{
    const auto* flag = std::getenv("SIMPLEFLUID_EQMOM_PEAK_WHEELER");
    if (!flag || *flag == '0' || !film.values.target<eqmom_source_detail::FrozenMassFilmLaw>())
        return WheelerMode::Off;
    const std::string_view value(flag);
    if (value == "6" || value == "1")
        return WheelerMode::R6;
    if (value == "4")
        return WheelerMode::R4;
    if (value == "6:tail5")
        return WheelerMode::R6Tail5;
    if (value == "6:all")
        return WheelerMode::All6;
    if (value == "4:all")
        return WheelerMode::All4;
    return WheelerMode::Off;
}

class ContinuousFilm
{
    struct RetryLegacy
    {
    };
    struct Destination
    {
        const FilmProbe* probe;
        double weight, mass;
    };
    struct RoutedNode : Destination
    {
        eqmom_source_detail::FilmGeometry geometry;
    };
    // One buffer per live recursion depth. Descending never invalidates a
    // parent's coarse span or the breakpoints still being traversed.
    struct Level
    {
        std::vector<RoutedNode> fine;
        Cuts breaks;
    };
    std::vector<Level> levels;
    struct AcceptedNode : Destination
    {
        eqmom_source_detail::FilmReceiver receiver;
        AcceptedNode(const RoutedNode& node) : Destination(node), receiver(node.geometry.certified_receiver()) {}
    };
    std::vector<AcceptedNode> routed;
    MomentSums signature_sums;
    std::vector<double> coarse_values, fine_values;
    std::vector<FilmProbe> brackets_scratch;
    std::vector<double> masses_scratch, drives_scratch;

    struct Partition
    {
        Cuts cuts;
        bool has_lower_cut = false;
        std::vector<std::vector<RoutedNode>> coarse;
    };

public:
    bool used_parent = false;
    bool used_wheeler = false;
    ContinuousFilm(SourceWork& w, std::size_t s, double old_moles, FilmCoefficientReuse* reuse,
        BirthBudget* births = nullptr, RetentionMode setting = RetentionMode::Off, WheelerMode peak = WheelerMode::Off)
        : work(w), law(*w.batch.film), coefficient_reuse(reuse), budget(births), incremental(w.overlap || births),
          available(old_moles), molar_mass(w.schema.catalog().species()[s].molarMass),
          lower(w.schema.segments().front().lower_mass_kg),
          limit(incremental ? w.pre.moles[s] : old_moles + w.pre.moles[s]), species(s), mode(setting), wheeler(peak)
    {
        const std::size_t donors = work.overlap ? work.schema.segments().size() : 1;
        if (work.overlap)
        {
            allow_acceleration = false;
            levels.resize(work.controls.max_panel_refinements);
            const auto segments = work.schema.segments();
            const auto add_edge = [&](double kg)
            {
                if (std::isfinite(kg))
                    edges.push_back(kg);
            };
            for (const auto& segment : segments)
                add_edge(segment.lower_mass_kg);
            for (const auto& segment : segments)
                add_edge(segment.upper_mass_kg);
            sort_cuts(edges);
        }
        const auto& rule = work.base ? work.base->rule : work.pre.rule;
        const auto component = [&](std::size_t r, std::size_t i, const EqmomPrimaryComponent& kernel, bool birth)
        {
            const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
            const auto& spec = work.schema.segments()[r];
            // A tail invisible in the donor sum may be the entire first
            // occupation of a receiver. Split the full native Beta support
            // at every reachable edge before evaluating restricted measures.
            const auto [lower_local, upper_local] =
                work.overlap && spec.cubic_beta1() ? std::pair{0., 1.} : represented_support(spec.kernel, kernel);
            FilmComponent entry{r, i, rates.size(), &kernel, {}, {}, {lower_local, upper_local, {}}};
            rates.emplace_back(&probe_storage);
            Cuts knots{lower_local, kernel.local_mean, upper_local};
            // Beta2 may have a shorter represented interval. Include the
            // physical edges to locate even exits beyond that interval.
            if (work.overlap && spec.kernel == EqmomKernelKind::Beta)
            {
                if (r && work.schema.join_has_overlap(r - 1) && lower_local > 0.)
                    knots.push_back(0.);
                if (work.schema.join_has_overlap(r) && upper_local < 1.)
                    knots.push_back(1.);
            }
            if (!birth)
                for (const auto& p : rule.segment(r))
                    if (p.primary_component_index == i)
                        cut(knots, lower_local, upper_local, p.local_coordinate);
            for (const double kg : edges)
                if (spec.lower_mass_kg < kg && kg < spec.upper_mass_kg)
                    cut(knots, lower_local, upper_local, coordinate.physical_mass_kg_to_local(kg));
            sort_cuts(knots);
            for (std::size_t j = 0; j < knots.size(); ++j)
            {
                if (j)
                    entry.probes.push_back(probe(entry, std::midpoint(knots[j - 1], knots[j])));
                entry.probes.push_back(probe(entry, knots[j]));
            }
            components.push_back(std::move(entry));
        };
        for (std::size_t r = 0; r < donors; ++r)
        {
            const auto& inverted = (work.base ? work.base->inversion : work.pre.inversion).segments[r];
            const auto primary = std::span{inverted.components}.first(inverted.active_components);
            for (std::size_t i = 0; i < primary.size(); ++i)
                if (primary[i].width > 0)
                    component(r, i, primary[i], false);
        }
        base_components = components.size();
        if (work.overlap)
            for (const auto& point : rule.points)
                if (point.is_dirac)
                    atoms.emplace_back(&point, freeze_probe(point));
        base_atoms = atoms.size();
        // Merge the base, ordinary atom spans and exceptional fresh
        // restrictions in chronological order in evaluate_panels.
        if (work.base)
        {
            const auto& history = work.measure.start->atoms;
            cohort_points.reserve(history.size());
            auto bands = std::span{work.measure.start->bands};
            for (std::size_t i = 0; i < history.size();)
            {
                const auto& atom = history[i];
                if (!bands.empty() && bands.front().first == i)
                {
                    // Replace the whole fresh panel set exactly once by the
                    // same analytic kernel. Its refined route packets remain
                    // cohorts. Never promote an incoming survivor to a cohort.
                    const auto& birth = bands.front();
                    bands = bands.subspan(1);
                    component(atom.segment, 0, birth.component, true);
                    if (std::ranges::any_of(components.back().probes, [](const auto& p) { return p.alpha > 0; }))
                    {
                        preceding_atoms.push_back(atoms.size());
                        i += birth.size;
                        continue;
                    }
                    // With no film on the support probes, keep the original
                    // positive nodes. They still see the stage's actual law.
                    components.pop_back();
                    rates.pop_back();
                }
                ++i;
                const auto coordinate = work.overlap->coordinate(atom.segment);
                const auto local = coordinate.physical_mass_kg_to_local(atom.mass_kg);
                const auto& point = cohort_points.emplace_back(atom.segment, 0, atom.mass_kg, local, atom.weight, true);
                atoms.emplace_back(&point, freeze_probe(point));
            }
        }
    }

    bool crosses_lower(double dissolved, std::span<const FilmSample> frozen)
    {
        for (const auto& component : components)
        {
            const auto below = [&](const auto& p) { return endpoint(p, dissolved) < lower; };
            if (!std::ranges::any_of(component.probes, below) ||
                !std::ranges::any_of(component.probes, [&](const auto& p) { return !below(p); }))
                continue;
            Cuts cuts;
            const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
            const auto masses = probe_values(component, mass_at, masses_scratch);
            if (allow_acceleration && std::ranges::is_sorted(masses))
            {
                try
                {
                    allow_acceleration = preimages(component, masses, mass_at, lower, cuts, true);
                }
                catch (const Failure&)
                {
                    allow_acceleration = false;
                }
                catch (const std::invalid_argument&)
                {
                    allow_acceleration = false;
                }
                catch (const std::out_of_range&)
                {
                    allow_acceleration = false;
                }
            }
            else
                allow_acceleration = false;
            if (!allow_acceleration)
            {
                cuts.clear();
                preimages(component, masses, mass_at, lower, cuts, false);
            }
            if (cuts.size() != 1)
                return true;
            const auto& kernel = *component.component;
            const auto full = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, 0., 1.);
            const bool left_exits = below(component.probes.front());
            const auto left = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, 0., cuts.front());
            const auto right = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, cuts.front(), 1.);
            if (left != full && right != full)
                return true;
            const bool represented_exit = left == full ? left_exits : !left_exits;
            // Keep the frozen rule when the cut is in a tail that contributes
            // no represented raw moment and the existing samples agree.
            for (std::size_t i = 0; i < frozen.size(); ++i)
            {
                const auto& p = work.pre.rule.points[i];
                const double mass = frozen[i].alpha > 0 ? frozen[i].mass : p.physical_mass_kg;
                if (p.segment_index == 0 && p.primary_component_index == component.index &&
                    ((mass < lower) != represented_exit))
                    return true;
            }
        }
        return false;
    }

    double solve(double initial, std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples)
    {
        // The bracket contains the entire original native species inventory.
        // Atomic jumps are retained. If one skips zero, no continuous root
        // can certify that substep and the source integrator can refine it.
        require(nonnegative(limit), IntegrationFailure, "Unrepresentable EQMOM continuous film inventory.");
        if (budget && budget->threshold_increment <= limit)
        {
            // The unshifted residual at the switch is -D*. Keep this exact
            // panel partition and these samples when the duty is fractional.
            const double delta = budget->threshold_increment;
            std::vector<Partition> partitions(components.size());
            require(
                locate_panels(delta, partitions, false), IntegrationFailure, "EQMOM film threshold partition failed.");
            const double residual = evaluate(delta, partitions, points, samples, false).first;
            certify_predecessor(points);
            if (budget->select(-residual))
                return law.liquid_volume_m3 * *work.batch.birth_equilibrium_mol_per_m3;
            initial = -budget->debit;
        }
        else if (!budget && allow_acceleration)
        {
            try
            {
                if (const auto solved = solve_bracketed(initial, points, samples, true))
                    return *solved;
            }
            catch (const Failure&)
            {
                // The original discrete solve remains authoritative on an
                // unrepresentable trial or a failed panel certificate.
            }
            catch (const std::invalid_argument&)
            {
                // An analytic restriction or an extra probe can be unresolved.
            }
            catch (const std::out_of_range&)
            {
                // A tabulated law can also reject a speculative abscissa.
            }
        }
        if (const auto solved = solve_bracketed(initial, points, samples, false))
        {
            const double stock = incremental ? available + *solved : *solved;
            require(nonnegative(stock), IntegrationFailure, "Unrepresentable EQMOM continuous film dissolved stock.");
            return stock;
        }
        throw Failure{IntegrationFailure, "EQMOM continuous film has no certified dissolved root."};
    }

private:
    SourceWork& work;
    const EqmomImplicitFilm& law;
    const double duration_per_volume = work.batch.duration_s / law.liquid_volume_m3;
    FilmCoefficientReuse* coefficient_reuse;
    BirthBudget* budget;
    const bool midpoint = work.record.stage == EqmomReplayStage::FilmAndBirths;
    bool incremental;
    double available, molar_mass, lower, limit;
    std::size_t species;
    RetentionMode mode;
    const WheelerMode wheeler;
    const bool k15 = eqmom_source_detail::k15_enabled();
    const bool split_signature = []
    {
        const char* value = std::getenv("SIMPLEFLUID_EQMOM_SIGNATURE_FLOOR");
        return value && std::string_view(value) == "1";
    }();
    using FrozenLaw = eqmom_source_detail::FrozenMassFilmLaw;
    const FrozenLaw::Enclosure* enclosure() const
    {
        if (mode == RetentionMode::Off)
            return nullptr;
        if (const auto* frozen = law.values.target<FrozenLaw>())
            return frozen->enclosure();
        if (const auto* direct = law.values.target<EnclosedFilmLaw>())
            return &direct->enclose;
        return nullptr;
    }
    const FrozenLaw::Enclosure* enclosed = enclosure();
    bool allow_acceleration = true;
    Cuts edges;
    mutable eqmom_source_detail::EndpointTailCache tails;
    FilmRules local_rules;
    FilmRules& rules = work.predecessor_rules ? *work.predecessor_rules : local_rules;
    const std::size_t solve_id = ++rules.solves;
    std::vector<Measure> transient_rule;
    std::vector<FilmComponent> components;
    std::size_t base_atoms = 0, base_components = 0;
    std::vector<std::size_t> preceding_atoms;
    std::vector<EqmomSecondaryPoint> cohort_points;
    std::vector<std::pair<const EqmomSecondaryPoint*, FilmProbe>> atoms;
    // Probes live through both root methods. A map rehash preserves references to
    // them, and the attempt releases all node storage together after the solve.
    alignas(std::max_align_t) std::array<std::byte, 24 * 1024> probe_buffer;
    std::pmr::monotonic_buffer_resource probe_storage{
        probe_buffer.data(), probe_buffer.size(), std::pmr::new_delete_resource()};
    mutable std::vector<std::pmr::unordered_map<double, FilmProbe>> rates;

    bool converged(double residual, double dissolved) const
    {
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        const double scale =
            incremental ? std::max(work.pre.moles[species], std::abs(dissolved)) : std::max(available, dissolved);
        return std::abs(residual) <= 8 * epsilon * scale;
    }

    std::optional<double> solve_bracketed(
        double initial, std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples, bool accelerated)
    {
        // Keep the increment on its own scale even if the published liquid
        // stock rounds to its old value. Only search the selected branch.
        double lo = incremental ? -available : 0., hi = limit;
        if (budget)
        {
            if (budget->debit > 0)
                lo = budget->threshold_increment;
            else
                hi = std::min(hi, budget->threshold_increment);
        }
        double dissolved = std::clamp(initial, lo, hi);
        double last = dissolved, last_residual = 0.;
        std::vector<Partition> partitions(components.size());
        for (unsigned iteration = 0; iteration < 80; ++iteration)
        {
            if (!locate_panels(dissolved, partitions, accelerated))
                return {};
            const auto [residual, slope] = evaluate(dissolved, partitions, points, samples, accelerated);
            if (converged(residual, dissolved))
            {
                if (accelerated && !converged(evaluate(dissolved, partitions, points, samples, false).first, dissolved))
                    return {};
                certify_predecessor(points);
                return dissolved;
            }
            if (residual < 0)
                lo = dissolved;
            else
                hi = dissolved;
            const double secant = iteration && residual != last_residual
                                      ? dissolved - residual * ((dissolved - last) / (residual - last_residual))
                                      : dissolved - residual / slope;
            last = dissolved;
            last_residual = residual;
            if (std::nextafter(lo, hi) >= hi)
                break;
            dissolved = lo < secant && secant < hi ? secant : std::midpoint(lo, hi);
        }
        return {};
    }

    static std::pair<double, double> represented_support(EqmomKernelKind kind, const EqmomPrimaryComponent& kernel)
    {
        const double mean = kernel.local_mean, width = kernel.width;
        if (kind == EqmomKernelKind::ShiftedGamma)
        {
            const double tail = std::numeric_limits<double>::infinity();
            const auto full = eqmom_restricted_moments(kind, kernel, 0., tail);
            for (double extent = 16 * std::max(width, std::sqrt(mean) * std::sqrt(width));
                std::isfinite(mean + extent) && extent > 0; extent *= 2)
            {
                const double hi = mean + extent;
                if (hi > mean && eqmom_restricted_moments(kind, kernel, 0., hi) == full)
                    return {0., hi};
            }
            throw Failure{IntegrationFailure, "EQMOM film could not bound the represented Gamma tail."};
        }
        const double deviation = std::sqrt(mean * (1 - mean)) * std::sqrt(width / (1 + width));
        const auto full = eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, 0., 1.);
        for (double radius = 8 * deviation; radius > 0 && radius < 1.; radius *= 1.5)
        {
            const double lo = std::max(0., mean - radius);
            const double hi = std::min(1., mean + radius);
            // Omit only tails whose removal leaves every represented
            // raw order exactly unchanged, including count and cubic mass.
            if (eqmom_restricted_moments(EqmomKernelKind::Beta, kernel, lo, hi) == full)
                return {lo, hi};
        }
        return {0., 1.};
    }

    const FilmProbe& probe(const FilmComponent& component, double local, double matched_kg = 0.) const
    {
        auto& values_at = rates[component.probe_index];
        if (const auto found = values_at.find(local); found != values_at.end())
            return found->second;
        const auto coordinate = work.overlap ? work.overlap->coordinate(component.segment)
                                             : EqmomSegmentCoordinate{work.schema, component.segment};
        const double mass = matched_kg > 0 ? matched_kg : coordinate.local_to_physical_mass_kg(local);
        require(nonnegative(mass), IntegrationFailure, "EQMOM continuous film has an unresolved physical abscissa.");
        // A probe at the excluded zero endpoint uses the first positive kg for the law.
        const double law_mass = mass == 0 ? std::numeric_limits<double>::denorm_min() : mass;
        const double law_local = mass == 0 ? coordinate.physical_mass_kg_to_local(law_mass) : local;
        auto p = freeze_probe({component.segment, component.index, law_mass, law_local, 1., false});
        p.local = local;
        p.mass = mass;
        return values_at.emplace(local, p).first->second;
    }

    FilmProbe freeze_probe(const EqmomSecondaryPoint& point, bool isolated = false) const
    {
        const auto values = film_values(work, point, isolated ? nullptr : coefficient_reuse);
        const double alpha = duration_per_volume * values.coefficient_m_per_s * values.transfer_area_m2;
        require(nonnegative(alpha), IntegrationFailure, "Unrepresentable EQMOM continuous film coefficient.");
        FilmProbe probe{point.local_coordinate, point.physical_mass_kg, alpha, values.equilibrium_mol_per_m3, {}};
        if (incremental && alpha > 0)
        {
            const double equilibrium_moles = law.liquid_volume_m3 * probe.equilibrium;
            if (std::isfinite(equilibrium_moles))
            {
                probe.initial_drive += available;
                probe.initial_drive += -equilibrium_moles;
                probe.initial_drive += std::fma(-law.liquid_volume_m3, probe.equilibrium, equilibrium_moles);
            }
            else
                probe.initial_drive += std::fma(-law.liquid_volume_m3, probe.equilibrium, available);
        }
        return probe;
    }

    double driving_force(const FilmProbe& p, double dissolved) const
    {
        if (!incremental)
            return std::fma(
                -law.liquid_volume_m3, p.equilibrium, midpoint ? std::midpoint(available, dissolved) : dissolved);
        if (p.alpha == 0)
            return 0.;
        if (!midpoint && budget && dissolved == budget->threshold_increment)
            return law.liquid_volume_m3 * (*work.batch.birth_equilibrium_mol_per_m3 - p.equilibrium);
        Sum drive = p.initial_drive;
        drive += midpoint ? .5 * dissolved : dissolved;
        return drive.value();
    }

    double endpoint(const FilmProbe& p, double dissolved) const
    {
        const double mass = std::fma(p.alpha * driving_force(p, dissolved), molar_mass, p.mass);
        require(std::isfinite(mass), IntegrationFailure, "EQMOM continuous film resize is nonfinite.");
        return mass;
    }

    bool has_zero_origin_cubic_destination() const
    {
        return work.overlap && lower == 0 &&
               work.schema.segment_coordinate(0) == EqmomCoordinateKind::CubeRootPhysicalMass;
    }

    template<class ValueAt>
    static std::span<const double> probe_values(
        const FilmComponent& component, ValueAt value_at, std::vector<double>& values)
    {
        values.clear();
        values.reserve(component.probes.size());
        for (const auto& point : component.probes)
            values.push_back(value_at(point));
        return values;
    }

    struct Preimage
    {
        double first = 1., last = 0.;
    };

    template<class ValueAt>
    bool preimages(const FilmComponent& component, std::span<const double> values, ValueAt value_at, double boundary,
        Cuts& cuts, bool accelerated, Preimage* extent = nullptr, std::span<const FilmProbe> brackets = {},
        double panel_lo = std::numeric_limits<double>::quiet_NaN(),
        double panel_hi = std::numeric_limits<double>::quiet_NaN()) const
    {
        if (brackets.empty())
            brackets = component.probes;
        const double lower_bound = std::isfinite(panel_lo) ? panel_lo : brackets.front().local;
        const double upper_bound = std::isfinite(panel_hi) ? panel_hi : brackets.back().local;
        for (std::size_t j = 1; j < brackets.size(); ++j)
        {
            auto left = brackets[j - 1].local;
            auto right = brackets[j].local;
            double left_value = values[j - 1], right_value = values[j];
            const bool below = left_value < boundary;
            if (below == (right_value < boundary))
                continue;
            double f_left = left_value - boundary, f_right = right_value - boundary;
            int last_side = 0;
            unsigned interpolation_attempts = 0;
            while (std::nextafter(left, right) < right)
            {
                // Once the entire bracket snaps to one panel edge, further
                // bisection cannot add a cut. Its last interior probe can
                // already round to the excluded physical endpoint.
                if ((work.schema.segment_is_cubic_beta1(component.segment) ||
                        (work.overlap && work.schema.segments()[component.segment].kernel == EqmomKernelKind::Beta)) &&
                    (within_boundary_ulps(left, upper_bound) || within_boundary_ulps(right, lower_bound)))
                    break;
                double mid = std::midpoint(left, right);
                if (accelerated && interpolation_attempts++ < 16)
                {
                    const double scale = std::max(std::abs(f_left), std::abs(f_right));
                    const double fraction = (f_left / scale) / ((f_left / scale) - (f_right / scale));
                    double secant = std::lerp(left, right, fraction);
                    // A rounded secant can land on the endpoint of a flat
                    // residual. Test its interior neighbor before bisecting.
                    if (secant == right && last_side != 1)
                        secant = std::nextafter(right, left);
                    if (left < secant && secant < right)
                        mid = secant;
                }
                const double value = value_at(probe(component, mid));
                const auto [min, max] = std::minmax(left_value, right_value);
                if (accelerated && !(min <= value && value <= max))
                    return false;
                if ((value < boundary) == below)
                {
                    left = mid;
                    left_value = value;
                    f_left = value - boundary;
                    f_right *= last_side == -1 ? .5 : 1.;
                    last_side = -1;
                }
                else
                {
                    right = mid;
                    right_value = value;
                    f_right = value - boundary;
                    f_left *= last_side == 1 ? .5 : 1.;
                    last_side = 1;
                }
            }
            // Enclose all crossing brackets before the panel cut is rounded or snapped.
            if (extent)
            {
                extent->first = std::min(extent->first, left);
                extent->last = std::max(extent->last, right);
            }
            film_cut(cuts, lower_bound, upper_bound, std::midpoint(left, right));
        }
        return true;
    }

    struct DonorBound
    {
        eqmom_source_detail::FilmTransfer forward, backward;
    };

    // A folded map can enter the band several times. Enclose all such intervals with
    // one tail and bound its post-film mass by the count times the band's upper edge.
    void bound_overlap(
        FilmComponent& component, std::span<const double> masses, double edge, Preimage extent, DonorBound& bound) const
    {
        const auto r = component.segment;
        const auto segments = work.schema.segments();
        const auto& spec = segments[r];
        const auto count = [&](double lo, double hi)
        {
            return eqmom_source_detail::cached_restricted_moments(
                spec.kernel, *component.component, lo, hi, tails, work.panel_stats)[0];
        };
        if (work.schema.join_has_overlap(r) && edge == segments[r + 1].lower_mass_kg)
        {
            const double hi = component.probes.back().local;
            component.forward_start = masses.front() >= edge ? 0. : std::min(hi, extent.first);
            if (work.controls.minimum_overlap_transfer_mass_kg > 0 && component.forward_start < 1.)
                bound.forward.mass_bound.add({count(component.forward_start, 1.), spec.upper_mass_kg});
        }
        if (r && work.schema.join_has_overlap(r - 1) && edge == segments[r - 1].upper_mass_kg)
        {
            const double lo = component.probes.front().local;
            component.backward_end = masses.back() <= edge ? component.probes.back().local : std::max(lo, extent.last);
            if (work.controls.minimum_overlap_transfer_mass_kg > 0 && component.backward_end > 0.)
                bound.backward.mass_bound.add({count(0., component.backward_end), edge});
        }
    }

    void freeze_retention(double dissolved, std::span<Partition> partitions, std::span<DonorBound> bounds)
    {
        const auto& schema = work.schema;
        const auto segments = schema.segments();
        auto& retention = work.overlap->retention;
        retention.clear();
        const auto accumulate = [&](std::size_t r, const FilmProbe& node, double mass, double weight, bool atom)
        {
            auto& transfer = mass > node.mass ? bounds[r].forward : bounds[r].backward;
            transfer.add(schema, *work.overlap, r, node.mass, mass, weight, atom);
        };

        // The edge preimages already partition each primary. Only positive
        // nodes of its restricted rule can occupy an exit interval. Reuse
        // that rule, including its tail omission checks, before refinement.
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            auto& component = components[i];
            auto& [cuts, has_lower_cut, coarse] = partitions[i];
            const auto& rule = component.positive_rules;
            const auto& spec = segments[component.segment];
            coarse.resize(cuts.size() - 1);
            for (std::size_t j = 1; j < cuts.size(); ++j)
            {
                const double lo = cuts[j - 1], hi = cuts[j];
                auto& panel = coarse[j - 1];
                panel.clear();
                // Preserve the represented Beta2 rule for in-support motion.
                // A separated exit still needs its own positive-rule certificate.
                if (hi <= rule.support_lo || lo >= rule.support_hi)
                {
                    const double mass = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
                    if (spec.lower_mass_kg < mass && mass < spec.upper_mass_kg)
                        continue;
                }
                append_routed_nodes(component, lo, hi, dissolved, work.controls.max_panel_refinements, panel, true);
                for (const auto& node : panel)
                {
                    auto& bound = bounds[component.segment];
                    auto& transfer = node.mass > node.probe->mass ? bound.forward : bound.backward;
                    transfer.add(schema, *work.overlap, component.segment, node.geometry, node.weight);
                }
            }
        }
        for (const auto& [point, node] : atoms)
            accumulate(point->segment_index, node, endpoint(node, dissolved), point->weight, true);

        const double floor = work.controls.minimum_overlap_transfer_mass_kg;
        retention.resize(bounds.size());
        for (std::size_t r = 0; r < bounds.size(); ++r)
        {
            retention[r].forward = schema.join_has_overlap(r) && bounds[r].forward.retain(floor);
            retention[r].backward = r && schema.join_has_overlap(r - 1) && bounds[r].backward.retain(floor);
        }
    }

    bool locate_panels(double dissolved, std::span<Partition> partitions, bool accelerated)
    {
        const auto segments = work.schema.segments();
        std::vector<DonorBound> bounds;
        if (work.overlap)
            bounds.resize(segments.size());
        const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
        const auto drive_at = [&](const FilmProbe& p) { return driving_force(p, dissolved); };
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            auto& component = components[i];
            const auto masses = probe_values(component, mass_at, masses_scratch);
            if (accelerated && !std::ranges::is_sorted(masses))
                return false;
            auto& cuts = partitions[i].cuts;
            cuts.assign({component.probes.front().local, component.probes.back().local});
            if (!preimages(component, masses, mass_at, lower, cuts, accelerated))
                return false;
            const auto lower_partitions = cuts.size();
            partitions[i].has_lower_cut = lower_partitions == 3;
            if (work.overlap)
            {
                cut(cuts, component.probes.front().local, component.probes.back().local,
                    component.positive_rules.support_lo);
                cut(cuts, component.probes.front().local, component.probes.back().local,
                    component.positive_rules.support_hi);
                const auto mapping = EqmomSegmentCoordinate{work.schema, component.segment};
                for (const double kg : edges)
                {
                    if (component.probes.front().mass < kg && kg < component.probes.back().mass)
                        film_cut(cuts, component.probes.front().local, component.probes.back().local,
                            mapping.physical_mass_kg_to_local(kg));
                    Preimage extent;
                    if (kg != lower && !preimages(component, masses, mass_at, kg, cuts, accelerated, &extent))
                        return false;
                    bound_overlap(component, masses, kg, extent, bounds[component.segment]);
                }
            }
            else
            {
                for (const auto& segment : work.schema.segments().subspan(1))
                    if (!preimages(component, masses, mass_at, segment.lower_mass_kg, cuts, accelerated))
                        return false;
                const double upper = work.schema.segments().back().upper_mass_kg;
                if (std::isfinite(upper) && !preimages(component, masses, mass_at, upper, cuts, accelerated))
                    return false;
            }
            if (accelerated && (lower_partitions > 3 || cuts.size() != lower_partitions))
                return false;

            // The gross legs have a kink at zero transfer even when the
            // signed balance and physical moments remain smooth.
            double min_drive = 0., max_drive = 0.;
            for (const auto& point : component.probes)
                if (point.alpha > 0)
                {
                    const double drive = drive_at(point);
                    min_drive = std::min(min_drive, drive);
                    max_drive = std::max(max_drive, drive);
                }
            if (min_drive < 0 && max_drive > 0)
            {
                const auto drives = probe_values(component, drive_at, drives_scratch);
                const auto mass_partitions = cuts.size();
                if (!preimages(component, drives, drive_at, 0., cuts, accelerated))
                {
                    cuts.resize(mass_partitions);
                    preimages(component, drives, drive_at, 0., cuts, false);
                }
            }
            sort_cuts(cuts);
        }
        if (!bounds.empty())
            freeze_retention(dissolved, partitions, bounds);
        return true;
    }

    FilmRules::Key rule_key(const FilmComponent& component, double lo, double hi, unsigned retries,
        PositiveRulePolicy policy, bool at_zero_lower, bool at_zero_upper) const
    {
        const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
        // All arithmetic is binary64 on this lane, with the same worker FP controls.
        return FilmRules::Key{&work.schema, component.component, component.segment, bits(lo), bits(hi),
            bits(component.positive_rules.support_lo), bits(component.positive_rules.support_hi),
            bits(work.controls.integration_relative_tolerance), bits(work.controls.minimum_overlap_transfer_mass_kg),
            work.controls.max_panel_refinements, retries, std::fegetround(), at_zero_lower, at_zero_upper, policy};
    }

    // Bound the rounded endpoint on the closed panel. The cubic mass
    // polynomial has only positive terms. In normal arithmetic the two
    // endpoint evaluations enclose its range after padding for coefficient
    // products and compensated summation. Reject unresolved scales.
    struct Interior
    {
        double low, high;
        int direction;
    };

    std::optional<Interior> interior(const FilmComponent& c, double lo, double hi, double dissolved) const
    {
        const auto r = c.segment;
        const auto& schema = work.schema;
        const auto specs = schema.segments();
        const auto& spec = specs[r];
        if (!spec.cubic_beta1() || c.probe_index >= base_components ||
            !(c.positive_rules.support_lo < lo && lo < hi && hi < c.positive_rules.support_hi) || midpoint ||
            std::fegetround() != FE_TONEAREST || (budget && dissolved == budget->threshold_increment))
            return {};
        const auto coord = work.overlap->coordinate(r);
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const double a = coord.local_to_physical_mass_kg(lo) * (1 - 512 * eps);
        const double b = coord.local_to_physical_mass_kg(hi) * (1 + 512 * eps);
        if (!(a > std::numeric_limits<double>::min() / eps && a < b && std::isfinite(b)))
            return {};
        const auto bounds = (*enclosed)(a, b, spec.law_regime_tag);
        if (!bounds)
            return {};
        const auto [k0, s0, e0] = bounds->low;
        const auto [k1, s1, e1] = bounds->high;
        if (!(nonnegative(k0) && nonnegative(k1) && k0 <= k1 && nonnegative(s0) && nonnegative(s1) && s0 <= s1 &&
                nonnegative(e0) && nonnegative(e1) && e0 <= e1))
            return {};

        // The same sequence of nonnegative multiplications is monotone.
        // Bound the error of the product, its FMA remainder and four
        // compensated additions by an absolute budget on the input scale.
        const double alpha0 = duration_per_volume * k0 * s0, alpha1 = duration_per_volume * k1 * s1;
        const double v = law.liquid_volume_m3;
        const double size = std::abs(available) + std::abs(dissolved) + v * e1;
        const double pad = 128 * eps * size + 128 * std::numeric_limits<double>::min();
        const double d0 = (available - v * e1) + dissolved - pad, d1 = (available - v * e0) + dissolved + pad;
        if (!(nonnegative(alpha0) && nonnegative(alpha1) && std::isfinite(d0) && std::isfinite(d1)))
            return {};
        const double delta0 = (d0 < 0 ? alpha1 : alpha0) * d0;
        const double delta1 = (d1 > 0 ? alpha1 : alpha0) * d1;
        // Bound the last product and FMA, including a possible subnormal
        // product. Less than a quarter of the minimum spacing proves identity.
        const double tiny = std::numeric_limits<double>::min();
        const double max_delta = std::max(std::abs(delta0), std::abs(delta1)) * molar_mass;
        if (!std::isfinite(max_delta))
            return {};
        const bool identity = max_delta + tiny < (eps / 8) * a;
        const double limit = 32 * eps / work.controls.integration_relative_tolerance;
        const double margin = 8 * eps * (b + max_delta) + 8 * tiny;
        if (!identity && !(delta0 * molar_mass > limit * b + margin || delta1 * molar_mass < -limit * b - margin))
            return {};
        const double L = std::fma(delta0, molar_mass, a) - margin;
        const double U = std::fma(delta1, molar_mass, b) + margin;
        // FilmTransfer only tests the band in the direction of motion.
        // A strictly positive (negative) displacement excludes the entire
        // backward (forward) branch, even on a cut touching its boundary.
        const int direction = identity ? 0 : delta0 > 0 ? 1 : -1;
        const double low =
            direction < 0 && r && schema.join_has_overlap(r - 1) ? specs[r - 1].upper_mass_kg : spec.lower_mass_kg;
        const double high =
            direction > 0 && schema.join_has_overlap(r) ? specs[r + 1].lower_mass_kg : spec.upper_mass_kg;
        if (!(L > low && U < high && (r || L > 4 * lower)))
            return {};
        return Interior{low, high, direction};
    }

    std::span<const Measure> retention_parent(
        FilmComponent& c, double lo, double hi, double dissolved, unsigned remaining, std::span<const Measure> legacy)
    {
        auto* stats = work.panel_stats;
        const auto guard = interior(c, lo, hi, dissolved);
        if (!guard)
            return legacy;
        auto key = rule_key(c, lo, hi, remaining, PositiveRulePolicy::KernelAdapted, false, false);
        key.role = FilmRules::Role::AdaptedRetention;
        auto& pool = rules.parents;
        auto found = std::ranges::find(pool, key, &FilmRules::Parent::key);
        if (found == pool.end())
        {
            const bool enabled = mode == RetentionMode::Enabled;
            auto rule =
                eqmom_source_detail::try_retention_rule({EqmomKernelKind::Beta, *c.component, lo, hi, 0, false, false},
                    work.overlap->coordinate(c.segment), enabled ? stats : nullptr, enabled ? &tails : nullptr);
            if (!rule)
                return legacy;
            if (rule->empty())
            {
                if (stats)
                {
                    ++stats->retention_eligible;
                    ++stats->retention_adapted_fallback;
                }
                return legacy;
            }
            if (pool.size() < FilmRules::max_parents)
            {
                pool.push_back({key, std::move(*rule)});
                found = std::prev(pool.end());
            }
            else
            {
                found = pool.begin() + rules.next_parent;
                *found = {key, std::move(*rule)};
                rules.next_parent = (rules.next_parent + 1) % FilmRules::max_parents;
            }
        }
        const auto& candidate = found->nodes;
        // Each decision contribution must be empty, for both directions.
        // Shadow probes are private and cannot affect the authoritative map.
        const auto clear = [&](std::span<const Measure> nodes)
        {
            for (const auto& n : nodes)
            {
                const auto& p = mode == RetentionMode::Shadow
                                    ? freeze_probe({c.segment, c.index, n.mass_kg, n.local, 0., false}, true)
                                    : probe(c, n.local, n.mass_kg);
                const double m = endpoint(p, dissolved);
                if (!(m > guard->low && m < guard->high && (c.segment || m > 4 * lower)))
                    return false;
                if (guard->direction == 0
                        ? m != p.mass
                        : guard->direction * (m - p.mass) <= 32 * std::numeric_limits<double>::epsilon() /
                                                                 work.controls.integration_relative_tolerance * p.mass)
                    return false;
            }
            return true;
        };
        const bool valid = clear(candidate);
        const bool reference = mode != RetentionMode::Shadow || clear(legacy);

        if (stats)
            ++stats->retention_eligible;
        if (!valid || !reference || (mode == RetentionMode::Shadow && candidate.size() > legacy.size()))
        {
            if (stats)
            {
                ++stats->retention_adapted_fallback;
                if (mode == RetentionMode::Shadow && valid != reference)
                    ++stats->retention_shadow_decision_flips;
            }
            return legacy;
        }
        if (stats)
        {
            ++stats->retention_adapted_used;
            stats->retention_legacy_nodes += legacy.size();
            stats->retention_adapted_nodes += candidate.size();
        }
        if (mode == RetentionMode::Shadow)
            return legacy;
        used_parent = true;
        return candidate;
    }

    std::span<const Measure> restricted_rule(FilmComponent& component, double lo, double hi, unsigned retries,
        PositiveRulePolicy policy, bool at_zero_lower = false, bool at_zero_upper = false,
        LegacyReason reason = LegacyReason::Count, WheelerTrial* trial = nullptr)
    {
        const auto kind = work.schema.segments()[component.segment].kernel;
        const auto coordinate = work.overlap ? work.overlap->coordinate(component.segment)
                                             : EqmomSegmentCoordinate{work.schema, component.segment};
        auto& raw = component.positive_rules;
        auto key = rule_key(component, lo, hi, retries, policy, at_zero_lower, at_zero_upper);
        key.k15 = k15 && reason == LegacyReason::Count && !at_zero_lower && !at_zero_upper;
        if (trial)
            key.wheeler = trial->mode;
        // Only a rule independent of the mutable raw-panel cache may
        // cross trials. Otherwise require the same solve and panel history.
        if (const auto found = std::ranges::find_if(rules.entries,
                [&](const auto& entry)
                {
                    return entry.key.lo == key.lo && entry.key.hi == key.hi && entry.key.matches(key) &&
                           (!entry.solve || (entry.solve == solve_id && entry.revision == raw.revision));
                });
            found != rules.entries.end())
        {
            if (trial)
                trial->speculative = found->key.role == FilmRules::Role::Speculative;
            ++rules.hits;
            if (work.panel_stats)
            {
                ++work.panel_stats->cache_hits;
                work.panel_stats->stable_hits += key.lo == key.support_lo || key.hi == key.support_hi;
                work.panel_stats->reused_nodes += found->nodes.size();
            }
            return rules.reuse(*found);
        }
        try
        {
            raw.consulted = false;
            const auto revision = raw.revision;
            if (policy == PositiveRulePolicy::KernelAdapted)
                transient_rule = eqmom_source_detail::routed_positive_rule(
                    {kind, *component.component, lo, hi, 0, at_zero_lower, at_zero_upper}, coordinate, work.panel_stats,
                    &tails, trial);
            else if (at_zero_lower || at_zero_upper)
                transient_rule = eqmom_source_detail::mapped_zero_positive_rule(kind, *component.component, lo, hi,
                    coordinate, at_zero_lower, at_zero_upper, policy, work.panel_stats, &tails, reason);
            else
                transient_rule = eqmom_source_detail::cached_positive_rule(kind, *component.component, lo, hi,
                    coordinate, component.positive_rules, policy, work.panel_stats, &tails, reason,
                    work.overlap && reason == LegacyReason::Count);
            // Omission, failed parents and recursively concatenated rules
            // never become certificates for this interval.
            if (revision == raw.revision && !transient_rule.empty() &&
                transient_rule.capacity() <= FilmRules::max_nodes)
            {
                // Moving cuts can fill the table during the estimator. Recycle
                // old entries so half1 still gets its own repeated restrictions.
                // A returned span is consumed before the next query.
                const auto required = transient_rule.capacity();
                if (required > FilmRules::max_nodes - rules.protected_nodes)
                    return transient_rule;
                if (rules.entries.size() == FilmRules::max_entries || required > FilmRules::max_nodes - rules.nodes)
                {
                    // Evict in batches to amortize moving the surviving descriptors.
                    const auto first = rules.entries.begin() + rules.protected_entries;
                    std::size_t discard = 0;
                    do
                        rules.nodes -= first[discard++].nodes.capacity();
                    while (discard < (rules.entries.size() - rules.protected_entries) / 4 ||
                           required > FilmRules::max_nodes - rules.nodes);
                    if (auto* stats = work.panel_stats)
                    {
                        stats->rule_evictions += discard;
                        for (std::size_t i = 0; i < discard; ++i)
                        {
                            const auto& k = first[i].key;
                            stats->stable_evictions += k.lo == k.support_lo || k.hi == k.support_hi;
                        }
                    }
                    rules.entries.erase(first, first + discard);
                }
                rules.nodes += required;
                if (auto* stats = work.panel_stats)
                {
                    stats->peak_nodes = std::max(stats->peak_nodes, rules.nodes);
                    stats->peak_entries = std::max(stats->peak_entries, rules.entries.size() + 1);
                }
                if (trial && trial->speculative)
                    key.role = FilmRules::Role::Speculative;
                return rules.entries
                    .emplace_back(key, std::move(transient_rule), raw.consulted ? solve_id : 0, revision)
                    .nodes;
            }
            return transient_rule;
        }
        catch (const std::invalid_argument& failure)
        {
            // A cut just above zero can leave a steep density on an
            // interior panel. Resolve its small-scale variation separately
            // using the same positive-rule and native-moment certificates.
            const double mid = lo > 0 && lo < hi / 16 ? std::sqrt(lo) * std::sqrt(hi) : std::midpoint(lo, hi);
            if (retries > 0 && lo < mid && mid < hi)
            {
                auto left = restricted_rule(component, lo, mid, retries - 1, policy, at_zero_lower, false, reason);
                // A noncached span expires on the next query.
                std::vector<Measure> combined(left.begin(), left.end());
                auto right = restricted_rule(component, mid, hi, retries - 1, policy, false, at_zero_upper, reason);
                combined.insert(combined.end(), right.begin(), right.end());
                transient_rule = std::move(combined);
                return transient_rule;
            }
            std::ostringstream diagnostic;
            diagnostic.precision(17);
            diagnostic << failure.what() << " Film panel [" << lo << ',' << hi
                       << "] with weight=" << component.component->weight << " mean=" << component.component->local_mean
                       << " width=" << component.component->width << " start_s=" << work.batch.start_time_s
                       << " dt_s=" << work.batch.duration_s;
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
    }

    struct MissedBand
    {
        std::size_t donor;
        bool forward;
    };

    void append_routed_nodes(FilmComponent& component, double lo, double hi, double dissolved, unsigned remaining,
        std::vector<RoutedNode>& points, bool retention = false, LegacyReason reason = LegacyReason::Count,
        WheelerTrial* comparison = nullptr)
    {
        // At a simple zero of the mapped kg, the new cubic coordinate varies
        // as the cube root of distance from the donor cut. Cluster also when
        // a zero just outside the panel makes the mapped coordinate steep.
        bool at_lower = false, at_upper = false;
        if (has_zero_origin_cubic_destination())
        {
            const double middle = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
            if (middle > 0)
            {
                at_lower = endpoint(probe(component, lo), dissolved) < middle / 4;
                at_upper = endpoint(probe(component, hi), dissolved) < middle / 4;
            }
        }
        // Legacy remains the comparator unless the entire panel proves
        // an empty transfer contribution and the candidate certifies.
        // When only the final comparison remains, use the reference rule
        // for both its parent and children. Sharp features and mapped zero
        // preimages then have the original resolution before exhaustion.
        const auto policy = retention || reason != LegacyReason::Count || remaining <= 1 ? PositiveRulePolicy::Legacy
                                                                                         : work.routed_policy;
        if (!retention && policy == PositiveRulePolicy::Legacy && reason == LegacyReason::Count)
            reason = remaining <= 1 ? LegacyReason::FinalDepth : LegacyReason::Explicit;
        std::span<const Measure> nodes;
        const auto standard = [&]
        {
            if (!comparison || policy != PositiveRulePolicy::KernelAdapted || at_lower || at_upper)
                return restricted_rule(component, lo, hi, remaining, policy, at_lower, at_upper, reason);
            WheelerTrial child{comparison->mode, component.segment};
            auto rule = restricted_rule(component, lo, hi, remaining, policy, false, false, reason, &child);
            comparison->speculative |= child.speculative;
            return rule;
        };
        if (retention && work.panel_stats)
            ++work.panel_stats->retention_total;
        if (retention && enclosed && remaining > 1 && !at_lower && !at_upper &&
            work.routed_policy == PositiveRulePolicy::KernelAdapted)
        {
            if (mode == RetentionMode::Shadow)
                nodes = standard();
            try
            {
                nodes = retention_parent(component, lo, hi, dissolved, remaining, nodes);
            }
            catch (...)
            {
                // A speculative bound or probe cannot replace a Legacy
                // result or change which ordinary failure is reported.
            }
            if (nodes.empty() && mode == RetentionMode::Enabled)
                nodes = standard();
        }
        else
            nodes = standard();
        if (auto* stats = work.panel_stats; stats && !nodes.empty())
        {
            if (!retention)
            {
                using Domain = eqmom_source_detail::FilmPanelDomain;
                const auto kind = work.schema.segments()[component.segment].kernel;
                const bool right = kind == EqmomKernelKind::Beta ? hi == 1. : !std::isfinite(hi);
                const auto domain =
                    at_lower || at_upper ? Domain::Mapped
                    : lo == 0 && right   ? Domain::Full
                    : !std::isfinite(hi) ? Domain::InfiniteTail
                    : eqmom_source_detail::kernel_panel_peak({kind, *component.component, lo, hi, 0, false, false})
                        ? Domain::Peak
                    : lo == 0 ? Domain::Left
                    : right   ? Domain::Right
                              : Domain::Interior;
                ++stats->routed_domains[static_cast<std::size_t>(domain)];
            }
            ++(retention ? stats->retention_rules : stats->routed_rules);
            (retention ? stats->retention_nodes : stats->routed_nodes) += nodes.size();
        }
        points.reserve(points.size() + nodes.size());
        for (const auto& node : nodes)
        {
            const auto& p = probe(component, node.local, node.mass_kg);
            const double mass = endpoint(p, dissolved);
            if (!work.overlap->retention.empty())
            {
                const auto r = component.segment;
                const auto& decision = work.overlap->retention[r];
                const auto segments = work.schema.segments();
                if (decision.forward &&
                    (mass >= segments[r].upper_mass_kg ||
                        (node.local < component.forward_start && mass > segments[r + 1].lower_mass_kg)))
                    throw MissedBand{r, true};
                if (decision.backward &&
                    (mass <= segments[r].lower_mass_kg ||
                        (node.local > component.backward_end && mass < segments[r - 1].upper_mass_kg)))
                    throw MissedBand{r, false};
            }
            points.push_back({{&p, node.weight, mass}, {p.mass, mass}});
        }
    }

    std::span<const double> routed_signature(
        const FilmComponent& component, std::span<const RoutedNode> nodes, int shift, std::vector<double>& result)
    {
        const auto orders = work.schema.total_moment_width();
        const auto joins = work.forward.size();
        auto& sums = signature_sums;
        sums.assign(orders + 4 * joins + 5, Sum{});
        for (const auto& node : nodes)
        {
            const auto& p = *node.probe;
            signature_packet(
                work.schema, *work.overlap, sums, component.segment, p.local, node.geometry, node.weight, shift);
        }
        values(sums, result);
        return result;
    }

    void resolve_interior_breaks(const FilmComponent& component, std::span<const RoutedNode> fine, double lo, double hi,
        double dissolved, Cuts& cuts)
    {
        cuts.clear();
        if (fine.size() < 2)
            return;
        const auto [least, greatest] = std::ranges::minmax_element(fine, {}, &RoutedNode::mass);
        const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
        const auto drive_at = [&](const FilmProbe& p) { return driving_force(p, dissolved); };
        auto& brackets = brackets_scratch;
        auto& masses = masses_scratch;
        auto& drives = drives_scratch;
        brackets.clear();
        masses.clear();
        drives.clear();
        brackets.reserve(fine.size());
        masses.reserve(fine.size());
        drives.reserve(fine.size());
        for (const auto& node : fine)
        {
            brackets.push_back(*node.probe);
            masses.push_back(node.mass);
            drives.push_back(drive_at(*node.probe));
        }
        for (const double kg : edges)
            if (least->mass < kg && kg <= greatest->mass)
                preimages(component, masses, mass_at, kg, cuts, false, nullptr, brackets, lo, hi);
        const auto [min_drive, max_drive] = std::ranges::minmax(drives);
        if (min_drive < 0 && max_drive > 0)
            preimages(component, drives, drive_at, 0., cuts, false, nullptr, brackets, lo, hi);
        sort_cuts(cuts);
    }

    // Use the original law only to locate the predictor switch. The centered
    // law still supplies all coefficients on both sides of the cut.
    void predictor_cuts(
        const FilmComponent& component, std::span<const RoutedNode> nodes, double lo, double hi, Cuts& cuts) const
    {
        const auto* centered = law.values.target<CenteredFilmLaw>();
        if (!centered || nodes.size() < 2)
            return;
        const auto r = component.segment;
        const auto& spec = work.schema.segments()[r];
        const auto coordinate = work.overlap->coordinate(r);
        const auto inside = [&](double x)
        {
            // Evaluate only the explicit predictor. A mass one ulp below the
            // cut need not have a representable interior inverse coordinate.
            const EqmomSecondaryPoint donor{r, component.index, coordinate.local_to_physical_mass_kg(x), x, 1., false};
            const double predicted = centered->predict(donor, centered->law(donor, spec.law_regime_tag));
            return work.schema.segment_supports_mass(r, predicted);
        };
        bool previous = inside(nodes.front().probe->local);
        for (std::size_t i = 1; i < nodes.size(); ++i)
        {
            double left = nodes[i - 1].probe->local, right = nodes[i].probe->local;
            const bool current = inside(right);
            if (current == previous)
                continue;
            while (std::nextafter(left, right) < right)
            {
                const double mid = std::midpoint(left, right);
                (inside(mid) == previous ? left : right) = mid;
            }
            film_cut(cuts, lo, hi, std::midpoint(left, right));
            previous = current;
        }
        sort_cuts(cuts);
    }

    struct PredictorPartition
    {
        Cuts cuts;
    };

    void append_routed_rule(FilmComponent& component, double lo, double hi, double dissolved, unsigned remaining,
        std::span<const RoutedNode> coarse, bool allow_partition)
    {
        if (coarse.empty())
            return;
        const double mid = std::midpoint(lo, hi);
        if (!(remaining > 0 && lo < mid && mid < hi))
        {
            // Binary scaling cannot recover bits already lost in a node
            // weight. Only a failed, negligible subnormal restriction can
            // be omitted here, even if one sibling returned no nodes.
            Sum count;
            for (const auto& node : coarse)
                count += node.weight;
            if (count.value() < std::numeric_limits<double>::min() &&
                eqmom_source_detail::negligible_subnormal_count(
                    work.schema.segments()[component.segment].kernel, *component.component, lo, hi))
                return;
            std::ostringstream diagnostic;
            diagnostic.precision(std::numeric_limits<double>::max_digits10);
            diagnostic << "EQMOM film quadrature did not resolve destination moments and gross join transfers on donor "
                       << component.segment << ", primary " << component.index << ", panel [" << lo << ", " << hi
                       << "] at dissolved increment " << dissolved << '.';
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
        auto& [fine, breaks] = levels[remaining - 1];
        fine.clear();
        // A finite cubic origin has a large inverse slope near the minimum.
        // Keep reference resolution when the parent samples this boundary layer.
        const bool near_minimum =
            lower > 0 && component.segment == 0 &&
            work.schema.segment_coordinate(0) == EqmomCoordinateKind::CubeRootPhysicalMass &&
            std::ranges::any_of(coarse, [&](const RoutedNode& p) { return p.mass > lower && p.mass / 4 < lower; });
        // Gross transfer uses the difference of two rounded masses. When
        // the allowed change in that difference is only a few mass ulps
        // across the entire panel, preserve the reference sampling grid.
        // This is only a dispatch test. No tolerance is added to the ledger.
        const double cancellation_limit =
            32 * std::numeric_limits<double>::epsilon() / work.controls.integration_relative_tolerance;
        const bool cancellation =
            std::ranges::all_of(coarse, [&](const RoutedNode& p)
                { return std::abs(p.mass - p.probe->mass) <= cancellation_limit * p.probe->mass; }) &&
            std::ranges::any_of(coarse, [](const RoutedNode& p) { return p.mass != p.probe->mass; });
        const auto reference_children = near_minimum   ? LegacyReason::NearMinimum
                                        : cancellation ? LegacyReason::Cancellation
                                                       : LegacyReason::Count;
        // Only sibling probes may speculate. A coarse rule is always
        // authoritative, including one rebuilt at an interior break.
        WheelerTrial attempt{wheeler, component.segment};
        WheelerTrial* trial = attempt.order() && component.probe_index < base_components &&
                                      work.schema.segments()[component.segment].kernel == EqmomKernelKind::Beta &&
                                      reference_children == LegacyReason::Count && remaining > 2
                                  ? &attempt
                                  : nullptr;
        std::size_t split;
        for (;;)
        {
            try
            {
                append_routed_nodes(
                    component, lo, mid, dissolved, remaining - 1, fine, false, reference_children, trial);
                split = fine.size();
                append_routed_nodes(
                    component, mid, hi, dissolved, remaining - 1, fine, false, reference_children, trial);
                // A single empty child still requires comparison.
                if (fine.empty())
                    return;
                resolve_interior_breaks(component, fine, lo, hi, dissolved, breaks);
                if (breaks.empty())
                {
                    // Lift both rules only when the peak is below one. Scaling down
                    // can round a positive subnormal packet to zero before routing.
                    // Keep the original weights for material, replay and publication.
                    double peak = 0.;
                    for (const auto& node : coarse)
                        peak = std::max(peak, node.weight);
                    for (const auto& node : fine)
                        peak = std::max(peak, node.weight);
                    const int shift = peak > 0 ? std::max(0, -std::ilogb(peak)) : 0;
                    // A local match at the ordinary gate can still amplify
                    // through repeated film updates (Step 12 and Run 29).
                    // Reserve four bits of margin only for speculation.
                    const double tolerance =
                        work.controls.integration_relative_tolerance / (attempt.speculative ? 16 : 1);
                    const auto a = routed_signature(component, coarse, shift, coarse_values);
                    const auto b = routed_signature(component, fine, shift, fine_values);
                    if (same_signature(a, b, tolerance) ||
                        (split_signature && reference_children == LegacyReason::Count && remaining > 2 &&
                            same_routed_signature(a, b, tolerance, work.schema.total_moment_width(), work.pre.number,
                                work.pre.scaled_mass * work.schema.mass_scale_kg(), shift)))
                    {
                        routed.insert(routed.end(), fine.begin(), fine.end());
                        used_wheeler |= attempt.speculative;
                        return;
                    }
                }
            }
            catch (...)
            {
                // In particular a speculative MissedBand must not change
                // retention. Let the ordinary probes determine precedence.
                if (!attempt.speculative)
                    throw;
            }
            if (!attempt.speculative)
                break;
            // Discard both children before descending, with no depth debit.
            if (work.panel_stats)
                ++work.panel_stats->wheeler_unwinds;
            trial = nullptr;
            attempt.speculative = false;
            fine.clear();
            breaks.clear();
        }
        // Keep every successful ordinary comparison unchanged. Only a
        // failed final comparison can request a different initial partition.
        if (allow_partition && remaining == 1 && breaks.empty())
        {
            predictor_cuts(component, fine, lo, hi, breaks);
            if (!breaks.empty())
                throw PredictorPartition{std::move(breaks)};
        }
        if (!breaks.empty())
        {
            if (used_parent)
                throw RetryLegacy{};
            breaks.push_back(hi);
            for (const double end : breaks)
            {
                fine.clear();
                append_routed_nodes(component, lo, end, dissolved, remaining - 1, fine);
                append_routed_rule(component, lo, end, dissolved, remaining - 1, fine, allow_partition);
                lo = end;
            }
            return;
        }
        append_routed_rule(component, lo, mid, dissolved, remaining - 1, std::span{fine}.first(split), allow_partition);
        append_routed_rule(
            component, mid, hi, dissolved, remaining - 1, std::span{fine}.subspan(split), allow_partition);
    }

    std::pair<double, double> evaluate(double dissolved, std::span<const Partition> partitions,
        std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples, bool trial)
    {
        // An interior reversal missed by the initial probes invalidates the donor bound.
        // Restart the whole trial without retention in that direction, never just one panel.
        for (;;)
            try
            {
                return evaluate_panels(dissolved, partitions, points, samples, trial);
            }
            catch (const MissedBand& missed)
            {
                if (used_parent)
                    throw RetryLegacy{};
                auto& decision = work.overlap->retention[missed.donor];
                (missed.forward ? decision.forward : decision.backward) = false;
            }
    }

    std::pair<double, double> evaluate_panels(double dissolved, std::span<const Partition> partitions,
        std::vector<EqmomSecondaryPoint>& points, std::vector<FilmSample>& samples, bool trial)
    {
        points.clear();
        samples.clear();
        Sum balance, slope;
        FilmMaterial material;
        balance += dissolved;
        if (!incremental)
            balance += -available;
        if (budget)
            balance += budget->debit;
        bool all_exit = true;
        slope += 1.;
        bool defer = false;
        const auto accumulate = [&](const EqmomSecondaryPoint& point, double mass, double alpha)
        {
            material.add(point.weight, point.physical_mass_kg, mass, lower, work.overlap.has_value());
            if (mass >= lower && !(work.overlap && mass == lower && mass < point.physical_mass_kg))
                slope += point.weight * (midpoint ? .5 * alpha : alpha);
        };
        const auto add = [&](const EqmomSecondaryPoint& point, const FilmProbe& p, double mass,
                             eqmom_source_detail::FilmReceiver receiver = {})
        {
            const bool exhausted = mass <= 0 && p.alpha > 0;
            all_exit &= exhausted || mass < lower || (work.overlap && mass == lower && mass < p.mass);
            if (!trial)
            {
                const double exchange = p.alpha * driving_force(p, dissolved);
                const double per_bubble = exhausted ? -(point.physical_mass_kg / molar_mass) : exchange;
                const double amount = point.weight * per_bubble;
                points.push_back(point);
                samples.push_back(
                    {p.alpha, p.equilibrium, amount, exhausted ? 0. : mass, exhausted, per_bubble, receiver});
            }
            if (!defer)
                accumulate(point, exhausted ? 0. : mass, p.alpha);
            return mass;
        };
        std::size_t atom_index = 0;
        const auto append_atoms = [&](std::size_t end)
        {
            while (atom_index < end)
            {
                const auto& [point, node] = atoms[atom_index++];
                add(*point, node, endpoint(node, dissolved));
            }
        };
        const auto finish_base = [&]
        {
            append_atoms(base_atoms);
            work.base_points = points.size();
        };
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            if (i == base_components)
                finish_base();
            if (i >= base_components)
                append_atoms(preceding_atoms[i - base_components]);
            auto& component = components[i];
            const auto coordinate = work.overlap ? work.overlap->coordinate(component.segment)
                                                 : EqmomSegmentCoordinate{work.schema, component.segment};
            // A cubic Beta1 base has one continuous component. Its full
            // restriction spans all routed panels. Fresh birth bands and
            // the following atom ranges belong to separate cohorts.
            const auto begin = points.size();
            defer = !trial && i < base_components && coordinate.cubic_beta1();
            const auto kind = work.schema.segments()[component.segment].kernel;
            const auto& [cuts, has_lower_cut, coarse] = partitions[i];
            std::vector<FilmComponent::Panel> panels;
            if (!work.overlap)
                panels.reserve(cuts.size() - 1);
            for (std::size_t j = 1; j < cuts.size(); ++j)
            {
                const double lo = cuts[j - 1], hi = cuts[j];
                if (work.overlap)
                {
                    const auto depth = work.controls.max_panel_refinements;
                    routed.clear();
                    try
                    {
                        append_routed_rule(component, lo, hi, dissolved, depth, coarse[j - 1], depth > 1);
                    }
                    catch (PredictorPartition& partition)
                    {
                        // Replace the first bisection with the physical cut.
                        // Discard all siblings and charge the same depth.
                        routed.clear();
                        partition.cuts.push_back(hi);
                        double start = lo;
                        std::vector<RoutedNode> parent;
                        for (double end : partition.cuts)
                        {
                            parent.clear();
                            append_routed_nodes(component, start, end, dissolved, depth - 1, parent);
                            append_routed_rule(component, start, end, dissolved, depth - 1, parent, false);
                            start = end;
                        }
                    }
                    for (const auto& node : routed)
                    {
                        const auto& p = *node.probe;
                        add({component.segment, component.index, p.mass, p.local, node.weight, false}, p, node.mass,
                            node.receiver);
                    }
                    continue;
                }
                const double representative = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
                // A monotone map with one lower cut has no surviving mass or
                // fixed-route slope on its left panel. Debit the original kg.
                if (trial && has_lower_cut && representative < lower)
                {
                    const auto moments = eqmom_source_detail::cached_restricted_moments(
                        kind, *component.component, lo, hi, tails, work.panel_stats);
                    if (moments[0] == 0 && std::ranges::any_of(moments, [](double m) { return m > 0; }))
                        throw Failure{IntegrationFailure, "EQMOM lower-exit count underflowed."};
                    material.subtract_lower_exit_mass(coordinate, moments);
                    continue;
                }
                auto& panel = panels.emplace_back(lo, hi);
                const auto previous = std::ranges::find_if(
                    component.panels, [=](const auto& saved) { return saved.lo == lo && saved.hi == hi; });
                if (previous != component.panels.end())
                {
                    panel.nodes = std::move(previous->nodes);
                    component.panels.erase(previous);
                }
                else
                {
                    // Native weight matching applies to the entire restriction.
                    // The unchanged abscissae can still retain their film probes.
                    std::span<const FilmComponent::Node> cached;
                    const auto previous_survivors = std::ranges::find(component.panels, hi, &FilmComponent::Panel::hi);
                    if (previous_survivors != component.panels.end())
                        cached = previous_survivors->nodes;
                    for (const auto& node : restricted_rule(
                             component, lo, hi, work.controls.max_panel_refinements, PositiveRulePolicy::Legacy))
                    {
                        while (!cached.empty() && cached.front().probe->local < node.local)
                            cached = cached.subspan(1);
                        const auto* p = !cached.empty() && cached.front().probe->local == node.local
                                            ? cached.front().probe
                                            : &probe(component, node.local, node.mass_kg);
                        panel.nodes.push_back({p, node.weight});
                    }
                }
                for (const auto& node : panel.nodes)
                {
                    const auto& p = *node.probe;
                    const EqmomSecondaryPoint point{
                        component.segment, component.index, p.mass, p.local, node.weight, false};
                    const double mass = add(point, p, endpoint(p, dissolved));
                    require((mass < lower) == (representative < lower), IntegrationFailure,
                        "EQMOM continuous film panel straddles the lower boundary.");
                    require(work.schema.owning_segment(mass) == work.schema.owning_segment(representative),
                        IntegrationFailure, "EQMOM continuous film panel straddles a segment boundary.");
                }
            }
            if (defer)
            {
                const auto& base = work.base ? work.measure.start->base : work.pre.moments;
                match_film_base(coordinate, base.segment(work.schema, component.segment),
                    std::span{points}.subspan(begin), work.controls.integration_relative_tolerance, &work,
                    std::span{samples}.subspan(begin));
                for (auto j = begin; j < points.size(); ++j)
                {
                    auto& sample = samples[j];
                    sample.amount = points[j].weight * sample.per_bubble_amount;
                    accumulate(points[j], sample.mass, sample.alpha);
                }
                defer = false;
            }
            component.panels = std::move(panels);
        }
        if (work.overlap)
        {
            if (components.size() == base_components)
                finish_base();
            append_atoms(atoms.size());
        }
        else
            for (const auto& p : work.pre.rule.points)
            {
                if (p.segment_index == 0 &&
                    work.pre.inversion.segments[0].components[p.primary_component_index].width > 0)
                    continue;
                const auto node = freeze_probe(p);
                add(p, node, endpoint(node, dissolved));
            }
        // The native inventory owns the debit on complete exhaustion. The
        // allocated film and outlet packets must independently certify it.
        if (budget && all_exit)
            balance += -work.pre.moles[species];
        else
            for (const auto& group : material.groups(work.schema, species))
                balance += group.family_moles;
        return {balance.value(), slope.value()};
    }

    void certify_predecessor(std::span<const EqmomSecondaryPoint> points) const
    {
        MomentSums reconstructed(work.schema.total_moment_width());
        for (const auto& point : points)
        {
            const auto r = point.segment_index;
            const auto coordinate = work.overlap ? work.overlap->coordinate(r) : EqmomSegmentCoordinate{work.schema, r};
            add_atom(coordinate,
                std::span{reconstructed}.subspan(work.schema.moment_offset(r), work.schema.moment_width(r)),
                point.local_coordinate, point.weight);
        }
        for (std::size_t k = 0; k < reconstructed.size(); ++k)
            require(agrees(reconstructed[k].value(), work.pre.moments.moments[k], roundoff), IntegrationFailure,
                "EQMOM continuous film panels do not reproduce the predecessor moments.");
    }
};
} // namespace

void add_film_signature(const EqmomPopulationSchema& schema, const eqmom_source_detail::EqmomOverlap& overlap,
    MomentSums& sums, std::size_t donor, double local, double before, double after, double original_weight, int shift)
{
    signature_packet(schema, overlap, sums, donor, local, {before, after}, original_weight, shift);
}

static void signature_packet(const EqmomPopulationSchema& schema, const eqmom_source_detail::EqmomOverlap& overlap,
    MomentSums& sums, std::size_t donor, double local, const eqmom_source_detail::FilmGeometry& geometry,
    double original_weight, int shift)
{
    const auto orders = schema.total_moment_width();
    const auto joins = schema.segments().size() - 1;
    const auto& start = geometry.start;
    const auto& finish = geometry.finish;
    const double before = start.kg(), mass = finish.kg();
    const double count = std::scalbn(original_weight, shift);
    const auto add_packet = [&](const EqmomSegmentCoordinate& coordinate, std::size_t r, double y, double weight)
    { add_atom(coordinate, std::span{sums}.subspan(schema.moment_offset(r), schema.moment_width(r)), y, weight); };
    if (mass == before)
    {
        add_packet(overlap.coordinate(donor), donor, local, count);
        return;
    }

    const auto route = overlap.route(donor, start, finish, count);
    // Correction packets visit the same join with the same displacement.
    std::size_t last_join = joins;
    double crossing = 0.;
    const auto traffic = [&](std::size_t recipient, double weight)
    {
        for_each_join(donor, recipient,
            [&](std::size_t join, bool forward)
            {
                const auto offset = orders + 4 * join + (forward ? 0 : 2);
                sums[offset] += weight;
                if (join != last_join)
                {
                    crossing = overlap.crossing_mass_kg(join, start, finish);
                    last_join = join;
                }
                add_product(sums[offset + 1], weight, crossing);
            });
    };
    route.for_each_segment(
        [&](std::size_t r, const auto& packet)
        {
            const auto coordinate = overlap.coordinate(r);
            const double y = geometry.coordinate(coordinate);
            packet.for_each(
                [&](double weight)
                {
                    add_packet(coordinate, r, y, weight);
                    traffic(r, weight);
                });
        });
    const auto material = orders + 4 * joins;
    if (route.outlet == OverlapOutlet::Lower)
    {
        sums[material + 2] += count;
        add_product(sums[material + 3], count, before);
    }
    else
    {
        const double change = mass - before;
        add_product(sums[material + (change < 0)], count, std::abs(change));
        if (route.outlet == OverlapOutlet::Upper)
        {
            sums[material + 4] += count;
            traffic(schema.segments().size() - 1, count);
        }
    }
}

bool solve_continuous_film(SourceWork& work, std::size_t species, double available, bool complete_dissolution,
    FilmCoefficientReuse* reuse, double& solved, std::vector<EqmomSecondaryPoint>& points,
    std::vector<FilmSample>& samples, BirthBudget* budget)
{
    if (work.overlap || budget)
    {
        auto setting = retention_mode();
        auto peak = work.overlap ? wheeler_mode(*work.batch.film) : WheelerMode::Off;
        const auto original = budget ? *budget : BirthBudget{};
        for (;;)
        {
            ContinuousFilm continuous(work, species, available, reuse, budget, setting, peak);
            try
            {
                solved = continuous.solve(0., points, samples);
                return true;
            }
            catch (...)
            {
                // An accepted comparison can perturb a later dissolved iterate.
                // Replay the entire solve before reporting any such failure.
                if (continuous.used_wheeler)
                {
                    peak = WheelerMode::Off;
                    if (work.panel_stats)
                        ++work.panel_stats->wheeler_unwinds;
                }
                else if (continuous.used_parent)
                {
                    setting = RetentionMode::Off;
                    peak = WheelerMode::Off;
                }
                else
                    throw;
                if (budget)
                    *budget = original;
                work.overlap->retention.clear();
            }
        }
    }
    const auto& schema = work.schema;
    if (complete_dissolution && schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum &&
        schema.segments().front().kernel == EqmomKernelKind::Beta)
    {
        ContinuousFilm continuous(work, species, available, reuse);
        if (continuous.crosses_lower(solved, samples))
        {
            solved = continuous.solve(solved, points, samples);
            return true;
        }
    }
    return false;
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail
