/** @file EqmomPopulationContinuousFilm.cc
 * @brief Continuous film probes, dissolved root solve, and panel certificates.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"

#include "MoM/details/EqmomSourceReceipts.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <memory_resource>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_source_detail::FilmMaterial;
using eqmom_source_detail::OverlapOutlet;
using enum EqmomEventStatus;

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

// A typical active attempt inserts about 350 probe nodes. Bound the pooled
// storage itself; a larger map keeps its ordinary allocation and lifetime.
class FilmProbeStorage final : public std::pmr::memory_resource
{
    alignas(std::max_align_t) std::array<std::byte, 24 * 1024> buffer;
    std::size_t used = 0;

    void* do_allocate(std::size_t bytes, std::size_t alignment) override
    {
        const auto size = std::max(bytes, std::size_t{1});
        auto space = buffer.size() - used;
        void* next = buffer.data() + used;
        if (std::align(alignment, size, next, space))
        {
            used = buffer.size() - space + size;
            return next;
        }
        return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }

    void do_deallocate(void* address, std::size_t bytes, std::size_t alignment) override
    {
        const std::less<const void*> before;
        if (before(address, buffer.data()) || !before(address, buffer.data() + buffer.size()))
            std::pmr::new_delete_resource()->deallocate(address, bytes, alignment);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }

public:
    FilmProbeStorage() = default;
    FilmProbeStorage(const FilmProbeStorage&) = delete;
    FilmProbeStorage& operator=(const FilmProbeStorage&) = delete;
};

// The canonical predecessor quadrature remains the thermal state anchor.
// These positive restricted rules are donor atoms for the film allocations only.
class ContinuousFilm
{
    struct RoutedNode
    {
        const FilmProbe* probe;
        double weight, mass;
    };
    struct Partition
    {
        Cuts cuts;
        bool has_lower_cut = false;
        std::vector<std::vector<RoutedNode>> coarse;
    };

public:
    ContinuousFilm(
        SourceWork& w, std::size_t s, double old_moles, FilmCoefficientReuse* reuse, BirthBudget* births = nullptr)
        : work(w), law(*w.batch.film), coefficient_reuse(reuse), budget(births), incremental(w.overlap || births),
          available(old_moles), molar_mass(w.schema.catalog().species()[s].molarMass),
          lower(w.schema.segments().front().lower_mass_kg),
          limit(incremental ? w.pre.moles[s] : old_moles + w.pre.moles[s]), species(s)
    {
        const std::size_t donors = work.overlap ? work.schema.segments().size() : 1;
        if (work.overlap)
        {
            allow_acceleration = false;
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
        for (std::size_t r = 0; r < donors; ++r)
        {
            const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
            const auto& spec = work.schema.segments()[r];
            const auto& inverted = work.pre.inversion.segments[r];
            const auto primary = std::span{inverted.components}.first(inverted.active_components);
            for (std::size_t i = 0; i < primary.size(); ++i)
            {
                const auto& kernel = primary[i];
                if (!(kernel.width > 0))
                    continue;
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
                for (const auto& p : work.pre.rule.segment(r))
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
            }
        }
        if (work.overlap)
            for (const auto& point : work.pre.rule.points)
                if (point.is_dirac)
                    atoms.emplace_back(&point, freeze_probe(point));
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
            const auto masses = probe_values(component, mass_at);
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
    FilmCoefficientReuse* coefficient_reuse;
    BirthBudget* budget;
    bool incremental;
    double available, molar_mass, lower, limit;
    std::size_t species;
    bool allow_acceleration = true;
    Cuts edges;
    std::vector<FilmComponent> components;
    std::vector<std::pair<const EqmomSecondaryPoint*, FilmProbe>> atoms;
    // Probes live through both root methods. A map rehash preserves references to
    // them, and the attempt releases all node storage together after the solve.
    FilmProbeStorage probe_storage;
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

    const FilmProbe& probe(const FilmComponent& component, double local) const
    {
        auto& values_at = rates[component.probe_index];
        if (const auto found = values_at.find(local); found != values_at.end())
            return found->second;
        const auto coordinate = EqmomSegmentCoordinate{work.schema, component.segment};
        const double mass = coordinate.local_to_physical_mass_kg(local);
        require(nonnegative(mass), IntegrationFailure, "EQMOM continuous film has an unresolved physical abscissa.");
        // A probe at the excluded zero endpoint uses the first positive kg for the law.
        const double law_mass = mass == 0 ? std::numeric_limits<double>::denorm_min() : mass;
        const double law_local = mass == 0 ? coordinate.physical_mass_kg_to_local(law_mass) : local;
        auto p = freeze_probe({component.segment, component.index, law_mass, law_local, 1., false});
        p.local = local;
        p.mass = mass;
        return values_at.emplace(local, p).first->second;
    }

    FilmProbe freeze_probe(const EqmomSecondaryPoint& point) const
    {
        const auto values = film_values(work, point, coefficient_reuse);
        const double alpha = (work.batch.duration_s / law.liquid_volume_m3) * values.coefficient_m_per_s *
                             values.transfer_area_m2;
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
            return std::fma(-law.liquid_volume_m3, p.equilibrium, dissolved);
        if (p.alpha == 0)
            return 0.;
        if (budget && dissolved == budget->threshold_increment)
            return law.liquid_volume_m3 * (*work.batch.birth_equilibrium_mol_per_m3 - p.equilibrium);
        Sum drive = p.initial_drive;
        drive += dissolved;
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
    static std::vector<double> probe_values(const FilmComponent& component, ValueAt value_at)
    {
        std::vector<double> values;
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
        { return eqmom_restricted_moments(spec.kernel, *component.component, lo, hi)[0]; };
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
            coarse.clear();
            for (std::size_t j = 1; j < cuts.size(); ++j)
            {
                const double lo = cuts[j - 1], hi = cuts[j];
                auto& panel = coarse.emplace_back();
                // Preserve the represented Beta2 rule for in-support motion.
                // A separated exit still needs its own positive-rule certificate.
                if (hi <= rule.support_lo || lo >= rule.support_hi)
                {
                    const double mass = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
                    if (spec.lower_mass_kg < mass && mass < spec.upper_mass_kg)
                        continue;
                }
                panel = routed_nodes(component, lo, hi, dissolved, work.controls.max_panel_refinements);
                for (const auto& node : panel)
                    accumulate(component.segment, *node.probe, node.mass, node.weight, false);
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
            const auto masses = probe_values(component, mass_at);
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
                const auto drives = probe_values(component, drive_at);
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

    std::vector<Measure> restricted_rule(FilmComponent& component, double lo, double hi, unsigned retries,
        bool at_zero_lower = false, bool at_zero_upper = false) const
    {
        const auto kind = work.schema.segments()[component.segment].kernel;
        const auto coordinate = EqmomSegmentCoordinate{work.schema, component.segment};
        try
        {
            if (at_zero_lower || at_zero_upper)
                return eqmom_source_detail::mapped_zero_positive_rule(
                    kind, *component.component, lo, hi, coordinate, at_zero_lower, at_zero_upper);
            return eqmom_source_detail::cached_positive_rule(
                kind, *component.component, lo, hi, coordinate, component.positive_rules);
        }
        catch (const std::invalid_argument& failure)
        {
            // A cut just above zero can leave a steep density on an
            // interior panel. Resolve its small-scale variation separately
            // using the same positive-rule and native-moment certificates.
            const double mid = lo > 0 && lo < hi / 16 ? std::sqrt(lo) * std::sqrt(hi) : std::midpoint(lo, hi);
            if (retries > 0 && lo < mid && mid < hi)
            {
                auto left = restricted_rule(component, lo, mid, retries - 1, at_zero_lower, false);
                auto right = restricted_rule(component, mid, hi, retries - 1, false, at_zero_upper);
                left.insert(left.end(), right.begin(), right.end());
                return left;
            }
            std::ostringstream diagnostic;
            diagnostic.precision(17);
            diagnostic << failure.what() << " Film panel [" << lo << ',' << hi << "] with weight="
                       << component.component->weight << " mean=" << component.component->local_mean
                       << " width=" << component.component->width
                       << " start_s=" << work.batch.start_time_s << " dt_s=" << work.batch.duration_s;
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
    }

    struct MissedBand
    {
        std::size_t donor;
        bool forward;
    };

    std::vector<RoutedNode> routed_nodes(
        FilmComponent& component, double lo, double hi, double dissolved, unsigned remaining) const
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
        const auto nodes = restricted_rule(component, lo, hi, remaining, at_lower, at_upper);
        std::vector<RoutedNode> points;
        points.reserve(nodes.size());
        for (const auto& node : nodes)
        {
            const auto& p = probe(component, node.local);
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
            points.push_back({&p, node.weight, mass});
        }
        return points;
    }

    std::vector<double> routed_signature(
        const FilmComponent& component, std::span<const RoutedNode> nodes, int shift) const
    {
        const auto orders = work.schema.total_moment_width();
        const auto joins = work.forward.size();
        MomentSums sums(orders + 4 * joins + 5);
        for (const auto& node : nodes)
        {
            const auto& p = *node.probe;
            add_film_signature(
                work.schema, *work.overlap, sums, component.segment, p.local, p.mass, node.mass, node.weight, shift);
        }
        return values(sums);
    }

    Cuts resolve_interior_breaks(const FilmComponent& component, std::span<const RoutedNode> fine, double lo,
        double hi, double dissolved) const
    {
        Cuts cuts;
        if (fine.size() < 2)
            return cuts;
        const auto [least, greatest] = std::ranges::minmax_element(fine, {}, &RoutedNode::mass);
        const auto mass_at = [&](const FilmProbe& p) { return endpoint(p, dissolved); };
        const auto drive_at = [&](const FilmProbe& p) { return driving_force(p, dissolved); };
        std::vector<FilmProbe> brackets;
        std::vector<double> masses, drives;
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
        return cuts;
    }

    std::vector<RoutedNode> routed_rule(FilmComponent& component, double lo, double hi, double dissolved,
        unsigned remaining, const std::vector<RoutedNode>& coarse) const
    {
        if (coarse.empty())
            return {};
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
                return {};
            std::ostringstream diagnostic;
            diagnostic.precision(std::numeric_limits<double>::max_digits10);
            diagnostic << "EQMOM film quadrature did not resolve destination moments and gross join transfers on donor "
                       << component.segment << ", primary " << component.index << ", panel [" << lo << ", " << hi
                       << "] at dissolved increment " << dissolved << '.';
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
        auto left = routed_nodes(component, lo, mid, dissolved, remaining - 1);
        auto right = routed_nodes(component, mid, hi, dissolved, remaining - 1);
        // Both children independently passed the positive rule's empty
        // restriction checks. A single empty child still requires comparison.
        if (left.empty() && right.empty())
            return {};
        std::vector<RoutedNode> fine;
        fine.reserve(left.size() + right.size());
        fine.insert(fine.end(), left.begin(), left.end());
        fine.insert(fine.end(), right.begin(), right.end());
        auto breaks = resolve_interior_breaks(component, fine, lo, hi, dissolved);
        if (!breaks.empty())
        {
            fine.clear();
            breaks.push_back(hi);
            for (const double end : breaks)
            {
                auto rule = routed_rule(component, lo, end, dissolved, remaining - 1,
                    routed_nodes(component, lo, end, dissolved, remaining - 1));
                fine.insert(fine.end(), rule.begin(), rule.end());
                lo = end;
            }
            return fine;
        }
        // Lift both rules only when the peak is below one. Scaling down
        // can round a positive subnormal packet to zero before routing.
        // Keep the original weights for material, replay and publication.
        double peak = 0.;
        for (const auto& node : coarse)
            peak = std::max(peak, node.weight);
        for (const auto& node : fine)
            peak = std::max(peak, node.weight);
        const int shift = peak > 0 ? std::max(0, -std::ilogb(peak)) : 0;
        if (same_signature(routed_signature(component, coarse, shift), routed_signature(component, fine, shift),
                work.controls.integration_relative_tolerance))
            return fine;
        left = routed_rule(component, lo, mid, dissolved, remaining - 1, left);
        right = routed_rule(component, mid, hi, dissolved, remaining - 1, right);
        left.insert(left.end(), right.begin(), right.end());
        return left;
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
        const auto add = [&](const EqmomSecondaryPoint& point, const FilmProbe& p, double mass)
        {
            const bool exhausted = mass <= 0 && p.alpha > 0;
            all_exit &= exhausted || mass < lower || (work.overlap && mass == lower && mass < p.mass);
            if (!trial)
            {
                const double exchange = p.alpha * driving_force(p, dissolved);
                const double per_bubble = exhausted ? -(point.physical_mass_kg / molar_mass) : exchange;
                const double amount = point.weight * per_bubble;
                points.push_back(point);
                samples.push_back({p.alpha, p.equilibrium, amount, exhausted ? 0. : mass, exhausted, per_bubble});
            }
            material.add(point.weight, point.physical_mass_kg, exhausted ? 0. : mass, lower, work.overlap.has_value());
            if (mass >= lower && !(work.overlap && mass == lower && mass < point.physical_mass_kg))
                slope += point.weight * p.alpha;
            return mass;
        };
        for (std::size_t i = 0; i < components.size(); ++i)
        {
            auto& component = components[i];
            const auto coordinate = EqmomSegmentCoordinate{work.schema, component.segment};
            const auto kind = work.schema.segments()[component.segment].kernel;
            const auto& [cuts, has_lower_cut, coarse] = partitions[i];
            std::vector<FilmComponent::Panel> panels;
            panels.reserve(cuts.size() - 1);
            for (std::size_t j = 1; j < cuts.size(); ++j)
            {
                const double lo = cuts[j - 1], hi = cuts[j];
                if (work.overlap)
                {
                    const auto depth = work.controls.max_panel_refinements;
                    for (const auto& node : routed_rule(component, lo, hi, dissolved, depth, coarse[j - 1]))
                    {
                        const auto& p = *node.probe;
                        add({component.segment, component.index, p.mass, p.local, node.weight, false}, p, node.mass);
                    }
                    continue;
                }
                const double representative = endpoint(probe(component, std::midpoint(lo, hi)), dissolved);
                // A monotone map with one lower cut has no surviving mass or
                // fixed-route slope on its left panel. Debit the original kg.
                if (trial && has_lower_cut && representative < lower)
                {
                    const auto moments = eqmom_restricted_moments(kind, *component.component, lo, hi);
                    if (moments[0] == 0 && std::ranges::any_of(moments, [](double m) { return m > 0; }))
                        throw Failure{IntegrationFailure, "EQMOM lower-exit count underflowed."};
                    material.subtract_lower_exit_mass(coordinate, moments);
                    continue;
                }
                auto& panel = panels.emplace_back(lo, hi);
                const auto previous = std::ranges::find_if(component.panels, [=](const auto& saved)
                    { return saved.lo == lo && saved.hi == hi; });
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
                    for (const auto& node : restricted_rule(component, lo, hi, work.controls.max_panel_refinements))
                    {
                        while (!cached.empty() && cached.front().probe->local < node.local)
                            cached = cached.subspan(1);
                        const auto* p = !cached.empty() && cached.front().probe->local == node.local
                                            ? cached.front().probe
                                            : &probe(component, node.local);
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
            component.panels = std::move(panels);
        }
        if (work.overlap)
            for (const auto& [point, node] : atoms)
                add(*point, node, endpoint(node, dissolved));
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
            add_atom(work.schema, reconstructed, point.segment_index, point.local_coordinate, point.weight);
        for (std::size_t k = 0; k < reconstructed.size(); ++k)
            require(agrees(reconstructed[k].value(), work.pre.moments.moments[k], roundoff), IntegrationFailure,
                "EQMOM continuous film panels do not reproduce the predecessor moments.");
    }
};
} // namespace

void add_film_signature(const EqmomPopulationSchema& schema, const eqmom_source_detail::EqmomOverlap& overlap,
    MomentSums& sums, std::size_t donor, double local, double before, double after, double original_weight, int shift)
{
    const auto orders = schema.total_moment_width();
    const auto joins = schema.segments().size() - 1;
    const double mass = std::max(0., after);
    const double count = std::scalbn(original_weight, shift);
    if (mass == before)
    {
        add_atom(schema, sums, donor, local, count);
        return;
    }
    const auto route = overlap.route(donor, before, mass, count);
    const auto traffic = [&](std::size_t recipient, double weight)
    {
        for_each_join(donor, recipient,
            [&](std::size_t join, bool forward)
            {
                const auto offset = orders + 4 * join + (forward ? 0 : 2);
                sums[offset] += weight;
                add_product(sums[offset + 1], weight, overlap.crossing_mass_kg(join, before, mass));
            });
    };
    route.for_each(
        [&](std::size_t r, double weight)
        {
            const auto local = EqmomSegmentCoordinate{schema, r}.physical_mass_kg_to_local(mass);
            add_atom(schema, sums, r, local, weight);
            traffic(r, weight);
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
        ContinuousFilm continuous(work, species, available, reuse, budget);
        solved = continuous.solve(0., points, samples);
        return true;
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
