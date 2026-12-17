/** @file EqmomPopulationCohorts.cc
 * @brief Positive birth rules and exact, window-local point transport.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include "MoM/quadratures/details/EqmomSmallGaussianRule.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
namespace
{
using enum EqmomEventStatus;
using Bits = std::uint64_t;
using PanelPair = std::array<Measure, 2>;

PanelPair panel_pair(const std::array<Sum, 4>& sums, double scale, double probability, double mu)
{
    const double norm = sums[0].value();
    require(norm > 0 && std::isfinite(norm), IntegrationFailure, "Unresolved EQMOM cohort density.");
    const double s1 = sums[1].value() / norm, s2 = sums[2].value() / norm, s3 = sums[3].value() / norm;
    const double v = std::fma(-s1, s1, s2);
    require(v > 0 && std::isfinite(v), IntegrationFailure, "Unresolved EQMOM cohort variance.");
    const double skew = std::fma(s1, std::fma(2 * s1, s1, -3 * s2), s3) / v;
    const double d = std::hypot(skew, 2 * std::sqrt(v));
    const double large = .5 * (d + std::abs(skew));
    const double a = skew > 0 ? v / large : large, b = skew > 0 ? large : v / large;
    // Recenter the numerical variance and skew, but keep the analytic
    // first moment as the node origin. The common density scale cancels.
    return PanelPair{
        {{std::fma(-scale, a, mu), probability * (b / d)}, {std::fma(scale, b, mu), probability * (a / d)}}};
}

// Integrate powers of x - mu directly. Independently rounded incomplete
// moments can lose the entire third central moment on a narrow panel.
PanelPair centered_pair(const EqmomPrimaryComponent& unit, double lo, double hi, double probability, double mu)
{
    require(lo < mu && mu < hi, IntegrationFailure, "Unresolved EQMOM cohort panel mean.");
    const double alpha = unit.local_mean / unit.width, beta = (1 - unit.local_mean) / unit.width;
    const double length = hi - lo;
    const double sigma = std::sqrt(unit.local_mean * (1 - unit.local_mean) * (unit.width / (1 + unit.width)));
    // Integrate in units of the smaller of panel width and parent
    // standard deviation so the centered powers retain their scale.
    const double scale = std::min(length, sigma);
    require(scale > 0, IntegrationFailure, "Unresolved EQMOM cohort panel scale.");

    // Reflect at the right endpoint. For a small endpoint shape a, the
    // substitution distance = length * t^(8/a) combines the Jacobian
    // and the singular factor into t^7 times a common constant.
    const bool reflect = hi == 1.;
    const double shape = reflect ? beta : alpha;
    const bool mapped = (lo == 0. || reflect) && shape < 8;
    const double origin = reflect ? 1 - mu : mu;
    const double other = reflect ? alpha : beta;
    // In an interior interval adjacent to a singular endpoint, the
    // density can still vary on the scale of the distance to that endpoint.
    const bool interior = lo > 0 && hi < 1;
    const bool from_left = reflect || (interior && lo < 1 - hi);
    const auto sample = [&](double t)
    {
        if (mapped)
        {
            const double delta = std::fma(length, std::pow(t, 8 / shape), -origin);
            const double log_density = (other - 1) * std::log1p(-delta / (1 - origin));
            const double t2 = t * t;
            return std::pair{reflect ? -delta : delta, t2 * t2 * t2 * t * std::exp(log_density)};
        }
        // Form the offset without first rounding x, especially near one.
        const double dx = std::fma(from_left ? length : -length, t, from_left ? lo - mu : hi - mu);
        const double log_density = std::fma(alpha - 1, std::log1p(dx / mu), (beta - 1) * std::log1p(-dx / (1 - mu)));
        return std::pair{dx, std::exp(log_density)};
    };

    // On an outer quantile the mass can occupy a tiny fraction of the
    // interval. Start at the inner edge with a parent-deviation scale
    // and double the covered span until the complete tail is included.
    const double initial_span = interior ? std::min({scale, lo, 1 - hi}) : scale;
    const double first = mapped ? 1. : initial_span / length;
    constexpr unsigned max_pieces = 256, max_tiles = 64;
    PanelPair previous{};
    for (unsigned pieces = 1; pieces <= max_pieces; pieces *= 2)
    {
        std::array<Sum, 4> sums{};
        double begin = 0, end = first;
        for (unsigned tile = 0; begin < 1; ++tile)
        {
            require(tile < max_tiles && end > begin, IntegrationFailure, "Unresolved EQMOM cohort panel span.");
            const double step = (end - begin) / pieces;
            for (unsigned j = 0; j < pieces; ++j)
            {
                const double left = std::fma(step, j, begin);
                for (const auto& point : eqmom_source_detail::small_gaussian_detail::legendre_8.nodes)
                {
                    const auto [dx, density] = sample(std::fma(step, point.local, left));
                    const double z = dx / scale;
                    const double weight = (step * point.weight) * density;
                    const double first_moment = weight * z;
                    sums[0] += weight;
                    sums[1] += first_moment;
                    sums[2] += first_moment * z;
                    sums[3] += first_moment * z * z;
                }
            }
            begin = end;
            end = std::min(1., 2 * end);
        }
        const auto current = panel_pair(sums, scale, probability, mu);
        constexpr double tolerance = 256 * std::numeric_limits<double>::epsilon();
        if (pieces > 1 && std::ranges::equal(previous, current, [](const Measure& x, const Measure& y)
                              { return agrees(x.local, y.local, tolerance) && agrees(x.weight, y.weight, tolerance); }))
            return current;
        previous = current;
    }
    throw Failure{IntegrationFailure, "EQMOM centered cohort nodes and weights did not converge."};
}

std::vector<Measure> birth_rule(EqmomPrimaryComponent unit)
{
    unit.weight = 1.;
    const auto raw = [&](double l, double u)
    {
        try
        {
            return eqmom_restricted_moments(EqmomKernelKind::Beta, unit, l, u);
        }
        catch (const std::invalid_argument& error)
        {
            throw Failure{IntegrationFailure, error.what()};
        }
    };
    constexpr unsigned panels = 16;
    std::vector<Measure> rule;
    rule.reserve(2 * panels);
    double lo = 0;
    for (unsigned j = 1; j <= panels; ++j)
    {
        double hi = 1;
        if (j < panels)
        {
            double a = lo;
            while (std::nextafter(a, hi) < hi)
            {
                const double x = std::midpoint(a, hi);
                if (raw(0, x)[0] < double(j) / panels)
                    a = x;
                else
                    hi = x;
            }
        }
        const auto block = raw(lo, hi);
        require(block[0] > 0, IntegrationFailure, "Unresolved EQMOM cohort probability panel.");
        const auto [left, right] = centered_pair(unit, lo, hi, block[0], block[1] / block[0]);
        require(lo < left.local && left.local < right.local && right.local < hi && left.weight > 0 && right.weight > 0,
            IntegrationFailure, "EQMOM cohort panel has no positive interior rule.");
        double l = left.weight, r = right.weight;
        for (unsigned k = 0; k < 4; ++k)
        {
            require(agrees(l + r, block[k], roundoff), IntegrationFailure, "EQMOM cohort panel moment mismatch.");
            l *= left.local;
            r *= right.local;
        }
        rule.push_back(left);
        rule.push_back(right);
        lo = hi;
    }
    return rule;
}

// Unsigned integer in units of the smallest binary64 quantum. A positive
// remainder may span all 2098 bits even if the leading count is ordinary.
class PositiveCount
{
    std::array<Bits, 33> words{};
    void add_word(std::size_t i, Bits value)
    {
        while (value)
        {
            require(i < words.size(), IntegrationFailure, "EQMOM cohort count overflow.");
            words[i] += value;
            value = words[i++] < value;
        }
    }

public:
    void add(double x)
    {
        require(x > 0 && std::isfinite(x), IntegrationFailure, "Invalid EQMOM cohort weight.");
        const Bits bits = std::bit_cast<Bits>(x);
        const auto exponent = bits >> 52;
        const Bits significand = (bits & ((Bits{1} << 52) - 1)) | (Bits{exponent != 0} << 52);
        const auto shift = exponent ? exponent - 1 : 0;
        add_word(shift / 64, significand << (shift % 64));
        if (shift % 64)
            add_word(shift / 64 + 1, significand >> (64 - shift % 64));
    }

    void emit(CohortAtom atom, std::vector<CohortAtom>& out)
    {
        for (std::size_t i = words.size(); i-- > 0;)
            while (words[i])
            {
                const auto top = i * 64 + std::bit_width(words[i]);
                const auto shift = top > 53 ? top - 53 : 0;
                const auto j = shift / 64, offset = shift % 64;
                Bits chunk = words[j] >> offset;
                words[j] &= (Bits{1} << offset) - 1;
                if (j != i)
                {
                    chunk |= words[i] << (64 - offset);
                    words[i] = 0;
                }
                atom.weight = std::scalbn(static_cast<double>(chunk), static_cast<int>(shift) - 1074);
                require(std::isfinite(atom.weight), IntegrationFailure, "EQMOM cohort count overflow.");
                out.push_back(atom);
            }
    }
};
} // namespace

bool cohort_stage(const EqmomPopulationSchema& schema, const EqmomEventBatch& batch, bool occupied)
{
    if (!schema.has_overlap() || !batch.film || !batch.birth_atoms.empty() || !batch.lower_outlet ||
        !std::holds_alternative<EqmomPhaseExchange>(*batch.lower_outlet) ||
        std::get<EqmomPhaseExchange>(*batch.lower_outlet) != EqmomPhaseExchange::Dissolved)
        return false;
    bool emit = false;
    for (const auto& birth : batch.birth_kernels)
    {
        if (birth.rate.weight == 0)
            continue;
        if (!batch.birth_equilibrium_mol_per_m3 || !birth.target_mean_mass_kg ||
            birth.segment >= schema.segments().size() || !schema.segment_is_cubic_beta1(birth.segment))
            return false;
        emit = true;
    }
    return occupied || emit;
}

void emit_cohort(
    SourceWork& work, std::size_t r, const EqmomPrimaryComponent& component, const RawMoments& exact, double target)
{
    auto& entries = work.measure.cache->entries;
    const CohortCache::Key key{
        work.schema.fingerprint(), r, std::bit_cast<Bits>(component.local_mean), std::bit_cast<Bits>(component.width)};
    auto it = std::ranges::find(entries, key, &CohortCache::Entry::key);
    if (it == entries.end())
    {
        entries.push_back({key, birth_rule(component)});
        it = std::prev(entries.end());
    }
    const auto coordinate = work.overlap->coordinate(r);
    auto& out = work.measure.end->atoms;
    const auto first = out.size();
    std::array<Sum, 4> sums{};
    Sum kg;
    double previous = work.schema.segments()[r].lower_mass_kg;
    for (const auto& node : it->nodes)
    {
        const double mass = coordinate.local_to_physical_mass_kg(node.local);
        const double weight = node.weight * component.weight;
        require(
            mass > previous && mass < work.schema.segments()[r].upper_mass_kg && weight > 0 && std::isfinite(weight),
            IntegrationFailure, "Unrepresentable EQMOM newborn atom.");
        previous = mass;
        out.push_back({r, mass, weight});
        add_product(kg, weight, mass);
        double term = weight;
        for (auto& sum : sums)
        {
            sum += term;
            term *= node.local;
        }
    }
    for (unsigned k = 0; k < sums.size(); ++k)
        require(agrees(sums[k].value(), exact[k], roundoff), IntegrationFailure, "EQMOM cohort moment mismatch.");
    require(agrees(kg.value(), component.weight * target, 64 * std::numeric_limits<double>::epsilon()),
        IntegrationFailure, "EQMOM cohort mass target mismatch.");

    // A whole-minus-prefix difference can round positive band traffic to
    // zero. Use the realized weight in the direct tail restriction.
    const auto& schema = work.schema;
    const auto positive = [&](double lo, double hi)
    {
        const auto raw = eqmom_restricted_moments(EqmomKernelKind::Beta, component, lo, hi);
        return std::ranges::any_of(raw, [](double x) { return x > 0; });
    };
    const auto local = [&](double kg) { return coordinate.physical_mass_kg_to_local(kg); };
    if ((r && schema.join_has_overlap(r - 1) && positive(0., local(schema.segments()[r - 1].upper_mass_kg))) ||
        (schema.join_has_overlap(r) && positive(local(schema.segments()[r + 1].lower_mass_kg), 1.)))
        work.measure.end->bands.push_back({first, out.size() - first, component});
}

void coalesce_cohorts(WindowMeasure& measure, CohortCache& cache)
{
    auto& atoms = measure.atoms;
    auto& order = cache.order;
    order.resize(atoms.size());
    std::iota(order.begin(), order.end(), std::size_t{});
    const auto key = [&](std::size_t i) { return std::pair{atoms[i].segment, std::bit_cast<Bits>(atoms[i].mass_kg)}; };
    std::ranges::sort(order, [&](auto a, auto b) { return std::pair{key(a), a} < std::pair{key(b), b}; });
    auto& links = cache.links;
    const auto n = atoms.size();
    links.assign(n, n);
    bool duplicates = false;
    for (std::size_t i = 1; i < n; ++i)
        if (key(order[i - 1]) == key(order[i]))
        {
            links[order[i - 1]] = order[i];
            duplicates = true;
        }
    if (!duplicates)
        return;
    auto& scratch = cache.scratch;
    scratch.clear();
    scratch.reserve(n);
    // Sorted indices link equal packets in emission order. Visit each
    // group at its first position and mark subsequent members as consumed.
    for (std::size_t i = 0; i < n; ++i)
    {
        if (links[i] == i)
            continue;
        if (links[i] == n)
            scratch.push_back(atoms[i]);
        else
        {
            PositiveCount count;
            for (auto j = i; j != n; j = std::exchange(links[j], j))
                count.add(atoms[j].weight);
            count.emit(atoms[i], scratch);
        }
    }
    atoms.swap(scratch);
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail
