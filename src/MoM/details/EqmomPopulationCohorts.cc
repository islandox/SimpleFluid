/** @file EqmomPopulationCohorts.cc
 * @brief Positive birth rules and exact, window-local point transport.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
namespace
{
using enum EqmomEventStatus;
using Bits = std::uint64_t;

std::vector<Measure> birth_rule(EqmomPrimaryComponent unit)
{
    unit.weight = 1.;
    const auto raw = [&](double l, double u) { return eqmom_restricted_moments(EqmomKernelKind::Beta, unit, l, u); };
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
        const double mu = block[1] / block[0], second = block[2] / block[0];
        const double v = std::fma(-mu, mu, second);
        require(v > 0, IntegrationFailure, "Unresolved EQMOM cohort variance.");
        const double skew = std::fma(-2 * mu, v, std::fma(-mu, second, block[3] / block[0])) / v;
        const double d = std::hypot(skew, 2 * std::sqrt(v));
        const double large = .5 * (d + std::abs(skew));
        const double a = skew > 0 ? v / large : large, b = skew > 0 ? large : v / large;
        const Measure left{mu - a, block[0] * (b / d)}, right{mu + b, block[0] * (a / d)};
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
