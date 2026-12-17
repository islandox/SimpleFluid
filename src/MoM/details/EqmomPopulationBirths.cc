/** @file EqmomPopulationBirths.cc
 * @brief Atomic and kernel births, material replay, and the mass-targeted Beta builder.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include "MoM/details/EqmomSourceReceipts.hh"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::ScaledMass;
using eqmom_source_detail::scaled_material;
namespace binary64 = detail::binary64;
using enum EqmomEventStatus;

namespace
{
constexpr double target_roundoff = 64 * std::numeric_limits<double>::epsilon();

double beta_birth_width(EqmomBetaBirthWidth width, double mean)
{
    return width.basis == EqmomBetaBirthWidthBasis::AbsoluteLocal ? width.value
                                                                  : width.value * std::min(mean, 1 - mean);
}

ScaledMass next_beta_birth_moment(ScaledMass moment, double mean, double width, std::size_t k)
{
    if (k == 0 || width == 0)
        return moment.times(mean);
    // Carry the factor's division residual through the scaled extensive
    // recurrence. Rounding each raw power in turn can move a compact birth
    // off its strict one-kernel branch after recovering the cubic order.
    const double order = static_cast<double>(k);
    Sum numerator, denominator;
    if (width > 1)
    {
        const double inverse = 1 / width;
        numerator += order;
        binary64::append_product(numerator, mean, inverse);
        denominator += order;
        denominator += inverse;
    }
    else
    {
        numerator += mean;
        binary64::append_product(numerator, order, width);
        denominator += 1;
        binary64::append_product(denominator, order, width);
    }
    const double factor = numerator.value() / denominator.value();
    auto next = moment.times(factor);
    if (factor > 0)
    {
        Sum residual = numerator;
        for (const double part : denominator.components())
            binary64::append_product(residual, -factor, part);
        const double error = residual.value() / denominator.value();
        binary64::append_product(
            next.mantissa, moment.mantissa.value(), std::scalbn(error, moment.exponent - next.exponent));
    }
    return next;
}

RawMoments beta_birth_moments(const EqmomPrimaryComponent& component)
{
    RawMoments moments{};
    auto order = ScaledMass::product({component.weight});
    for (std::size_t k = 0; k < moments.size(); ++k)
    {
        moments[k] = order.in_units(0);
        if (k + 1 < moments.size())
            order = next_beta_birth_moment(order, component.local_mean, component.width, k);
    }
    return moments;
}

struct BetaBirthMass
{
    const EqmomSegmentCoordinate& coordinate;
    ScaledMass target_gap;
    bool upper;

    // Use the exact cuts to measure the distance, with the difference
    // between the stored polynomial's upper limit and the exact upper cut
    // retained in the upper deficit.
    BetaBirthMass(const EqmomSegmentCoordinate& mapping, const EqmomSegmentSpec& spec, double target)
        : coordinate(mapping), upper(target > std::midpoint(spec.lower_mass_kg, spec.upper_mass_kg))
    {
        const double cut = upper ? spec.upper_mass_kg : spec.lower_mass_kg;
        target_gap.exponent = std::ilogb(std::abs(target - cut));
        auto& gap = target_gap.mantissa;
        gap += std::scalbn(upper ? cut : target, -target_gap.exponent);
        gap += -std::scalbn(upper ? target : cut, -target_gap.exponent);
        if (upper)
        {
            const int units = std::ilogb(spec.upper_mass_kg - spec.lower_mass_kg);
            Sum correction;
            correction += std::scalbn(spec.lower_mass_kg, -units);
            correction += -std::scalbn(spec.upper_mass_kg, -units);
            for (std::size_t k = 1; k <= coordinate.mass_order(); ++k)
                coordinate.mass_term(k, 1).append_to(correction, units);
            ScaledMass{correction, units}.append_to(gap, target_gap.exponent);
        }
        if (!(gap.value() > 0 && std::isfinite(gap.value())))
            throw std::invalid_argument("EQMOM Beta birth target has an unresolved cut distance.");
    }

    // Signed mass residual relative to the larger distance from the cut.
    [[nodiscard]] double residual(double mean, double width) const
    {
        std::array<ScaledMass, 3> terms;
        auto moment = ScaledMass::product({1});
        Sum deficit;
        int units = target_gap.exponent;
        for (std::size_t k = 0; k < coordinate.mass_order(); ++k)
        {
            const double order = static_cast<double>(k);
            const double inv_denom = k == 0      ? 1.
                                     : width > 1 ? (1 / width) / (order + 1 / width)
                                                 : 1 / std::fma(order, width, 1.);
            if (upper)
                binary64::append_product(deficit, moment.in_units(0), inv_denom);
            moment = next_beta_birth_moment(moment, mean, width, k);
            auto& term = terms[k];
            if (upper)
                term = coordinate.mass_term(k + 1, deficit.value()).times(1 - mean);
            else
            {
                term = coordinate.mass_term(k + 1, moment.mantissa.value());
                term.exponent += moment.exponent;
            }
            if (term.mantissa.value() > 0)
                units = std::max(units, term.exponent);
        }

        Sum computed, difference;
        for (const auto& term : terms)
            term.append_to(computed, units);
        difference.append(computed);
        target_gap.times(-1).append_to(difference, units);
        return (upper ? -1 : 1) * difference.value() / std::max(computed.value(), target_gap.in_units(units));
    }
};

double solve_beta_birth_mean(const BetaBirthMass& mass, EqmomBetaBirthWidth width)
{
    double lo = 0, hi = 1;
    double lower_sign = mass.residual(lo, beta_birth_width(width, lo));
    double upper_sign = mass.residual(hi, beta_birth_width(width, hi));
    constexpr double sign_roundoff = target_roundoff / 4;
    if (!(lower_sign < -sign_roundoff && upper_sign > sign_roundoff))
        throw std::invalid_argument("EQMOM Beta birth mass has no certified sign bracket.");
    bool interior_lower = false, interior_upper = false;
    while (true)
    {
        const double mid = std::midpoint(lo, hi);
        if (!(lo < mid && mid < hi))
            break;
        const double error = mass.residual(mid, beta_birth_width(width, mid));
        if (!std::isfinite(error))
            throw std::invalid_argument("Unrepresentable EQMOM Beta birth mass residual.");
        interior_lower |= error < -sign_roundoff;
        interior_upper |= error > sign_roundoff;
        if (error < 0)
        {
            lo = mid;
            lower_sign = error;
        }
        else
        {
            hi = mid;
            upper_sign = error;
        }
    }

    const double mean = -lower_sign <= upper_sign ? lo : hi;
    interior_lower |= mass.residual(mean / 2, beta_birth_width(width, mean / 2)) < -sign_roundoff && mean / 2 > 0;
    const double above = std::midpoint(mean, 1.);
    interior_upper |= above < 1 && mass.residual(above, beta_birth_width(width, above)) > sign_roundoff;
    if (!interior_lower || !interior_upper || !(mean > 0 && mean < 1))
        throw std::invalid_argument("EQMOM Beta birth mean cannot be resolved inside its cut interval.");
    return mean;
}

bool positive_beta_moments(std::span<const double> moments)
{
    return std::ranges::all_of(moments, [](double m) { return std::isfinite(m) && m > 0; }) &&
           std::adjacent_find(moments.begin(), moments.end(), std::less_equal{}) == moments.end();
}

bool agrees_with_birth_target(double actual, double expected)
{
    return expected > 0 && std::isfinite(expected) && std::isfinite(actual) &&
           std::abs(actual - expected) / expected <= target_roundoff;
}

void targeted_birth_material(SourceWork& work, const EqmomBirthKernel& birth, double count, int units,
    const Sum& analytic_mass, const Sum& replay_mass, std::span<const Measure> samples,
    std::span<double> native_packets)
{
    const double target = *birth.target_mean_mass_kg;
    const double target_kg = ScaledMass::product({count, target}).in_units(units);
    require(agrees_with_birth_target(analytic_mass.value(), target_kg) &&
                agrees_with_birth_target(replay_mass.value(), target_kg),
        IntegrationFailure, "EQMOM targeted birth analytic or frozen replay kg differs from the target.");

    std::vector<double> packet;
    const auto& schema = work.schema;
    const auto& species = schema.catalog().species();
    const auto fractions = schema.mass_fractions();
    packet.reserve(species.size());
    for (std::size_t s = 0; s < species.size(); ++s)
        packet.push_back(binary64::product({count, target, fractions[s]}, species[s].molarMass, target_roundoff));

    const auto packet_at = [&](std::size_t i)
    { return native_packets.subspan(i * species.size(), species.size()); };
    MomentSums moles(species.size());
    for (std::size_t i = 0; i < samples.size(); ++i)
        for (std::size_t s = 0; s < species.size(); ++s)
            moles[s] += packet_at(i)[s];

    const auto check_moles = [&]
    {
        for (std::size_t s = 0; s < species.size(); ++s)
            require(
                (fractions[s] == 0 && moles[s].value() == 0) || agrees_with_birth_target(moles[s].value(), packet[s]),
                IntegrationFailure, "EQMOM targeted birth replay species differs from the target.");
    };
    check_moles();

    // The target packet owns donor reservation. Keep the sampled replay
    // on its available side as well, so an exactly sufficient donor
    // cannot overdraw during chronological thermal replay.
    double factor = 1;
    for (std::size_t s = 0; s < species.size(); ++s)
        if (packet[s] > 0)
            factor = std::min(factor, packet[s] / moles[s].value());
    const auto within_target = [&]
    {
        for (std::size_t s = 0; s < species.size(); ++s)
        {
            auto overdraw = moles[s];
            overdraw += -packet[s];
            if (overdraw.value() > 0)
                return false;
        }
        return true;
    };
    const auto coordinate = EqmomSegmentCoordinate{schema, birth.segment};
    if (!within_target())
    {
        // A common scale preserves fixed composition on every sample.
        // The small downward margin covers rounding of the scaled packets.
        factor *= 1 - 4 * binary64::epsilon;
        std::ranges::fill(moles, Sum{});
        for (std::size_t i = 0; i < samples.size(); ++i)
        {
            auto sampled_packet = packet_at(i);
            for (std::size_t s = 0; s < species.size(); ++s)
            {
                auto& amount = sampled_packet[s];
                const double scaled = factor * amount;
                require(amount == 0 || scaled > 0, IntegrationFailure,
                    "EQMOM targeted birth replay lost a positive material sample.");
                amount = scaled;
                moles[s] += amount;
            }
            const double mass = coordinate.local_to_physical_mass_kg(samples[i].local);
            const double material = scaled_material(schema, samples[i].weight, mass);
            require(binary64::close(schema.scaled_mass(sampled_packet), material, roundoff),
                IntegrationFailure, "EQMOM targeted birth adjusted packet differs from its physical sample.");
        }
        check_moles();
        require(within_target(), IntegrationFailure,
            "EQMOM targeted birth replay cannot fit its exact target donor packet.");
    }
    work.exchange(packet, birth.counterpart);
    if (work.retain_replay || work.compact)
        for (std::size_t i = 0; i < samples.size(); ++i)
        {
            const double mass = coordinate.local_to_physical_mass_kg(samples[i].local);
            work.receipt({EqmomAllocationKind::Birth, samples[i].weight, {}, {}, 0, 0, mass},
                &birth.counterpart, packet_at(i));
            work.product_destination(birth.segment, mass, samples[i].weight);
        }
}

std::vector<Measure> gaussian_birth_replay(const EqmomPopulationSchema& schema, std::size_t segment,
    const EqmomPrimaryComponent& component, const RawMoments& moments)
{
    EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
    auto block = expanded.segment(schema, segment);
    const auto native = EqmomSegmentCoordinate{schema, segment}.project_raw_moments(moments);
    std::copy_n(native.begin(), block.size(), block.begin());
    EqmomFamilyInversion inversion{std::vector<EqmomSegmentInversion>(schema.segments().size())};
    for (auto& fit : inversion.segments)
        fit.status = EqmomInversionStatus::Empty;
    auto& fit = inversion.segments[segment];
    fit.status = EqmomInversionStatus::OneKernel;
    fit.active_components = 1;
    fit.components[0] = component;
    const auto rule = build_eqmom_quadrature(schema, expanded, inversion);
    constexpr double replay_roundoff = 16 * binary64::epsilon;
    require(rule.relative_moment_errors[segment][0] <= replay_roundoff &&
                rule.relative_mass_errors[segment] <= replay_roundoff,
        IntegrationFailure, "EQMOM Gaussian birth replay failed the source count or kg certificate.");
    std::vector<Measure> samples;
    for (const auto& point : rule.segment(segment))
        samples.push_back({point.local_coordinate, point.weight});
    return samples;
}
} // namespace

double maximum_birth_debit(const EqmomPopulationSchema& schema, const EqmomEventBatch& batch, double molar_mass)
{
    const auto dissolved = [](const EqmomTransferCounterpart& counterpart)
    {
        const auto* phase = std::get_if<EqmomPhaseExchange>(&counterpart);
        return phase && *phase == EqmomPhaseExchange::Dissolved;
    };
    Sum maximum;
    const auto add = [&](double rate, double kg)
    {
        require(kg > 0 && std::isfinite(kg), InvalidInput, "Invalid conditional EQMOM birth mass.");
        maximum.append(binary64::product_terms({batch.duration_s, rate, kg}, molar_mass));
    };
    for (const auto& birth : batch.birth_atoms)
    {
        require(dissolved(birth.counterpart) && nonnegative(birth.number_per_s) && schema.owning_segment(birth.mass_kg),
            InvalidInput, "Conditional EQMOM atoms require a valid dissolved birth.");
        if (birth.number_per_s > 0)
            add(birth.number_per_s, birth.mass_kg);
    }
    for (const auto& birth : batch.birth_kernels)
    {
        const auto r = birth.segment;
        require(dissolved(birth.counterpart) && nonnegative(birth.rate.weight) && r < schema.segments().size(),
            InvalidInput, "Conditional EQMOM kernels require a valid dissolved birth.");
        if (birth.rate.weight == 0)
            continue;
        const auto& spec = schema.segments()[r];
        const EqmomSegmentCoordinate coordinate{schema, r};
        auto unit = birth.rate;
        unit.weight = 1;
        require(nonnegative(unit.width) &&
                    schema.segment_supports_mass(r, coordinate.local_to_physical_mass_kg(unit.local_mean)),
            InvalidInput, "Invalid conditional EQMOM kernel.");
        // In cubic coordinates the mass functional also uses orders two and three.
        const double kg = coordinate.segment_mass_kg(
            birth.target_mean_mass_kg ? beta_birth_moments(unit)
                                      : eqmom_restricted_moments(spec.kernel, unit, 0, local_upper(spec)));
        if (const auto target = birth.target_mean_mass_kg)
            require(spec.kernel == EqmomKernelKind::Beta && unit.width > 0 && *target > spec.lower_mass_kg &&
                        *target < spec.upper_mass_kg && agrees_with_birth_target(kg, *target),
                InvalidInput, "Invalid conditional EQMOM Beta mass target.");
        add(birth.rate.weight, birth.target_mean_mass_kg.value_or(kg));
    }
    require(nonnegative(maximum.value()), IntegrationFailure, "Unrepresentable EQMOM birth budget.");
    return maximum.value();
}

std::optional<EqmomPrimaryComponent> births(SourceWork& work, bool handoff)
{
    double duty = 1.;
    Sum prior_debit;
    std::size_t species = 0;
    if (work.batch.birth_equilibrium_mol_per_m3)
    {
        if (work.budget.debit == 0)
            return {};
        duty = work.budget.debit / work.budget.maximum;
        species = work.schema.catalog().index(work.batch.film->species);
        prior_debit = work.dissolved.debit[species];
    }
    const auto realized = [&](double rate)
    {
        const double count =
            duty == 1 ? work.batch.duration_s * rate : binary64::product({duty, work.batch.duration_s, rate});
        require(count > 0 && std::isfinite(count), IntegrationFailure, "Unrepresentable EQMOM birth count.");
        return count;
    };
    const auto& schema = work.schema;
    for (const auto& birth : work.batch.birth_atoms)
    {
        const auto r = schema.owning_segment(birth.mass_kg);
        require(r.has_value() && nonnegative(birth.number_per_s), InvalidInput, "Invalid EQMOM atomic birth.");
        if (!(birth.number_per_s > 0))
            continue;
        const double count = realized(birth.number_per_s);
        work.born += count;
        if (work.overlap)
            work.product(birth.mass_kg, count, *r);
        else
            work.produce(*r, EqmomSegmentCoordinate{work.schema, *r}.physical_mass_kg_to_local(birth.mass_kg), count);
        work.material({EqmomAllocationKind::Birth, count, {}, {}, 0, 0, birth.mass_kg}, birth.counterpart,
            scaled_material(work.schema, count, birth.mass_kg));
    }
    // All other events act on the frozen predecessor. Only a single positive
    // Beta birth can populate an exactly empty predecessor with this measure.
    bool first_from_vacuum = handoff && work.pre.number == 0 && work.born.value() == 0 &&
                             std::ranges::all_of(work.pre.moles, [](double moles) { return moles == 0; });
    std::optional<EqmomPrimaryComponent> singleton;
    for (const auto& birth : work.batch.birth_kernels)
    {
        require(birth.segment < schema.segments().size() && nonnegative(birth.rate.weight), InvalidInput,
            "Invalid EQMOM continuous birth.");
        if (!(birth.rate.weight > 0))
            continue;
        const auto r = birth.segment;
        const auto& spec = schema.segments()[r];
        auto component = birth.rate;
        component.weight = realized(component.weight);
        const bool atomic = !(component.width > 0);
        if (std::exchange(first_from_vacuum, false) && r == 0 && spec.kernel == EqmomKernelKind::Beta && !atomic)
            singleton = component;
        else
            singleton.reset();
        if (birth.target_mean_mass_kg)
            require(spec.kernel == EqmomKernelKind::Beta && !atomic &&
                        *birth.target_mean_mass_kg > spec.lower_mass_kg &&
                        *birth.target_mean_mass_kg < spec.upper_mass_kg,
                InvalidInput, "EQMOM targeted birth requires an interior finite Beta mass.");
        const auto coordinate = EqmomSegmentCoordinate{work.schema, r};
        const double representative = coordinate.local_to_physical_mass_kg(component.local_mean);
        require(schema.segment_supports_mass(r, representative), SupportViolation,
            "EQMOM birth mean is outside its declared segment.");
        const auto exact = birth.target_mean_mass_kg
                               ? beta_birth_moments(component)
                               : eqmom_restricted_moments(spec.kernel, component, 0, local_upper(spec));
        if (birth.target_mean_mass_kg)
            require(positive_beta_moments(std::span{exact}.first(raw_width(schema, r))), IntegrationFailure,
                "EQMOM targeted birth integrated moments cannot be resolved.");
        add_raw_moments(schema, work.endpoint, r, exact);
        add_raw_moments(schema, work.created, r, exact);
        work.born += exact[0];
        const int units = coordinate.contraction_exponent(exact);
        Sum extensive_mass, replay_mass;
        coordinate.append_mass_to(extensive_mass, exact, units);
        std::vector<Measure> samples;
        std::vector<double> native_packets;
        try
        {
            samples = panel_rule(work.schema, r, component, 0, local_upper(spec), atomic);
        }
        catch (Failure& failure)
        {
            if (birth.target_mean_mass_kg)
            {
                std::ostringstream diagnostic;
                diagnostic << "EQMOM targeted Beta birth segment " << r << " with shapes "
                           << component.local_mean / component.width << " and "
                           << (1 - component.local_mean) / component.width << " on [0, 1]: " << failure.message;
                failure.message = diagnostic.str();
            }
            throw;
        }
        const auto record_samples = [&]
        {
            const std::size_t width = work.pre.moles.size();
            if (birth.target_mean_mass_kg)
                native_packets.resize(samples.size() * width);
            for (std::size_t i = 0; i < samples.size(); ++i)
            {
                const auto& p = samples[i];
                const double mass = coordinate.local_to_physical_mass_kg(p.local);
                require(
                    schema.segment_supports_mass(r, mass), SupportViolation, "EQMOM birth sample left its segment.");
                if (birth.target_mean_mass_kg)
                    require(mass > spec.lower_mass_kg && mass < spec.upper_mass_kg, SupportViolation,
                        "EQMOM targeted birth sample rounded onto a physical cut.");
                ScaledMass::product({p.weight, mass}).append_to(replay_mass, units);
                const double material = scaled_material(work.schema, p.weight, mass);
                if (birth.target_mean_mass_kg)
                    eqmom_coordinate_detail::species_moles(schema, material,
                        std::span{native_packets}.subspan(i * width, width));
                else
                {
                    work.material({EqmomAllocationKind::Birth, p.weight, {}, {}, 0, 0, mass},
                        birth.counterpart, material);
                    work.product_destination(r, mass, p.weight);
                }
            }
        };
        try
        {
            record_samples();
        }
        catch (const std::invalid_argument&)
        {
            if (!birth.target_mean_mass_kg)
                throw;
            // Full support has a Gaussian rule for the same kernel. Use it
            // if individual adaptive tail packets cannot represent moles.
            // A source-rule support failure is handled before this retry.
            replay_mass = {};
            try
            {
                samples = gaussian_birth_replay(schema, r, component, exact);
                record_samples();
            }
            catch (const std::invalid_argument& error)
            {
                throw Failure{
                    IntegrationFailure, "EQMOM targeted Beta birth cannot represent full-support replay packets: " +
                                            std::string(error.what())};
            }
        }
        require(agrees(replay_mass.value(), extensive_mass.value(), roundoff), IntegrationFailure,
            "EQMOM birth replay did not reproduce the integrated material.");
        if (birth.target_mean_mass_kg)
            targeted_birth_material(work, birth, component.weight, units, extensive_mass, replay_mass,
                samples, native_packets);
        if (work.measure.end)
            emit_cohort(work, r, component, exact, *birth.target_mean_mass_kg);
    }
    if (work.batch.birth_equilibrium_mol_per_m3)
    {
        Sum realized_debit = work.dissolved.debit[species];
        for (const double part : prior_debit.components())
            realized_debit += -part;
        require(agrees(realized_debit.value(), work.budget.debit, roundoff), InconsistentEndpoint,
            "EQMOM realized birth packets disagree with the coupled dissolved budget.");
    }
    return singleton;
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail

namespace SimpleFluid::Reacting
{
EqmomBirthKernel make_eqmom_beta_birth_for_mean_mass(const EqmomPopulationSchema& schema, double number_per_s,
    double target_mean_mass_kg, EqmomBetaBirthWidth width, EqmomTransferCounterpart counterpart)
{
    using eqmom_coordinate_detail::EqmomSegmentCoordinate;
    using eqmom_event_detail::agrees_with_birth_target;
    using eqmom_event_detail::BetaBirthMass;
    using eqmom_event_detail::beta_birth_moments;
    using eqmom_event_detail::beta_birth_width;
    using eqmom_event_detail::nonnegative;
    using eqmom_event_detail::positive_beta_moments;
    using eqmom_event_detail::solve_beta_birth_mean;

    if (!nonnegative(number_per_s) || !(std::isfinite(width.value) && width.value > 0) ||
        (width.basis != EqmomBetaBirthWidthBasis::AbsoluteLocal &&
            width.basis != EqmomBetaBirthWidthBasis::FractionOfNearestEndpointDistance))
        throw std::invalid_argument("Invalid EQMOM targeted Beta birth rate or width.");
    const auto r = schema.owning_segment(target_mean_mass_kg);
    if (!r)
        throw std::invalid_argument("EQMOM Beta birth target has no physical segment owner.");
    const auto& spec = schema.segments()[*r];
    if (spec.kernel != EqmomKernelKind::Beta ||
        !(target_mean_mass_kg > spec.lower_mass_kg && target_mean_mass_kg < spec.upper_mass_kg))
        throw std::invalid_argument("EQMOM Beta birth target must be strictly inside a finite Beta segment.");
    EqmomBirthKernel birth{
        *r, {number_per_s, 0., target_mean_mass_kg, 0.}, std::move(counterpart), target_mean_mass_kg};
    if (number_per_s == 0)
        return birth;
    if (std::nextafter(target_mean_mass_kg, spec.lower_mass_kg) == spec.lower_mass_kg ||
        std::nextafter(target_mean_mass_kg, spec.upper_mass_kg) == spec.upper_mass_kg)
        throw std::invalid_argument("EQMOM Beta birth target is unresolved adjacent to a cut.");

    const auto coordinate = EqmomSegmentCoordinate{schema, *r};
    auto& rate = birth.rate;
    rate.local_mean = coordinate.cubic()
                          ? solve_beta_birth_mean(BetaBirthMass{coordinate, spec, target_mean_mass_kg}, width)
                          : coordinate.physical_mass_kg_to_local(target_mean_mass_kg);
    rate.width = beta_birth_width(width, rate.local_mean);
    const double representative = coordinate.local_to_physical_mass_kg(rate.local_mean);
    if (!(rate.local_mean > 0 && rate.local_mean < 1 && std::isfinite(rate.width) && rate.width > 0 &&
            representative > spec.lower_mass_kg && representative < spec.upper_mass_kg))
        throw std::invalid_argument("EQMOM Beta birth mean, width or physical abscissa is unrepresentable.");

    auto unit = rate;
    unit.weight = 1;
    const auto moments = beta_birth_moments(unit);
    const auto rate_moments = beta_birth_moments(rate);
    const auto orders = eqmom_event_detail::raw_width(schema, *r);
    if (!positive_beta_moments(std::span{moments}.first(orders)) ||
        !positive_beta_moments(std::span{rate_moments}.first(orders)) ||
        !agrees_with_birth_target(coordinate.segment_mass_kg(moments), target_mean_mass_kg))
        throw std::invalid_argument("EQMOM Beta birth moments do not certify the physical mass target.");
    return birth;
}
} // namespace SimpleFluid::Reacting
