#include "equations/EqmomCharacteristics.hh"

#include "equations/details/EqmomKernel.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace SimpleFluid::Reacting::EqmomCharacteristicDetail
{
namespace
{
constexpr double roundoff = 16.0 * std::numeric_limits<double>::epsilon();

struct Rate
{
    const EqmomGrowthLaw& law;
    const EqmomSegmentSpec& segment;

    const EqmomAffineGrowth* affine() const
    {
        const auto match = std::ranges::find(law.affine, segment.law_regime_tag, &EqmomAffineGrowth::law_regime_tag);
        return match == law.affine.end() ? nullptr : &*match;
    }

    static bool is_dilation(const EqmomAffineGrowth* model)
    {
        if (!model)
            return true;
        const double speed = model->speed_kg_per_s;
        if (speed == 0)
            return model->reference_mass_kg == 0 || model->slope_per_s == 0;
        const int units = std::ilogb(std::abs(speed));
        SimpleFluid::detail::CompensatedSum<double> intercept;
        intercept += std::scalbn(speed, -units);
        eqmom_coordinate_detail::ScaledMass::product({-model->slope_per_s, model->reference_mass_kg})
            .append_to(intercept, units);
        return intercept.value() == 0;
    }

    double operator()(double mass, double time) const
    {
        if (!(mass >= segment.lower_mass_kg && mass <= segment.upper_mass_kg))
            throw Rejection{EqmomEventStatus::IntegrationFailure, "EQMOM growth law evaluation crossed its segment"};
        const auto* model = affine();
        const double value = model
                                 ? std::fma(model->slope_per_s, mass - model->reference_mass_kg, model->speed_kg_per_s)
                             : law.rate ? law.rate(mass, segment.law_regime_tag, time)
                                        : 0.0;
        if (!std::isfinite(value))
            throw Rejection{EqmomEventStatus::InvalidInput, "nonfinite EQMOM growth rate"};
        return value;
    }
};

struct Advance
{
    double mass;
    double elapsed;
    int boundary = 0; ///< One for upper, minus one for lower, zero within the segment.
    double derivative = 1.0;
};

Advance affine_advance(const Rate& rate, double mass, double remaining, double direction)
{
    const auto* model = rate.affine();
    const double slope = model ? direction * model->slope_per_s : 0.0;
    const double speed = direction * rate(mass, 0.0);
    if (speed == 0.0)
        return {mass, remaining, 0, std::exp(slope * remaining)};

    const bool forward = speed > 0.0;
    const double boundary = forward ? rate.segment.upper_mass_kg : rate.segment.lower_mass_kg;
    if (std::isfinite(boundary))
    {
        const double distance = boundary - mass;
        const double interface_speed = direction * rate(boundary, 0.0);
        if (distance == 0.0)
            return {boundary, 0.0, forward ? 1 : -1};
        if (interface_speed != 0.0 && std::signbit(interface_speed) == std::signbit(speed))
        {
            const double relative = slope * distance / speed;
            const double travel = slope == 0.0 || relative == 0.0 ? distance / speed
                                  : (relative <= -1.0 || !std::isfinite(relative))
                                      ? (std::log(std::abs(interface_speed)) - std::log(std::abs(speed))) / slope
                                      : std::log1p(relative) / slope;
            if (travel >= 0.0 && travel <= remaining)
                return {boundary, travel, forward ? 1 : -1, std::exp(slope * travel)};
        }
    }

    const double exponent = slope * remaining;
    const double factor = slope == 0.0 || exponent == 0.0 ? remaining : std::expm1(exponent) / slope;
    const double endpoint = std::fma(speed, factor, mass);
    if (!std::isfinite(endpoint) || endpoint < rate.segment.lower_mass_kg || endpoint > rate.segment.upper_mass_kg)
        throw Rejection{EqmomEventStatus::UnrepresentableEndpoint, "unrepresentable EQMOM affine characteristic"};
    return {endpoint, remaining, 0, std::exp(exponent)};
}

double interior_time(double begin, double end)
{
    const auto interior = [=](double time) { return std::min(begin, end) < time && time < std::max(begin, end); };
    const double probe = std::lerp(begin, end, 0x1p-12);
    if (interior(probe))
        return probe;
    const double mid = std::midpoint(begin, end);
    if (interior(mid))
        return mid;
    throw Rejection{EqmomEventStatus::StepSizeExhausted, "EQMOM time group has no representable interior"};
}

// Two-stage Gauss-Legendre collocation samples only the open time step.
// Reduce the trial when a stage would evaluate outside the current mass segment.
std::optional<double> gauss_step(const Rate& rate, double mass, double start, double step)
{
    constexpr double offset = 0.28867513459481288225; // sqrt(3)/6
    const double end = start + step;
    const double t1 = std::fma(0.5 - offset, step, start);
    const double t2 = std::fma(0.5 + offset, step, start);
    const auto interior = [=](double time) { return std::min(start, end) < time && time < std::max(start, end); };
    if (!(interior(t1) && interior(t2) && t1 != t2))
        return std::nullopt;

    double k1 = rate(mass, t1), k2 = rate(mass, t2);
    for (unsigned iteration = 0; iteration < 32; ++iteration)
    {
        const double x1 = std::fma(step, std::fma(0.25, k1, (0.25 - offset) * k2), mass);
        const double x2 = std::fma(step, std::fma(0.25 + offset, k1, 0.25 * k2), mass);
        const auto admissible = [&](double x)
        { return x >= rate.segment.lower_mass_kg && x <= rate.segment.upper_mass_kg; };
        if (!admissible(x1) || !admissible(x2))
            return std::nullopt;
        const double n1 = rate(x1, t1), n2 = rate(x2, t2);
        const double scale = std::max({std::abs(k1), std::abs(k2), std::abs(n1), std::abs(n2)});
        if (std::max(std::abs(n1 - k1), std::abs(n2 - k2)) <= roundoff * scale)
            return std::fma(step, std::midpoint(n1, n2), mass);
        k1 = n1;
        k2 = n2;
    }
    return std::nullopt;
}

double group_time(double start, double end, double direction, double elapsed)
{
    const double time = std::fma(direction, elapsed, start);
    return direction > 0.0 ? std::min(time, end) : std::max(time, end);
}

Advance numerical_advance(const Rate& rate, double mass, double start, double end, double width, double tolerance)
{
    const double direction = end >= start ? 1.0 : -1.0;
    const double lower = rate.segment.lower_mass_kg;
    const double upper = rate.segment.upper_mass_kg;
    const double remaining = std::abs(end - start);
    const double initial_rate = direction * rate(mass, interior_time(start, end));
    if (mass == lower && initial_rate < 0.0)
        return {lower, 0.0, -1};
    if (mass == upper && initial_rate > 0.0)
        return {upper, 0.0, 1};

    auto locate = [&](double mass_left, double time_left, double step, double boundary, int side)
    {
        double lo = 0.0;
        double hi = step;
        for (unsigned iteration = 0; iteration < 64; ++iteration)
        {
            const double mid = std::midpoint(lo, hi);
            if (mid == lo || mid == hi)
                break;
            const auto sample = gauss_step(rate, mass_left, time_left, direction * mid);
            const bool hit = !sample || (side > 0 ? *sample >= boundary : *sample <= boundary);
            if (hit)
                hi = mid;
            else
                lo = mid;
        }
        return hi;
    };

    SimpleFluid::detail::CompensatedSum<double> elapsed;
    double step = remaining / 16.0;
    for (unsigned iteration = 0; iteration < 32768; ++iteration)
    {
        const double done = elapsed.value();
        const double left = remaining - done;
        if (left <= 0.0)
            return {mass, remaining};
        step = std::min(step, left);
        const double time = group_time(start, end, direction, done);
        const double half_step = 0.5 * step;
        const double half_time = group_time(start, end, direction, done + half_step);
        if (half_step == 0.0 || half_time == time)
            throw Rejection{EqmomEventStatus::StepSizeExhausted, "EQMOM characteristic time step exhausted"};

        const auto whole = gauss_step(rate, mass, time, direction * step);
        const auto middle = gauss_step(rate, mass, time, direction * half_step);
        const auto finish = middle && *middle >= lower && *middle <= upper
                                ? gauss_step(rate, *middle, half_time, direction * half_step)
                                : std::nullopt;
        if (!whole || !middle || !finish)
        {
            // A modest reduction keeps the last stage inside the segment
            // while allowing the endpoint to bracket the boundary.
            step *= 0.8;
            continue;
        }
        const double scale = std::max({width, std::abs(mass), std::abs(*finish)});
        const double error = std::abs(*finish - *whole);
        const double allowed = std::max(roundoff * scale, tolerance * scale * (step / remaining));
        if (!std::isfinite(error) || error > allowed)
        {
            step *= 0.5;
            continue;
        }

        const auto hit = [&](double from, double to)
        {
            if (to > upper || (to == upper && from < upper))
                return 1;
            if (to < lower || (to == lower && from > lower))
                return -1;
            return 0;
        };
        for (unsigned half = 0; half < 2; ++half)
        {
            const double from = half == 0 ? mass : *middle;
            const int side = hit(from, half == 0 ? *middle : *finish);
            if (side != 0)
            {
                const double boundary = side > 0 ? upper : lower;
                const double event =
                    done + half * half_step + locate(from, half == 0 ? time : half_time, half_step, boundary, side);
                return {boundary, remaining - event <= roundoff * remaining ? remaining : event, side};
            }
        }
        elapsed += step;
        mass = *finish;
        if (error <= 0.0625 * allowed)
            step = std::min(2.0 * step, remaining / 16.0);
    }
    throw Rejection{EqmomEventStatus::IntegrationFailure, "EQMOM characteristic evaluation limit exceeded"};
}

std::vector<double> group_ends(const EqmomGrowthLaw& law, double start, double end)
{
    std::vector<double> bounds;
    for (double time : law.time_breaks_s)
    {
        if (std::min(start, end) < time && time < std::max(start, end))
            bounds.push_back(time);
    }
    std::ranges::sort(bounds);
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    if (end < start)
        std::ranges::reverse(bounds);
    bounds.push_back(end);
    return bounds;
}

Characteristic trace_between(const EqmomPopulationSchema& schema, const EqmomGrowthLaw& law, std::size_t segment,
    double mass, double start, double end, double tolerance)
{
    const auto segments = schema.segments();
    const double direction = end >= start ? 1.0 : -1.0;
    Characteristic result{mass, segment, Terminal::None, {}, 1.0, {}, true};
    std::optional<double> common_slope;
    const auto groups = group_ends(law, start, end);
    double begin = start;
    for (double group_end : groups)
    {
        SimpleFluid::detail::CompensatedSum<double> elapsed;
        const double duration = std::abs(group_end - begin);
        for (std::size_t events = 0; elapsed.value() < duration; ++events)
        {
            // An autonomous route can visit each segment at most once within a group.
            const auto cap = law.rate ? 32768 : segments.size() + 1;
            if (events == cap)
                throw Rejection{EqmomEventStatus::NonuniqueTransmission, "EQMOM characteristic crossed too often"};
            const Rate rate{law, segments[segment]};
            const auto* model = rate.affine();
            const bool exact = model || !law.rate;
            const double slope = model ? model->slope_per_s : 0.0;
            if (!exact || (common_slope && *common_slope != slope))
                result.affine_slope.reset();
            common_slope = slope;
            result.pure_dilation = result.pure_dilation && result.affine_slope.has_value() && Rate::is_dilation(model);
            const double time = group_time(begin, group_end, direction, elapsed.value());
            const double remaining = duration - elapsed.value();
            const Advance advance = exact ? affine_advance(rate, result.mass, remaining, direction)
                                          : numerical_advance(rate, result.mass, time, group_end,
                                                schema.segment_width_kg(segment), tolerance);
            elapsed += advance.elapsed;
            result.mass = advance.mass;
            if (result.affine_slope)
                *result.affine_slope *= advance.derivative;

            const bool done = advance.elapsed >= remaining || elapsed.value() >= duration;
            if (advance.boundary == 0)
                break;

            const bool forward = advance.boundary > 0;
            if (forward && segment + 1 == segments.size())
            {
                result.terminal = Terminal::Upper;
                result.segment.reset();
                return result;
            }
            if (!forward && segment == 0)
            {
                result.terminal = Terminal::Lower;
                result.segment.reset();
                return result;
            }
            // The right segment owns an internal boundary at the end of each time group.
            if (!forward && done)
                break;
            const std::size_t next = forward ? segment + 1 : segment - 1;
            result.crossings.push_back({std::max(segment, next), forward});
            result.segment = next;
            if (done)
                break;

            const double crossing_time = group_time(begin, group_end, direction, elapsed.value());
            const double evaluation_time =
                law.rate && (crossing_time == begin || crossing_time == group_end)
                    ? interior_time(crossing_time, crossing_time == begin ? group_end : begin)
                    : crossing_time;
            const double incoming = rate(result.mass, evaluation_time);
            const double outgoing = Rate{law, segments[next]}(result.mass, evaluation_time);
            const double sign = forward ? direction : -direction;
            if (sign * outgoing < 0.0)
                throw Rejection{EqmomEventStatus::BoundaryTrapping, "opposing one-sided EQMOM growth rates"};
            if (!(sign * outgoing > 0.0) || !(sign * incoming > 0.0))
                throw Rejection{EqmomEventStatus::NonuniqueTransmission, "indeterminate EQMOM boundary transmission"};
            if (result.affine_slope)
                *result.affine_slope *= outgoing / incoming;
            segment = next;
        }
        if (group_end != end)
            result.turning_masses.push_back(result.mass);
        begin = group_end;
        segment = *result.segment;
    }
    if (result.affine_slope && (!std::isfinite(*result.affine_slope) || !(*result.affine_slope > 0.0)))
        result.affine_slope.reset();
    return result;
}
} // namespace

Characteristic trace(const EqmomPopulationSchema& schema, const EqmomGrowthLaw& law, std::size_t source_segment,
    double mass, double start, double duration, double relative_tolerance)
{
    return trace_between(schema, law, source_segment, mass, start, start + duration, relative_tolerance);
}

std::vector<double> preimage_cuts(const eqmom_kernel_detail::KernelSchema& kernel, const EqmomGrowthLaw& law,
    std::size_t source_segment, double start, double duration, double relative_tolerance)
{
    const auto& schema = kernel.population();
    const auto segments = schema.segments();
    const auto& donor = segments[source_segment];
    const auto coordinate = kernel.coordinate(source_segment);
    const double end = start + duration;
    std::vector<double> cuts;
    auto add_preimage = [&](std::size_t segment, double mass, double time)
    {
        // A backward characteristic from a forward-repelling interface can meet an
        // opposing one-sided law. Beyond that interface this branch has no preimage.
        Characteristic initial{mass, segment, Terminal::None, {}, {}};
        if (time > start)
        {
            try
            {
                initial = trace_between(schema, law, segment, mass, time, start, relative_tolerance);
            }
            catch (const Rejection& rejection)
            {
                if (rejection.status == EqmomEventStatus::BoundaryTrapping ||
                    rejection.status == EqmomEventStatus::NonuniqueTransmission)
                    return;
                throw;
            }
        }
        if (initial.mass > donor.lower_mass_kg && initial.mass < donor.upper_mass_kg)
            cuts.push_back(coordinate.physical_mass_kg_to_local(initial.mass));
    };

    auto add_boundary = [&](std::size_t right, double mass, double begin, double time)
    {
        const double inside_time = law.rate ? interior_time(time, begin) : time;
        if (right > 0 && Rate{law, segments[right - 1]}(mass, inside_time) >= 0.0)
            add_preimage(right - 1, mass, time);
        if (right < segments.size() && Rate{law, segments[right]}(mass, inside_time) <= 0.0)
            add_preimage(right, mass, time);
    };
    // The range of donor masses reaching one interface in a group is bounded
    // by the group's endpoint preimages and by tangencies at zero interface
    // speed. Time breaks additionally expose jumps and unresolved rapid turns.
    auto add_turns = [&](std::size_t segment, double mass, double begin, double finish)
    {
        const Rate rate{law, segments[segment]};
        constexpr unsigned probes = 32;
        double earlier = interior_time(begin, finish);
        double speed = rate(mass, earlier);
        for (unsigned i = 1; i <= probes; ++i)
        {
            const double later =
                i == probes ? interior_time(finish, begin) : std::lerp(begin, finish, static_cast<double>(i) / probes);
            if (!(later > earlier && later < finish))
                continue;
            const double next = rate(mass, later);
            if (speed != 0.0 && std::signbit(next) != std::signbit(speed))
            {
                double lo = earlier;
                double hi = later;
                for (unsigned iteration = 0; iteration < 64; ++iteration)
                {
                    const double mid = std::midpoint(lo, hi);
                    if (mid == lo || mid == hi)
                        break;
                    if (std::signbit(rate(mass, mid)) == std::signbit(speed))
                        lo = mid;
                    else
                        hi = mid;
                }
                add_preimage(segment, mass, hi);
            }
            else if (speed == 0.0 && next != 0.0)
                add_preimage(segment, mass, earlier);
            else if (speed != 0.0 && next == 0.0)
                add_preimage(segment, mass, later);
            earlier = later;
            speed = next;
        }
    };
    for (double mass : law.turning_masses_kg)
    {
        const auto segment = schema.owning_segment(mass);
        if (segment)
            add_preimage(*segment, mass, start);
    }
    double begin = start;
    for (double time : group_ends(law, start, end))
    {
        for (std::size_t right = 0; right < segments.size(); ++right)
        {
            add_boundary(right, segments[right].lower_mass_kg, begin, time);
            if (law.rate)
            {
                add_turns(right, segments[right].lower_mass_kg, begin, time);
                if (right > 0)
                    add_turns(right - 1, segments[right].lower_mass_kg, begin, time);
            }
        }
        const double upper = segments.back().upper_mass_kg;
        if (std::isfinite(upper))
        {
            add_boundary(segments.size(), upper, begin, time);
            if (law.rate)
                add_turns(segments.size() - 1, upper, begin, time);
        }
        for (double mass : law.turning_masses_kg)
        {
            const auto segment = schema.owning_segment(mass);
            if (segment)
                add_preimage(*segment, mass, time);
        }
        begin = time;
    }
    std::ranges::sort(cuts);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}
} // namespace SimpleFluid::Reacting::EqmomCharacteristicDetail
