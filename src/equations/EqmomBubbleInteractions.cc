#include "equations/EqmomBubbleInteractions.hh"

#include "MoM/details/EqmomSymmetricKernel.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <boost/math/special_functions/gamma.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using std::numbers::pi;
namespace binary64 = detail::binary64;

bool positive(double x)
{
    return x > 0. && std::isfinite(x);
}

bool nonnegative(double x)
{
    return x >= 0. && std::isfinite(x);
}

void validate(const EqmomBubbleProperties& p)
{
    require(positive(p.rho_l) && positive(p.mu_l) && positive(p.sigma) && positive(p.mu_l / p.rho_l),
        "Bubble interactions require positive liquid density, dynamic and kinematic viscosity and tension.");
    require(nonnegative(p.gravity_m_per_s2) && nonnegative(p.shear_per_s) && nonnegative(p.dissipation_m2_per_s3),
        "Invalid local gravity, shear or turbulent dissipation.");
    require(p.diameter_m && p.rise_speed_m_per_s && nonnegative(p.maximum_rise_speed_m_per_s) &&
                (!p.maximum_diameter_m || positive(*p.maximum_diameter_m)),
        "Bubble interactions require diameter and rise laws with valid physical bounds.");
}

void validate(const EqmomBubbleProperties& p, EqmomCoalescenceOptions options)
{
    validate(p);
    require(options.model == EqmomCoalescenceModel::MultiMechanismRigidDrainage && positive(options.hamaker_J),
        "Invalid coalescence model or Hamaker constant.");
}

double diameter(const EqmomBubbleProperties& p, double mass)
{
    require(positive(mass), "Bubble interaction mass must be finite and positive.");
    const double d = p.diameter_m(mass);
    require(positive(d) && (!p.maximum_diameter_m || d <= *p.maximum_diameter_m),
        "Bubble diameter is invalid or exceeds its declared bound.");
    return d;
}

double speed(const EqmomBubbleProperties& p, double d)
{
    const double u = p.rise_speed_m_per_s(d);
    require(nonnegative(u) && u <= p.maximum_rise_speed_m_per_s, "Bubble rise speed violates its certificate.");
    if (p.rise_speed_ceiling_m_per_s)
    {
        const double ceiling = p.rise_speed_ceiling_m_per_s(d);
        require(nonnegative(ceiling) && u <= ceiling, "Bubble rise speed exceeds the diameter-dependent ceiling.");
    }
    return u;
}

// Keep the mathematical envelope and the rounded point evaluation separate.
// Allow for roundoff in the positive products, roots and final sum.
double upper_bound(double value)
{
    if (value == 0.)
        return 0.;
    const double upper = std::nextafter(
        value * (1. + 64. * std::numeric_limits<double>::epsilon()), std::numeric_limits<double>::infinity());
    require(positive(upper), "Bubble interaction support bound is not representable.");
    return upper;
}

struct Frequencies
{
    double buoyancy, shear, turbulent = 0., turbulent_shear = 0.;
    bool viscous = false;
};

Frequencies frequencies(const EqmomBubbleProperties& p, double a, double b, double relative_speed)
{
    const double sum = a + b, square = sum * sum, cube = square * sum;
    Frequencies h{pi / 4. * square * relative_speed, cube / 6. * p.shear_per_s};
    const double eps = p.dissipation_m2_per_s3;
    if (eps > 0.)
    {
        h.turbulent_shear = std::sqrt(eps / (p.mu_l / p.rho_l));
        const double viscous = .162 * cube * h.turbulent_shear;
        const double inertial = .089 * pi * square * std::cbrt(eps) * std::hypot(std::cbrt(a), std::cbrt(b));
        require(positive(viscous) && positive(inertial), "Unrepresentable turbulent collision rates.");
        h.viscous = viscous <= inertial;
        h.turbulent = std::min(viscous, inertial);
    }
    require(nonnegative(h.buoyancy) && nonnegative(h.shear) && (relative_speed == 0. || h.buoyancy > 0.) &&
                (p.shear_per_s == 0. || h.shear > 0.),
        "Unrepresentable bubble collision frequencies.");
    return h;
}

double collision_bound(const EqmomBubbleProperties& p, double a, double b)
{
    double speed_bound = p.maximum_rise_speed_m_per_s;
    if (p.rise_speed_ceiling_m_per_s)
    {
        const double ceiling = p.rise_speed_ceiling_m_per_s(std::max(a, b));
        require(nonnegative(ceiling), "Invalid rise speed ceiling for the collision support.");
        speed_bound = std::min(speed_bound, ceiling);
    }
    const auto h = frequencies(p, a, b, speed_bound);
    return upper_bound(h.buoyancy + h.shear + h.turbulent);
}

EqmomCoalescenceEvaluation evaluate(const EqmomBubbleProperties& p, double x, double y, double hamaker)
{
    if (y < x)
        std::swap(x, y);
    const double a = diameter(p, x), b = diameter(p, y);
    require(a <= b, "Bubble diameter must be nondecreasing in mass.");
    const double u = speed(p, a);
    const double v = a == b ? 0. : std::abs(u - speed(p, b));
    const auto h = frequencies(p, a, b, v);

    EqmomCoalescenceEvaluation result;
    const double r = result.equivalent_radius_m = a / (1. + a / b);
    const double h0 = result.initial_thickness_m = std::min(1.e-4, .1 * r);
    const double hf = result.rupture_thickness_m = std::cbrt(hamaker * r / (8. * pi * p.sigma));
    require(positive(h0) && positive(hf), "Unrepresentable bubble film thickness.");
    const double r2 = r * r;
    const auto mechanism = [&](double frequency, double force, double contact)
    {
        EqmomCollisionMechanism m{frequency, force, contact};
        require(nonnegative(force) && nonnegative(contact), "Unrepresentable bubble encounter.");
        if (frequency == 0.)
            return m;
        // All active closures are strictly positive in exact arithmetic.
        require(force > 0. && contact > 0., "Active bubble encounter underflowed.");
        if (h0 <= hf)
        {
            m.efficiency = 1.;
            return m;
        }
        // Factor the difference of inverse squares near immediate rupture.
        const double inverse_difference = ((h0 - hf) / h0) * (1. + hf / h0) / (hf * hf);
        m.drainage_s = (1.5 * pi * p.mu_l * r2 / force) * std::log1p((h0 - hf) / hf) +
                       (3. * p.mu_l * force * r2 / (16. * pi * p.sigma * p.sigma)) * inverse_difference;
        require(nonnegative(m.drainage_s), "Unrepresentable rigid film drainage time.");
        const double ratio = m.drainage_s / contact;
        m.efficiency = ratio > 50. ? 0. : std::exp(-ratio);
        return m;
    };
    const auto shear = [&](double frequency, double rate)
    { return mechanism(frequency, 6. * pi * p.mu_l * r2 * rate, rate > 0. ? 1. / rate : 0.); };
    const auto inertia = [&](double velocity) { return .5 * p.rho_l * pi * r2 * velocity * velocity; };
    if (v > 0.)
        result.buoyancy = mechanism(h.buoyancy, 6. * pi * p.mu_l * r * v + inertia(v), r / v);
    result.shear = shear(h.shear, p.shear_per_s);
    result.viscous_turbulence = h.viscous;
    if (h.viscous)
        result.turbulence = shear(h.turbulent, h.turbulent_shear);
    else if (h.turbulent > 0.)
    {
        const double velocity = std::numbers::sqrt2 * std::cbrt(p.dissipation_m2_per_s3 * (2. * r));
        result.turbulence = mechanism(h.turbulent, inertia(velocity), r / velocity);
    }
    result.kernel_m3_per_s = h.buoyancy * result.buoyancy.efficiency + h.shear * result.shear.efficiency +
                             h.turbulent * result.turbulence.efficiency;
    require(nonnegative(result.kernel_m3_per_s), "Nonfinite EQMOM coalescence kernel.");
    return result;
}

double ramp(double value, double critical)
{
    if (value <= critical)
        return 0.;
    const double excess = (value - critical) / value;
    return excess * excess;
}

double capillary(const EqmomBubbleProperties& p, double d)
{
    const double ca = binary64::product({.5, p.mu_l, p.shear_per_s, d}, p.sigma);
    require(nonnegative(ca), "Unrepresentable bubble capillary number.");
    return ca;
}

double weber(const EqmomBubbleProperties& p, double d, double u)
{
    const double we = binary64::product({p.rho_l, u, u, d}, p.sigma);
    require(nonnegative(we), "Unrepresentable bubble Weber number.");
    return we;
}
} // namespace

struct eqmom_source_detail::SymmetricKernel::Model
{
    EqmomBubbleProperties properties;
    double hamaker;
};

double eqmom_source_detail::SymmetricKernel::operator()(double x, double y) const
{
    return evaluate(model->properties, x, y, model->hamaker).kernel_m3_per_s;
}

EqmomCoalescenceEvaluation evaluate_eqmom_coalescence(
    const EqmomBubbleProperties& p, double x, double y, EqmomCoalescenceOptions options)
{
    if (options.model == EqmomCoalescenceModel::None)
        return {};
    validate(p, options);
    return evaluate(p, x, y, options.hamaker_J);
}

EqmomCoalescenceLaw make_eqmom_coalescence_law(const EqmomPopulationSchema& schema, std::span<const double> counts,
    EqmomBubbleProperties p, EqmomCoalescenceOptions options)
{
    if (options.model == EqmomCoalescenceModel::None)
        return {};
    validate(p, options);
    require(counts.size() == schema.segments().size() && std::ranges::all_of(counts, nonnegative),
        "Coalescence requires nonnegative counts in schema order.");

    EqmomCoalescenceLaw law;
    std::vector<std::optional<double>> bounds, upper_diameters;
    bounds.reserve(counts.size());
    upper_diameters.reserve(counts.size());
    double previous = 0.;
    for (const auto& segment : schema.segments())
    {
        const auto upper = segment.upper_mass_kg;
        const auto maximum = std::isfinite(upper) ? std::optional{diameter(p, upper)} : p.maximum_diameter_m;
        upper_diameters.push_back(maximum);
        if (!maximum)
            bounds.push_back(std::nullopt);
        else
        {
            require(*maximum >= previous, "Bubble diameter bounds must be nondecreasing.");
            previous = *maximum;
            bounds.push_back(collision_bound(p, *maximum, *maximum));
        }
        if (counts[bounds.size() - 1] > 0.)
        {
            require(bounds.back().has_value() || options.measure == EqmomCollisionMeasure::Secondary,
                "Occupied unbounded EQMOM coalescence requires a global diameter bound.");
            if (bounds.back())
                law.support_bound = *bounds.back();
        }
    }
    law.occupied_bound = [id = schema.fingerprint(), bounds = std::move(bounds)](
                             const EqmomPopulationSchema& family, std::size_t r)
    {
        require(family.fingerprint() == id, "Foreign EQMOM coalescence certificate.");
        return bounds.at(r);
    };
    auto model = std::make_shared<const eqmom_source_detail::SymmetricKernel::Model>(std::move(p), options.hamaker_J);
    law.segment_pair_bound = [id = schema.fingerprint(), diameters = std::move(upper_diameters), model](
                                 const EqmomPopulationSchema& family, std::size_t r,
                                 std::size_t s) -> std::optional<double>
    {
        require(family.fingerprint() == id, "Foreign EQMOM coalescence certificate.");
        const auto [first, second] = std::minmax(r, s);
        const auto& a = diameters.at(first);
        const auto& b = diameters.at(second);
        if (!a || !b)
            return std::nullopt;
        return collision_bound(model->properties, *a, *b);
    };
    law.mass_pair_bound = [model](double x, double y)
    {
        require(positive(x) && positive(y), "Bubble interaction mass must be finite and positive.");
        const auto [first, second] = std::minmax(x, y);
        const auto& properties = model->properties;
        const double a = diameter(properties, first), b = diameter(properties, second);
        return collision_bound(properties, a, b);
    };
    law.kernel = eqmom_source_detail::SymmetricKernel{std::move(model)};
    return law;
}

std::optional<EqmomBreakupLaw> make_eqmom_breakup_law(
    const EqmomPopulationSchema& schema, EqmomBubbleProperties p, EqmomBreakupOptions options)
{
    if (options.model == EqmomBreakupModel::None)
        return std::nullopt;
    validate(p);
    require(options.model == EqmomBreakupModel::CapillaryWeber && positive(options.critical_ca) &&
                positive(options.critical_we),
        "Invalid breakup model or thresholds.");
    EqmomBreakupLaw law;
    switch (options.daughters)
    {
        case EqmomBreakupDaughterMode::Symmetric:
            law.daughters = {{.5, 1.}};
            break;
        case EqmomBreakupDaughterMode::SmoothBeta: {
            const double shape = options.beta_shape;
            require(shape >= 2. && std::isfinite(shape), "Smooth Beta daughters require shape >= 2.");
            using Policy = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
            const double peak = 2. / (std::sqrt(pi) * boost::math::tgamma_delta_ratio(shape, .5, Policy{}));
            require(positive(peak), "Invalid Beta daughter normalization.");
            law.daughter_density = [shape, peak](double eta, double, std::uint32_t)
            {
                require(eta >= 0. && eta <= 1., "Invalid daughter mass fraction.");
                if (eta == 0. || eta == 1.)
                    return 0.;
                const double z = 2. * eta - 1.;
                const double log_base = std::abs(z) < .5 ? std::log1p(-z * z) : std::log(4. * eta * (1. - eta));
                return peak * std::exp((shape - 1.) * log_base);
            };
            break;
        }
        default:
            throw std::invalid_argument("Unknown EQMOM daughter mode.");
    }

    // For z=We_crit/We in (0,1), z*(1-z)^2 has maximum 4/27.
    const double u = p.maximum_rise_speed_m_per_s;
    const double slip_bound =
        binary64::product({4. / 27., p.rho_l, u, u, u}, p.sigma, binary64::default_tolerance, options.critical_we);
    for (const auto& segment : schema.segments())
    {
        const double upper = segment.upper_mass_kg;
        const auto d = std::isfinite(upper) ? std::optional{diameter(p, upper)} : p.maximum_diameter_m;
        const double shear = p.shear_per_s * (d ? ramp(capillary(p, *d), options.critical_ca) : 1.);
        const bool inactive = d && weber(p, *d, u) <= options.critical_we;
        law.support_bounds.push_back(upper_bound(shear + (inactive ? 0. : slip_bound)));
    }
    law.frequency = [p = std::move(p), options](double mass, std::uint32_t)
    {
        const double d = diameter(p, mass), velocity = speed(p, d);
        double rate = p.shear_per_s * ramp(capillary(p, d), options.critical_ca);
        const double we = weber(p, d, velocity);
        if (we > options.critical_we)
            rate += binary64::product({velocity, ramp(we, options.critical_we)}, d);
        require(nonnegative(rate), "Unrepresentable bubble breakup rate.");
        return rate;
    };
    return law;
}
} // namespace SimpleFluid::Reacting
