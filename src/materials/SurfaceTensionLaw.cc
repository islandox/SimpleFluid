#include "materials/SurfaceTensionLaw.hh"

#include <bit>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}

struct ConstantSurfaceTension
{
    double sigma;
    SurfaceTensionPoint operator()(double) const { return {sigma, 0}; }
};
} // namespace

SurfaceTensionLaw::SurfaceTensionLaw(std::string identity, std::uint64_t revision, double minimum_temperature_K,
    double maximum_temperature_K, bool identically_zero, Evaluator evaluator, std::string parameter_signature)
    : identity(std::move(identity)), revision(revision), minimum_temperature_K(minimum_temperature_K),
      maximum_temperature_K(maximum_temperature_K), identically_zero(identically_zero),
      parameter_signature(std::move(parameter_signature)), d_evaluator(std::move(evaluator))
{
    if (this->identity.empty() || revision == 0 || !positive(minimum_temperature_K) ||
        !positive(maximum_temperature_K) || minimum_temperature_K >= maximum_temperature_K || !d_evaluator)
        throw std::invalid_argument("QBMM surface tension requires identity, revision, a positive T interval and law.");
}

SurfaceTensionPoint SurfaceTensionLaw::evaluate(double temperature_K) const
{
    if (!positive(temperature_K))
        throw std::invalid_argument("QBMM surface tension needs a positive finite temperature.");
    if (temperature_K < minimum_temperature_K || temperature_K > maximum_temperature_K)
        throw std::invalid_argument("QBMM surface-tension temperature is outside its declared interval.");
    const auto point = d_evaluator(temperature_K);
    if (!nonnegative(point.sigma_N_per_m) || !std::isfinite(point.d_sigma_dT_N_per_m_K) ||
        (identically_zero && (point.sigma_N_per_m != 0 || point.d_sigma_dT_N_per_m_K != 0)))
        throw std::invalid_argument("QBMM surface tension or derivative violates the declared law.");
    return point;
}

std::string surface_tension_law_signature(const SurfaceTensionLaw& law)
{
    std::string result;
    const auto number = [&](std::uint64_t value)
    {
        for (unsigned shift = 0; shift < 64; shift += 8)
            result.push_back(static_cast<char>((value >> shift) & 0xffu));
    };
    const auto string = [&](const std::string& value)
    {
        number(value.size());
        result += value;
    };
    string(law.identity);
    number(law.revision);
    number(std::bit_cast<std::uint64_t>(law.minimum_temperature_K));
    number(std::bit_cast<std::uint64_t>(law.maximum_temperature_K));
    number(law.identically_zero);
    const auto* constant = law.d_evaluator.target<ConstantSurfaceTension>();
    number(constant != nullptr);
    if (constant)
        number(std::bit_cast<std::uint64_t>(constant->sigma));
    string(law.parameter_signature);
    return result;
}

SurfaceTensionLaw make_constant_surface_tension_law(double sigma_N_per_m, std::string identity, std::uint64_t revision,
    double minimum_temperature_K, double maximum_temperature_K)
{
    if (!nonnegative(sigma_N_per_m))
        throw std::invalid_argument("QBMM constant surface tension must be nonnegative and finite.");
    return SurfaceTensionLaw(std::move(identity), revision, minimum_temperature_K, maximum_temperature_K,
        sigma_N_per_m == 0, ConstantSurfaceTension{sigma_N_per_m});
}
} // namespace SimpleFluid::Reacting
