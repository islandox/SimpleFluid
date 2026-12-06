#pragma once

#include "MoM/quadratures/details/QbmmArithmetic.hh"

#include <vector>

namespace SimpleFluid::Reacting::qbmm_detail
{
// Shared backward-Euler film balance at a fixed liquid volume. Keep the
// extensive driving difference until the final transfer is formed.
template<class Film, class Emit>
void implicit_film_transfers(double dissolved, double volume, const std::vector<Film>& requests, Emit emit)
{
    // Center the solve on the stiffest equilibrium. Recompute the centered
    // numerator at a node when subtracting its offset would cancel.
    const auto& stiffest = *std::ranges::max_element(requests, {}, &Film::alpha);
    const double reference = stiffest.equilibrium_concentration;
    const double maximum = std::numeric_limits<double>::max();
    const double max_equilibrium =
        std::ranges::max(requests, {}, &Film::equilibrium_concentration).equilibrium_concentration;
    const double peak_inventory = std::max(dissolved, volume * max_equilibrium);
    const double bound = maximum / (1. + static_cast<double>(requests.size()));
    const bool normalize = stiffest.alpha > bound || (peak_inventory > 1 && stiffest.alpha > bound / peak_inventory);
    const double scale = normalize && stiffest.alpha > 1 ? std::scalbn(1., std::ilogb(stiffest.alpha)) : 1.;
    Sum denominator;
    denominator += 1 / scale;
    for (const auto& request : requests)
        denominator += request.alpha / scale;
    const double denominator_value = denominator.value();
    const auto centered_numerator = [&](double center)
    {
        Sum numerator;
        numerator.append(product_terms({dissolved}, scale));
        numerator.append(product_terms({-volume, center}, scale));
        for (const auto& request : requests)
            numerator.append(product_terms({request.alpha, request.equilibrium_concentration - center, volume}, scale));
        return numerator;
    };
    const double reference_numerator = centered_numerator(reference).value();
    for (const auto& request : requests)
    {
        const double gap = request.equilibrium_concentration - reference;
        double driving_numerator = reference_numerator;
        if (gap != 0)
        {
            const double shift = gap * volume * denominator_value;
            driving_numerator -= shift;
            if (!std::isnormal(shift) ||
                std::abs(driving_numerator) <= .5 * std::max(std::abs(reference_numerator), std::abs(shift)))
                driving_numerator = centered_numerator(request.equilibrium_concentration).value();
        }
        if (driving_numerator == 0)
            continue;
        const double transfer =
            product({request.alpha, driving_numerator}, scale, qbmm_reconstruction_tolerance, denominator_value);
        emit(request, transfer);
    }
}
} // namespace SimpleFluid::Reacting::qbmm_detail
