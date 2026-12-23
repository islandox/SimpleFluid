/** @file EqmomSmallGaussianRule.hh
 * @brief Fixed-capacity Gaussian rules for the source measure.
 */
#pragma once

#include "MoM/quadratures/EqmomSourceMeasure.hh"
#include "MoM/quadratures/details/EqmomGaussianRule.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
/** Ordered nodes with positive weights. A failed construction leaves the active span empty. */
struct SIMPLEFLUID_EQUATIONS_LOCAL SmallRule
{
    std::array<MeasureNode, 12> nodes{};
    std::uint8_t size = 0;

    [[nodiscard]] std::span<MeasureNode> active() noexcept { return std::span{nodes}.first(size); }
    [[nodiscard]] std::span<const MeasureNode> active() const noexcept { return std::span{nodes}.first(size); }
};

struct SIMPLEFLUID_EQUATIONS_LOCAL GaussianScratch
{
    std::array<double, 8> diagonal{};
    std::array<double, 8> off_diagonal{};
    std::array<double, 8> first{};
};

namespace small_gaussian_detail
{
// Nodes and weights computed from polynomial roots and weight formulas in 90-digit arithmetic.
// Legendre uses the uniform probability measure on [0, 1]. Laguerre uses exp(-x) on [0, infinity).
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule legendre_4{
    {{
        {0.06943184420297371238802676, 0.1739274225687269286865320},
        {0.3300094782075718675986671, 0.3260725774312730713134680},
        {0.6699905217924281324013329, 0.3260725774312730713134680},
        {0.9305681557970262876119732, 0.1739274225687269286865320},
    }},
    4};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule legendre_5{
    {{
        {0.04691007703066800360118656, 0.1184634425280945437571320},
        {0.2307653449471584544818428, 0.2393143352496832340206458},
        {0.50, 0.2844444444444444444444444},
        {0.7692346550528415455181572, 0.2393143352496832340206458},
        {0.9530899229693319963988134, 0.1184634425280945437571320},
    }},
    5};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule legendre_6{
    {{
        {0.03376524289842398609384922, 0.08566224618958517252014807},
        {0.1693953067668677431693002, 0.1803807865240693037849168},
        {0.3806904069584015456847491, 0.2339569672863455236949352},
        {0.6193095930415984543152509, 0.2339569672863455236949352},
        {0.8306046932331322568306998, 0.1803807865240693037849168},
        {0.9662347571015760139061508, 0.08566224618958517252014807},
    }},
    6};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule legendre_8{
    {{
        {0.01985507175123188415821957, 0.05061426814518812957626568},
        {0.1016667612931866302042230, 0.1111905172266872352721780},
        {0.2372337950418355070911305, 0.1568533229389436436689811},
        {0.4082826787521750975302619, 0.1813418916891809914825752},
        {0.5917173212478249024697381, 0.1813418916891809914825752},
        {0.7627662049581644929088695, 0.1568533229389436436689811},
        {0.8983332387068133697957770, 0.1111905172266872352721780},
        {0.9801449282487681158417804, 0.05061426814518812957626568},
    }},
    8};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule laguerre_4{
    {{
        {0.3225476896193923118003615, 0.6031541043416336016359660},
        {1.745761101158346575686817, 0.3574186924377996866414920},
        {4.536620296921127983279285, 0.03888790851500538427243817},
        {9.395070912301133129233536, 0.0005392947055613274501037906},
    }},
    4};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule laguerre_5{
    {{
        {0.2635603197181409102030619, 0.5217556105828086524758609},
        {1.413403059106516792218408, 0.3986668110831759274541333},
        {3.596425771040722081223187, 0.07594244968170759538765331},
        {7.085810005858837556922124, 0.003611758679922048454461263},
        {12.64080084427578265943322, 0.00002336997238577622789114908},
    }},
    5};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule laguerre_6{
    {{
        {0.2228466041792606894643548, 0.4589646739499635935682849},
        {1.188932101672623030743151, 0.4170008307721209941133776},
        {2.992736326059314077691325, 0.1133733820740449757387062},
        {5.775143569104510501839830, 0.01039919745314907489891330},
        {9.837467418382589917715547, 0.0002610172028149320594792429},
        {15.98287398060170178254579, 8.985479064296212388252921e-7},
    }},
    6};

SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule legendre_10{{{
                                                                       {0x1.ab83f3aa1a507p-7, 0x1.1115f8b62dc1fp-5},
                                                                       {0x1.1459a858d3435p-4, 0x1.32138c878efe5p-4},
                                                                       {0x1.4848dbae43cd1p-3, 0x1.c0b059d00bc31p-4},
                                                                       {0x1.2219ffb7f4a92p-2, 0x1.13baa7a559bfep-3},
                                                                       {0x1.b3c6be1db8762p-2, 0x1.2e9de7014d6efp-3},
                                                                       {0x1.261ca0f123c4fp-1, 0x1.2e9de7014d6efp-3},
                                                                       {0x1.6ef3002405ab7p-1, 0x1.13baa7a559bfep-3},
                                                                       {0x1.adedc9146f0ccp-1, 0x1.c0b059d00bc31p-4},
                                                                       {0x1.dd74caf4e5979p-1, 0x1.32138c878efe5p-4},
                                                                       {0x1.f951f0315796cp-1, 0x1.1115f8b62dc1fp-5},
                                                                   }},
    10};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule legendre_12{{{
                                                                       {0x1.2e1c4e37a2fdep-7, 0x1.8275d9dea6d8fp-6},
                                                                       {0x1.88bc58023ba64p-5, 0x1.b60602bce6181p-5},
                                                                       {0x1.d73d4449dc328p-4, 0x1.47d7258f22d8fp-4},
                                                                       {0x1.a6961f47f100fp-3, 0x1.a0163e6b1ab72p-4},
                                                                       {0x1.43ab96faba731p-2, 0x1.de3155c256ab5p-4},
                                                                       {0x1.bfe1681c273c7p-2, 0x1.fe40ce6d4f025p-4},
                                                                       {0x1.200f4bf1ec61dp-1, 0x1.fe40ce6d4f025p-4},
                                                                       {0x1.5e2a3482a2c67p-1, 0x1.de3155c256ab5p-4},
                                                                       {0x1.965a782e03bfcp-1, 0x1.a0163e6b1ab72p-4},
                                                                       {0x1.c5185776c479bp-1, 0x1.47d7258f22d8fp-4},
                                                                       {0x1.e7743a7fdc45ap-1, 0x1.b60602bce6181p-5},
                                                                       {0x1.fb478ec721741p-1, 0x1.8275d9dea6d8fp-6},
                                                                   }},
    12};

SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule laguerre_8{{{
                                                                      {0x1.5cbb915f670afp-3, 0x1.7a0c92d51d657p-2},
                                                                      {0x1.ceb1ffd1617fdp-1, 0x1.acd6711e60ff2p-2},
                                                                      {0x1.20239b4fde732p+1, 0x1.680733b342602p-3},
                                                                      {0x1.11119d974e47bp+2, 0x1.11265f197bb3ap-5},
                                                                      {0x1.c2f01d367f568p+2, 0x1.6e491379be760p-9},
                                                                      {0x1.5845c35e27087p+3, 0x1.7cb24556fcd7fp-14},
                                                                      {0x1.f7b3a3b1a44fdp+3, 0x1.c79336fddf81fp-21},
                                                                      {0x1.6dcf63396143ep+4, 0x1.201286cd734ecp-30},
                                                                  }},
    8};
SIMPLEFLUID_EQUATIONS_LOCAL inline constexpr SmallRule laguerre_10{{{
                                                                       {0x1.1a33768c970c9p-3, 0x1.3bd7fce3cf5f3p-2},
                                                                       {0x1.757b111411adfp-1, 0x1.9abf2ec5fba27p-2},
                                                                       {0x1.ceef8f76edab9p+0, 0x1.be9a961cb3158p-3},
                                                                       {0x1.b3622dede64a3p+1, 0x1.fc9ed52df0e64p-5},
                                                                       {0x1.635c18c52f60ap+2, 0x1.37588055dc806p-7},
                                                                       {0x1.0a909c7e41380p+3, 0x1.8acb133884d94p-11},
                                                                       {0x1.7b004b28537adp+3, 0x1.da1c7bd225785p-16},
                                                                       {0x1.0477d70f4ebbcp+4, 0x1.c84440dfb409fp-22},
                                                                       {0x1.5ff203f6e1d6fp+4, 0x1.f9a7ddd2bcda1p-30},
                                                                       {0x1.debb2cca53dc4p+4, 0x1.16fe3e009670fp-40},
                                                                   }},
    10};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool valid_order(unsigned order) noexcept
{
    return order >= 4 && order <= 6;
}

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool solve_rule(std::span<double> diagonal,
    std::span<double> off_diagonal, std::span<double> first, double scale, double upper, double count,
    SmallRule& output) noexcept
{
    using namespace eqmom_quadrature_detail;
    if (!first_eigenvector_components(diagonal, off_diagonal, first))
        return false;

    int weight_exponent = 0;
    const double weight_mantissa = std::frexp(count, &weight_exponent);
    auto nodes = std::span{output.nodes}.first(diagonal.size());
    for (std::size_t i = 0; i < diagonal.size(); ++i)
    {
        const double local = diagonal[i] * scale;
        if (!(local > 0 && local < upper && std::isfinite(first[i])))
            return false;
        const double weight = gaussian_weight(first[i], weight_mantissa, weight_exponent);
        if (!(weight > 0 && std::isfinite(weight)))
            return false;
        nodes[i] = {local, weight};
    }

    std::ranges::sort(nodes, {}, &MeasureNode::local);
    if (std::ranges::adjacent_find(nodes, {}, &MeasureNode::local) != nodes.end())
        return false;
    output.size = static_cast<std::uint8_t>(nodes.size());
    return true;
}
} // namespace small_gaussian_detail

/** Shifted Gauss–Legendre rule on [0, 1]. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool small_legendre(unsigned order, SmallRule& output) noexcept
{
    using namespace small_gaussian_detail;
    switch (order)
    {
        case 4:
            output = legendre_4;
            return true;
        case 5:
            output = legendre_5;
            return true;
        case 6:
            output = legendre_6;
            return true;
        case 8:
            output = legendre_8;
            return true;
        case 10:
            output = legendre_10;
            return true;
        case 12:
            output = legendre_12;
            return true;
        default:
            output.size = 0;
            return false;
    }
}

/** Standard Gauss–Laguerre rule for the probability density exp(-x). */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool small_laguerre(unsigned order, SmallRule& output) noexcept
{
    using namespace small_gaussian_detail;
    switch (order)
    {
        case 4:
            output = laguerre_4;
            return true;
        case 5:
            output = laguerre_5;
            return true;
        case 6:
            output = laguerre_6;
            return true;
        case 8:
            output = laguerre_8;
            return true;
        case 10:
            output = laguerre_10;
            return true;
        default:
            output.size = 0;
            return false;
    }
}

/** Full-support Gaussian rule for Beta(mean / width, (1 - mean) / width) with the given total count. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool small_beta(
    unsigned order, double mean, double width, GaussianScratch& scratch, SmallRule& output, double count = 1.) noexcept
{
    using namespace small_gaussian_detail;
    output.size = 0;
    if (!valid_order(order) ||
        !(mean > 0 && mean < 1 && width > 0 && std::isfinite(width) && count > 0 && std::isfinite(count)))
        return false;

    auto diagonal = std::span{scratch.diagonal}.first(order);
    auto off_diagonal = std::span{scratch.off_diagonal}.first(order);
    auto first = std::span{scratch.first}.first(order);
    eqmom_quadrature_detail::shifted_jacobi(diagonal, off_diagonal, mean, 1 - mean, width);
    return solve_rule(diagonal, off_diagonal, first, 1., 1., count, output);
}

/** Full-support Gaussian rule for Gamma(shape = mean / width, scale = width) with the given total count. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool small_gamma(
    unsigned order, double mean, double width, GaussianScratch& scratch, SmallRule& output, double count = 1.) noexcept
{
    using namespace small_gaussian_detail;
    output.size = 0;
    if (!valid_order(order) ||
        !(mean > 0 && std::isfinite(mean) && width > 0 && std::isfinite(width) && count > 0 && std::isfinite(count)))
        return false;

    auto diagonal = std::span{scratch.diagonal}.first(order);
    auto off_diagonal = std::span{scratch.off_diagonal}.first(order);
    auto first = std::span{scratch.first}.first(order);
    const double scale = eqmom_quadrature_detail::scaled_laguerre(diagonal, off_diagonal, mean, width);
    return solve_rule(diagonal, off_diagonal, first, scale, std::numeric_limits<double>::infinity(), count, output);
}

/** One-sided Gauss–Jacobi rule for the probability density p * x^(p - 1) on [0, 1]. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL inline bool small_power(
    unsigned order, double p, GaussianScratch& scratch, SmallRule& output) noexcept
{
    using namespace small_gaussian_detail;
    output.size = 0;
    if ((!valid_order(order) && order != 8) || !(p > 0 && std::isfinite(p)))
        return false;

    auto diagonal = std::span{scratch.diagonal}.first(order);
    auto off_diagonal = std::span{scratch.off_diagonal}.first(order);
    auto first = std::span{scratch.first}.first(order);
    // The inverse precision is also the complementary mean. Form it
    // directly from p, so a mean rounded to one cannot lose that shape.
    const double precision = 1. + p;
    const double complement = 1. / precision;
    eqmom_quadrature_detail::shifted_jacobi(diagonal, off_diagonal, p / precision, complement, complement);
    return solve_rule(diagonal, off_diagonal, first, 1., 1., 1., output);
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail
