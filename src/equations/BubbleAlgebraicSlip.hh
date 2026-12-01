/** @file BubbleAlgebraicSlip.hh
 * @brief Single-bubble drag and terminal rise speed, and the Richardson–Zaki exponent.
 */
#pragma once

#include "utils/export_helper.hh"

#include <optional>

namespace SimpleFluid::Reacting
{

enum class AlgebraicBubbleSlipModel
{
    Celata2007,
    Stokes,
    SchillerNaumann,
    Tomiyama1998Pure,
    Tomiyama1998SlightlyContaminated,
    Tomiyama1998FullyContaminated
};

struct AlgebraicBubbleTerminalResult
{
    double speed = 0.;    ///< Terminal speed in m/s.
    double reynolds = 0.; ///< Diameter-based Reynolds number.
    double eotvos = 0.;
    double morton = 0.; ///< Zero if unavailable for Celata2007.
    double drag_coefficient = 0.;
    bool within_experimental_range = false;
};

/** Evaluate drag at positive Reynolds number and nonnegative Eotvos number. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT double algebraic_bubble_drag_coefficient(
    AlgebraicBubbleSlipModel model, double reynolds, double eotvos = 0.);

/** Solve for the positive terminal speed using SI inputs and the gravity magnitude.
 * Surface tension is required for Celata and Tomiyama. Without surface tension,
 * Stokes and Schiller–Naumann report zero Eotvos and Morton diagnostics. Zero gravity
 * gives an all-zero result with the range flag false. The range flag reports
 * correlation applicability. Invalid input, range errors in binary64 arithmetic,
 * and nonconvergence raise exceptions.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT AlgebraicBubbleTerminalResult solve_algebraic_bubble_terminal_velocity(
    AlgebraicBubbleSlipModel model, double radius, double rho_l, double rho_g, double mu_l, std::optional<double> sigma,
    double gravity, int max_iterations = 100, double relative_tolerance = 1.e-10);

/** Evaluate the Richardson–Zaki exponent at a finite, nonnegative Reynolds number. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT double richardson_zaki_exponent(double reynolds);

} // namespace SimpleFluid::Reacting
