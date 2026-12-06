#include "solvers/details/LowMachQbmmAlgebraicSlip.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/details/AlgebraicPopulationSlip.hh"

#include <stdexcept>

namespace SimpleFluid::Reacting::algebraic_slip_detail
{
void validate_collective_options(
    const EqmomMesh& mesh, const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode mode)
{
    using collective_detail::require_uniform_value;
    collective_detail::collective_local_validation(mesh, "Algebraic drift options",
        [&]
        {
            validate_options(options);
            if (mode != AlgebraicFamilyRadiusMode::VolumeMean && mode != AlgebraicFamilyRadiusMode::SauterMean)
                throw std::invalid_argument("Unknown algebraic family radius mode.");
        });
    for (std::size_t axis = 0; axis < 3; ++axis)
        require_uniform_value(mesh, options.gravity_m_per_s2.component(axis), "Algebraic drift gravity");
    require_uniform_value(mesh, static_cast<int>(options.gate), "Algebraic drift gate");
    require_uniform_value(mesh, static_cast<int>(options.model), "Algebraic drift model");
    require_uniform_value(mesh, options.max_iterations, "Algebraic drift iteration limit");
    require_uniform_value(mesh, options.relative_tolerance, "Algebraic drift tolerance");
    require_uniform_value(mesh, static_cast<int>(mode), "Algebraic family radius mode");
    const auto& rz = options.richardson_zaki;
    require_uniform_value(mesh, int(rz.enabled), "Richardson–Zaki activation");
    require_uniform_value(mesh, static_cast<int>(rz.mode), "Richardson–Zaki mode");
    require_uniform_value(mesh, rz.constant_exponent.value_or(-1.), "Richardson–Zaki constant exponent");
    require_uniform_value(mesh, rz.maximum_void_fraction.value_or(-1.), "Richardson–Zaki applicability cap");
}
} // namespace SimpleFluid::Reacting::algebraic_slip_detail
