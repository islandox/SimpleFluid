/** @file EqmomSymmetricKernel.hh
 * @brief Private callable for pure, frozen coalescence laws.
 */
#pragma once

#include "utils/export_helper.hh"

#include <memory>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
// The provider must own its inputs and be pure. Both orders use the same arguments.
// Replacing or wrapping the callable restores the general kernel path.
struct SIMPLEFLUID_EQUATIONS_LOCAL SymmetricKernel
{
    struct Model;
    std::shared_ptr<const Model> model;

    double operator()(double x, double y) const;
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
