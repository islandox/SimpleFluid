/**
 * @file SchurAssembly.hh
 * @brief Shared accounting for streamed products in coupled block and Schur assembly.
 */

#pragma once

#include "solvers/CoupledPressureVelocitySolver.hh"

namespace SimpleFluid::detail
{

/** @brief Count application-owned streamed product matrices during their lifetime. */
class ScopedCoupledProduct
{
public:
    explicit ScopedCoupledProduct(CoupledPressureVelocityCacheStatistics* statistics);
    ~ScopedCoupledProduct();
    ScopedCoupledProduct(const ScopedCoupledProduct&) = delete;
    ScopedCoupledProduct& operator=(const ScopedCoupledProduct&) = delete;

private:
    CoupledPressureVelocityCacheStatistics* d_statistics;
};

} // namespace SimpleFluid::detail

#include "solvers/details/coupled/SchurAssembly.ipp"
