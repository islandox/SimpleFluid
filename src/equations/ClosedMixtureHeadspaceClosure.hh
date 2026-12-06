/**
 * @file ClosedMixtureHeadspaceClosure.hh
 * @brief Physical evaluation of a closed lumped headspace with a supplied gas EOS.
 */
#pragma once

#include "equations/PlanarFreeSurfaceClosure.hh"
#include "equations/ReactingThermodynamics.hh"

namespace SimpleFluid::detail::closed_mixture_headspace
{

struct InventoryCandidate
{
    GasMolesBySpecies moles, escaped;
    GasMoleSums amount_sums, escape_sums;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL HeadspaceMetadata make_metadata(
    const Reacting::MixtureThermodynamics* thermodynamics, std::string provider_identity,
    std::uint64_t provider_revision);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_options(const HeadspaceOptions& options, const HeadspaceMetadata& metadata,
    const Reacting::MixtureThermodynamics* thermodynamics);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL GasMoleSums make_amount_sums(const GasMolesBySpecies& amounts);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL InventoryCandidate prospective(const GasMolesBySpecies& moles,
    const GasMolesBySpecies& accumulated_escapes, const GasMoleSums& amount_sums, const GasMoleSums& escape_sums,
    const GasMolesBySpecies& escaped);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL HeadspaceState recover(const Reacting::MixtureThermodynamics& thermodynamics,
    real_t volume, real_t temperature, const GasMolesBySpecies& amounts);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_initial_pressure(const HeadspaceState& candidate, real_t initial_pressure);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_commit_state(const HeadspaceState& state, real_t vessel_volume);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_receipt(const HeadspaceState& expected, const HeadspaceState& supplied);

} // namespace SimpleFluid::detail::closed_mixture_headspace
