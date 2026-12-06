/**
 * @file ScalarSourceDecayTransport.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Liquid-phase scalar source-decay scalar model.
 * @version 0.1
 * @date 2026-07-21
 *
 * @copyright Copyright (c) 2026
 *
 */
#pragma once
#include "utils/export_helper.hh"

#include "geometry/MeshConcepts.hh"

#include "FVM/TransportAssemblyPacks.hh"
#include "dataclass/Database.hh"
#include "dataclass/DatabaseOptionReader.hh"
#include "dataclass/typedefs.hh"
#include "fields/MeshFieldTraits.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid
{

/**
 * @brief Runtime controls for scalar source-decay groups.
 */
struct ScalarSourceDecayOptions
{
    int group_count = 0;
    ArrReal decay_constants;
    ArrReal initial_concentrations;
    ArrReal source_terms; ///< Scalar amount/(bulk m3 s), independently supplied for each group.
    real_t effective_diffusivity = 0.0; ///< Shared liquid-phase diffusivity.
};

/**
 * @brief Globally reduced inventory balance for one scalar_group group and step.
 *
 * Every quantity is an integrated inventory rather than a rate.  A positive
 * boundary_outflow is inventory that left the domain during the step.
 */
template<class Scalar> struct ScalarInventoryDiagnostics
{
    Scalar inventory_before{};
    Scalar source_added{};
    Scalar decay_removed{};
    Scalar positivity_adjustment{};
    Scalar boundary_outflow{};
    Scalar inventory_after{};
    Scalar balance_error{};
};

/**
 * @brief Validate scalar_group group counts, vectors, and transport constants.
 *
 * @param options Candidate scalar_group configuration.
 */
inline void validate_scalar_source_decay_options(
    const ScalarSourceDecayOptions& options)
{
    if (options.group_count < 0)
    {
        throw std::invalid_argument(
            "Scalar group group count cannot be negative.");
    }
    const auto count = static_cast<size_t>(options.group_count);
    auto check_size =
        [count](const ArrReal& values, const std::string& label)
    {
        if (!values.empty() && values.size() != count)
        {
            throw std::invalid_argument(
                label + " must be empty or match scalar_group_count.");
        }
        for (const auto value : values)
        {
            if (!std::isfinite(value))
            {
                throw std::invalid_argument(
                    label + " values must be finite.");
            }
        }
    };
    check_size(options.decay_constants, "scalar_group_decay_constants");
    check_size(
        options.initial_concentrations,
        "scalar_group_initial_concentrations");
    check_size(options.source_terms, "scalar_group_source_terms");
    for (const auto value : options.decay_constants)
    {
        if (value < 0.0)
        {
            throw std::invalid_argument(
                "Scalar group decay constants cannot be negative.");
        }
    }
    for (const auto value : options.initial_concentrations)
    {
        if (value < 0.0)
        {
            throw std::invalid_argument(
                "Scalar group initial concentrations cannot be negative.");
        }
    }
    for (const auto value : options.source_terms)
    {
        if (value < 0.0)
        {
            throw std::invalid_argument(
                "Scalar group source terms cannot be negative.");
        }
    }
    if (!std::isfinite(options.effective_diffusivity)
        || options.effective_diffusivity < 0.0)
    {
        throw std::invalid_argument(
            "Scalar group effective diffusivity must be finite and non-negative.");
    }
}

/**
 * @brief Parse scalar source-decay options from a flat database.
 *
 * @param database Database containing optional scalar_group keys.
 * @return Validated scalar_group options.
 */
inline ScalarSourceDecayOptions
scalar_source_decay_options_from_database(
    const Database& database)
{
    for (const auto* key : {
             "precursor_group_count",
             "precursor_decay_constants",
             "precursor_initial_concentrations",
             "precursor_source_terms",
             "precursor_power_yields",
             "precursor_effective_diffusivity"})
    {
        if (database.contains(key))
        {
            throw std::invalid_argument(
                std::string(key) + " is retired; configure scalar_group_* inventory sources and transport explicitly.");
        }
    }

    ScalarSourceDecayOptions options;
    const detail::DatabaseOptionReader reader(
        database, "Scalar source-decay model");
    options.group_count = reader.value_or<int>(
        "scalar_group_count", options.group_count);
    options.decay_constants = reader.value_or<ArrReal>(
        "scalar_group_decay_constants", options.decay_constants);
    options.initial_concentrations = reader.value_or<ArrReal>(
        "scalar_group_initial_concentrations",
        options.initial_concentrations);
    options.source_terms = reader.value_or<ArrReal>(
        "scalar_group_source_terms", options.source_terms);
    options.effective_diffusivity = reader.value_or<real_t>(
        "scalar_group_effective_diffusivity",
        options.effective_diffusivity);
    validate_scalar_source_decay_options(options);
    return options;
}

/**
 * @brief Conservative liquid-phase scalar source-decay transport.
 *
 * The persistent state is the mixture-volume inventory @f$\alpha_l C_i@f$.
 * Source and decay are integrated exactly over each step, then conservative
 * liquid advection and optional diffusion solve for @f$C_i@f$ with storage
 * and advection weight @f$\alpha_l@f$, diffusion coefficient
 * @f$\alpha_l D_i^{eff}@f$, and homogeneous zero-flux diffusion boundaries.
 *
 * Amount units are declared by the caller and must be identical in concentration,
 * bulk-volume sources, and the optional spatial source field. This utility does
 * not define species stoichiometry, thermal coupling, or a reaction mechanism.
 *
 * @tparam Pack Tpetra type pack used for mesh and field storage.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes,
         SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_EQUATIONS_EXPORT ScalarSourceDecayTransport
{
public:
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using mesh_type = MeshType;
    using field_traits = MeshFieldTraits<Pack, mesh_type>;
    using field_type = typename field_traits::scalar_cell_type;
    using face_flux_field_type = typename field_traits::scalar_face_type;
    using diagnostics_type = ScalarInventoryDiagnostics<scalar_type>;

    /** Complete accepted scalar_group state, tied to one configuration and geometry. */
    class StateSnapshot
    {
        friend class ScalarSourceDecayTransport;
        const ScalarSourceDecayTransport* owner = nullptr;
        std::shared_ptr<const int> configuration;
        std::uint64_t epoch{};
        std::array<std::vector<std::vector<scalar_type>>, 3> values;
        std::vector<diagnostics_type> diagnostics;
        bool inventory_initialized{};
    };

    [[nodiscard]] StateSnapshot snapshot() const;
    void restore(const StateSnapshot& saved);

    /**
     * @brief Construct a scalar_group model on a mesh.
     * @note Construction validates options collectively on the mesh communicator.
     */
    ScalarSourceDecayTransport(SP<const mesh_type> mesh, ScalarSourceDecayOptions options = {});

    /**
     * @brief Replace scalar_group options and rebuild group fields.
     * @note Invoke collectively on every mesh rank.
     */
    void configure(const ScalarSourceDecayOptions& options);

    /**
     * @brief True when at least one scalar_group group is active.
     */
    bool enabled() const noexcept
    {
        return !d_fields.empty();
    }

    /**
     * @brief Number of configured scalar_group groups.
     */
    size_t group_count() const noexcept { return d_fields.size(); }

    /**
     * @brief Concentration field for a zero-based scalar_group group index.
     */
    const field_type& concentration(size_t group) const
    {
        return *d_fields.at(group);
    }

    /**
     * @brief Conserved liquid inventory @f$\alpha_l C_i@f$ for a group.
     */
    const field_type& liquid_inventory(size_t group) const
    {
        return *d_inventories.at(group);
    }

    /**
     * @brief Source field for a zero-based scalar_group group index.
     */
    const field_type& source(size_t group) const
    {
        return *d_sources.at(group);
    }

    /**
     * @brief Fields that can be published to solution output.
     */
    const std::map<std::string, const field_type*>& output_fields() const
        noexcept
    {
        return d_output_fields;
    }

    /**
     * @brief Last globally reduced inventory balance for a scalar_group group.
     *
     * The returned values are replicated on every rank after each advance.
     */
    const diagnostics_type& last_inventory_diagnostics(size_t group) const
    {
        return d_last_inventory_diagnostics.at(group);
    }

    /**
     * @brief Initialize conserved inventories from the current liquid fraction.
     *
     * Call before transport to bind concentrations to the initial liquid fraction.
     * The first advance initializes lazily when this call is omitted.
     */
    void initialize_inventory(const field_type& alpha_l);

private:
    template<TpetraTypePack, SimpleFluid::MeshType> friend class ScalarSourceDecayDriver;

    struct SIMPLEFLUID_EQUATIONS_LOCAL GroupCandidate
    {
        explicit GroupCandidate(const SP<const mesh_type>& mesh);

        field_type concentration;
        field_type inventory;
        field_type source;
        diagnostics_type diagnostics;
        scalar_type reaction_inventory_reference{};
    };

    struct SIMPLEFLUID_EQUATIONS_LOCAL TransportWeights
    {
        explicit TransportWeights(const SP<const mesh_type>& mesh);

        field_type liquid_fraction;
        field_type diffusivity;
    };

    struct SIMPLEFLUID_EQUATIONS_LOCAL GroupTransportRequest
    {
        FVM::WeightedScalarTerms<Pack, mesh_type> terms;
        FVM::CoefficientTransportBoundary<Pack, mesh_type> boundary;
        FVM::WeightedScalarAssemblyOptions<Pack, mesh_type> options;
    };

    SIMPLEFLUID_EQUATIONS_LOCAL
    bool prepare_step(scalar_type time_step, const field_type& alpha_l, const field_type* additional_source,
        const face_flux_field_type* liquid_face_flux) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void evaluate_reaction(size_t group, scalar_type time_step, const field_type& alpha_l,
        const field_type* additional_source, GroupCandidate& candidate) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void prepare_transport_weights(const field_type& alpha_l, TransportWeights& weights) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    GroupTransportRequest close_group_transport(scalar_type time_step, const GroupCandidate& candidate,
        const TransportWeights& weights, const face_flux_field_type& face_flux, field_type& old_concentration) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void accept_transport_candidate(const field_type& old_concentration, const TransportWeights& weights,
        GroupCandidate& candidate) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void commit_step(const std::vector<GroupCandidate>& candidates);

    /** @brief Validate options collectively before group-dependent allocation. */
    SIMPLEFLUID_EQUATIONS_LOCAL
    void validate_collective_configuration(
        const ScalarSourceDecayOptions& options) const;

    /** @brief Require every rank to select the same collective update path. */
    SIMPLEFLUID_EQUATIONS_LOCAL
    void validate_collective_advance_selection(
        scalar_type time_step,
        const field_type* additional_source,
        const face_flux_field_type* liquid_face_flux) const;

    /** @brief Require a finite liquid fraction in the interval (0, 1]. */
    static scalar_type checked_liquid_fraction(scalar_type value)
    {
        if (!std::isfinite(value)
            || value <= scalar_type{}
            || value > scalar_type{1})
        {
            throw std::invalid_argument(
                "Scalar group liquid fractions must be finite and in (0, 1].");
        }
        return value;
    }

    SIMPLEFLUID_EQUATIONS_LOCAL
    void validate_liquid_fraction_field(const field_type& alpha_l) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void reconstruct_concentrations(const field_type& alpha_l, GroupCandidate& candidate) const;

    SIMPLEFLUID_EQUATIONS_LOCAL
    void update_inventory_diagnostics(scalar_type time_step, const field_type& alpha_l,
        const face_flux_field_type* liquid_face_flux, GroupCandidate& candidate) const;

    /** @brief Sum a rank-local scalar and replicate it on every rank. */
    scalar_type global_sum(scalar_type local_value) const
    {
        scalar_type result{};
        Teuchos::reduceAll(
            *d_mesh->owned_cell_map()->getComm(),
            Teuchos::REDUCE_SUM,
            1,
            &local_value,
            &result);
        return result;
    }

    /** @brief Replicate the maximum of a rank-local integer flag. */
    int global_max(int local_value) const
    {
        int result{};
        Teuchos::reduceAll(
            *d_mesh->owned_cell_map()->getComm(),
            Teuchos::REDUCE_MAX,
            1,
            &local_value,
            &result);
        return result;
    }

    /** @brief Replicate the maximum of a rank-local scalar. */
    scalar_type global_maximum(scalar_type local_value) const
    {
        scalar_type result{};
        Teuchos::reduceAll(
            *d_mesh->owned_cell_map()->getComm(),
            Teuchos::REDUCE_MAX,
            1,
            &local_value,
            &result);
        return result;
    }

    static ArrReal complete_vector(
        const ArrReal& values,
        size_t count,
        real_t fallback)
    {
        if (values.empty())
        {
            return ArrReal(count, fallback);
        }
        return values;
    }

    std::shared_ptr<const int> d_snapshot_configuration;
    SP<const mesh_type> d_mesh;
    ScalarSourceDecayOptions d_options;
    ArrReal d_decay_constants;
    ArrReal d_initial_concentrations;
    ArrReal d_source_terms;
    std::vector<std::unique_ptr<field_type>> d_fields;
    std::vector<std::unique_ptr<field_type>> d_inventories;
    std::vector<std::unique_ptr<field_type>> d_sources;
    std::vector<diagnostics_type> d_last_inventory_diagnostics;
    std::map<std::string, const field_type*> d_output_fields;
    std::uint64_t d_restore_generation = 0;
    bool d_inventory_initialized = false;
};
extern template class ScalarSourceDecayTransport<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
