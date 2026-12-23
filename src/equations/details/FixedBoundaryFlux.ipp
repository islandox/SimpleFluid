/** @file FixedBoundaryFlux.ipp
 * @brief Inline definitions for FixedBoundaryFlux.hh.
 */

namespace SimpleFluid::detail
{

inline void validate_fixed_boundary_flux_configuration(const Teuchos::Comm<int>& comm,
    const std::vector<std::string>& names, bool has_provider, std::uint64_t generation,
    std::optional<std::uint64_t> revision, const char* mismatch_message)
{
    const auto agrees = [&](const auto value)
    {
        auto minimum = value;
        auto maximum = value;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &value, &minimum);
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &value, &maximum);
        return minimum == maximum;
    };
    const bool count_matches = agrees(static_cast<int>(names.size()));

    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& name : names)
    {
        for (const unsigned char character : name)
        {
            hash ^= character;
            hash *= 1099511628211ULL;
        }
        hash ^= 0xffU;
        hash *= 1099511628211ULL;
    }

    const bool names_match = agrees(static_cast<unsigned long long>(hash));
    const bool generation_matches = agrees(static_cast<unsigned long long>(generation));
    const bool revision_matches = !revision || agrees(static_cast<unsigned long long>(*revision));
    const int local_provider_error = has_provider == !names.empty() ? 0 : 1;
    int any_provider_error = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_provider_error, &any_provider_error);
    if (!count_matches || !names_match || !generation_matches || !revision_matches || any_provider_error != 0)
    {
        throw std::invalid_argument(mismatch_message);
    }
}

template<class Mesh, class Admissible>
void validate_fixed_boundary_flux_faces(const Teuchos::Comm<int>& comm, const Mesh& mesh,
    const std::vector<std::string>& names, Admissible&& admissible, const char* owner, const char* requirement)
{
    for (const auto& name : names)
    {
        int local_faces = 0;
        for (const auto& [batch_id, batch] : mesh.boundary_batches())
        {
            if (mesh.boundary_batch_name(batch_id) != name)
            {
                continue;
            }
            for (const auto face_lid : batch.face_lids)
            {
                local_faces += mesh.is_owned_face(face_lid) ? 1 : 0;
            }
        }
        const int local_condition_error = admissible(name) ? 0 : 1;
        int global_faces = 0;
        int any_condition_error = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_faces, &global_faces);
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_condition_error, &any_condition_error);
        if (global_faces == 0 || any_condition_error != 0)
        {
            throw std::invalid_argument(std::string(owner) + " fixed-flux boundary '" + name + "' " + requirement);
        }
    }
}

template<class Mesh, class Provider, class Create, class Store>
auto sample_fixed_boundary_fluxes(const Teuchos::Comm<int>& comm, const Mesh& mesh,
    const std::vector<std::string>& names, const Provider& provider, Create&& create, Store&& store)
{
    return collective_stage(comm,
        collective_peer_error("Fixed boundary volume-flux provider failed on another mesh rank."),
        [&]
        {
            auto values = create();
            for (const auto& [batch_id, batch] : mesh.boundary_batches())
            {
                const auto& name = mesh.boundary_batch_name(batch_id);
                if (!std::binary_search(names.begin(), names.end(), name))
                {
                    continue;
                }
                for (std::size_t in_batch = 0; in_batch < batch.face_lids.size(); ++in_batch)
                {
                    const auto face_lid = batch.face_lids[in_batch];
                    if (!mesh.is_owned_face(face_lid))
                    {
                        continue;
                    }
                    const auto value = provider(batch_id, in_batch, face_lid);
                    if (!std::isfinite(value))
                    {
                        throw std::invalid_argument("Fixed boundary volume flux must be finite [m^3/s].");
                    }
                    store(values, face_lid, value);
                }
            }
            return values;
        });
}

template<class Cache>
Cache fixed_boundary_flux_cache(const Cache& boundary_cache, const std::vector<std::string>& names)
{
    auto result = boundary_cache;
    for (const auto& name : names)
    {
        result.type_by_name[name] = BoundaryConditionType::Neumann;
    }
    return result;
}

} // namespace SimpleFluid::detail
