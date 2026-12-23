/** @file MetadataAgreement.ipp
 * @brief Keep configuration min/max and restart broadcast protocols distinct.
 */
#pragma once

namespace SimpleFluid::collective_detail
{

template<class Mesh> void require_uniform_text(const Mesh& mesh, std::string_view text, TextAgreementMessages messages)
{
    collective_local_validation(mesh, messages.size_check,
        [&] { require(text.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()), messages.too_large); });
    const auto size = static_cast<int>(text.size());
    require_uniform_value(mesh, size, messages.length);
    std::vector<int> local, minimum, maximum;
    collective_local_validation(mesh, messages.buffers,
        [&]
        {
            local.assign(text.begin(), text.end());
            minimum.resize(size);
            maximum.resize(size);
        });
    if (size > 0)
    {
        const auto comm = mesh.owned_cell_map()->getComm();
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, size, local.data(), minimum.data());
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, size, local.data(), maximum.data());
    }
    require(minimum == maximum, messages.mismatch);
}

template<class Mesh, class CheckedCount>
void require_uniform_bytes(
    const Mesh& mesh, std::span<const std::byte> local, const char* context, CheckedCount checked_count)
{
    int count = 0;
    std::vector<unsigned char> root;
    collective_local_validation(mesh, context,
        [&]
        {
            count = checked_count(local.size());
            root.reserve(local.size());
            for (const auto byte : local)
                root.push_back(std::to_integer<unsigned char>(byte));
        });
    require_uniform_value(mesh, count, context);
    if (count > 0)
        Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, count, root.data());
    collective_local_validation(mesh, context,
        [&]
        {
            require(std::ranges::equal(root, local,
                        [](unsigned char a, std::byte b) { return a == std::to_integer<unsigned char>(b); }),
                context);
        });
}

} // namespace SimpleFluid::collective_detail
