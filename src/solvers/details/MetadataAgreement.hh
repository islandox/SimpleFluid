/** @file MetadataAgreement.hh
 * @brief Exact rank agreement for reacting configuration and restart metadata.
 */
#pragma once

#include "equations/CollectiveValidation.hh"
#include "utils/Require.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace SimpleFluid::collective_detail
{

struct TextAgreementMessages
{
    const char* size_check;
    const char* too_large;
    const char* length;
    const char* buffers;
    const char* mismatch;
};

template<class Mesh> void require_uniform_text(const Mesh& mesh, std::string_view text, TextAgreementMessages messages);

template<class Mesh, class CheckedCount>
void require_uniform_bytes(
    const Mesh& mesh, std::span<const std::byte> local, const char* context, CheckedCount checked_count);

} // namespace SimpleFluid::collective_detail

#include "solvers/details/MetadataAgreement.ipp"
