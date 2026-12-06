/** @file SharedMaterialProvider.hh
 * @brief Shared ownership of a validated version-1 material provider.
 */
#pragma once

#include "materials/MaterialProvider.hh"

#include <concepts>
#include <memory>
#include <type_traits>

namespace SimpleFluid
{
/**
 * @brief Keep a C ABI provider's owner alive across copies and evaluations.
 *
 * The owner supplies a descriptor and keeps its name, context, and callback
 * code alive. For dynamically loaded providers, the owner must retain the
 * module through destruction of the provider context.
 */
class SharedMaterialProvider
{
public:
    using properties_type = MaterialProvider::properties_type;

    template<class Owner>
        requires requires(const Owner& owner) {
            requires std::same_as<std::remove_cvref_t<decltype(owner.descriptor())>, sf_material_provider>;
        }
    explicit SharedMaterialProvider(std::shared_ptr<const Owner> owner)
        : d_owner(owner), d_provider(checked_descriptor(owner))
    {
    }

    SharedMaterialProvider(const SharedMaterialProvider&) = default;
    SharedMaterialProvider& operator=(const SharedMaterialProvider&) = default;

    size_t composition_count() const noexcept { return d_provider.composition_count(); }
    std::string_view name() const noexcept { return d_provider.name(); }
    uint64_t capabilities() const noexcept { return d_provider.capabilities(); }
    bool has_capability(uint64_t capability) const noexcept { return d_provider.has_capability(capability); }

    /** @brief Borrow the validated wrapper while the descriptor owner is retained. */
    const MaterialProvider& provider() const noexcept { return d_provider; }

    /** @copydoc MaterialProvider::evaluate_staged */
    void evaluate_staged(std::span<const sf_material_input> inputs, std::span<properties_type> staged) const
    {
        d_provider.evaluate_staged(inputs, staged);
    }

private:
    template<class Owner> static sf_material_provider checked_descriptor(const std::shared_ptr<const Owner>& owner)
    {
        if (!owner || owner.use_count() == 0)
            throw std::invalid_argument("Shared material provider requires an owner");
        return owner->descriptor();
    }

    std::shared_ptr<const void> d_owner;
    MaterialProvider d_provider;
};
} // namespace SimpleFluid
