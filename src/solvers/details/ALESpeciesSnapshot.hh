#pragma once

#include "solvers/details/ALESpeciesConvergence.hh"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::detail::ale_species
{
struct PhaseOmissions
{
    std::size_t liquid_only_species{}, nonliquid_events{}, gas_subsets{};
};

struct SIMPLEFLUID_SOLVERS_LOCAL SnapshotLayout
{
    std::size_t cell_values{}, values{}, allowances{};
    std::size_t logical_cell_values{}, logical_event_end{}, logical_values{};
    std::uint64_t eqmom_schema_fingerprint{};
    std::size_t owned_cells{}, packed_cell_width{}, logical_cell_width{};
    std::size_t packed_eqmom_start{}, logical_eqmom_start{};
    double minimum_overlap_transfer_mass_kg{};
    std::vector<SegmentScale> segments;

    static SnapshotLayout typed(std::size_t owned_cells, std::size_t species, std::size_t populations,
        std::size_t events, std::size_t subsets, PhaseOmissions omitted = {}, std::size_t eqmom_width = 0,
        std::uint64_t eqmom_fingerprint = 0, double minimum_overlap_transfer_mass_kg = 0.,
        std::span<const SegmentScale> segments = {})
    {
        const auto add = [](std::size_t left, std::size_t right) {
            if (right > std::numeric_limits<std::size_t>::max() - left)
                throw std::length_error("ALE species snapshot size overflow.");
            return left + right;
        };
        const auto multiply = [](std::size_t left, std::size_t right) {
            if (left && right > std::numeric_limits<std::size_t>::max() / left)
                throw std::length_error("ALE species snapshot size overflow.");
            return left * right;
        };
        if (omitted.liquid_only_species > species || omitted.nonliquid_events > events || omitted.gas_subsets > subsets)
            throw std::logic_error("ALE species phase omissions exceed the convergence schema.");
        const auto compartments = add(4, populations);
        const auto inventories = multiply(compartments, species);
        const auto carried_and_heat = add(multiply(8, compartments), 3);
        const auto per_cell = add(
            add(add(multiply(7, inventories), add(populations, 4)), multiply(2, carried_and_heat)), eqmom_width);
        const auto omitted_inventory = multiply(omitted.liquid_only_species, compartments - 1);
        const auto packed_cell_width = per_cell - multiply(7, omitted_inventory);
        const auto logical_cells = multiply(owned_cells, per_cell);
        const auto logical_event_end = add(logical_cells, multiply(8, events));
        const auto subset_slots = multiply(2, subsets);
        const auto cell_values = multiply(owned_cells, packed_cell_width);
        const auto retained_events = events - omitted.nonliquid_events;
        const auto logical_eqmom_start = add(inventories, populations);
        SnapshotLayout layout{cell_values,
            add(add(cell_values, multiply(8, retained_events)), subset_slots - omitted.gas_subsets),
            add(retained_events, subsets), logical_cells, logical_event_end, add(logical_event_end, subset_slots),
            eqmom_fingerprint, owned_cells, packed_cell_width, per_cell, logical_eqmom_start - omitted_inventory,
            logical_eqmom_start, minimum_overlap_transfer_mass_kg, {}};

        if (!std::isfinite(minimum_overlap_transfer_mass_kg) || minimum_overlap_transfer_mass_kg < 0 ||
            (minimum_overlap_transfer_mass_kg > 0 && segments.empty()))
            throw std::invalid_argument("Invalid ALE EQMOM overlap mass scale or missing segment layout.");
        layout.segments.reserve(segments.size());
        std::size_t offset = 0;
        for (auto segment : segments)
        {
            if (segment.offset != offset || (segment.width != 3 && segment.width != 5) ||
                segment.width > eqmom_width - offset)
                throw std::invalid_argument("Invalid ALE EQMOM segment width or offset.");
            offset += segment.width;
            segment.count_scale = 0;
            if (segment.beta)
            {
                if (!std::isfinite(segment.upper_kg) || segment.upper_kg <= 0)
                    throw std::invalid_argument("Invalid ALE EQMOM Beta support.");
                if (minimum_overlap_transfer_mass_kg > 0)
                {
                    segment.count_scale = minimum_overlap_transfer_mass_kg / segment.upper_kg;
                    if (!std::isfinite(segment.count_scale) || segment.count_scale <= 0)
                        throw std::invalid_argument("Unrepresentable ALE EQMOM segment count scale.");
                }
            }
            else if (segment.upper_kg != std::numeric_limits<double>::infinity() || offset != eqmom_width)
                throw std::invalid_argument("Invalid ALE EQMOM ShiftedGamma support.");
            layout.segments.push_back(segment);
        }
        if (!segments.empty() && offset != eqmom_width)
            throw std::invalid_argument("ALE EQMOM segments do not cover the expanded moment layout.");
        return layout;
    }

    bool operator==(const SnapshotLayout&) const = default;

    bool signed_slot(std::size_t index) const noexcept
    {
        if (index < logical_cell_values) return false;
        if (index < logical_event_end) return (index - logical_cell_values) % 8 == 7;
        return (index - logical_event_end) % 2 == 1;
    }
};

struct SnapshotMaximum
{
    double residual{};
    std::size_t index = std::numeric_limits<std::size_t>::max();
    ConvergenceEntry before{}, after{};
};

struct SIMPLEFLUID_SOLVERS_LOCAL SnapshotLocation
{
    static constexpr auto absent = std::numeric_limits<std::size_t>::max();
    std::size_t cell = absent, segment = absent, coordinate = absent;
    double before_count{}, after_count{}, count_scale{};
};

struct SIMPLEFLUID_SOLVERS_LOCAL SnapshotLeader
{
    SnapshotMaximum maximum;
    SnapshotLocation location;
};

struct SIMPLEFLUID_SOLVERS_LOCAL SnapshotLeaders
{
    SnapshotLeader raw, effective, unscaled;
};

class SIMPLEFLUID_SOLVERS_LOCAL SnapshotReference
{
  public:
    SnapshotReference() = default;

    template<class Visit>
    static SnapshotReference capture(const SnapshotLayout& layout, Visit&& visit)
    {
        SnapshotReference ref;
        ref.layout_ = layout;
        if (layout.values) ref.values_ = std::make_unique_for_overwrite<double[]>(layout.values);
        if (layout.allowances)
            ref.allowances_ = std::make_unique_for_overwrite<double[]>(layout.allowances);
        Cursor<false> cursor(ref);
        visit(cursor);
        cursor.finish();
        return ref;
    }

    template<class Visit>
    static SnapshotReference stage(SnapshotReference ref, const SnapshotLayout& layout, Visit&& visit,
        SnapshotMaximum& maximum, SnapshotLeaders* leaders = nullptr)
    {
        if (ref.layout_ != layout || (layout.values && !ref.values_) || (layout.allowances && !ref.allowances_))
            throw std::logic_error("ALE species/event schema changed during a trial.");
        Cursor<true> cursor(ref, leaders != nullptr);
        visit(cursor);
        cursor.finish();
        maximum = cursor.maximum;
        if (leaders)
            *leaders = cursor.leaders;
        return ref;
    }

    bool empty() const noexcept { return !values_; }

  private:
    template<bool Compare>
    class Cursor
    {
      public:
          explicit Cursor(SnapshotReference& reference, bool collect_leaders = false)
              : ref(reference), collect_leaders(collect_leaders)
          {
          }
        void skip(std::size_t count)
        {
            if (count > ref.layout_.logical_values - ordinal) schema_error();
            ordinal += count;
        }
        void ordinary(double value, const SnapshotLocation* location = nullptr)
        {
            if (index >= ref.layout_.values || ordinal >= ref.layout_.logical_values || ref.layout_.signed_slot(ordinal))
                schema_error();
            if constexpr (Compare)
                observe({ref.values_[index]}, {value}, location);
            ref.values_[index++] = value;
            ++ordinal;
        }
        void eqmom_segment(std::size_t owned, std::size_t r, std::span<const double> block)
        {
            const auto& layout = ref.layout_;
            if (owned != eqmom_owned || owned >= layout.owned_cells || r != eqmom_segment_index ||
                r >= layout.segments.size())
                schema_error();
            const auto& segment = layout.segments[r];
            if (index != owned * layout.packed_cell_width + layout.packed_eqmom_start + segment.offset ||
                ordinal != owned * layout.logical_cell_width + layout.logical_eqmom_start + segment.offset ||
                block.size() != segment.width || index > layout.cell_values || ordinal > layout.logical_cell_values ||
                segment.width > layout.cell_values - index || segment.width > layout.logical_cell_values - ordinal)
                schema_error();

            const double after_count = validate_block(block, segment.beta);
            double before_count = 0;
            if constexpr (Compare)
                before_count = validate_block({ref.values_.get() + index, segment.width}, segment.beta);

            const bool certified =
                segment.beta && before_count < segment.count_scale && after_count < segment.count_scale;
            for (std::size_t k = 0; k < block.size(); ++k)
            {
                if constexpr (Compare)
                {
                    const SnapshotLocation location{owned, r, k, before_count, after_count, segment.count_scale};
                    if (certified)
                    {
                        const ConvergenceEntry before{ref.values_[index]}, after{block[k]};
                        const auto effective = segment_residual(before.value, after.value, segment.count_scale, true);
                        update_maximum(maximum, effective, before, after);
                        if (collect_leaders)
                            track(relative_change(before, after), effective, before, after, true, location);
                        ref.values_[index++] = after.value;
                        ++ordinal;
                    }
                    else
                        ordinary(block[k], &location);
                }
                else
                    ordinary(block[k]);
            }

            if (++eqmom_segment_index == layout.segments.size())
            {
                ++eqmom_owned;
                eqmom_segment_index = 0;
            }
        }
        void signed_net(double value, double allowance)
        {
            if (index >= ref.layout_.values || ordinal >= ref.layout_.logical_values || !ref.layout_.signed_slot(ordinal)
                || signed_index >= ref.layout_.allowances)
                schema_error();
            if constexpr (Compare) observe({ref.values_[index], ref.allowances_[signed_index]}, {value, allowance});
            ref.values_[index++] = value;
            ref.allowances_[signed_index++] = allowance;
            ++ordinal;
        }
        void finish() const
        {
            if (index != ref.layout_.values || signed_index != ref.layout_.allowances ||
                ordinal != ref.layout_.logical_values ||
                (!ref.layout_.segments.empty() && (eqmom_owned != ref.layout_.owned_cells || eqmom_segment_index != 0)))
                schema_error();
        }
        SnapshotMaximum maximum;
        SnapshotLeaders leaders;

    private:
        [[noreturn]] static void schema_error() { throw std::logic_error("ALE species/event snapshot schema mismatch."); }
        static double validate_block(std::span<const double> block, bool beta)
        {
            const double count = block.front();
            const bool shifted = block[1] > 0;
            if (!std::isfinite(count) || count < 0 || (shifted && count == 0))
                throw std::runtime_error("Invalid ALE EQMOM block count or occupancy.");
            for (const double value : block.subspan(1))
                if (!std::isfinite(value) || value < 0 || (value > 0) != shifted || (beta && value > count))
                    throw std::runtime_error("Invalid ALE EQMOM block coordinate or occupancy.");
            return count;
        }
        void update_maximum(SnapshotMaximum& best, double residual, ConvergenceEntry before, ConvergenceEntry after)
        {
            if (residual > best.residual)
                best = {residual, ordinal, before, after};
        }
        void track(double raw, double effective, ConvergenceEntry before, ConvergenceEntry after, bool certified,
            const SnapshotLocation& location)
        {
            const auto update = [&](SnapshotLeader& best, double residual)
            {
                if (residual > best.maximum.residual)
                    best = {{residual, ordinal, before, after}, location};
            };
            update(leaders.raw, raw);
            update(leaders.effective, effective);
            if (!certified)
                update(leaders.unscaled, effective);
        }
        void observe(ConvergenceEntry before, ConvergenceEntry after, const SnapshotLocation* segment = nullptr)
        {
            const auto residual = relative_change(before, after);
            update_maximum(maximum, residual, before, after);
            if (collect_leaders)
            {
                SnapshotLocation location;
                if (segment)
                    location = *segment;
                else if (ordinal < ref.layout_.logical_cell_values)
                    location.cell = ordinal / ref.layout_.logical_cell_width;
                track(residual, residual, before, after, false, location);
            }
        }
        SnapshotReference& ref;
        bool collect_leaders;
        std::size_t index{}, signed_index{}, ordinal{};
        std::size_t eqmom_owned{}, eqmom_segment_index{};
    };

    SnapshotLayout layout_;
    std::unique_ptr<double[]> values_;
    std::unique_ptr<double[]> allowances_;
};
}
