#pragma once

#include "utils/export_helper.hh"
#include <Teuchos_Comm.hpp>
#include <Teuchos_RCP.hpp>

#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <type_traits>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
// Private, step-scoped executor. The mesh communicator is borrowed. Only the
// owner thread uses this object. Collective resources need explicit closure.
class SIMPLEFLUID_EQUATIONS_LOCAL EqmomNodePreview
{
public:
    EqmomNodePreview(const Teuchos::RCP<const Teuchos::Comm<int>>& comm, const void* model);
    ~EqmomNodePreview();
    EqmomNodePreview(const EqmomNodePreview&) = delete;
    EqmomNodePreview& operator=(const EqmomNodePreview&) = delete;

    static EqmomNodePreview* current(const void* model) noexcept;
    bool permits(bool capable) const;
    template<class Job> void run(std::span<const std::uint64_t> weights, Job&& job)
    {
        run_jobs(weights, &job, [](void* payload, std::size_t ordinal) noexcept
        {
            (*static_cast<std::remove_reference_t<Job>*>(payload))(ordinal);
        });
    }
    void finish(std::exception_ptr failure);
    void close_collectively() noexcept;

private:
    void run_jobs(std::span<const std::uint64_t>, void*, void (*)(void*, std::size_t) noexcept);
    struct State;
    std::unique_ptr<State> state_;
    EqmomNodePreview* previous_ = nullptr;
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
