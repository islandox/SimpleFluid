#include "equations/CollectiveValidation.hh"
#include "parallel/CollectiveConstruction.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_Comm.hpp>
#include <Tpetra_Core.hpp>
#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
using SimpleFluid::collective_detail::collective_local_validation;
using SimpleFluid::collective_detail::collective_local_validation_batch;
using SimpleFluid::collective_detail::CollectiveValidationBatchScratch;
using SimpleFluid::collective_detail::require_uniform_value;
using SimpleFluid::detail::collective_make_shared;
using SimpleFluid::detail::collective_peer_error;
using SimpleFluid::detail::collective_stage;

testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

class LocalFailure : public std::logic_error
{
public:
    using std::logic_error::logic_error;
};

template<class Exception, class Operation> void expect_failure(Operation&& operation, std::string_view message)
{
    try
    {
        operation();
        ADD_FAILURE() << "Expected exception with message: " << message;
    }
    catch (const Exception& error)
    {
        EXPECT_EQ(std::string_view(error.what()), message);
    }
    catch (...)
    {
        ADD_FAILURE() << "Unexpected exception type. Expected message: " << message;
    }
}

template<class Operation>
void expect_agreed_failure(
    bool failing_rank, Operation&& operation, std::string_view local_message, std::string_view peer_message)
{
    if (failing_rank)
        expect_failure<LocalFailure>(operation, local_message);
    else
        expect_failure<std::runtime_error>(operation, peer_message);
}

struct ConstructionCounts
{
    int attempts = 0;
    int destructions = 0;
};

struct TrackedConstruction
{
    TrackedConstruction(ConstructionCounts& counters, bool fail) : counts(counters)
    {
        ++counts.attempts;
        if (fail)
            throw LocalFailure("Local constructor failed.");
    }

    ~TrackedConstruction() { ++counts.destructions; }

    ConstructionCounts& counts;
};

struct ValidationMesh
{
    struct Map
    {
        Teuchos::RCP<const Teuchos::Comm<int>> comm;
        auto getComm() const { return comm; }
    } map;

    const Map* owned_cell_map() const { return &map; }
};

struct LocalValidation
{
    int& calls;
    bool fail;

    void operator()() &&
    {
        ++calls;
        if (fail)
            throw LocalFailure("Local validation failed.");
    }
};

TEST(CollectiveAgreementTest, StagePropagatesLocalFailureAndMovesSuccessfulResult)
{
    const auto comm = Tpetra::getDefaultComm();
    const bool failing_rank = comm->getRank() == comm->getSize() - 1;
    int peer_factory_calls = 0;
    const auto peer_failure = [&]
    {
        ++peer_factory_calls;
        return std::runtime_error("Stage failed on another rank.");
    };
    const auto run_stage = [&](bool fail)
    {
        return collective_stage(*comm, peer_failure,
            [&]
            {
                if (fail && failing_rank)
                    throw LocalFailure("Local stage failed.");
                return std::make_unique<int>(comm->getRank());
            });
    };

    expect_agreed_failure(
        failing_rank, [&] { run_stage(true); }, "Local stage failed.", "Stage failed on another rank.");
    EXPECT_EQ(peer_factory_calls, failing_rank ? 0 : 1);

    const auto result = run_stage(false);
    EXPECT_EQ(peer_factory_calls, failing_rank ? 0 : 1);
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(*result, comm->getRank());
}

TEST(CollectiveAgreementTest, ConstructionFailureDestroysPeerObjectsAndAllowsRetry)
{
    const auto comm = Tpetra::getDefaultComm();
    const bool failing_rank = comm->getRank() == comm->getSize() - 1;
    ConstructionCounts counts;

    expect_agreed_failure(
        failing_rank, [&] { collective_make_shared<TrackedConstruction>(*comm, counts, failing_rank); },
        "Local constructor failed.", "Collective object construction failed on another rank.");
    EXPECT_EQ(counts.attempts, 1);
    const int failed_attempt_destructions = failing_rank ? 0 : 1;
    EXPECT_EQ(counts.destructions, failed_attempt_destructions);

    {
        const auto object = collective_make_shared<TrackedConstruction>(*comm, counts, false);
        EXPECT_NE(object, nullptr);
        EXPECT_EQ(counts.attempts, 2);
        EXPECT_EQ(counts.destructions, failed_attempt_destructions);
    }
    EXPECT_EQ(counts.destructions, failed_attempt_destructions + 1);
}

TEST(CollectiveAgreementTest, DiagnosticsAreFormattedOnlyAfterDisagreement)
{
    const auto comm = Tpetra::getDefaultComm();
    const ValidationMesh mesh{{comm}};
    int conversions = 0;
    struct PhaseName
    {
        int& conversions;
        operator std::string_view() const
        {
            ++conversions;
            return "exchange";
        }
    };
    const auto peer = collective_peer_error("Failed phase ", PhaseName{conversions});
    collective_stage(*comm, peer, [] {});
    EXPECT_EQ(conversions, 0);
    const bool failing_rank = comm->getRank() == 0;
    expect_agreed_failure(
        failing_rank,
        [&]
        {
            collective_stage(*comm, peer,
                [&]
                {
                    if (failing_rank)
                        throw LocalFailure("Local exchange failed.");
                });
        },
        "Local exchange failed.", "Failed phase exchange");
    EXPECT_EQ(conversions, failing_rank ? 0 : 1);

    const auto context = [&]
    {
        ++conversions;
        return "Wall " + std::to_string(7);
    };
    conversions = 0;
    require_uniform_value(mesh, 7, context);
    EXPECT_EQ(conversions, 0);
    if (comm->getSize() > 1)
    {
        expect_failure<std::invalid_argument>(
            [&] { require_uniform_value(mesh, comm->getRank(), context); }, "Wall 7 must agree on every rank.");
        EXPECT_EQ(conversions, 1);
    }
}

TEST(CollectiveAgreementTest, LocalValidationPreservesFailureAndEvaluatesContextLazily)
{
    const auto comm = Tpetra::getDefaultComm();
    const bool failing_rank = comm->getRank() == comm->getSize() - 1;
    const ValidationMesh mesh{{comm}};
    int validation_calls = 0;
    int context_calls = 0;
    const auto context = [&]
    {
        ++context_calls;
        return std::string("Lazy equation validation");
    };

    expect_agreed_failure(
        failing_rank, [&]
        { collective_local_validation(mesh, "Equation validation", LocalValidation{validation_calls, failing_rank}); },
        "Local validation failed.", "Equation validation failed on another rank.");
    expect_agreed_failure(
        failing_rank,
        [&] { collective_local_validation(mesh, context, LocalValidation{validation_calls, failing_rank}); },
        "Local validation failed.", "Lazy equation validation failed on another rank.");
    EXPECT_EQ(context_calls, failing_rank ? 0 : 1);

    EXPECT_NO_THROW(collective_local_validation(mesh, context, LocalValidation{validation_calls, false}));
    EXPECT_EQ(validation_calls, 3);
    EXPECT_EQ(context_calls, failing_rank ? 0 : 1);
}

TEST(CollectiveAgreementTest, BatchAgreesFailureAndActivationAndReusesScratch)
{
    const auto comm = Tpetra::getDefaultComm();
    const bool failing_rank = comm->getRank() == comm->getSize() - 1;
    const ValidationMesh mesh{{comm}};
    constexpr std::array operations{0, 1, 2};
    const std::array expected_visits{1, 0, 1};
    const std::vector<unsigned char> expected_active{1, 0, 1};
    std::array<int, operations.size()> visits{};
    CollectiveValidationBatchScratch scratch;

    const auto run_batch = [&](bool fail, bool mismatch) -> const std::vector<unsigned char>&
    {
        visits.fill(0);
        return collective_local_validation_batch(
            mesh, "Equation batch", operations,
            [&](int descriptor) { return descriptor != 1 || (mismatch && failing_rank); },
            [&](int descriptor)
            {
                ++visits[descriptor];
                if (fail && failing_rank && descriptor == 0)
                    throw LocalFailure("Local batch callback failed.");
            },
            scratch);
    };

    const auto& active = run_batch(false, false);
    EXPECT_EQ(&active, &scratch.globally_active);
    EXPECT_EQ(active, expected_active);
    EXPECT_EQ(visits, expected_visits);
    const auto* local_status_data = scratch.local_status.data();
    const auto* global_status_data = scratch.global_status.data();
    const auto* active_data = scratch.globally_active.data();

    expect_agreed_failure(
        failing_rank, [&] { run_batch(true, false); }, "Local batch callback failed.",
        "Equation batch failed on another rank.");
    EXPECT_EQ(visits, expected_visits);
    if (comm->getSize() > 1)
    {
        expect_failure<std::invalid_argument>(
            [&] { run_batch(false, true); }, "Equation batch activation must agree on every rank.");
    }

    EXPECT_EQ(run_batch(false, false), expected_active);
    EXPECT_EQ(visits, expected_visits);
    EXPECT_EQ(scratch.local_status.data(), local_status_data);
    EXPECT_EQ(scratch.global_status.data(), global_status_data);
    EXPECT_EQ(scratch.globally_active.data(), active_data);
}
} // namespace
