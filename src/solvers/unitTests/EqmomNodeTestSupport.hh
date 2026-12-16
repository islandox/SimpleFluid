/** @file EqmomNodeTestSupport.hh
 * @brief FUNNELED MPI startup and scoped EQMOM execution controls for Low-Mach tests.
 */
#pragma once

#include "utils/testing_environment.hh"
#include <cstdlib>
#include <gtest/gtest.h>
#include <optional>
#include <string>

namespace SimpleFluid::Reacting::eqmom_node_test
{
class NodeEnvironment : public utils_test::KokkosEnvironment
{
    bool owns_mpi = false;

    void SetUp() override
    {
#ifdef HAVE_TEUCHOS_MPI
        int initialized = 0, level = MPI_THREAD_SINGLE;
        MPI_Initialized(&initialized);
        if (!initialized)
        {
            utils_test::configure_openmpi_local_test_backend();
            ASSERT_EQ(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &level), MPI_SUCCESS);
            owns_mpi = true;
        }
        else
            MPI_Query_thread(&level);
        ASSERT_GE(level, MPI_THREAD_FUNNELED);
#endif
        utils_test::KokkosEnvironment::SetUp();
    }

    void TearDown() override
    {
        utils_test::KokkosEnvironment::TearDown();
#ifdef HAVE_TEUCHOS_MPI
        if (owns_mpi)
            MPI_Finalize();
#endif
    }
};
struct ScopedSetting
{
    const char* name;
    std::optional<std::string> original;

    ScopedSetting(const char* key, const char* value) : name(key)
    {
        if (const auto* current = std::getenv(name))
            original = current;
        EXPECT_EQ(setenv(name, value, 1), 0);
    }

    ~ScopedSetting()
    {
        if (original)
            setenv(name, original->c_str(), 1);
        else
            unsetenv(name);
    }
};

inline constexpr char mode[] = "SIMPLEFLUID_EQMOM_NODE_MODE";
} // namespace SimpleFluid::Reacting::eqmom_node_test
