/** @file testMaterialFieldUpdater.cc
 * @brief Tests the generic isobaric updater on native material fields.
 */
#include "equations/MaterialFieldUpdater.hh"

#include "geometry/MeshHandle.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "materials/MaterialProvider.hh"
#include "materials/SharedMaterialProvider.hh"
#include "utils/testing_environment.hh"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
using Pack = SimpleFluid::DefaultTpetraTypes;
using Mesh = SimpleFluid::MeshHandle<Pack>;
using Fields = SimpleFluid::MaterialPropertyFields<Pack, Mesh>;
using Context = SimpleFluid::BoussinesqUpdateContext<Pack, Mesh>;

testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

constexpr double absolute_pressure = 1048576.0;
constexpr std::array composition{4.0, 6.5};

struct MockProperties
{
    double density;
    double specific_heat_capacity;
    double dynamic_viscosity;
    double thermal_conductivity;
};

struct BatchBuffers
{
    std::uintptr_t inputs;
    std::uintptr_t staged;
    std::size_t size;
};

struct AnalyticProvider
{
    using properties_type = MockProperties;

    enum class Failure
    {
        none,
        later_row_exception,
        later_row_nonfinite_conductivity
    };

    std::shared_ptr<std::vector<BatchBuffers>> calls;
    Failure failure = Failure::none;

    std::size_t composition_count() const { return 2; }

    void evaluate_staged(std::span<const sf_material_input> inputs, std::span<properties_type> staged) const
    {
        if (calls)
            calls->push_back({reinterpret_cast<std::uintptr_t>(inputs.data()),
                reinterpret_cast<std::uintptr_t>(staged.data()), inputs.size()});
        for (std::size_t row = 0; row < inputs.size(); ++row)
        {
            if (row == 1 && failure == Failure::later_row_exception)
                throw std::out_of_range("Analytic provider rejected the second row.");
            const auto& input = inputs[row];
            if (input.composition_count != composition_count() || !input.composition)
                throw std::invalid_argument("Analytic provider requires two composition entries.");
            const auto t = input.temperature_kelvin;
            const auto p = input.absolute_pressure_pascal;
            const auto a = input.composition[0];
            const auto b = input.composition[1];
            staged[row] = {200.0 + t + 2.0 * a, 10.0 * t + 3.0 * b, p / 1048576.0 + (t - 256.0) / 256.0 + a / 16.0,
                t / 128.0 + b / 8.0};
            if (row == 1 && failure == Failure::later_row_nonfinite_conductivity)
                staged[row].thermal_conductivity = std::numeric_limits<double>::infinity();
        }
    }
};

template<class Provider>
concept CanStoreProvider = requires(std::shared_ptr<const Mesh> mesh, Provider provider) {
    SimpleFluid::make_material_field_updater<Pack, Mesh>(mesh, provider, SimpleFluid::IsobaricMaterialState{});
};

static_assert(CanStoreProvider<AnalyticProvider>);
static_assert(!CanStoreProvider<SimpleFluid::MaterialProvider>);

std::shared_ptr<const Mesh> make_mesh()
{
    auto topology = std::make_shared<SimpleFluid::Meshes::OrthogonalCartesian3D>(
        SimpleFluid::Vec3D<SimpleFluid::ArrReal>{{{0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 1.0}}});
    return std::make_shared<Mesh>(std::move(topology));
}

SimpleFluid::IsobaricMaterialState reference_state()
{
    return {absolute_pressure, {composition[0], composition[1]}};
}

SimpleFluid::BoussinesqModelOptions initial_options()
{
    SimpleFluid::BoussinesqModelOptions options;
    options.specific_heat_capacity = 2.0;
    options.dynamic_viscosity = 3.0;
    options.thermal_conductivity = 4.0;
    return options;
}

void expect_material(const Fields& material, Pack::local_ordinal_type cell, const MockProperties& expected)
{
    SCOPED_TRACE(cell);
    EXPECT_DOUBLE_EQ(material.density.value(cell), expected.density);
    EXPECT_DOUBLE_EQ(material.specific_heat_capacity.value(cell), expected.specific_heat_capacity);
    EXPECT_DOUBLE_EQ(material.dynamic_viscosity.value(cell), expected.dynamic_viscosity);
    EXPECT_DOUBLE_EQ(material.thermal_conductivity.value(cell), expected.thermal_conductivity);
}

class MaterialFieldUpdaterTest : public testing::Test
{
protected:
    const std::shared_ptr<const Mesh> mesh = make_mesh();
    Fields material{mesh, initial_options(), {}};
    Fields::field_type temperature{mesh, 300.0, "T"};
    Fields::field_type pressure{mesh, -2.0e6, "p"};
    Context::velocity_field_type velocity{mesh, Mesh::Vec3{}, "U"};

    Context context() const { return {0.0, 0, *mesh, temperature, pressure, velocity}; }
};

TEST_F(MaterialFieldUpdaterTest, UpdatesOwnedFieldsFromTemperatureAndOwnedComposition)
{
    ASSERT_EQ(mesh->num_owned_cells(), 2u);
    temperature.set_owned_value(1, 332.0);
    pressure.set_owned_value(1, 5.0e6);
    auto state = reference_state();
    material.set_updater(SimpleFluid::make_material_field_updater<Pack, Mesh>(mesh, AnalyticProvider{}, state));
    state.composition.assign(2, 100.0);

    material.update(context());

    expect_material(material, 0, {508.0, 3019.5, 1.421875, 3.15625});
    expect_material(material, 1, {540.0, 3339.5, 1.546875, 3.40625});
}

TEST_F(MaterialFieldUpdaterTest, RejectsForeignContextOrFieldsBeforeEvaluation)
{
    const auto foreign = make_mesh();
    Fields foreign_material(foreign, initial_options(), {});
    Fields::field_type foreign_temperature(foreign, 300.0, "T");
    Fields::field_type foreign_pressure(foreign, 0.0, "p");
    Context::velocity_field_type foreign_velocity(foreign, Mesh::Vec3{}, "U");
    const auto calls = std::make_shared<std::vector<BatchBuffers>>();
    const auto updater =
        SimpleFluid::make_material_field_updater<Pack, Mesh>(mesh, AnalyticProvider{calls}, reference_state());

    const Context foreign_context{0.0, 0, *foreign, foreign_temperature, foreign_pressure, foreign_velocity};
    EXPECT_THROW(updater(foreign_context, foreign_material), std::invalid_argument);
    const Context foreign_temperature_context{0.0, 0, *mesh, foreign_temperature, pressure, velocity};
    EXPECT_THROW(updater(foreign_temperature_context, material), std::invalid_argument);
    EXPECT_THROW(updater(context(), foreign_material), std::invalid_argument);
    EXPECT_TRUE(calls->empty());
}

TEST_F(MaterialFieldUpdaterTest, ValidatesFixedMappingAtConstruction)
{
    const auto construct = [&](SimpleFluid::IsobaricMaterialState state)
    { return SimpleFluid::make_material_field_updater<Pack, Mesh>(mesh, AnalyticProvider{}, std::move(state)); };

    EXPECT_THROW(construct({0.0, {4.0, 6.5}}), std::invalid_argument);
    EXPECT_THROW(construct({absolute_pressure, {4.0}}), std::invalid_argument);
    EXPECT_THROW(
        construct({absolute_pressure, {4.0, std::numeric_limits<double>::quiet_NaN()}}), std::invalid_argument);
}

TEST_F(MaterialFieldUpdaterTest, LaterProviderRejectionPreservesAllFourFields)
{
    temperature.set_owned_value(1, 332.0);
    const auto updater = SimpleFluid::make_material_field_updater<Pack, Mesh>(
        mesh, AnalyticProvider{nullptr, AnalyticProvider::Failure::later_row_exception}, reference_state());

    EXPECT_THROW(updater(context(), material), std::out_of_range);
    for (Pack::local_ordinal_type cell : {0, 1})
        expect_material(material, cell, {1.0, 2.0, 3.0, 4.0});
}

TEST_F(MaterialFieldUpdaterTest, LaterInvalidOutputPreservesAllFourFields)
{
    temperature.set_owned_value(1, 332.0);
    const auto updater = SimpleFluid::make_material_field_updater<Pack, Mesh>(mesh,
        AnalyticProvider{nullptr, AnalyticProvider::Failure::later_row_nonfinite_conductivity}, reference_state());

    EXPECT_ANY_THROW(updater(context(), material));
    for (Pack::local_ordinal_type cell : {0, 1})
        expect_material(material, cell, {1.0, 2.0, 3.0, 4.0});
}

TEST_F(MaterialFieldUpdaterTest, CallbackCopiesKeepIndependentReusableBatchBuffers)
{
    const auto calls = std::make_shared<std::vector<BatchBuffers>>();
    const auto updater =
        SimpleFluid::make_material_field_updater<Pack, Mesh>(mesh, AnalyticProvider{calls}, reference_state());
    updater(context(), material);
    const auto copy = updater;
    Fields copy_material(mesh, initial_options(), {});

    temperature.set_owned_value(0, 332.0);
    copy(context(), copy_material);
    expect_material(copy_material, 0, {540.0, 3339.5, 1.546875, 3.40625});
    expect_material(material, 0, {508.0, 3019.5, 1.421875, 3.15625});
    updater(context(), material);
    expect_material(material, 0, {540.0, 3339.5, 1.546875, 3.40625});
    copy(context(), copy_material);

    ASSERT_EQ(calls->size(), 4u);
    for (const auto& batch : *calls)
        EXPECT_EQ(batch.size, 2u);
    EXPECT_NE((*calls)[0].inputs, (*calls)[1].inputs);
    EXPECT_NE((*calls)[0].staged, (*calls)[1].staged);
    EXPECT_EQ((*calls)[0].inputs, (*calls)[2].inputs);
    EXPECT_EQ((*calls)[0].staged, (*calls)[2].staged);
    EXPECT_EQ((*calls)[1].inputs, (*calls)[3].inputs);
    EXPECT_EQ((*calls)[1].staged, (*calls)[3].staged);
}

struct CProviderOwner
{
    const double base_density = 9.0;

    sf_material_provider descriptor() const
    {
        return {SF_MATERIAL_ABI_VERSION_1, sizeof(sf_material_provider), "owned", 0, 0, this,
            [](const void* context, std::size_t count, const sf_material_input* inputs, sf_material_properties* outputs,
                char*, std::size_t) -> int
            {
                const auto& owner = *static_cast<const CProviderOwner*>(context);
                for (std::size_t row = 0; row < count; ++row)
                {
                    if (inputs[row].composition_count != 0 || inputs[row].composition != nullptr)
                        return SF_MATERIAL_INVALID_ARGUMENT;
                    outputs[row] = {owner.base_density + inputs[row].temperature_kelvin, 8.0, 7.0, 6.0, 1.0};
                }
                return SF_MATERIAL_SUCCESS;
            }};
    }
};

TEST_F(MaterialFieldUpdaterTest, StoredCallbackKeepsOwnedCProviderAlive)
{
    std::weak_ptr<const CProviderOwner> owner_lifetime;
    {
        const auto owner = std::make_shared<const CProviderOwner>();
        owner_lifetime = owner;
        material.set_updater(SimpleFluid::make_material_field_updater<Pack, Mesh>(
            mesh, SimpleFluid::SharedMaterialProvider(owner), {absolute_pressure, {}}));
    }
    EXPECT_FALSE(owner_lifetime.expired());
    material.update(context());
    expect_material(material, 0, {309.0, 8.0, 7.0, 6.0});
    material.clear_updater();
    EXPECT_TRUE(owner_lifetime.expired());
}

TEST(MaterialFieldUpdaterOptionsTest, RejectsCoefficientsOutsideDestinationScalarRange)
{
    using SimpleFluid::material_updater_detail::checked_coefficients;
    EXPECT_THROW(checked_coefficients<float>(MockProperties{1.0, 2.0, 3.0, std::numeric_limits<double>::max()}),
        std::invalid_argument);
    EXPECT_THROW(checked_coefficients<float>(MockProperties{std::numeric_limits<double>::min(), 2.0, 3.0, 4.0}),
        std::invalid_argument);
}

TEST(MaterialFieldUpdaterOptionsTest, EvaluatesReferenceStateWithoutEnablingDensityFeedback)
{
    const auto options = SimpleFluid::material_model_options(AnalyticProvider{}, 300.0, absolute_pressure, composition);
    EXPECT_DOUBLE_EQ(options.reference_density, 508.0);
    EXPECT_DOUBLE_EQ(options.density, 508.0);
    EXPECT_DOUBLE_EQ(options.specific_heat_capacity, 3019.5);
    ASSERT_TRUE(options.dynamic_viscosity);
    ASSERT_TRUE(options.thermal_conductivity);
    EXPECT_DOUBLE_EQ(*options.dynamic_viscosity, 1.421875);
    EXPECT_DOUBLE_EQ(*options.thermal_conductivity, 3.15625);
    EXPECT_FALSE(options.density_feedback_enabled);
}

TEST(MaterialFieldUpdaterOptionsTest, AcceptsBorrowedProviderForSynchronousEvaluation)
{
    const double density = 9.0;
    const sf_material_provider descriptor{SF_MATERIAL_ABI_VERSION_1, sizeof(sf_material_provider), "borrowed", 0, 0,
        &density,
        [](const void* context, std::size_t count, const sf_material_input* inputs, sf_material_properties* outputs,
            char*, std::size_t) -> int
        {
            if (count != 1 || inputs[0].composition_count != 0 || inputs[0].composition != nullptr)
                return SF_MATERIAL_INVALID_ARGUMENT;
            outputs[0] = {*static_cast<const double*>(context), 8.0, 7.0, 6.0, 0.0};
            return SF_MATERIAL_SUCCESS;
        }};
    const SimpleFluid::MaterialProvider provider(descriptor);

    const auto options = SimpleFluid::material_model_options(provider, 300.0, absolute_pressure);
    EXPECT_DOUBLE_EQ(options.reference_density, density);
    EXPECT_DOUBLE_EQ(options.density, density);
    EXPECT_DOUBLE_EQ(options.specific_heat_capacity, 8.0);
    EXPECT_EQ(options.dynamic_viscosity, 7.0);
    EXPECT_EQ(options.thermal_conductivity, 6.0);
}
} // namespace
