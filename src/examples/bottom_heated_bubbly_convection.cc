/** @file bottom_heated_bubbly_convection.cc
 * @brief Demonstrates buoyant circulation with localized heat and hydrogen sources.
 */
#include "IF97ReferenceWater.hh"
#include "PrescribedHydrogenReference.hh"
#include "VerificationBackends.hh"
#include "VerificationLinearSolvers.hh"
#include "VerificationMesh.hh"
#include "VerificationNonlinearSolvers.hh"
#include "VerificationParallel.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/BoussinesqSolver.hh"
#include "solvers/MultiphysicsSolverCoupler.hh"
#include <memory>

#include <Tpetra_Core.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

// External Sheng/Winter uranyl-reference law, not a general material model.
// C_U is uranium concentration in mol/m3; the returned radius is in metres.
// Keep the external library's C symbol while making its reference inputs explicit.
extern "C" double thermal_solution_nucleation_radius(double temperature_kelvin,
    double uranium_concentration_mol_per_m3, double hydrogen_yield_molecules_per_100_ev,
    double absolute_pressure_pa, double reference_pressure_pa);

namespace
{
using Pack = SimpleFluid::DefaultTpetraTypes;
using Mesh = SimpleFluid::MeshHandle<Pack>;
using Field = SimpleFluid::ScalarCellFieldStored<Pack, Mesh>;

void require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

int run(int argc, char** argv)
{
    std::filesystem::path output = "bottom_heated_bubbly_convection";
    std::filesystem::path properties = "verification/openfoam/bottomHeatedBubblyConvection/reference.properties";
    std::filesystem::path water_file = "verification/openfoam/reference_water.properties";
    std::filesystem::path mesh_file = "verification/openfoam/bottomHeatedBubblyConvection/mesh.dat";
    int requested_steps = 0;
    double source_scale = 1.0;
    SimpleFluid::Verification::LinearSolverControls linear_controls;
    SimpleFluid::Verification::BackendControls backend_controls;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        require(i + 1 < argc, "Missing value for " + arg);
        const std::string value = argv[++i];
        if (arg == "--output")
            output = value;
        else if (arg == "--properties")
            properties = value;
        else if (arg == "--water-properties")
            water_file = value;
        else if (arg == "--mesh-file")
            mesh_file = value;
        else if (arg == "--steps")
            requested_steps = std::stoi(value);
        else if (arg == "--source-scale")
            source_scale = std::stod(value);
        else if (arg == "--gas-transport")
        {
            throw std::invalid_argument(
                "--gas-transport is retired: typed reference transport skips exact zero schema components.");
        }
        else if (linear_controls.parse(arg, value))
            continue;
        else if (backend_controls.parse(arg, value))
            continue;
        else
            throw std::invalid_argument("Unknown argument " + arg);
    }
    require(std::isfinite(source_scale) && source_scale >= 0 && requested_steps >= 0, "Invalid run override");
    std::ifstream input(properties);
    require(input.good(), "Cannot read " + properties.string());
    std::map<std::string, double> params;
    for (std::string line; std::getline(input, line);)
    {
        line = line.substr(0, line.find('#'));
        std::istringstream stream(line);
        std::string key, extra;
        double value;
        if (!(stream >> key))
            continue;
        require(
            bool(stream >> value) && std::isfinite(value) && !(stream >> extra) && params.emplace(key, value).second,
            "Invalid or duplicate case parameter");
    }
    const auto p = [&](const std::string& key) { return params.at(key); };
    const auto reference = SimpleFluid::Verification::load_if97_reference_water(water_file);
    const auto& water = reference.liquid;
    const auto grid = SimpleFluid::Verification::read_verification_mesh(mesh_file);
    const auto& x = grid.x;
    const auto& z = grid.z;
    const int nx = static_cast<int>(x.size() - 1), nz = static_cast<int>(z.size() - 1);
    const double width = p("width"), height = p("height"), depth = p("depth"), dt = p("dt");
    const double beta = reference.thermal_expansion;
    const double volume_scale = width * height * depth / 8e-7;
    const int total_steps = static_cast<int>(std::llround(p("end_time") / dt));
    const int steps = requested_steps ? requested_steps : total_steps;
    const int stride = static_cast<int>(std::llround(p("write_interval") / dt));
    require(nx >= 4 && nz >= 4 && width > 0 && height > 0 && depth > 0 && dt > 0 && stride > 0,
        "Invalid mesh or time parameters");
    require(std::abs(x.front()) < 1e-12 && std::abs(z.front()) < 1e-12 && std::abs(grid.y.front()) < 1e-12 &&
                std::abs(x.back() - width) < 1e-12 && std::abs(z.back() - height) < 1e-12 &&
                std::abs(grid.y.back() - depth) < 1e-12,
        "Shared mesh extents differ from physical case");
    auto mesh = SimpleFluid::Verification::make_backend_mesh<Pack>(grid, backend_controls);
    const SimpleFluid::Verification::ParallelContext parallel(mesh->owned_cell_map()->getComm());
    output = parallel.output_directory(output);
    SimpleFluid::BoundaryConditionSet bc;
    for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
    {
        bc.temperature[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0};
        bc.velocity[name] = {SimpleFluid::BoundaryConditionType::NoSlip, {}};
        bc.pressure[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0};
        bc.turbulence.turbulent_kinetic_energy[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0};
        bc.turbulence.specific_dissipation_rate[name] = {SimpleFluid::BoundaryConditionType::Neumann, 0};
    }
    for (const auto* name : {"xmin", "xmax", "zmax"})
        bc.temperature[name] = {SimpleFluid::BoundaryConditionType::Dirichlet, water.temperature};
    for (const auto* name : {"ymin", "ymax", "zmax"})
        bc.velocity[name] = {SimpleFluid::BoundaryConditionType::Slip, {}};
    SimpleFluid::TimeStepperOptions time;
    time.time_step = dt;
    time.steps = 1;
    time.gravity_x = time.gravity_y = 0;
    time.gravity_z = -p("gravity");
    time.reference_temperature = water.temperature;
    time.thermal_expansion = beta;
    time.kinematic_viscosity = water.kinematic_viscosity();
    time.thermal_diffusivity = water.thermal_diffusivity();
    time.pressure_velocity_coupling = SimpleFluid::PressureVelocityCoupling::PISO;
    time.n_pressure_correctors = 3;
    time.n_outer_correctors = 1;
    time.coefficient_interpolation = SimpleFluid::FVM::FaceCoefficientInterpolation::Linear;
    backend_controls.apply(time);
    SimpleFluid::LinearSolverOptions linear;
    linear.tolerance = 1e-11;
    linear.max_iterations = 1000;
    SimpleFluid::BoussinesqModelOptions model;
    model.reference_density = model.density = water.density;
    model.specific_heat_capacity = water.specific_heat_capacity;
    model.dynamic_viscosity = water.dynamic_viscosity;
    model.thermal_conductivity = water.thermal_conductivity;
    auto solver_shared = std::make_shared<SimpleFluid::BoussinesqSolver<Pack>>(mesh, bc, time, linear, model);
    auto& solver = *solver_shared;
    SimpleFluid::MultiphysicsSolverCoupler<Pack> solver_coupling(solver_shared);
    linear_controls.apply_flow(solver);
    SimpleFluid::MaterialFeedbackOptions feedback;
    feedback.density_mode = SimpleFluid::DensityFeedbackMode::BoussinesqVoid;
    feedback.reference_density = feedback.liquid_density = water.density;
    feedback.gas_density = water.absolute_pressure * p("hydrogen_molar_mass") / (p("gas_constant") * water.temperature);
    feedback.reference_temperature = water.temperature;
    feedback.thermal_expansion = beta;
    feedback.reference_dynamic_viscosity = water.dynamic_viscosity;
    feedback.min_density = water.density * 0.9;
    solver_coupling.configure_material_feedback(feedback);
    Field power(mesh, 0.0, "bottom_power");
    for (size_t cell = 0; cell < mesh->num_owned_cells(); ++cell)
    {
        const auto c = mesh->cell_centroid(static_cast<Pack::local_ordinal_type>(cell));
        if (c.x > width / 3 && c.x < 2 * width / 3 && c.z < height / 8)
            power.set_owned_value(static_cast<Pack::local_ordinal_type>(cell), source_scale * p("power_density"));
    }
    power.sync_ghosts();
    auto& prescribed_heat = solver_coupling.add_prescribed_heat_source();
    prescribed_heat.initialize_from_power_density(power);
    const double expected_power = source_scale * p("power_density") * (width / 3) * (height / 8) * depth;
    require(std::abs(prescribed_heat.integrated_power() - expected_power) < 1e-12 * volume_scale,
        "Mesh must align with source boundaries and preserve integrated heating");
    namespace H2 = SimpleFluid::Verification::HydrogenReference;
    // IF97 water is the documented prescribed carrier, not a fabricated finite-solvent stock.
    H2::Parameters gas_reference{water.temperature, water.absolute_pressure, p("hydrogen_molar_mass"),
        p("gas_constant"), reference.surface_tension, water.density, water.specific_heat_capacity,
        water.dynamic_viscosity, water.thermal_conductivity, p("slip_velocity"), 0};
    auto gas = H2::field_options(
        gas_reference,
        [&power, yield = p("yield_mol_per_j")](const SimpleFluid::Reacting::ReactionContext& context)
        {
            const auto& location = context.environment.location;
            if (!location || !location->ownedCell)
                throw std::invalid_argument("The spatial reference feed requires an actual owned source frame.");
            return yield * power.value(static_cast<Pack::local_ordinal_type>(*location->ownedCell));
        },
        [reference_uranium_concentration_mol_per_m3 = p("uranium_concentration"),
            reference_hydrogen_yield_molecules_per_100_ev = p("yield_molecules_per_100_ev"),
            reference_pressure = water.absolute_pressure](double temperature, double pressure)
        {
            return thermal_solution_nucleation_radius(temperature, reference_uranium_concentration_mol_per_m3,
                reference_hydrogen_yield_molecules_per_100_ev, pressure, reference_pressure);
        });
    gas.transport_solver_tolerance = p("gas_transport_tolerance");
    solver_coupling.configure_reacting_gas(gas);
    solver_coupling.initialize_linear_temperature({0, 0, 1}, water.temperature, water.temperature);
    // The source-off rest control also starts at the turbulence floor.
    const double initial_tke = source_scale == 0 ? p("sst_k_min") : p("sst_initial_k");
    SimpleFluid::TurbulenceModelOptions sst;
    sst.model = SimpleFluid::TurbulenceModelType::SSTKOmega;
    sst.initial_turbulent_kinetic_energy = initial_tke;
    sst.initial_specific_dissipation_rate = p("sst_initial_omega");
    sst.min_turbulent_kinetic_energy = p("sst_k_min");
    sst.min_specific_dissipation_rate = p("sst_omega_min");
    sst.turbulent_prandtl_number = p("sst_prandtl");
    sst.gradient_scheme = SimpleFluid::FVM::CellGradientScheme::GaussLinear;
    sst.coefficient_interpolation = SimpleFluid::FVM::FaceCoefficientInterpolation::Linear;
    sst.buoyancy_model = SimpleFluid::TurbulenceBuoyancyModel::OpenFOAMBoussinesq;
    sst.initial_wall_distance = std::min(width, height);
    sst.wall_treatment = SimpleFluid::TurbulenceWallTreatmentType::ResolvedLowReSST;
    sst.wall_options.boundary_names = {"xmin", "xmax", "zmin"};
    sst.wall_options.sst_omega_wall_coefficient = p("sst_wall_omega_coefficient");
    auto& turbulence = solver.configure_turbulence(sst);
    Field distance(mesh, "reference_wall_distance"), initial_k(mesh, "reference_initial_k");
    Field initial_omega(mesh, "reference_initial_omega"), initial_nut(mesh, "reference_initial_nut");
    for (size_t owned = 0; owned < mesh->num_owned_cells(); ++owned)
    {
        const auto id = static_cast<Pack::local_ordinal_type>(owned);
        const auto c = mesh->cell_centroid(id);
        const double d = std::min({c.x, width - c.x, c.z});
        const double omega = std::max(p("sst_initial_omega"), 6 * water.kinematic_viscosity() / (0.075 * d * d));
        distance.set_owned_value(id, d);
        initial_k.set_owned_value(id, initial_tke);
        initial_omega.set_owned_value(id, omega);
        initial_nut.set_owned_value(id, initial_tke / omega);
    }
    distance.sync_ghosts();
    initial_k.sync_ghosts();
    initial_omega.sync_ghosts();
    initial_nut.sync_ghosts();
    turbulence.set_wall_distance(distance, solver.material_properties(), water.density);
    turbulence.restore_transported_state(
        initial_k, initial_omega, initial_nut, solver.velocity(), solver.material_properties(), water.density);
    auto* bubbles = solver_coupling.find_reacting_gas_model();
    auto& gas_driver = *solver_coupling.find_reacting_gas_transport_driver();
    // Explicit policy for this localized gas reference; user overrides stay last.
    auto gas_linear = gas_driver.transport_linear_solver_options();
    gas_linear.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
    gas_linear.preconditioner = SimpleFluid::LinearPreconditioner::SymmetricGaussSeidel;
    gas_driver.set_transport_linear_solver_options(gas_linear);
    linear_controls.apply_gas(gas_driver);
    SimpleFluid::Verification::LinearSolverHistory linear_history(output);
    std::ofstream gas_history(output / "gas_transport_statistics.csv");
    gas_history.exceptions(std::ios::badbit | std::ios::failbit);
    gas_history
        << std::setprecision(17)
        << "step,time_s,field,skipped,solves,iterations,assemblies,assembly_seconds,solve_seconds,total_seconds\n";
    std::optional<SimpleFluid::Verification::NonlinearSolverHistory> nonlinear_history;
    if (time.pressure_velocity_coupling == SimpleFluid::PressureVelocityCoupling::CoupledNonlinear)
        nonlinear_history.emplace(output);
    std::filesystem::create_directories(output);
    std::ofstream fields(output / "fields.csv"), history(output / "history.csv"),
        turbulent_fields(output / "turbulence.csv");
    turbulent_fields.exceptions(std::ios::badbit | std::ios::failbit);
    turbulent_fields << std::setprecision(17)
                     << "time_s,sample,k_m2_s2,omega_1_s,nut_m2_s,wall_distance_m,wall_yplus\n";
    std::ofstream wall_history(output / "wall_resolution.csv");
    wall_history.exceptions(std::ios::badbit | std::ios::failbit);
    wall_history << std::setprecision(17) << "step,time_s,wall_yplus_max\n";
    fields.exceptions(std::ios::badbit | std::ios::failbit);
    history.exceptions(std::ios::badbit | std::ios::failbit);
    fields << std::setprecision(17)
           << "time_s,sample,x_lower_m,x_upper_m,z_lower_m,z_upper_m,temperature_K,density_kg_m3,alpha_g,ux_m_s,uy_m_s,"
              "uz_m_s\n";
    history
        << std::setprecision(17)
        << "time_s,sample,temperature_max_K,temperature_mean_K,alpha_max,speed_max_m_s,uz_min_m_s,uz_max_m_s,hydrogen_"
           "mol,produced_mol,escaped_mol,hydrogen_balance_mol,heat_power_W,continuity_per_s,thermal_step_residual_J,"
           "wall_heat_loss_W,k_mean_m2_s2,omega_mean_1_s,nut_max_m2_s,wall_yplus_max\n";
    double wall_heat_loss = 0;
    double thermal_residual = 0, maximum_speed = 0, maximum_temperature = water.temperature, alpha_max = 0, uzmin = 0,
           uzmax = 0;
    auto write = [&](int step)
    {
        double mean_temperature = 0, max_div = 0, k_integral = 0, omega_integral = 0, nut_max = 0, yplus_max = 0;
        for (const auto& patch : turbulence.wall_y_plus_statistics())
            yplus_max = std::max(yplus_max, patch.maximum);
        maximum_speed = alpha_max = uzmin = uzmax = 0;
        maximum_temperature = water.temperature;
        bool local_valid = true;
        for (size_t cell = 0; cell < mesh->num_owned_cells(); ++cell)
        {
            const auto id = static_cast<Pack::local_ordinal_type>(cell);
            const auto c = mesh->cell_centroid(id);
            const auto u = solver.velocity().value(id);
            const auto T = solver.temperature().value(id), a = bubbles->alpha_g().value(id);
            const double tk = turbulence.turbulent_kinetic_energy().value(id);
            const double omega = turbulence.specific_dissipation_rate()->value(id);
            const double nut = turbulence.turbulent_kinematic_viscosity().value(id);
            k_integral += tk * mesh->cell_volume(id);
            omega_integral += omega * mesh->cell_volume(id);
            nut_max = std::max(nut_max, nut);
            local_valid = local_valid && std::isfinite(tk) && tk >= p("sst_k_min") && std::isfinite(omega) &&
                          omega >= p("sst_omega_min") && std::isfinite(nut) && nut >= 0;
            const double speed = std::sqrt(u.dot(u));
            local_valid =
                local_valid && std::isfinite(T) && T > 290 && T < 320 && std::isfinite(speed) && a >= 0 && a < 0.02;
            maximum_temperature = std::max(maximum_temperature, T);
            maximum_speed = std::max(maximum_speed, speed);
            alpha_max = std::max(alpha_max, a);
            uzmin = std::min(uzmin, u.z);
            uzmax = std::max(uzmax, u.z);
            mean_temperature += T * mesh->cell_volume(id) / (width * height * depth);
            double divergence = 0;
            for (const auto face : mesh->faces(id))
                divergence +=
                    (mesh->owner_cell(face) == id ? 1 : -1) * solver.pressure_corrected_face_fluxes().local_value(face);
            max_div = std::max(max_div, std::abs(divergence) / mesh->cell_volume(id));
            const auto ix = grid.interval(x, c.x), iz = grid.interval(z, c.z);
            const auto iy = grid.interval(grid.y, c.y);
            if (iy == grid.ny() / 2)
            {
                turbulent_fields << solver.time() << "," << iz * nx + ix << "," << tk << "," << omega << "," << nut
                                 << "," << distance.value(id) << "," << turbulence.wall_y_plus()->value(id) << "\n";
                fields << solver.time() << ',' << iz * nx + ix << ',' << x[ix] << ',' << x[ix + 1] << ',' << z[iz]
                       << ',' << z[iz + 1] << ',' << T << ',' << water.density * (1 - beta * (T - water.temperature))
                       << ',' << a << ',' << u.x << ',' << u.y << ',' << u.z << '\n';
            }
        }
        parallel.require(local_valid, "Convection left the dilute, reference-water operating envelope");
        mean_temperature = parallel.sum(mean_temperature);
        maximum_temperature = parallel.max(maximum_temperature);
        maximum_speed = parallel.max(maximum_speed);
        alpha_max = parallel.max(alpha_max);
        uzmin = parallel.min(uzmin);
        uzmax = parallel.max(uzmax);
        max_div = parallel.max(max_div);
        const double inventory = bubbles->global_species_moles(H2::hydrogen);
        const double produced = H2::history(*bubbles).external_supply;
        const double escaped = H2::history(*bubbles).physical_outflow;
        const double balance = inventory + escaped - produced;
        require(std::abs(balance) < 1e-13 * volume_scale && max_div < 1e-6,
            "Hydrogen or incompressible continuity gate failed");
        require(std::abs(thermal_residual) < 1e-6 * volume_scale, "Discrete heat-source/conduction step budget failed");
        history << solver.time() << ",global," << maximum_temperature << ',' << mean_temperature << ',' << alpha_max
                << ',' << maximum_speed << ',' << uzmin << ',' << uzmax << ',' << inventory << ',' << produced << ','
                << escaped << ',' << balance << ',' << prescribed_heat.integrated_power() << ',' << max_div << ','
                << thermal_residual << ',' << wall_heat_loss << ','
                << parallel.sum(k_integral) / (width * height * depth) << ','
                << parallel.sum(omega_integral) / (width * height * depth) << ',' << parallel.max(nut_max) << ','
                << yplus_max << '\n';
        if (parallel.rank() == 0)
            std::cout << "step=" << step << " t=" << solver.time() << " Tmax=" << maximum_temperature
                      << " alpha=" << alpha_max << " Umax=" << maximum_speed << " uz=[" << uzmin << ',' << uzmax
                      << "]\n";
    };
    write(0);
    mesh->owned_cell_map()->getComm()->barrier();
    const SimpleFluid::Verification::LoopTimer loop_timer;
    for (int step = 1; step <= steps; ++step)
    {
        std::vector<double> old_temperature(mesh->num_owned_cells()), capacity(mesh->num_owned_cells());
        for (size_t cell = 0; cell < mesh->num_owned_cells(); ++cell)
        {
            const auto id = static_cast<Pack::local_ordinal_type>(cell);
            old_temperature[cell] = solver.temperature().value(id);
            capacity[cell] = solver.material_properties().density.value(id) * water.specific_heat_capacity;
        }
        try
        {
            solver_coupling.step();
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error("Step " + std::to_string(step) + ": " + error.what());
        }
        linear_history.write(
            step, solver.time(), solver.last_step_statistics(), bubbles->last_statistics().transport_linear);
        // Keep completed-step progress observable during long parallel runs.
        linear_history.flush();
        const auto& gas_statistics = bubbles->last_statistics();
        constexpr std::array<const char*, 5> gas_fields{
            "operator_slot_0", "operator_slot_1", "operator_slot_2", "operator_slot_3", "operator_slot_4"};
        for (size_t field = 0; field < gas_fields.size(); ++field)
        {
            const auto& work = gas_statistics.transport_work[field];
            gas_history << step << ',' << solver.time() << ',' << gas_fields[field] << ',' << work.skipped << ','
                        << work.solves << ',' << work.iterations << ',' << work.assemblies << ','
                        << parallel.max(work.assembly_seconds) << ',' << parallel.max(work.solve_seconds) << ','
                        << parallel.max(work.total_seconds) << '\n';
        }
        gas_history << step << ',' << solver.time() << ",gas_update,0,0,0,0,0,0,"
                    << parallel.max(gas_statistics.gas_update_seconds) << '\n';
        gas_history.flush();
        if (nonlinear_history)
            nonlinear_history->write(
                step, solver.time(), solver.last_nonlinear_result(), solver.last_volume_continuity_residuals().maximum);
        double yplus_max = 0;
        for (const auto& patch : turbulence.wall_y_plus_statistics())
            yplus_max = std::max(yplus_max, patch.maximum);
        wall_history << step << "," << solver.time() << "," << yplus_max << "\n";
        wall_history.flush();
        require(std::isfinite(yplus_max) && yplus_max <= p("sst_yplus_limit"),
            "Resolved SST wall y+ exceeds target; refine the shared wall mesh");
        require(std::abs(solver.time() - step * dt) < 1e-10, "Accepted physical time mismatch");
        double local_thermal_residual = 0;
        double local_wall_heat = 0;
        for (size_t cell = 0; cell < mesh->num_owned_cells(); ++cell)
        {
            const auto id = static_cast<Pack::local_ordinal_type>(cell);
            const double T = solver.temperature().value(id);
            local_thermal_residual += capacity[cell] * mesh->cell_volume(id) * (T - old_temperature[cell]);
            for (const auto face : mesh->faces(id))
            {
                if (!mesh->is_exterior_face(face))
                    continue;
                const auto f = mesh->face_centroid(face);
                if (std::abs(f.x) < 1e-12 || std::abs(f.x - width) < 1e-12 || std::abs(f.z - height) < 1e-12)
                {
                    const double face_conductivity =
                        std::abs(f.z - height) < 1e-12
                            ? water.thermal_conductivity + capacity[cell] *
                                                               turbulence.turbulent_kinematic_viscosity().value(id) /
                                                               p("sst_prandtl")
                            : water.thermal_conductivity;
                    const double rate = face_conductivity * mesh->face_area(face) * (T - water.temperature) /
                                        mesh->cell_to_face_distance(face, id);
                    local_thermal_residual += dt * rate;
                    local_wall_heat += rate;
                }
            }
        }
        thermal_residual = parallel.sum(local_thermal_residual) - prescribed_heat.integrated_power() * dt;
        wall_heat_loss = parallel.sum(local_wall_heat);
        if (step % stride == 0 || step == steps)
            write(step);
    }
    if (source_scale == 0)
        require(maximum_speed < 1e-9 && alpha_max == 0 && maximum_temperature - water.temperature < 1e-8,
            "Zero-source control moved or heated");
    else if (steps >= total_steps)
        require(maximum_temperature - water.temperature > 0.05 && alpha_max > 1e-6 && uzmax > 1e-5 && uzmin < -1e-5,
            "Bottom source failed to develop heated bubbly upward flow and downward return flow");
    fields.flush();
    turbulent_fields.flush();
    history.flush();
    linear_history.flush();
    parallel.write_timing(output, loop_timer.wall_seconds(), loop_timer.cpu_seconds());
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    Tpetra::ScopeGuard scope(&argc, &argv);
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << "Bottom convection: " << error.what() << '\n';
        return 1;
    }
}
