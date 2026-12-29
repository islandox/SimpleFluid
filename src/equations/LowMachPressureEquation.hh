/** @file LowMachPressureEquation.hh
 * @brief Native low-Mach pressure closure on mapped meshes.
 */
#pragma once
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshHandle.hh"
#include "utils/export_helper.hh"
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace SimpleFluid::FVM
{
class ALEControlVolumeState;
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> class CellGradientCache;
} // namespace SimpleFluid::FVM

namespace SimpleFluid::Reacting
{
class SIMPLEFLUID_EQUATIONS_EXPORT LowMachPressureEquation
{
public:
    using Pack = DefaultTpetraTypes;
    using Mesh = MeshHandle<Pack>;
    using Traits = MeshFieldTraits<Pack, Mesh>;
    using ScalarField = Traits::scalar_cell_type;
    using VectorField = Traits::vector_cell_type;
    using FaceField = Traits::scalar_face_type;

    enum class CellPressureGradient
    {
        HomogeneousNeumann, ///< Default closed-wall cell reconstruction.
        Interior            ///< Neighbor pressure differences, including at body-forced walls.
    };

    /** Upper cap of an AnchoredMaterialALE projection at a fixed ambient datum.
     * The relative material anchor is the nonnegative escape rate on marked faces.
     * All exterior carrier rates remain fixed at the certified sweep. The cap-area
     * mean of the pressure correction in the adjacent cells is zero.
     */
    struct VentedCap
    {
        std::span<const unsigned char> cap_faces; ///< Binary mask in owned face order.
    };

    struct Input
    {
        const ScalarField& density; ///< Actual mixture density with synchronized ghosts.
        double time_step;
        std::span<const double> integrated_volume_target; ///< Owned cell order, m3/s.
        const FaceField& predictor_carrier_flux;          ///< Absolute, owner-oriented m3/s.
        CellPressureGradient cell_gradient = CellPressureGradient::HomogeneousNeumann;
        std::optional<VentedCap> vented_cap = std::nullopt;
    };

    struct Closed
    {
    };
    struct ClosedWithEos
    {
        std::span<const double> volume_susceptibility; ///< Owned chi=-dV/dp in m3/Pa.
    };

    /** Material rate theta*phi + slip with unnormalized theta. Zero theta requires zero slip. */
    struct Material
    {
        std::span<const double> volume_susceptibility;
        const FaceField& carrier_fraction;
        const FaceField& slip_flux;
    };

    /** Material rate W0 + theta*(phi - phi0). Zero theta preserves the anchor W0. */
    struct KineticMaterial
    {
        std::span<const double> volume_susceptibility;
        const FaceField& carrier_fraction;
        const FaceField& anchored_material_rate;
        const FaceField& reference_carrier_flux;
    };

    /** Absolute material target includes the caller's theta-dependent mesh correction. */
    struct MaterialALE
    {
        Material material;
        const FVM::ALEControlVolumeState& ale;
    };

    /** Relative material target; anchor is relative and both carrier rates are absolute. */
    struct AnchoredMaterialALE
    {
        KineticMaterial material;
        const FVM::ALEControlVolumeState& ale;
    };

    using Mode = std::variant<Closed, ClosedWithEos, Material, KineticMaterial, MaterialALE, AnchoredMaterialALE>;

    struct State
    {
        FaceField& corrected_carrier_flux;
        ScalarField& mechanical_pressure;
        VectorField& velocity;
    };

    struct PhysicalResiduals
    {
        double maximum_continuity_residual = 0; ///< Cell-integrated m3/s.
        double global_compatibility_residual = 0;
        double maximum_linearized_continuity_residual = 0; ///< Includes chi*delta_p/dt, integrated m3/s.
        double continuity_scale = 0;                 ///< Original physical normalization, before EOS linearization.
        double thermodynamic_pressure_increment = 0; ///< Removed uniform mechanical gauge; add this to p0.
        double vented_volume_rate_defect = 0;        ///< Trial-wide volume mode left to the height iteration, m3/s.
        double maximum_compatible_continuity_residual = 0; ///< Physical residual with the vented volume mode removed.
    };

    /** Synchronous projection closure with frozen canonical face laws and physical right-hand side. */
    class Closure
    {
        friend class LowMachPressureEquation;
        friend class LowMachPressureDriver;

        struct FaceLaw
        {
            Pack::local_ordinal_type owner = -1;
            Pack::local_ordinal_type neighbor = -1;
            double predictor = 0;
            double carrier_mobility = 0;
            Mesh::Vec3 gradient_mobility{}; ///< Subtract the centered gradient response on skew faces.
            double fraction = 1;
            double rate = 0; ///< Slip flux or anchored material rate.
            double reference = 0;

            double material_mobility() const noexcept { return fraction * carrier_mobility; }
            SIMPLEFLUID_LOCAL double material_flux(double carrier_flux, bool anchored) const;
        };

        const LowMachPressureEquation* equation;
        bool material;
        bool anchored;
        bool reactive;
        bool vented;
        bool corrected;
        Pack::global_ordinal_type gauge;
        CellPressureGradient cell_gradient;
        double continuity_limit;
        PhysicalResiduals residuals;
        std::vector<FaceLaw> faces;
        std::vector<double> target;
        std::vector<double> continuity_rhs;
        std::vector<double> eos_diagonal;
        std::vector<double> velocity_mobility;
        std::vector<double> cap_weights;
        std::vector<double> volume_weights;
    };

    struct RecoveryScratch
    {
        FaceField& carrier_flux;
        VectorField& gradient;
    };

    struct Candidate
    {
        std::vector<double> mechanical_pressure;
        std::vector<VectorField::vec_type> velocity;
        PhysicalResiduals residuals;
    };

    explicit LowMachPressureEquation(SP<const Mesh> mesh);
    ~LowMachPressureEquation();
    LowMachPressureEquation(const LowMachPressureEquation&) = delete;
    LowMachPressureEquation& operator=(const LowMachPressureEquation&) = delete;

    SIMPLEFLUID_LOCAL const Mesh& mesh() const noexcept;

    /** Freeze the normal pressure response and the selected material law.
     * Orthogonal faces use dt*harmonic(1/rho)*A/d. Composite faces split the area
     * along the center line and use the centered cell gradient for the remainder.
     * Fixed walls prescribe zero absolute carrier rate. Active ALE walls prescribe the swept rate;
     * closed walls require zero slip or relative anchor. A vented cap fixes the gauge and may
     * carry outward dispersed material. In closed mode positive total chi fixes the uniform pressure mode.
     * If any internal material mobility vanishes, every cell must have positive chi.
     */
    Closure close(const Input& input, const Mode& mode, double continuity_tolerance) const;

    /** Recover and validate projected fields before the driver publishes them.
     * The correction must have synchronized ghosts. The candidate carrier flux is written to scratch.
     */
    Candidate recover_candidate(
        const Closure& closed, const ScalarField& correction, const State& state, const RecoveryScratch& scratch) const;

private:
    friend class LowMachPressureDriver;
    friend class LowMachMixtureSolver;
    // The driver owns a private face field on these maps. Standalone
    // closures and recovery retain call-local scratch.
    SIMPLEFLUID_EQUATIONS_LOCAL Closure close_impl(
        const Input& input, const Mode& mode, double tolerance, FaceField* material_predictor) const;
    SIMPLEFLUID_EQUATIONS_LOCAL Candidate recover_impl(const Closure& closed, const ScalarField& correction,
        const State& state, const RecoveryScratch& scratch, FaceField* material_candidate) const;
    SIMPLEFLUID_LOCAL const FVM::CellGradientCache<Pack, Mesh>& gradient_cache() const noexcept;
    struct SIMPLEFLUID_EQUATIONS_LOCAL Implementation;
    std::unique_ptr<Implementation> d;
};
} // namespace SimpleFluid::Reacting
