// HAE-async's per-mode fast solve: a C++ port of CoupledAsyncHAE._fast_solve and
// the helpers it uses (scenarios.reach_max, homotopy_builders, corridor_lane,
// coupled_planner.solve_footprint_consistent, merge_topology, squeezed,
// corridor_satisfied).
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "hae/corridor.hpp"
#include "hae/qp.hpp"

namespace hae {

// What the fast solve reads of the scenario.
struct PlanningView {
    std::vector<Obstacle> obstacles;
    bool allow_lane_change = false;
};

// HAE parameters the fast solve uses (CoupledSingleStageHAE class attributes).
struct HAEParams {
    double l1_lambda = 12.0;   // L1_LAMBDA
    double l1_vref = 5.0;      // L1_VREF
    bool sharp_aeb = false;    // the oracle's sharp_aeb (forward-AEB check in L3)
};

struct FastSolveResult {
    std::optional<std::vector<double>> X;   // 6 x (N+1), row-major, or none
    bool brake = false;                      // mode 4: the deterministic brake is requested
    bool sharp = false;                      // the plan is the confirmed-AEB QP solution (mode 3)
};

class FastSolver {
public:
    FastSolver(CoupledQP& qp, const CorridorConstants& cc, const HAEParams& hae = HAEParams())
        : full_(&qp), qp_(&qp), cc_(cc), hae_(hae) {}

    // The tuned planner's second QP: modes 0 and 1 (the nominal and L1 solves) run on `comfort` with the braking
    // bound `nominal_amin` (async_comfort_class._fast_solve / NOMINAL_AMIN); modes 2 and 3 keep the full QP.
    void set_comfort(CoupledQP* comfort, double nominal_amin) {
        comfort_ = comfort;
        nominal_amin_ = nominal_amin;
    }
    // Per-cycle scenario inputs: scenarios.EGO_EXTRA (heading_extent) and the map-derived lateral target offsets
    // (lateral_shift; empty = none) that every solve of the cycle uses for the own lane.
    void set_cycle_inputs(double ego_extra, std::vector<double> target_offsets) {
        cc_.ego_extra = ego_extra;
        offsets_ = std::move(target_offsets);
    }

    // CoupledAsyncHAE._fast_solve(scn, X0_lon, t0, x6, mode, v_des); the QP's
    // centripetal offsets for this cycle are passed in alat_offset (set_centripetal)
    FastSolveResult fast_solve(const PlanningView& view, const double x6[6], double t0, int mode, double v_des,
                               const std::vector<double>& alat_offset);

    // scenarios.reach_max (default limits)
    std::vector<double> reach_max(const double x_lon[3]) const;

    struct Footprint {
        Corridor homo;
        std::optional<std::vector<double>> X;
        std::string status;
        double obj = 0;                      // qp.obj_val of the accepted solve
    };
    // solve_footprint_consistent / merge_topology; backstop: the exact solve on failure
    // (the synchronous ladder); off in the async primary loop
    Footprint footprint_consistent(const PlanningView& v, double ego_s, double t0, double L, double current_lane,
                                   const std::vector<double>& reach, double rear_l, const double x6[6],
                                   double l_target, double ref_v, double amin, const std::vector<double>& c_hae,
                                   bool check_forward_aeb, const std::vector<double>& alat_offset, bool backstop);
    std::optional<std::vector<double>> merge_topology(const PlanningView& v, double ego_s, double t0,
                                                      const double x6[6], double target, double ref_v,
                                                      const std::vector<double>& alat_offset, bool backstop);
    double nearest_lane(double l) const;
    double corridor_lane(double ego_l, double target) const;

private:
    Corridor build(const PlanningView& v, double ego_s, double t0, double l_target, double current_lane,
                   std::optional<int> merge_step, const std::vector<double>& rear_reach, double rear_l,
                   const std::vector<double>* path) const;
    bool corridor_satisfied(const std::vector<double>& X, const Corridor& h, double tol = 5e-3) const;
    bool squeezed(const Corridor& h) const;
    double lane_clear_dist() const { return cc_.ego_half_w + cc_.ego_extra + cc_.obs_half_w + cc_.lat_buffer; }

    CoupledQP* full_;                   // the full-limit QP
    CoupledQP* qp_;                     // the QP of the running solve
    CoupledQP* comfort_ = nullptr;
    double nominal_amin_ = -5.0;
    std::vector<double> offsets_;
    CorridorConstants cc_;
    HAEParams hae_;
};

}  // namespace hae
