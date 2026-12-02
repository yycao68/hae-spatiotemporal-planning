// The HAE escape ladder: a C++ port of coupled_planner.CoupledSingleStageHAE.plan
// (HAE-sync's planning cycle, and HAE-async's off-loop oracle) up to the plan and
// escape level it chooses: the candidate lanes with the exact backstop, the L2
// speed-gain upgrade, the L1 stall watchdog and _escape (L2 topology, the L3
// emergency QP, the L4 brake state).
//
// Not ported: the trajectory of a cycle with no plan (coast_trajectory +
// settle_or_brake, status "shared_budget_brake"): the level is 0 there and
// HAE-async uses only the level.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "hae/async_loop.hpp"

namespace hae {

struct LadderParams {
    // CoupledSingleStageHAE class attributes (HAEParams carries L1_LAMBDA, L1_VREF, sharp_aeb)
    double stall_ds = 0.02, stall_v = 0.5, clear_range = 30.0, clear_lat = 2.5;
    int stall_count = 3;
    double l2_ratio = 0.80, l2_gain = 1.0;
    int max_escape_level = 4;
    double centripetal_max = 6.0;
};

struct LadderResult {
    int escape_level = 0;
    std::string status;                       // Python's info["status"]
    std::optional<std::vector<double>> X;     // 6 x (N+1), row-major; none: no plan (a brake)
};

class EscapeLadder {
public:
    // qp_cfg: the ladder's own QP (the synchronous planner's: 6000 iterations, backstop on)
    EscapeLadder(const QPConfig& qp_cfg, const QPConstants& qc, const CorridorConstants& cc, const HAEParams& hp,
                 const LadderParams& lp, double v_des, std::vector<double> ref_s, std::vector<double> kappa);

    LadderResult plan(const PlanningView& view, double desired_speed, const double X_lon[3], const double X_lat[3],
                      double t);

    // what CoupledAsyncHAE does to its oracle before each launch
    void reset_watchdog() {
        stagnation_ = 0;
        has_last_s_ = false;
        l1_active_ = false;
    }

    const CoupledQP& qp() const { return qp_; }

private:
    struct Candidate {
        std::optional<std::vector<double>> X;
        std::string status;
        double obj;
    };
    std::vector<Candidate> candidates(const PlanningView& v, const double x6[6], double t, double ref_v,
                                      const std::vector<double>& c_hae);
    std::optional<std::vector<double>> topology(const PlanningView& v, const double x6[6], double t, double ref_v);
    LadderResult escape(const PlanningView& v, const double x6[6], double t, double desired_speed);
    bool road_clear(const PlanningView& v, double t, double ego_s, double ego_l) const;

    QPConfig cfg_;
    QPConstants qc_;
    CorridorConstants cc_;
    HAEParams hp_;
    LadderParams lp_;
    CoupledQP qp_;
    FastSolver solver_;
    double v_des_;
    std::vector<double> ref_s_, kappa_, alat_;
    int stagnation_ = 0;
    bool has_last_s_ = false, l1_active_ = false;
    double last_s_ = 0;
};

// coupled_planner.centripetal_offsets for a reference given as (station, curvature) samples
std::vector<double> centripetal_offsets(const std::vector<double>& ref_s, const std::vector<double>& kappa,
                                        const double X_lon[3], int N, double dt, double cap);

}  // namespace hae
