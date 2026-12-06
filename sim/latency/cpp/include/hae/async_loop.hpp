// HAE-async's primary loop: a C++ port of async_coupled_planner.CoupledAsyncHAE.plan
// (mode bookkeeping, hysteresis, the L4 standing relaunch, escape launch and
// adoption, the checked hold) with its brake law (coupled_planner.coupled_brake)
// and hold check (scenarios.shifted_plan_if_safe, common.held_step_collides).
//
// The escape ladder runs off the loop (CoupledSingleStageHAE.plan in Python); this
// loop only needs the LEVEL it returns, which the caller supplies through
// `oracle_level` when the loop launches an escape.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "hae/primary.hpp"

namespace hae {

using Rows = std::vector<std::array<double, 3>>;   // (n, 3): station or offset, speed, acceleration

struct LoopParams {
    // CoupledSingleStageHAE / CoupledAsyncHAE class attributes
    double stall_v = 0.5, clear_range = 30.0, clear_lat = 2.5, l2_ratio = 0.80;
    int clear_cycles = 5, clear_cycles_l3 = 1, l4_relaunch = 5, cooldown = 5;
    double escape_ms = 100.0;     // deterministic escape delay model (ESCAPE_MS)
    double centripetal_max = 6.0; // coupled_planner.CENTRIPETAL_MAX
    long long cycle_iters = 0;    // per-cycle OSQP iteration budget (CYCLE_ITERS); 0: off
};

struct LoopInput {
    PlanningView view;
    double desired_speed = 0;
    std::array<double, 3> X_lon{}, X_lat{};
    double t = 0;
    // the tuned planner's per-cycle scenario inputs (set_centripetal / the wrapper)
    double ego_extra = 0;                   // scenarios.EGO_EXTRA
    std::vector<double> target_offsets;     // (N,) lateral_shift offsets of the own-lane target, or empty
    std::optional<double> accel_cap;        // turn_limit: cap of the comfort QP's a_max
};

struct LoopOutput {
    Rows lon, lat;
    std::string status;
    int escape_level = 0;
    bool hold_brake = false;
    bool launched = false;       // an escape was launched this cycle
};

class AsyncPrimaryLoop {
public:
    AsyncPrimaryLoop(const QPConfig& qp_cfg, const QPConstants& qc, const CorridorConstants& cc, const HAEParams& hp,
                     const LoopParams& lp, double v_des, std::vector<double> ref_s, std::vector<double> kappa,
                     const std::optional<QPConfig>& comfort = std::nullopt, double nominal_amin = -5.0);

    // One planning cycle. oracle_level() is called when an escape is launched and
    // returns the level the off-loop ladder chose.
    LoopOutput plan(const LoopInput& in, const std::function<int()>& oracle_level);
    const CoupledQP& qp() const { return qp_; }
    // OSQP iterations of both QPs (the comfort QP solves modes 0 and 1)
    long long iterations() const { return qp_.iterations() + (qp_comfort_ ? qp_comfort_->iterations() : 0); }

private:
    struct Result;
    LoopOutput plan_(const LoopInput& in, const std::function<int()>& oracle_level);
    FastSolveResult fast(const LoopInput& in, const double x6[6], int mode, double v_des);
    void issue(const std::vector<double>& X, LoopOutput& out);
    void brake(const LoopInput& in, LoopOutput& out);
    std::optional<std::pair<Rows, Rows>> prev_still_safe(const LoopInput& in) const;
    bool stalled(const LoopInput& in, const std::vector<double>& X) const;
    bool slow_progress(const LoopInput& in, const std::vector<double>& X, double v_des) const;
    std::vector<double> centripetal(const double* X_lon) const;
    void top_up();
    bool budget_failed() const { return lp_.cycle_iters > 0 && qp_.budget_hit(); }
    LoopOutput& budget_hold(const LoopInput& in, LoopOutput& out);

    QPConfig cfg_;
    QPConstants qc_;
    CorridorConstants cc_;
    HAEParams hp_;
    LoopParams lp_;
    CoupledQP qp_;
    std::unique_ptr<CoupledQP> qp_comfort_;   // the nominal / L1 QP of the tuned planner (a_max, j_max, w_j)
    double comfort_a_max_ = 0;
    FastSolver solver_;
    double v_des_;
    std::vector<double> ref_s_, kappa_, alat_;
    // state (CoupledAsyncHAE.reset)
    int mode_ = 0, escape_left_ = 0, l4_wait_ = 0, clear_ = 0, cooldown_ = 0, cycle_ = 0, brake_cycle_ = -1;
    std::optional<int> pending_;
    bool braking_ = false, last_set_ = false;
    long long reserve_ = 0;           // the half of the cycle's budget held for its second solve
    Rows last_lon_, last_lat_;
};

// coupled_planner.coupled_brake: the L4 stop of both axes from the entry state
std::pair<Rows, Rows> coupled_brake(int N, double dt, const double lon_state[3], const double lat_state[3],
                                    const QPConstants& c);

// scenarios.shifted_plan_if_safe (None: empty optional)
std::optional<std::pair<Rows, Rows>> shifted_plan_if_safe(const PlanningView& v, double t0, const double X0_lon[3],
                                                          const double X0_lat[3], const Rows& prev_lon,
                                                          const Rows& prev_lat, double dt, int n_cert,
                                                          const CorridorConstants& cc);

}  // namespace hae
