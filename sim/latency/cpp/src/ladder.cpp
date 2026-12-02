// See ladder.hpp. Each function names the Python it mirrors.
#include "hae/ladder.hpp"

#include <algorithm>
#include <cmath>

namespace hae {

namespace {
constexpr double EGO_LANE = 0.0;
constexpr double A_EMERGENCY = -8.0;
}  // namespace

std::vector<double> centripetal_offsets(const std::vector<double>& ref_s, const std::vector<double>& kappa,
                                        const double X_lon[3], int N, double dt, double cap) {
    std::vector<double> c(N + 1, 0.0);
    if (ref_s.empty()) return c;
    const double s0 = X_lon[0], v0 = std::max(0.0, X_lon[1]);
    const size_t n = ref_s.size();
    for (int k = 0; k <= N; ++k) {
        const double x = s0 + v0 * dt * k;
        double kap;
        if (x <= ref_s[0])
            kap = kappa[0];
        else if (x >= ref_s[n - 1])
            kap = kappa[n - 1];
        else {
            const size_t j = std::upper_bound(ref_s.begin(), ref_s.end(), x) - ref_s.begin() - 1;
            const double slope = (kappa[j + 1] - kappa[j]) / (ref_s[j + 1] - ref_s[j]);
            kap = slope * (x - ref_s[j]) + kappa[j];
        }
        c[k] = std::min(std::max(kap * std::pow(v0, 2.0), -cap), cap);
    }
    return c;
}

EscapeLadder::EscapeLadder(const QPConfig& qp_cfg, const QPConstants& qc, const CorridorConstants& cc,
                           const HAEParams& hp, const LadderParams& lp, double v_des, std::vector<double> ref_s,
                           std::vector<double> kappa)
    : cfg_(qp_cfg), qc_(qc), cc_(cc), hp_(hp), lp_(lp), qp_(qp_cfg, qc), solver_(qp_, cc, hp), v_des_(v_des),
      ref_s_(std::move(ref_s)), kappa_(std::move(kappa)) {}

// CoupledSingleStage._solve_candidates (backstop on)
std::vector<EscapeLadder::Candidate> EscapeLadder::candidates(const PlanningView& v, const double x6[6], double t,
                                                              double ref_v, const std::vector<double>& c_hae) {
    std::vector<double> lanes;
    if (v.allow_lane_change)
        lanes = {EGO_LANE, -cc_.lane_width};
    else
        lanes = {solver_.nearest_lane(x6[3])};
    const std::vector<double> reach = solver_.reach_max(x6);
    std::vector<Candidate> out;
    for (double L : lanes) {
        FastSolver::Footprint f = solver_.footprint_consistent(v, x6[0], t, L, solver_.corridor_lane(x6[3], L), reach,
                                                               x6[3], x6, L, ref_v, -5.0, c_hae, false, alat_, true);
        out.push_back({f.X, f.status, f.X ? f.obj : INFINITY});
    }
    return out;
}

// CoupledSingleStageHAE._topology (backstop on): the target with the highest speed at step 14
std::optional<std::vector<double>> EscapeLadder::topology(const PlanningView& v, const double x6[6], double t,
                                                          double ref_v) {
    const int K = cfg_.N + 1, k14 = std::min(14, cfg_.N);
    std::optional<std::vector<double>> best;
    double best_score = 0;
    for (double target : {-cc_.lane_width, EGO_LANE}) {
        auto X = solver_.merge_topology(v, x6[0], t, x6, target, ref_v, alat_, true);
        if (X && (!best || (*X)[1 * K + k14] > best_score)) {
            best = X;
            best_score = (*X)[1 * K + k14];
        }
    }
    return best;
}

// CoupledSingleStageHAE._escape
LadderResult EscapeLadder::escape(const PlanningView& v, const double x6[6], double t, double desired_speed) {
    LadderResult r;
    if (lp_.max_escape_level >= 2 && v.allow_lane_change) {
        auto X = topology(v, x6, t, desired_speed);
        if (X) {
            r.X = X;
            r.status = "l2_topology";
            r.escape_level = 2;
            return r;
        }
    }
    const double cur = solver_.nearest_lane(x6[3]);
    if (lp_.max_escape_level >= 3) {
        const std::vector<double> reach = solver_.reach_max(x6);
        FastSolver::Footprint f =
            solver_.footprint_consistent(v, x6[0], t, cur, solver_.corridor_lane(x6[3], cur), reach, x6[3], x6, cur,
                                         0.0, A_EMERGENCY, {}, hp_.sharp_aeb, alat_, true);
        if (f.X) {
            r.X = f.X;
            r.status = f.status == "aeb_qp" ? "aeb_qp" : "l3_emergency";
            r.escape_level = 3;
            return r;
        }
    }
    if (lp_.max_escape_level >= 4) {   // _brake_state: the L4 stop as a 6 x (N+1) state
        const int N = cfg_.N, K = N + 1;
        auto b = coupled_brake(N, cfg_.dt, x6, x6 + 3, qc_);
        std::vector<double> X(6 * K);
        for (int d = 0; d < 6; ++d) X[d * K] = x6[d];
        for (int k = 0; k < N; ++k)
            for (int d = 0; d < 3; ++d) {
                X[d * K + k + 1] = b.first[k][d];
                X[(3 + d) * K + k + 1] = b.second[k][d];
            }
        r.X = X;
        r.status = "l4_minimum_risk_stop";
        r.escape_level = 4;
        return r;
    }
    r.status = "infeasible";
    return r;
}

// coupled_planner.road_clear
bool EscapeLadder::road_clear(const PlanningView& v, double t, double ego_s, double ego_l) const {
    for (const Obstacle& ob : v.obstacles) {
        const ObstacleState st = obstacle_state(ob, t, cc_);
        if (st.s < ego_s || st.s - ego_s > lp_.clear_range) continue;
        if (ob.all_lanes() || std::fabs(st.l - ego_l) < lp_.clear_lat) return false;
    }
    return true;
}

// CoupledSingleStage.plan with CoupledSingleStageHAE's ladder (use_hae)
LadderResult EscapeLadder::plan(const PlanningView& v, double desired_speed, const double X_lon[3],
                                const double X_lat[3], double t) {
    const int N = cfg_.N, K = N + 1, k14 = std::min(14, N), k9 = std::min(9, N);
    alat_ = centripetal_offsets(ref_s_, kappa_, X_lon, N, cfg_.dt, lp_.centripetal_max);   // set_centripetal
    const double x6[6] = {X_lon[0], X_lon[1], X_lon[2], X_lat[0], X_lat[1], X_lat[2]};
    const double ego_s = X_lon[0];
    const double v_nom = desired_speed;
    const double v_des = l1_active_ ? std::max(hp_.l1_vref, v_nom) : v_nom;
    LadderResult r;
    bool escaped = false;

    const std::vector<Candidate> results = candidates(v, x6, t, v_des, {});
    const Candidate* best = nullptr;
    for (const Candidate& c : results)
        if (c.X && (!best || c.obj < best->obj)) best = &c;
    const bool feas = best != nullptr;
    if (feas) {
        r.X = best->X;
        r.status = best->status;
    } else {
        r = escape(v, x6, t, desired_speed);
        escaped = r.escape_level > 0;
    }
    // L2: a feasible plan far below the desired speed with a lane change allowed
    if (lp_.max_escape_level >= 2 && feas && v.allow_lane_change &&
        (*r.X)[1 * K + k14] < lp_.l2_ratio * std::max(1.0, v_des)) {
        auto X2 = topology(v, x6, t, v_des);
        if (X2 && (*X2)[1 * K + k14] > (*r.X)[1 * K + k14] + lp_.l2_gain) {
            r.X = X2;
            r.status = "l2_topology";
            escaped = true;
            r.escape_level = std::max(r.escape_level, 2);
        }
    }
    // L1 stall watchdog
    const bool clear_ahead = road_clear(v, t, ego_s, X_lat[0]);
    if (!clear_ahead)
        stagnation_ = 0;
    else if (has_last_s_ && std::fabs(ego_s - last_s_) < lp_.stall_ds)
        ++stagnation_;
    else
        stagnation_ = std::max(0, stagnation_ - 1);
    last_s_ = ego_s;
    has_last_s_ = true;
    const bool predicted_stall = r.X && (*r.X)[1 * K + k9] < lp_.stall_v;
    if (lp_.max_escape_level >= 1 && feas && !escaped && clear_ahead &&
        (stagnation_ >= lp_.stall_count || predicted_stall)) {
        const std::vector<double> c_hae(N, -hp_.l1_lambda * 1.0);
        const std::vector<Candidate> res = candidates(v, x6, t, std::max(hp_.l1_vref, v_nom), c_hae);
        const Candidate* b1 = nullptr;
        for (const Candidate& c : res)
            if (c.X && (!b1 || c.obj < b1->obj)) b1 = &c;
        if (b1) {
            r.X = b1->X;
            r.status = b1->status;
            l1_active_ = true;
            escaped = true;
            r.escape_level = std::max(r.escape_level, 1);
        }
    }
    if (!r.X) r.status = "shared_budget_brake";
    return r;
}

}  // namespace hae
