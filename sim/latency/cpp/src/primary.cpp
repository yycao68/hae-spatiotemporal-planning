// See primary.hpp. Each function names the Python it mirrors.
#include "hae/primary.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace hae {

namespace {
constexpr double A_EMERGENCY = -8.0;   // planners.A_EMERGENCY
constexpr double EGO_LANE = 0.0;
}  // namespace

double FastSolver::nearest_lane(double l) const {
    const double adj = -cc_.lane_width;
    return std::fabs(l - EGO_LANE) <= std::fabs(l - adj) ? EGO_LANE : adj;
}

// scenarios.corridor_lane
double FastSolver::corridor_lane(double ego_l, double target) const {
    const double other = target == EGO_LANE ? -cc_.lane_width : EGO_LANE;
    return std::fabs(ego_l - other) < lane_clear_dist() ? other : target;
}

// scenarios.reach_max with its default limits: a_max from the tightened QP (the
// ceiling 3 - SOLVE_MARGIN, the budget less the 5 m/s steering cap), j_max 5,
// backoff 0.1, v_max 33.33
std::vector<double> FastSolver::reach_max(const double x_lon[3]) const {
    const QPConstants& c = qp_->constants();
    const QPConfig& cfg = qp_->config();
    const double T = std::tan(M_PI / 8);
    const double speed = c.steer_v_floor;
    const double alat_cap = std::pow(speed, 2.0) * std::tan(c.steer_max) / c.wheelbase;
    const double budget = c.a_budget - c.solve_margin;
    const double room = std::min(budget - T * std::fabs(alat_cap), (budget - std::fabs(alat_cap)) / T);
    const double a_max = std::min(3.0 - c.solve_margin, room);
    const double j_max = 5.0, backoff = 0.1, v_max = 33.33, dt = cfg.dt;
    double s = x_lon[0], v = x_lon[1], a = x_lon[2];
    std::vector<double> out(cfg.N);
    for (int k = 0; k < cfg.N; ++k) {
        const double target = v < v_max ? a_max : 0.0;
        const double j = std::min(std::max((target - a) / dt, -j_max), j_max);
        const double v_next = v + a * dt + 0.5 * j * std::pow(dt, 2.0);
        if (v_next > v_max) {
            s += v * dt;
            v = v_max;
            a = 0.0;
            out[k] = s - backoff * (k + 1);
            continue;
        }
        s += v * dt + 0.5 * a * std::pow(dt, 2.0) + j * std::pow(dt, 3.0) / 6.0;
        v = v_next;
        a += j * dt;
        out[k] = s - backoff * (k + 1);
    }
    return out;
}

Corridor FastSolver::build(const PlanningView& v, double ego_s, double t0, double l_target, double current_lane,
                           std::optional<int> merge_step, const std::vector<double>& rear_reach, double rear_l,
                           const std::vector<double>* path) const {
    CorridorRequest r;
    r.ego_s = ego_s;
    r.t0 = t0;
    r.l_target = l_target;
    r.current_lane = current_lane;
    r.N = qp_->config().N;
    r.dt = qp_->config().dt;
    r.merge_step = merge_step;
    r.rear_l = rear_l;
    r.rear_reach = rear_reach;
    if (path) r.ego_l_path = *path;
    return build_corridor(v.obstacles, r, cc_);
}

// coupled_planner.squeezed
bool FastSolver::squeezed(const Corridor& h) const {
    if (!h.s_lb_hard) return false;
    for (size_t k = 0; k < h.s_ub.size(); ++k)
        if ((*h.s_lb_hard)[k] > h.s_ub[k]) return true;
    return false;
}

// coupled_planner.corridor_satisfied
bool FastSolver::corridor_satisfied(const std::vector<double>& X, const Corridor& h, double tol) const {
    const int kh = qp_->config().k_hard, K = qp_->config().N + 1;
    for (int k = 0; k < kh; ++k) {
        const double s = X[k + 1];
        if (!(s <= h.s_ub[k] + tol && s >= h.s_lb[k] - tol)) return false;
    }
    if (h.s_lb_hard) {
        const int n = std::min(static_cast<int>(h.s_lb_hard->size()), K - 1);
        for (int k = 0; k < n; ++k)
            if (!(X[k + 1] >= (*h.s_lb_hard)[k] - tol)) return false;
    }
    return true;
}

static std::vector<double> lateral_path(const std::vector<double>& X, int N) {
    const int K = N + 1;
    return std::vector<double>(X.begin() + 3 * K + 1, X.begin() + 3 * K + 1 + N);   // X[3, 1:]
}

// coupled_planner.solve_footprint_consistent (max_iter = FOOTPRINT_ITERS = 3, backstop off)
FastSolver::Footprint FastSolver::footprint_consistent(const PlanningView& v, double ego_s, double t0, double L,
                                                       double current_lane, const std::vector<double>& reach,
                                                       double rear_l, const double x6[6], double l_target,
                                                       double ref_v, double amin, const std::vector<double>& c_hae,
                                                       bool check_forward_aeb,
                                                       const std::vector<double>& alat_offset, bool backstop) {
    const QPConfig& cfg = qp_->config();
    Footprint out;
    Corridor homo = build(v, ego_s, t0, L, current_lane, std::nullopt, reach, rear_l, nullptr);
    std::vector<double> min_station;
    const bool aeb_check = check_forward_aeb && x6[1] > 0. && cfg.k_hard;
    if (aeb_check) {
        std::vector<double> hi;
        reach_envelope_scalar(cfg.N, cfg.dt, x6, std::min(amin, x6[2]), std::max(cfg.a_max, x6[2]), cfg.j_max,
                              min_station, hi);
    }
    auto needs_sharp = [&](const Corridor& h) {
        if (!aeb_check) return false;
        for (int k = 0; k < cfg.k_hard; ++k)
            if (h.s_ub[k] + qp_->constants().rollout_tol < min_station[k]) return true;
        return false;
    };
    for (int it = 0; it < 3; ++it) {
        if (squeezed(homo)) {
            out.homo = homo;
            out.status = "squeezed";
            return out;
        }
        const bool sharp = needs_sharp(homo);
        SolveRequest r;
        std::copy(x6, x6 + 6, r.x0);
        r.s_lb = homo.s_lb;
        r.s_ub = homo.s_ub;
        r.l_target = l_target;
        r.ref_v = ref_v;
        r.amin = amin;
        r.target_offsets = offsets_;
        r.c_hae = c_hae;
        if (homo.s_lb_hard) r.s_lb_hard = *homo.s_lb_hard;
        r.sharp_braking = sharp;
        r.alat_offset = alat_offset;
        std::string st;
        SolveResult res = qp_->solve(r, backstop, &st);
        if (res.status != FastStatus::Optimal) {
            out.homo = homo;
            out.status = st;
            return out;
        }
        const std::vector<double> path = lateral_path(res.X, cfg.N);
        Corridor h2 = build(v, ego_s, t0, L, current_lane, std::nullopt, reach, rear_l, &path);
        if (corridor_satisfied(res.X, h2) && (!sharp || needs_sharp(h2))) {
            out.homo = h2;
            out.X = res.X;
            out.obj = res.obj_val;
            out.status = sharp ? "aeb_qp" : st;
            return out;
        }
        homo = h2;
    }
    out.homo = homo;
    out.status = "infeasible";
    return out;
}

// coupled_planner.merge_topology (backstop off)
std::optional<std::vector<double>> FastSolver::merge_topology(const PlanningView& v, double ego_s, double t0,
                                                              const double x6[6], double target, double ref_v,
                                                              const std::vector<double>& alat_offset, bool backstop) {
    const QPConfig& cfg = qp_->config();
    const int N = cfg.N, K = N + 1;
    const double l_now = x6[3];
    const double cur = corridor_lane(l_now, target);
    int m = 0;
    const double clear = lane_clear_dist();
    const std::vector<double> reach = reach_max(x6);
    std::optional<std::vector<double>> path;
    for (int it = 0; it < 6; ++it) {
        Corridor homo = build(v, ego_s, t0, target, cur, m, reach, l_now, path ? &*path : nullptr);
        if (squeezed(homo)) return std::nullopt;
        SolveRequest r;
        std::copy(x6, x6 + 6, r.x0);
        r.s_lb = homo.s_lb;
        r.s_ub = homo.s_ub;
        r.l_target = target;
        r.ref_v = std::max(5.0, ref_v);
        r.target_offsets = offsets_;
        if (homo.s_lb_hard) r.s_lb_hard = *homo.s_lb_hard;
        r.alat_offset = alat_offset;
        SolveResult res = qp_->solve(r, backstop);
        if (res.status != FastStatus::Optimal) return std::nullopt;
        const std::vector<double> lat = lateral_path(res.X, N);
        Corridor h_fp = build(v, ego_s, t0, target, cur, m, reach, l_now, &lat);
        const bool fp_ok = corridor_satisfied(res.X, h_fp);
        if (target == cur) {
            if (fp_ok) return res.X;
            path = lat;
            continue;
        }
        int last_near = -1;
        for (int k = 1; k <= N; ++k)
            if (!(std::fabs(res.X[3 * K + k] - cur) >= clear)) last_near = k - 1;
        const int k_clear = last_near < 0 ? 0 : last_near + 1;
        if (k_clear <= m && fp_ok) return res.X;
        m = std::max(m, k_clear);
        path = lat;
    }
    return std::nullopt;
}

// async_coupled_planner.CoupledAsyncHAE._fast_solve
FastSolveResult FastSolver::fast_solve(const PlanningView& v, const double x6[6], double t0, int mode, double v_des,
                                       const std::vector<double>& alat_offset) {
    struct Active {
        CoupledQP*& slot;
        CoupledQP* saved;
        ~Active() { slot = saved; }
    } active{qp_, qp_};
    if (mode <= 1 && comfort_) qp_ = comfort_;

    FastSolveResult out;
    if (mode == 4) {
        out.brake = true;
        return out;
    }
    const QPConfig& cfg = qp_->config();
    const double ego_s = x6[0];
    const int K = cfg.N + 1;
    if (mode == 2) {   // _fast_topology: the target with the highest planned speed at step 14
        std::optional<std::vector<double>> best;
        double best_score = 0;
        for (double target : {-cc_.lane_width, EGO_LANE}) {
            auto X = merge_topology(v, ego_s, t0, x6, target, v_des, alat_offset, false);
            if (X) {
                const double score = (*X)[1 * K + std::min(14, cfg.N)];
                if (!best || score > best_score) {
                    best = X;
                    best_score = score;
                }
            }
        }
        out.X = best;
        return out;
    }
    const double amin = mode == 3 ? A_EMERGENCY : nominal_amin_;
    const double ref_v = mode == 3 ? 0.0 : (mode == 1 ? std::max(hae_.l1_vref, v_des) : v_des);
    std::vector<double> c_hae;
    if (mode == 1) c_hae.assign(cfg.N, -hae_.l1_lambda * 1.0);
    const std::vector<double> reach = reach_max(x6);
    const double rear_l = x6[3];
    if (mode == 3) {   // emergency: the lane the ego is in
        const double cur = nearest_lane(x6[3]);
        Footprint f = footprint_consistent(v, ego_s, t0, cur, corridor_lane(x6[3], cur), reach, rear_l, x6, cur,
                                           ref_v, amin, {}, hae_.sharp_aeb, alat_offset, false);
        out.X = f.X;
        out.sharp = f.status == "aeb_qp";
        return out;
    }
    // homotopy_builders: candidate lanes, the best objective wins
    std::vector<double> lanes;
    if (v.allow_lane_change)
        lanes = {EGO_LANE, -cc_.lane_width};
    else
        lanes = {nearest_lane(x6[3])};
    std::optional<std::vector<double>> best;
    double best_obj = 0;
    for (double L : lanes) {
        Footprint f = footprint_consistent(v, ego_s, t0, L, corridor_lane(x6[3], L), reach, rear_l, x6, L, ref_v,
                                           amin, c_hae, false, alat_offset, false);
        if (f.X) {
            const double obj = f.obj;
            if (!best || obj < best_obj) {
                best = f.X;
                best_obj = obj;
            }
        }
    }
    out.X = best;
    return out;
}

}  // namespace hae
