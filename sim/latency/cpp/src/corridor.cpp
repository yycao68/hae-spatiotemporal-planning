// See corridor.hpp. Each block names the Python it mirrors; expressions keep
// Python's evaluation order (left to right, ** before *).
#include "hae/corridor.hpp"

#include <algorithm>
#include <cmath>

namespace hae {

namespace {

constexpr double EGO_LANE = 0.0;

double py_pow2(double x) { return std::pow(x, 2.0); }   // Python's x ** 2

}  // namespace

ObstacleState obstacle_state(const Obstacle& ob, double t, const CorridorConstants& c) {
    if (ob.kind == Obstacle::Kind::Stop) return {ob.s, 0.0, 0.0};
    // Predicted.state
    const double tau = std::max(0.0, t - ob.t_now);
    const double l = ob.l0 + ob.ldot * std::min(tau, c.pred_lat_t);
    const double v0 = ob.v0, a = ob.a0;
    if (v0 == 0 && a < 0) return {ob.s0 - ob.sh, l, 0.0};
    if (v0 * a < 0 && tau > -v0 / a) {                       // stops
        const double ts = -v0 / a;
        return {ob.s0 + v0 * ts + 0.5 * a * py_pow2(ts) - ob.sh, l, 0.0};
    }
    const double vmax = std::max(c.v_cap, std::fabs(v0));
    const double cap = (a != 0.0) ? std::copysign(vmax, a) : 0.0;
    if (a != 0.0 && std::fabs(v0 + a * tau) > vmax && (v0 + a * tau) * a > 0) {
        const double tc = std::max(0.0, (cap - v0) / a);
        const double sc = v0 * tc + 0.5 * a * py_pow2(tc);
        return {ob.s0 + sc + cap * (tau - tc) - ob.sh, l, cap};
    }
    return {ob.s0 + v0 * tau + 0.5 * a * py_pow2(tau) - ob.sh, l, v0 + a * tau};
}

namespace {

struct Ctx {
    const CorridorConstants& c;
    double adj_lane() const { return -c.lane_width; }
    // scenarios.nearest_lane
    double nearest_lane(double l) const {
        return std::fabs(l - EGO_LANE) <= std::fabs(l - adj_lane()) ? EGO_LANE : adj_lane();
    }
    // scenarios._in_lane
    bool in_lane(double l_obs, double l_lane, double hw) const {
        return std::fabs(l_obs - l_lane) < c.ego_half_w + c.ego_extra + hw + c.lat_buffer;
    }
    double half_w(const Obstacle& ob) const { return ob.all_lanes() ? c.obs_half_w : ob.half_w; }
    // scenarios.ob_in_lanes (lanes: one or two lane centres)
    bool ob_in_lanes(const Obstacle& ob, double l_o, const double* lanes, int n) const {
        if (ob.all_lanes()) return true;
        for (int i = 0; i < n; ++i)
            if (in_lane(l_o, lanes[i], half_w(ob))) return true;
        return false;
    }
    // scenarios.lane_clear_dist
    double lane_clear_dist(const Obstacle& ob) const {
        return c.ego_half_w + c.ego_extra + half_w(ob) + c.lat_buffer;
    }
    // scenarios.lateral_overlap
    bool lateral_overlap(const Obstacle& ob, double lateral, double ego_lateral) const {
        return std::fabs(lateral - ego_lateral) < c.ego_half_w + half_w(ob);
    }
    // scenarios.alongside_at
    bool alongside_at(const Obstacle& ob, double ego_s, double ego_l, const ObstacleState& st0) const {
        if (ob.all_lanes()) return false;
        const double gap = st0.s + ob.sh - ego_s;
        return std::fabs(gap) < ob.hold_length && std::fabs(st0.l - ego_l) >= c.ego_half_w + ob.half_w;
    }
};

}  // namespace

Corridor build_corridor(const std::vector<Obstacle>& obstacles, const CorridorRequest& r,
                        const CorridorConstants& c) {
    const Ctx x{c};
    const int N = r.N;
    const int M = static_cast<int>(obstacles.size());
    const bool has_rear = r.rear_l.has_value();
    const double own = has_rear ? x.nearest_lane(*r.rear_l) : 0.0;
    std::optional<double> ego_l = r.ego_l;
    if (!ego_l && has_rear) ego_l = r.rear_l;
    const bool staying = ego_l && x.nearest_lane(*ego_l) == r.l_target;
    const bool has_path = !r.ego_l_path.empty();

    // states at t0 (station0 and the alongside test use the same evaluation)
    std::vector<ObstacleState> st0(M);
    for (int i = 0; i < M; ++i) st0[i] = obstacle_state(obstacles[i], r.t0, c);
    std::vector<char> skip_ub(M, 0);
    if (staying)
        for (int i = 0; i < M; ++i) skip_ub[i] = x.alongside_at(obstacles[i], r.ego_s, *ego_l, st0[i]);

    Corridor out;
    out.s_ub.assign(N, r.ego_s + r.big);
    out.s_lb.assign(N, r.ego_s - r.big);
    const bool entering = (ego_l && x.nearest_lane(*ego_l) != r.l_target) ||
                          (!ego_l && r.current_lane != r.l_target);
    std::vector<double> hard;
    if (entering) hard.assign(N, r.ego_s - r.big);
    double swept_lb = r.ego_s - r.big;
    out.forward_gap0 = r.big;

    for (int k = 0; k < N; ++k) {
        const double t = r.t0 + (k + 1) * r.dt;
        double lanes[2];
        int n_lanes;
        if (r.merge_step && r.l_target != r.current_lane && k >= *r.merge_step) {
            lanes[0] = r.l_target;
            n_lanes = 1;
        } else {
            lanes[0] = r.current_lane;
            lanes[1] = r.l_target;
            n_lanes = (r.current_lane == r.l_target) ? 1 : 2;   // a Python set
        }
        for (int i = 0; i < M; ++i) {
            const Obstacle& ob = obstacles[i];
            const ObstacleState st = obstacle_state(ob, t, c);
            const double s_o = st.s, l_o = st.l;
            const bool by_lane = x.ob_in_lanes(ob, l_o, lanes, n_lanes);
            const bool by_footprint = !by_lane && has_path && !ob.all_lanes() &&
                                      std::fabs(l_o - r.ego_l_path[k]) < x.lane_clear_dist(ob);
            if (!(by_lane || by_footprint)) continue;
            const double s_o0 = st0[i].s;
            const double l_ego_k = has_path ? r.ego_l_path[k] : ego_l ? *ego_l : r.l_target;
            if (s_o0 >= r.ego_s) {
                if (!skip_ub[i] || x.lateral_overlap(ob, l_o, l_ego_k))
                    out.s_ub[k] = std::min(out.s_ub[k], s_o - c.lon_margin);
            } else if (ob.follows) {
                if (skip_ub[i] && !x.lateral_overlap(ob, l_o, l_ego_k)) continue;
                double lb = s_o + c.lon_margin;
                if (r.swept)
                    swept_lb = std::max(swept_lb, obstacle_state(ob, r.t0 + r.dt, c).s + c.lon_margin);
                const bool capped = has_rear && (by_footprint || x.ob_in_lanes(ob, l_o, &own, 1));
                if (capped) lb = std::min(lb, r.rear_reach[k]);
                out.s_lb[k] = std::max(out.s_lb[k], lb);
                if (entering && !capped && !ob.all_lanes() && x.ob_in_lanes(ob, l_o, &r.l_target, 1))
                    hard[k] = std::max(hard[k], lb);
            }
        }
    }

    if (r.swept) {
        const double ub = *std::min_element(out.s_ub.begin(), out.s_ub.end());
        std::fill(out.s_ub.begin(), out.s_ub.end(), ub);
        std::fill(out.s_lb.begin(), out.s_lb.end(), swept_lb);
    }

    const double initial[2] = {r.current_lane, r.l_target};
    const int n_initial = (r.current_lane == r.l_target) ? 1 : 2;
    for (int i = 0; i < M; ++i)
        if (x.ob_in_lanes(obstacles[i], st0[i].l, initial, n_initial) && st0[i].s >= r.ego_s)
            out.forward_gap0 = std::min(out.forward_gap0, st0[i].s - r.ego_s);

    if (entering) {
        bool any = false;
        for (double h : hard) any = any || h > r.ego_s - r.big;
        if (!r.swept && any) out.s_lb_hard = std::move(hard);
    }
    return out;
}

}  // namespace hae
