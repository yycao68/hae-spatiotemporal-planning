// See async_loop.hpp. Each function names the Python it mirrors.
#include "hae/async_loop.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hae {

namespace {

constexpr double EGO_LANE = 0.0;
constexpr double A_EMERGENCY = -8.0;
constexpr double A_LAT_STOP = 3.0;
constexpr double JOINT_BRAKE_MIN_LAT_SPEED = 0.5;
constexpr double JOINT_BRAKE_MAX_ENTRY_LAT_ACCEL = 0.5;
constexpr double LAT_REST_TOL = 0.01;   // coupled_planner.LAT_REST_TOL = REST_SPEED

double p2(double x) { return std::pow(x, 2.0); }
double p3(double x) { return std::pow(x, 3.0); }
double oct_t() { return std::tan(M_PI / 8); }
double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

double budget_norm(double a_s, double a_l) {
    const double x = std::fabs(a_s), y = std::fabs(a_l), t = oct_t();
    return std::max(x + t * y, t * x + y);
}
double budget_room(double a_other, double budget) {
    const double y = std::fabs(a_other);
    return std::min(budget - oct_t() * y, (budget - y) / oct_t());
}

// np.linspace(0, 1, 21)
double frac21(int i) { return i == 20 ? 1.0 : i * (1.0 / 20.0); }

// TripleIntegrator.propagate: (N, 3) trajectory from X0 under the jerk sequence U
Rows propagate(int N, double dt, const double X0[3], const std::vector<double>& U) {
    Rows out(N);
    double s = X0[0], v = X0[1], a = X0[2];
    for (int k = 0; k < N; ++k) {
        const double j = U[k];
        s = s + v * dt + 0.5 * a * p2(dt) + j * p3(dt) / 6.0;
        v = v + a * dt + 0.5 * j * p2(dt);
        a = a + j * dt;
        out[k] = {s, v, a};
    }
    return out;
}

// planners.lateral_stop_ramps
std::vector<Rows> lateral_stop_ramps(int N, double dt, const double initial[3], double accel_limit,
                                     double jerk_limit) {
    std::vector<Rows> ramps;
    for (int steps = 1; steps <= N / 2; ++steps) {
        const double duration = steps * dt;
        const double peak = -initial[1] / duration - initial[2] / 2;
        const double first = (peak - initial[2]) / duration;
        const double second = -peak / duration;
        if (std::fabs(peak) > accel_limit || std::max(std::fabs(first), std::fabs(second)) > jerk_limit + 1e-12)
            continue;
        std::vector<double> jerk(N, 0.0);
        for (int k = 0; k < steps; ++k) jerk[k] = first;
        for (int k = steps; k < 2 * steps; ++k) jerk[k] = second;
        Rows lat = propagate(N, dt, initial, jerk);
        const double rest = lat[2 * steps - 1][0];
        for (int k = 2 * steps - 1; k < N; ++k) lat[k] = {rest, 0.0, 0.0};
        ramps.push_back(std::move(lat));
    }
    return ramps;
}

// planners.brake_primitive
Rows brake_primitive(int N, double dt, const double X0[3], double a_target, double j_limit) {
    const double station = X0[0], speed = X0[1], accel = X0[2];
    Rows out(N);
    if (speed <= 0.) {
        for (auto& r : out) r = {station, 0., 0.};
        return out;
    }
    const double sgn = (a_target - accel) > 0 ? 1.0 : ((a_target - accel) < 0 ? -1.0 : 0.0);
    const double jerk = sgn * j_limit;
    const double ramp_time = jerk != 0.0 ? std::fabs((a_target - accel) / jerk) : 0.;
    const double hold_accel = jerk != 0.0 ? a_target : accel;
    double stop_time = INFINITY;
    const double disc = p2(accel) - 2. * jerk * speed;
    if (jerk != 0.0 && disc >= 0. && (jerk < 0. || accel < 0.)) {
        const double root = std::sqrt(disc);
        const double first_zero = accel < 0. ? 2. * speed / (root - accel) : (accel + root) / -jerk;
        if (first_zero <= ramp_time) stop_time = first_zero;
    }
    if (std::isinf(stop_time) && hold_accel < 0.) {
        const double ramp_end_speed = speed + ramp_time * (accel + 0.5 * jerk * ramp_time);
        stop_time = ramp_time - ramp_end_speed / hold_accel;
    }
    for (int k = 0; k < N; ++k) {
        const double t = dt * (k + 1);
        const double moving = std::min(t, stop_time);
        const double ramp = std::min(moving, ramp_time);
        const double hold = moving - ramp;
        const double ramp_speed = speed + ramp * (accel + 0.5 * jerk * ramp);
        const double pos = station + ramp * (speed + ramp * (0.5 * accel + jerk * ramp / 6.)) +
                           hold * (ramp_speed + 0.5 * hold_accel * hold);
        const double spd = t < stop_time ? ramp_speed + hold_accel * hold : 0.;
        const double acc = t < ramp_time ? accel + jerk * ramp : hold_accel;
        out[k] = {pos, spd, t < stop_time ? acc : 0.};
    }
    return out;
}

// coupled_planner._budget_brake (None: empty)
std::optional<Rows> budget_brake(int N, double dt, const double lon_state[3], const Rows& lat,
                                 const std::vector<double>& scale, double a_budget) {
    double p = lon_state[0], v = lon_state[1], a = lon_state[2];
    Rows out(N);
    bool stopped = v <= 0.0;
    for (int k = 0; k < N; ++k) {
        if (stopped) {
            out[k] = {p, 0.0, 0.0};
            continue;
        }
        const double a_lat = lat[k][2];
        const double target = -(scale[k] * budget_room(a_lat, a_budget));
        const double a_next = clip(target, a - 8.0 * dt, a + 8.0 * dt);
        if (budget_norm(a_next, a_lat) > a_budget + 1e-9) return std::nullopt;
        const double j = (a_next - a) / dt;
        const double v_next = v + a * dt + 0.5 * j * p2(dt);
        if (v_next <= 0.0) {
            // np.roots([0.5 j, a, v]): the smallest real root in [0, dt]
            double tau = dt;
            std::vector<double> valid;
            if (std::fabs(j) > 1e-12) {
                const double A = 0.5 * j, disc = a * a - 4 * A * v;
                if (disc >= 0) {
                    const double r = std::sqrt(disc);
                    for (double x : {(-a - r) / (2 * A), (-a + r) / (2 * A)})
                        if (0.0 <= x && x <= dt) valid.push_back(x);
                } else if (std::sqrt(-disc) / (2 * std::fabs(A)) < 1e-9) {
                    // np.roots keeps a complex pair whose imaginary part is below 1e-9
                    const double x = -a / (2 * A);
                    if (0.0 <= x && x <= dt) valid.push_back(x);
                }
            } else {
                const double x = -v / a;
                if (0.0 <= x && x <= dt) valid.push_back(x);
            }
            if (!valid.empty()) tau = *std::min_element(valid.begin(), valid.end());
            p += v * tau + 0.5 * a * p2(tau) + j * p3(tau) / 6.0;
            v = 0.0;
            a = 0.0;
            stopped = true;
        } else {
            p += v * dt + 0.5 * a * p2(dt) + j * p3(dt) / 6.0;
            v = v_next;
            a = a_next;
        }
        out[k] = {p, v, a};
    }
    return out;
}

// coupled_planner._steering_trajectory_feasible
bool steering_trajectory_feasible(int N, double dt, const double lon0[3], const double lat0[3], const Rows& lon,
                                  const Rows& lat, const QPConstants& c) {
    for (int k = 0; k < N; ++k) {
        const std::array<double, 3> ls = k ? lon[k - 1] : std::array<double, 3>{lon0[0], lon0[1], lon0[2]};
        const std::array<double, 3> ts = k ? lat[k - 1] : std::array<double, 3>{lat0[0], lat0[1], lat0[2]};
        const double lon_jerk = (lon[k][2] - ls[2]) / dt, lat_jerk = (lat[k][2] - ts[2]) / dt;
        const bool active = std::fabs(ts[1]) > LAT_REST_TOL || std::fabs(ts[2]) > LAT_REST_TOL ||
                            std::fabs(lat[k][1]) > LAT_REST_TOL || std::fabs(lat[k][2]) > LAT_REST_TOL;
        if (!active) continue;
        double max_delta = 0, max_rate = 0;
        for (int i = 0; i < 21; ++i) {
            const double t = dt * frac21(i);
            const double speed = ls[1] + ls[2] * t + 0.5 * lon_jerk * p2(t);
            if (speed <= LAT_REST_TOL) return false;   // REST_SPEED
            const double a_lon = ls[2] + lon_jerk * t, a_lat = ts[2] + lat_jerk * t;
            const double ratio = c.wheelbase * a_lat / p2(speed);
            const double delta = std::atan(ratio);
            const double rate =
                c.wheelbase * (lat_jerk / p2(speed) - 2.0 * a_lat * a_lon / p3(speed)) / (1.0 + p2(ratio));
            max_delta = std::max(max_delta, std::fabs(delta));
            max_rate = std::max(max_rate, std::fabs(rate));
        }
        if (max_delta > c.steer_max + 1e-9 || max_rate > c.steer_rate_max + 1e-9) return false;
    }
    return true;
}

// scenarios.nearest_lane
double nearest_lane(double l, const CorridorConstants& cc) {
    return std::fabs(l - EGO_LANE) <= std::fabs(l - (-cc.lane_width)) ? EGO_LANE : -cc.lane_width;
}
double half_w_of(const Obstacle& ob, const CorridorConstants& cc) { return ob.all_lanes() ? cc.obs_half_w : ob.half_w; }
double hold_length_of(const Obstacle& ob, const CorridorConstants& cc) {
    return ob.all_lanes() ? cc.lon_half : ob.hold_length;
}
double sh_of(const Obstacle& ob) { return ob.all_lanes() ? 0.0 : ob.sh; }

// common._segment_hits_box
bool segment_hits_box(const double start[2], const double end[2], double width, double length) {
    double enter = 0.0, leave = 1.0;
    const double halves[2] = {length, width};
    for (int d = 0; d < 2; ++d) {
        const double delta = end[d] - start[d];
        if (delta == 0.0) {
            if (std::fabs(start[d]) >= halves[d]) return false;
            continue;
        }
        double near = (-halves[d] - start[d]) / delta, far = (halves[d] - start[d]) / delta;
        if (near > far) std::swap(near, far);
        enter = std::max(enter, near);
        leave = std::min(leave, far);
        if (enter >= leave) return false;
    }
    return true;
}

// common.held_step_collides (executed_samples: cubic Hermite, stopping ramp)
bool held_step_collides(const std::vector<Obstacle>& obs, double t0, const double ls[3], const double ts[3],
                        const std::array<double, 3>& le, const std::array<double, 3>& te, double dt,
                        const CorridorConstants& cc) {
    // stopping_ramp
    bool has_stop = false;
    double duration = 0, jerk = 0;
    {
        const double distance = le[0] - ls[0], speed = ls[1], accel = ls[2];
        if (!(speed <= 0 || distance <= 0 || le[1] != 0 || le[2] != 0)) {
            const double root = std::sqrt(std::max(0., 4 * p2(speed) + 6 * accel * distance));
            duration = std::min(dt, 6 * distance / (2 * speed + root));
            jerk = -2 * (speed + accel * duration) / p2(duration);
            has_stop = true;
        }
    }
    std::vector<std::array<double, 2>> prev(obs.size());
    std::vector<char> has_prev(obs.size(), 0);
    for (int i = 0; i < 21; ++i) {
        const double alpha = frac21(i);
        const double blend = p2(alpha) * (3 - 2 * alpha);
        const double tangent = dt * alpha * (1 - alpha);
        auto position = [&](const double* s, const double* e) {
            return (1 - blend) * s[0] + blend * e[0] + tangent * ((1 - alpha) * s[1] - alpha * e[1]);
        };
        const double elapsed = alpha * dt;
        double station = position(ls, le.data());
        if (has_stop)
            station = elapsed >= duration
                          ? le[0]
                          : std::min(le[0], ls[0] + elapsed * (ls[1] + elapsed * (.5 * ls[2] + elapsed * jerk / 6)));
        const double lateral = position(ts, te.data());
        for (size_t o = 0; o < obs.size(); ++o) {
            const ObstacleState st = obstacle_state(obs[o], t0 + elapsed, cc);
            const double off[2] = {st.s + sh_of(obs[o]) - station, obs[o].all_lanes() ? 0.0 : st.l - lateral};
            if (!std::isfinite(off[0]) || !std::isfinite(off[1])) {
                has_prev[o] = 0;
                continue;
            }
            const double width = cc.ego_half_w + half_w_of(obs[o], cc);
            const double length = hold_length_of(obs[o], cc);
            if ((std::fabs(0 - off[0]) < length && std::fabs(0 - off[1]) < width) ||
                (has_prev[o] && segment_hits_box(prev[o].data(), off, width, length)))
                return true;
            prev[o] = {off[0], off[1]};
            has_prev[o] = 1;
        }
    }
    return false;
}

}  // namespace

std::pair<Rows, Rows> coupled_brake(int N, double dt, const double lon_state[3], const double lat_state[3],
                                    const QPConstants& c) {
    if (std::fabs(lat_state[1]) < LAT_REST_TOL && std::fabs(lat_state[2]) < LAT_REST_TOL) {
        Rows lat(N, {lat_state[0], 0.0, 0.0});
        return {brake_primitive(N, dt, lon_state, A_EMERGENCY, 8.0), lat};
    }
    const double vel[2] = {lon_state[1], lat_state[1]}, acc[2] = {lon_state[2], lat_state[2]};
    // steering_caps(x, 0.0, 8.0): no amin, the 5 m/s design floor
    const double alat_cap = p2(c.steer_v_floor) * std::tan(c.steer_max) / c.wheelbase;
    const double jlat_cap = std::min(8.0, p2(c.steer_v_floor) * c.steer_rate_max / c.wheelbase);
    const double a_lat_max = std::min(A_LAT_STOP, alat_cap);
    const bool beyond_heading = std::fabs(vel[1]) > c.heading_tan * std::max(vel[0], 0.0) + 1e-10;
    const bool joint = vel[0] <= c.steer_v_floor && std::fabs(vel[1]) >= JOINT_BRAKE_MIN_LAT_SPEED &&
                       std::fabs(acc[1]) < JOINT_BRAKE_MAX_ENTRY_LAT_ACCEL;
    const std::vector<Rows> ramps = lateral_stop_ramps(N, dt, lat_state, a_lat_max, jlat_cap);
    std::optional<std::pair<double, std::pair<Rows, Rows>>> best;
    for (const Rows& lat : ramps) {
        std::vector<char> active(N);
        for (int k = 0; k < N; ++k) {
            const std::array<double, 3> pr = k ? lat[k - 1] : std::array<double, 3>{lat_state[0], lat_state[1], lat_state[2]};
            active[k] = std::fabs(pr[1]) > LAT_REST_TOL || std::fabs(pr[2]) > LAT_REST_TOL;
        }
        const std::vector<double> fractions = joint ? std::vector<double>{1.0, 0.75, 0.5, 0.25, 0.0}
                                                    : std::vector<double>{1.0};
        for (double fraction : fractions) {
            std::vector<double> scale(N);
            for (int k = 0; k < N; ++k) scale[k] = active[k] ? fraction : 1.0;
            auto lon_opt = budget_brake(N, dt, lon_state, lat, scale, c.a_budget);
            if (!lon_opt) continue;
            const Rows& lon = *lon_opt;
            if (joint && !steering_trajectory_feasible(N, dt, lon_state, lat_state, lon, lat, c)) continue;
            if (!beyond_heading) {
                bool bad = false;
                for (int k = 0; k < N && !bad; ++k)
                    bad = std::fabs(lat[k][1]) > c.heading_tan * lon[k][1] + 1e-10;
                if (bad) continue;
                for (int k = 0; k < N && !bad; ++k) {
                    const std::array<double, 3> pl = k ? lat[k - 1] : std::array<double, 3>{lat_state[0], lat_state[1], lat_state[2]};
                    if (!(lon[k][1] > 0.) && (std::fabs(pl[1]) > 1e-10 || std::fabs(pl[2]) > 1e-10)) bad = true;
                }
                if (bad) continue;
                bool control_bad = std::fabs(vel[1]) > c.heading_tan * vel[0] + 1e-10;
                for (int k = 0; k < N && !control_bad; ++k) {
                    if (!(lon[k][1] > 0.)) continue;
                    const std::array<double, 3> pl = k ? lat[k - 1] : std::array<double, 3>{lat_state[0], lat_state[1], lat_state[2]};
                    const std::array<double, 3> po = k ? lon[k - 1] : std::array<double, 3>{lon_state[0], lon_state[1], lon_state[2]};
                    const double cl = pl[1] + dt / 2 * pl[2], co = po[1] + dt / 2 * po[2];
                    control_bad = std::fabs(cl) > c.heading_tan * co + 1e-10;
                }
                if (control_bad) continue;
            }
            if (!joint) return {lon, lat};
            if (!best || lon[N - 1][0] < best->first) best = std::make_pair(lon[N - 1][0], std::make_pair(lon, lat));
        }
    }
    if (best) return best->second;
    if (beyond_heading)
        for (const Rows& lat : ramps) {
            auto lon = budget_brake(N, dt, lon_state, lat, std::vector<double>(N, 1.0), c.a_budget);
            if (lon) return {*lon, lat};
        }
    const double slope = vel[0] > 0 ? clip(vel[1] / vel[0], -c.heading_tan, c.heading_tan) : 0.0;
    double authority = c.a_budget / budget_norm(1.0, slope);
    if (slope != 0.0) authority = std::min(authority, alat_cap / std::fabs(slope));
    const double entry[3] = {lon_state[0], lon_state[1], clip(acc[0], -authority, authority)};
    const Rows lon = brake_primitive(N, dt, entry, -authority,
                                     slope != 0.0 ? std::min(8.0, jlat_cap / std::fabs(slope)) : 8.0);
    Rows lat(N);
    for (int k = 0; k < N; ++k)
        lat[k] = {lat_state[0] + slope * (lon[k][0] - lon_state[0]), slope * lon[k][1], slope * lon[k][2]};
    return {lon, lat};
}

std::optional<std::pair<Rows, Rows>> shifted_plan_if_safe(const PlanningView& v, double t0, const double X0_lon[3],
                                                          const double X0_lat[3], const Rows& prev_lon,
                                                          const Rows& prev_lat, double dt, int n_cert,
                                                          const CorridorConstants& cc) {
    if (prev_lon.size() < 2) return std::nullopt;
    for (int d = 0; d < 3; ++d)
        if (!(std::fabs(prev_lon[0][d] - X0_lon[d]) <= 1e-6) || !(std::fabs(prev_lat[0][d] - X0_lat[d]) <= 1e-6))
            return std::nullopt;
    const Rows lon(prev_lon.begin() + 1, prev_lon.end()), lat(prev_lat.begin() + 1, prev_lat.end());
    const double occupied = nearest_lane(X0_lat[0], cc);
    if (!v.allow_lane_change)
        for (auto& r : lat)
            if (nearest_lane(r[0], cc) != occupied) return std::nullopt;
    if (held_step_collides(v.obstacles, t0, X0_lon, X0_lat, lon[0], lat[0], dt, cc)) return std::nullopt;
    const bool staying = nearest_lane(lat.back()[0], cc) == nearest_lane(X0_lat[0], cc);
    std::vector<char> beside(v.obstacles.size(), 0);
    if (staying)
        for (size_t o = 0; o < v.obstacles.size(); ++o) {   // alongside_at
            const Obstacle& ob = v.obstacles[o];
            if (ob.all_lanes()) continue;
            const ObstacleState s0 = obstacle_state(ob, t0, cc);
            beside[o] = std::fabs(s0.s + ob.sh - X0_lon[0]) < ob.hold_length &&
                        std::fabs(s0.l - X0_lat[0]) >= cc.ego_half_w + ob.half_w;
        }
    for (size_t k = 0; k < lon.size(); ++k) {
        const double t = t0 + (k + 1) * dt;
        for (size_t o = 0; o < v.obstacles.size(); ++o) {
            const Obstacle& ob = v.obstacles[o];
            const ObstacleState st = obstacle_state(ob, t, cc);
            const double l_o = ob.all_lanes() ? lat[k][0] : st.l;
            const double hw = cc.ego_half_w + half_w_of(ob, cc);
            if (std::fabs(lon[k][0] - (st.s + sh_of(ob))) < hold_length_of(ob, cc) && std::fabs(lat[k][0] - l_o) < hw)
                return std::nullopt;
            const double ds = st.s - lon[k][0];
            if (static_cast<int>(k) < n_cert && 0.0 <= ds && ds < cc.lon_margin - 1e-2) {
                bool in_lanes = ob.all_lanes();
                if (!in_lanes) {
                    const double lanes[2] = {nearest_lane(lat[k][0], cc), lat[k][0]};
                    for (double L : lanes)
                        in_lanes = in_lanes || std::fabs(l_o - L) < cc.ego_half_w + cc.ego_extra + ob.half_w + cc.lat_buffer;
                }
                const bool overlap = std::fabs(l_o - lat[k][0]) < cc.ego_half_w + half_w_of(ob, cc);
                if (in_lanes && !(beside[o] && !overlap)) return std::nullopt;
            }
        }
    }
    return std::make_pair(lon, lat);
}

AsyncPrimaryLoop::AsyncPrimaryLoop(const QPConfig& qp_cfg, const QPConstants& qc, const CorridorConstants& cc,
                                   const HAEParams& hp, const LoopParams& lp, double v_des, std::vector<double> ref_s,
                                   std::vector<double> kappa, const std::optional<QPConfig>& comfort,
                                   double nominal_amin)
    : cfg_(qp_cfg), qc_(qc), cc_(cc), hp_(hp), lp_(lp), qp_(qp_cfg, qc), solver_(qp_, cc, hp), v_des_(v_des),
      ref_s_(std::move(ref_s)), kappa_(std::move(kappa)) {
    if (qp_cfg.clarabel_only && lp.cycle_iters > 0)
        throw std::invalid_argument("the iteration budget needs the OSQP primary (clarabel_only ignores it)");
    if (comfort) {
        if (lp.cycle_iters > 0) throw std::invalid_argument("the iteration budget is not implemented for the comfort QP");
        qp_comfort_ = std::make_unique<CoupledQP>(*comfort, qc);
        comfort_a_max_ = comfort->a_max;
        solver_.set_comfort(qp_comfort_.get(), nominal_amin);
    }
}

// coupled_planner.centripetal_offsets (np.interp of the curvature)
std::vector<double> AsyncPrimaryLoop::centripetal(const double* X_lon) const {
    const int N = cfg_.N;
    std::vector<double> c(N + 1, 0.0);
    if (ref_s_.empty()) return c;
    const double s0 = X_lon[0], v0 = std::max(0.0, X_lon[1]);
    const size_t n = ref_s_.size();
    for (int k = 0; k <= N; ++k) {
        const double x = s0 + v0 * cfg_.dt * k;
        double kap;
        if (x <= ref_s_[0])
            kap = kappa_[0];
        else if (x >= ref_s_[n - 1])
            kap = kappa_[n - 1];
        else {
            const size_t j = std::upper_bound(ref_s_.begin(), ref_s_.end(), x) - ref_s_.begin() - 1;
            const double slope = (kappa_[j + 1] - kappa_[j]) / (ref_s_[j + 1] - ref_s_[j]);
            kap = slope * (x - ref_s_[j]) + kappa_[j];
        }
        c[k] = clip(kap * p2(v0), -lp_.centripetal_max, lp_.centripetal_max);
    }
    return c;
}

FastSolveResult AsyncPrimaryLoop::fast(const LoopInput& in, const double x6[6], int mode, double v_des) {
    return solver_.fast_solve(in.view, x6, in.t, mode, v_des, alat_);
}

void AsyncPrimaryLoop::issue(const std::vector<double>& X, LoopOutput& out) {   // _split
    const int N = cfg_.N, K = N + 1;
    out.lon.assign(N, {});
    out.lat.assign(N, {});
    for (int k = 0; k < N; ++k)
        for (int d = 0; d < 3; ++d) {
            out.lon[k][d] = X[d * K + k + 1];
            out.lat[k][d] = X[(3 + d) * K + k + 1];
        }
    last_lon_ = out.lon;
    last_lat_ = out.lat;
    last_set_ = true;
}

void AsyncPrimaryLoop::brake(const LoopInput& in, LoopOutput& out) {
    brake_cycle_ = cycle_;
    auto b = coupled_brake(cfg_.N, cfg_.dt, in.X_lon.data(), in.X_lat.data(), qc_);
    out.lon = b.first;
    out.lat = b.second;
    last_lon_ = out.lon;
    last_lat_ = out.lat;
    last_set_ = true;
}

std::optional<std::pair<Rows, Rows>> AsyncPrimaryLoop::prev_still_safe(const LoopInput& in) const {
    if (!last_set_) return std::nullopt;
    auto kept = shifted_plan_if_safe(in.view, in.t, in.X_lon.data(), in.X_lat.data(), last_lon_, last_lat_, cfg_.dt,
                                     cfg_.k_hard - 1, cc_);
    if (kept && !braking_) {
        const double le[3] = {kept->first[0][0], kept->first[0][1], kept->first[0][2]};
        const double te[3] = {kept->second[0][0], kept->second[0][1], kept->second[0][2]};
        if (!first_step_steering_ok(in.X_lon.data(), in.X_lat.data(), le, te, cfg_.dt, qc_)) return std::nullopt;
    }
    return kept;
}

// CoupledAsyncHAE._top_up
void AsyncPrimaryLoop::top_up() {
    if (lp_.cycle_iters <= 0) return;
    if (reserve_) {
        qp_.add_budget(reserve_);
        reserve_ = 0;
    }
    qp_.clear_budget_hit();
}

// CoupledAsyncHAE._budget_hold
LoopOutput& AsyncPrimaryLoop::budget_hold(const LoopInput& in, LoopOutput& out) {
    auto kept = prev_still_safe(in);
    if (kept) {
        out.lon = kept->first;
        out.lat = kept->second;
        last_lon_ = out.lon;
        last_lat_ = out.lat;
        out.status = "hold_prev";
    } else {
        brake(in, out);
        out.status = "hold_brake";
    }
    out.escape_level = mode_;
    out.hold_brake = out.status == "hold_brake";
    return out;
}

bool AsyncPrimaryLoop::stalled(const LoopInput& in, const std::vector<double>& X) const {
    const int K = cfg_.N + 1;
    if (!(X[1 * K + std::min(9, cfg_.N)] < lp_.stall_v)) return false;
    for (const Obstacle& ob : in.view.obstacles) {   // road_clear
        const ObstacleState st = obstacle_state(ob, in.t, cc_);
        if (st.s < in.X_lon[0] || st.s - in.X_lon[0] > lp_.clear_range) continue;
        if (ob.all_lanes() || std::fabs(st.l - in.X_lat[0]) < lp_.clear_lat) return false;
    }
    return true;
}

bool AsyncPrimaryLoop::slow_progress(const LoopInput& in, const std::vector<double>& X, double v_des) const {
    const int K = cfg_.N + 1;
    return in.view.allow_lane_change && X[1 * K + std::min(14, cfg_.N)] < lp_.l2_ratio * std::max(1.0, v_des);
}

LoopOutput AsyncPrimaryLoop::plan(const LoopInput& in, const std::function<int()>& oracle_level) {
    if (!in.target_offsets.empty() && static_cast<int>(in.target_offsets.size()) != cfg_.N)
        throw std::invalid_argument("target_offsets needs one entry per horizon step (N) or none");
    if (!std::isfinite(in.ego_extra) || in.ego_extra < 0)
        throw std::invalid_argument("ego_extra must be finite and non-negative");
    alat_ = centripetal(in.X_lon.data());    // set_centripetal
    cc_.ego_extra = in.ego_extra;
    solver_.set_cycle_inputs(in.ego_extra, in.target_offsets);
    if (qp_comfort_) qp_comfort_->set_a_max(in.accel_cap ? std::min(comfort_a_max_, *in.accel_cap) : comfort_a_max_);
    // per-cycle budget (CoupledAsyncHAE.plan)
    if (lp_.cycle_iters > 0) {
        // half reserved only in a cycle that will adopt an escape level (CoupledAsyncHAE.plan)
        const bool adopting = pending_.has_value() && escape_left_ <= 1 &&
                              !(*pending_ == 2 && !in.view.allow_lane_change);   // a dropped L2 is not adopted
        qp_.set_iteration_budget(adopting ? lp_.cycle_iters / 2 : lp_.cycle_iters);
        reserve_ = adopting ? lp_.cycle_iters - lp_.cycle_iters / 2 : 0;
    } else {
        qp_.set_iteration_budget(std::nullopt);
        reserve_ = 0;
    }
    qp_.clear_budget_hit();
    ++cycle_;
    LoopOutput out = plan_(in, oracle_level);
    bool braked_now = brake_cycle_ == cycle_;
    if (out.status == "hold_prev" && braking_) {
        out.status = "hold_prev_brake";
        out.hold_brake = true;
        braked_now = true;
    }
    braking_ = braked_now;
    return out;
}

LoopOutput AsyncPrimaryLoop::plan_(const LoopInput& in, const std::function<int()>& oracle_level) {
    LoopOutput out;
    const double x6[6] = {in.X_lon[0], in.X_lon[1], in.X_lon[2], in.X_lat[0], in.X_lat[1], in.X_lat[2]};
    const double v_des = in.desired_speed;
    if (!in.view.allow_lane_change) {
        if (mode_ == 2) mode_ = 0, clear_ = 0;
        if (pending_ && *pending_ == 2) pending_.reset(), escape_left_ = 0;
    }
    FastSolveResult r = fast(in, x6, mode_, v_des);
    std::optional<std::vector<double>> X = r.X;
    bool brake_flag = r.brake;
    out.escape_level = mode_;
    if (brake_flag) {
        top_up();
        FastSolveResult n = fast(in, x6, 0, v_des);
        if (n.X) {
            mode_ = 0, clear_ = 0, pending_.reset(), escape_left_ = 0;
            issue(*n.X, out);
            out.status = "optimal";
            out.escape_level = 0;
            return out;
        }
        X.reset();
        brake_flag = false;
    }
    cooldown_ = std::max(0, cooldown_ - 1);
    const bool needs_escape =
        X && mode_ == 0 && cooldown_ == 0 && (stalled(in, *X) || slow_progress(in, *X, v_des));
    if (X && !needs_escape) {
        issue(*X, out);
        if (mode_ > 0) {
            top_up();
            FastSolveResult n = fast(in, x6, 0, v_des);
            const bool nominal_ok = n.X && !n.brake && !stalled(in, *n.X) && (mode_ != 2 || !slow_progress(in, *n.X, v_des));
            if (nominal_ok) {
                ++clear_;
                if (clear_ >= (mode_ == 3 ? lp_.clear_cycles_l3 : lp_.clear_cycles)) {
                    mode_ = 0, clear_ = 0;
                    issue(*n.X, out);
                    out.escape_level = 0;
                }
            } else {
                clear_ = 0;
            }
        }
        escape_left_ = 0;
        pending_.reset();
        out.status = "optimal";
        return out;
    }
    // a primary failure, also one the budget caused, launches the escape as usual
    clear_ = 0;
    bool launched = false;
    const bool standing_l4 = mode_ == 4 && in.X_lon[1] <= 0.0;
    l4_wait_ = (standing_l4 && l4_wait_ > 0) ? l4_wait_ - 1 : 0;
    if (escape_left_ <= 0 && !pending_ && standing_l4 && l4_wait_ > 0) {
        const std::vector<int> modes = in.view.allow_lane_change ? std::vector<int>{2, 3} : std::vector<int>{3};
        for (int m : modes) {
            top_up();
            FastSolveResult rm = fast(in, x6, m, v_des);
            if (rm.X && !rm.brake) {
                mode_ = m, l4_wait_ = 0;
                issue(*rm.X, out);
                out.status = "escape_applied";
                out.escape_level = m;
                return out;
            }
        }
        brake(in, out);
        out.status = "hold_brake";
        out.escape_level = 4;
        out.hold_brake = true;
        return out;
    }
    if (escape_left_ <= 0 && !pending_ && standing_l4) l4_wait_ = lp_.l4_relaunch;
    if (escape_left_ <= 0 && !pending_) {
        pending_ = oracle_level();
        escape_left_ = std::max(1, static_cast<int>(std::ceil(lp_.escape_ms / (1e3 * cfg_.dt))));
        launched = out.launched = true;
    }
    if (escape_left_ > 0 && !launched) --escape_left_;
    if (escape_left_ <= 0 && pending_) {
        mode_ = *pending_;
        pending_.reset();
        if (mode_ == 0) cooldown_ = lp_.cooldown + 1;
        top_up();
        FastSolveResult re = fast(in, x6, mode_, v_des);
        out.escape_level = mode_;
        if (re.brake) {
            brake(in, out);
            out.status = "escape_brake";
            return out;
        }
        if (re.X) {
            issue(*re.X, out);
            out.status = "escape_applied";
            return out;
        }
        auto kept = prev_still_safe(in);
        if (kept) {
            out.lon = kept->first;
            out.lat = kept->second;
            last_lon_ = out.lon;
            last_lat_ = out.lat;
            out.status = "hold_prev";
            return out;
        }
        if (budget_failed()) return budget_hold(in, out);   // the adopted level stays
        mode_ = 4;
        brake(in, out);
        out.status = "escape_brake";
        out.escape_level = 4;
        return out;
    }
    std::optional<std::pair<Rows, Rows>> kept;
    if (!X) kept = prev_still_safe(in);
    if (X) {
        issue(*X, out);
        out.status = "hold_track";
    } else if (kept) {
        out.lon = kept->first;
        out.lat = kept->second;
        last_lon_ = out.lon;
        last_lat_ = out.lat;
        out.status = "hold_prev";
    } else {
        brake(in, out);
        out.status = "hold_brake";
    }
    out.escape_level = mode_;
    out.hold_brake = out.status == "hold_brake";
    return out;
}

}  // namespace hae
