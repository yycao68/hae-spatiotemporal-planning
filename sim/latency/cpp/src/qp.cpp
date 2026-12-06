// See qp.hpp. Each function names the Python it mirrors.
#include "hae/qp.hpp"

#include <osqp.h>
#ifdef HAE_HAVE_CLARABEL
extern "C" {   // Clarabel's C header has no extern "C" guard of its own
#include <clarabel.h>
}
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace hae {

namespace {

constexpr double OSQP_INF = 1e30;

double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }  // np.clip
double p2(double x) { return std::pow(x, 2.0); }
double p3(double x) { return std::pow(x, 3.0); }

double oct_t() { return std::tan(M_PI / 8); }   // common.OCT_T

// common.budget_norm
double budget_norm(double a_s, double a_l) {
    const double x = std::fabs(a_s), y = std::fabs(a_l), t = oct_t();
    return std::max(x + t * y, t * x + y);
}

// planners.first_jerk_bounds
void first_jerk_bounds(double accel, double dt, double j_max, bool sharp, const QPConstants& c, double* lo,
                       double* hi) {
    if (!sharp) {
        *lo = -j_max;
        *hi = j_max;
        return;
    }
    const double target_ceiling = std::min(c.aeb_release_request, -accel);
    *lo = c.aeb_first_jerk_min;
    *hi = std::min(j_max, (target_ceiling - accel) / dt);
}

// coupled_planner.steering_caps (amin given)
void steering_caps(const double* x0, double jl_nominal, double amin, double j_max, double dt,
                   const double* first_jerk_min, const QPConstants& c, double* alat_cap, double* jlat_cap) {
    double speed = c.steer_v_floor;
    const double a0 = x0[2], v0 = std::max(0.0, x0[1]);
    const double a_floor = std::min(std::min(0.0, amin), a0 + j_max * dt * 1.0);   // accel_floor(...)[1]
    const double a1 = std::max(a0 + (first_jerk_min ? *first_jerk_min : -j_max) * dt, a_floor);
    const double jerk = (a1 - a0) / dt;
    const double v1 = v0 + a0 * dt + 0.5 * jerk * p2(dt);
    speed = std::min(std::min(speed, v0), std::max(0.0, v1));
    if (jerk > 0.0 && a0 < 0.0 && 0.0 < a1) {
        const double t_min = -a0 / jerk;
        if (t_min < dt) speed = std::min(speed, std::max(0.0, v0 + a0 * t_min + 0.5 * jerk * p2(t_min)));
    }
    *alat_cap = p2(speed) * std::tan(c.steer_max) / c.wheelbase;
    *jlat_cap = std::min(jl_nominal, p2(speed) * c.steer_rate_max / c.wheelbase);
}

// coupled_planner.budget_cap
std::vector<double> budget_cap(double a0, double al0, double j_max, double jl_max, double dt, int N, double budget,
                               const std::vector<double>& offsets, const std::vector<double>& lateral_cap) {
    std::vector<double> caps(N, budget);
    const double entry_norm = budget_norm(a0, al0 + offsets[0]);
    if (entry_norm <= budget) return caps;
    caps[0] = entry_norm;
    double lateral = al0;
    for (int step = 1; step < N; ++step) {
        const double longitudinal = std::max(0.0, std::fabs(a0) - step * dt * j_max);
        const double target = clip(-offsets[step], -lateral_cap[step], lateral_cap[step]);
        lateral += clip(target - lateral, -jl_max * dt, jl_max * dt);
        const double required = budget_norm(longitudinal, lateral + offsets[step]);
        if (required <= budget) break;
        caps[step] = required;
    }
    return caps;
}

// coupled_planner.dynamic_bounds: floor, ceil, budget, lat, each (N1,), concatenated
std::vector<double> dynamic_bounds(const double* x0, double amin, double a_max, double j_max, double alat_cap,
                                   double jlat_cap, double dt, int N1, double margin, const std::vector<double>* tru,
                                   const std::vector<double>& offsets, double a_budget) {
    const double a0 = x0[2], al0 = x0[5];
    std::vector<double> out(4 * N1);
    double* floor = out.data();
    double* ceil = floor + N1;
    double* budget = ceil + N1;
    double* lat = budget + N1;
    std::vector<double> latv(N1);
    for (int k = 0; k < N1; ++k) {
        floor[k] = std::min(amin + margin, a0 + j_max * dt * k);
        ceil[k] = std::max(a_max - margin, a0 - j_max * dt * k);
        lat[k] = std::max(std::max(alat_cap - margin, 0.0), std::fabs(al0) - jlat_cap * dt * k);
        latv[k] = lat[k];
    }
    const std::vector<double> b = budget_cap(a0, al0, j_max, jlat_cap, dt, N1, a_budget - margin, offsets, latv);
    std::copy(b.begin(), b.end(), budget);
    if (margin != 0.0) {
        std::vector<double> own;
        if (!tru) {
            own = dynamic_bounds(x0, amin, a_max, j_max, alat_cap, jlat_cap, dt, N1, 0.0, nullptr, offsets, a_budget);
            tru = &own;
        }
        const double* t = tru->data();
        for (int k = 0; k < N1; ++k) budget[k] = std::min(budget[k], t[2 * N1 + k]);
        for (int part = 0; part < 4; ++part) out[part * N1] = t[part * N1];
    }
    return out;
}

// coupled_planner.lateral_entry_rows: lo, hi, excess, each (N,)
void lateral_entry_rows(const double* x0, const double* lat_cap, double jlat_cap, double dt, int N,
                        const double* floor, double j_max, const QPConstants& c, std::vector<double>& lo,
                        std::vector<double>& hi, std::vector<double>& excess) {
    const double l0 = x0[3], ld0 = x0[4], ldd0 = x0[5], vs0 = std::max(0.0, x0[1]);
    const double J = c.entry_lat_scale * jlat_cap;
    auto extremal = [&](double sign, std::vector<double>& ls, std::vector<double>& vs) {
        double l = l0, v = ld0, a = ldd0;
        ls.resize(N);
        vs.resize(N);
        for (int k = 0; k < N; ++k) {
            const double A = c.entry_lat_scale * lat_cap[k + 1] * 1.0;
            const double j = clip((sign * A - a) / dt, -J, J);
            l += v * dt + 0.5 * a * p2(dt) + j * p3(dt) / 6.0;
            v += a * dt + 0.5 * j * p2(dt);
            a += j * dt;
            ls[k] = l;
            vs[k] = v;
        }
    };
    std::vector<double> l_dn, v_dn, l_up, v_up;
    extremal(-1.0, l_dn, v_dn);
    extremal(+1.0, l_up, v_up);
    lo.resize(N);
    hi.resize(N);
    excess.resize(N);
    double a = x0[2], v = vs0;
    for (int k = 0; k < N; ++k) {
        hi[k] = std::max(c.lat_road_hi, l_dn[k] + 1e-3);
        lo[k] = std::min(c.lat_road_lo, l_up[k] - 1e-3);
        const double a_next = std::max(floor[k + 1] * 1.0, a - j_max * dt);
        v = std::max(0.0, v + 0.5 * (a + a_next) * dt);
        a = a_next;
        const double v_ext = ld0 > 0 ? v_dn[k] : -v_up[k];
        const double need = std::max(v_ext, 0.0) - c.heading_tan * v;
        excess[k] = need > 0.0 ? need + 1e-3 : 0.0;
    }
}

// TripleIntegrator powers for reach_envelope: Mp_free (N,3), Mv_free, Mp_u (N,N), Mv_u
struct Batch {
    int N;
    double dt;
    std::vector<double> Mp_free, Mv_free, Mp_u, Mv_u;
    explicit Batch(int N_, double dt_) : N(N_), dt(dt_), Mp_free(3 * N_), Mv_free(3 * N_), Mp_u(N_ * N_, 0.0), Mv_u(N_ * N_, 0.0) {
        const double A[3][3] = {{1.0, dt, 0.5 * p2(dt)}, {0.0, 1.0, dt}, {0.0, 0.0, 1.0}};
        const double B[3] = {p3(dt) / 6.0, p2(dt) / 2.0, dt};
        std::vector<std::array<double, 9>> P(N + 1);
        P[0] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        for (int p = 1; p <= N; ++p)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    double s = 0;
                    for (int t = 0; t < 3; ++t) s += P[p - 1][3 * i + t] * A[t][j];
                    P[p][3 * i + j] = s;
                }
        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < 3; ++j) {
                Mp_free[3 * k + j] = P[k + 1][j];
                Mv_free[3 * k + j] = P[k + 1][3 + j];
            }
            for (int i = 0; i <= k; ++i) {
                const auto& Q = P[k - i];
                Mp_u[N * k + i] = Q[0] * B[0] + Q[1] * B[1] + Q[2] * B[2];
                Mv_u[N * k + i] = Q[3] * B[0] + Q[4] * B[1] + Q[5] * B[2];
            }
        }
    }
};

// TripleIntegrator.reach_envelope
void reach_envelope(const Batch& b, const double* x0, const double* a_floor, const double* a_ceil, double j_max,
                    double dt, const double* first_jerk_min, std::vector<double>& lo, std::vector<double>& hi) {
    const int N = b.N;
    std::vector<double> step(N + 1), u_up(N), u_dn(N), up(N + 1), dn(N + 1);
    for (int k = 0; k <= N; ++k) step[k] = j_max * dt * k;
    for (int k = 0; k <= N; ++k) {
        up[k] = std::min(x0[2] + step[k], a_ceil[k]);
        const double down = !first_jerk_min ? step[k] : (k == 0 ? 0.0 : -*first_jerk_min * dt + step[k - 1]);
        dn[k] = std::max(x0[2] - down, a_floor[k]);
    }
    for (int k = 0; k < N; ++k) {
        u_up[k] = (up[k + 1] - up[k]) / dt;
        u_dn[k] = (dn[k + 1] - dn[k]) / dt;
    }
    lo.assign(N, 0.0);
    hi.assign(N, 0.0);
    int k0 = -1;
    for (int k = 0; k < N; ++k) {
        double f = 0, fv = 0, su = 0, sd = 0, sv = 0;
        for (int j = 0; j < 3; ++j) {
            f += b.Mp_free[3 * k + j] * x0[j];
            fv += b.Mv_free[3 * k + j] * x0[j];
        }
        for (int i = 0; i < N; ++i) {
            su += b.Mp_u[N * k + i] * u_up[i];
            sd += b.Mp_u[N * k + i] * u_dn[i];
            sv += b.Mv_u[N * k + i] * u_dn[i];
        }
        hi[k] = f + su;
        lo[k] = f + sd;
        if (k0 < 0 && fv + sv <= 0.0) k0 = k;
    }
    if (k0 >= 0) {
        const double base = (k0 ? lo[k0 - 1] : x0[0]) - 0.15;
        for (int k = k0; k < N; ++k) lo[k] = base;
    }
}

}  // namespace

// row indices of DirectCoupledOSQP.__init__
struct CoupledQP::Rows {
    int r_init = 0, r_speed0 = 0, r_first_lon_jerk = 0;
    std::vector<int> r_accel, r_budget, r_lat_accel, r_lat_jerk, r_lat_pos, r_head_p, r_head_n, r_hard, r_lo, r_hi,
        r_tail;
    std::vector<double> budget_lcoef;
    std::vector<int> iq_s, iq_v, iq_l, iq_sig;
    std::unique_ptr<Batch> batch;
};

CoupledQP::CoupledQP(const QPConfig& cfg, const QPConstants& c) : cfg_(cfg), c_(c), rows_(new Rows) {
    const int N = cfg.N;
    const double dt = cfg.dt;
    N_ = N;
    kh_ = cfg.k_hard;
    M_ = N - kh_;
    n_ = 6 * (N + 1) + 2 * N + M_;
    auto xi = [](int k) { return 6 * k; };
    auto ui = [N](int k) { return 6 * (N + 1) + 2 * k; };
    auto si = [N](int j) { return 6 * (N + 1) + 2 * N + j; };
    const double A[3][3] = {{1.0, dt, 0.5 * p2(dt)}, {0.0, 1.0, dt}, {0.0, 0.0, 1.0}};
    const double B[3] = {p3(dt) / 6.0, p2(dt) / 2.0, dt};
    for (auto& row : Ad_) std::fill(row, row + 6, 0.0);
    for (auto& row : Bd_) std::fill(row, row + 2, 0.0);
    for (int blk = 0; blk < 2; ++blk)
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) Ad_[3 * blk + i][3 * blk + j] = A[i][j];
            Bd_[3 * blk + i][blk] = B[i];
        }
    Rows& R = *rows_;
    for (int k = 1; k <= N; ++k) {
        R.iq_s.push_back(6 * k);
        R.iq_v.push_back(6 * k + 1);
        R.iq_l.push_back(6 * k + 3);
    }
    for (int j = 0; j < M_; ++j) R.iq_sig.push_back(si(0) + j);
    Pd_.assign(n_, 0.0);
    for (int k = 0; k < N; ++k) {
        Pd_[xi(k + 1) + 1] = 2 * cfg.w_v;
        Pd_[xi(k + 1) + 3] = 2 * cfg.w_l;
        Pd_[ui(k) + 0] = 2 * cfg.w_j;
        Pd_[ui(k) + 1] = 2 * cfg.w_j;
    }
    q_.assign(n_, 0.0);

    // triplets, row by row
    std::vector<int> rr, cc;
    std::vector<double> vv;
    int r = 0;
    auto add = [&](std::initializer_list<std::pair<int, double>> co, double lo, double up) {
        for (auto& p : co) {
            rr.push_back(r);
            cc.push_back(p.first);
            vv.push_back(p.second);
        }
        l_.push_back(lo);
        u_.push_back(up);
        ++r;
    };
    auto add_v = [&](const std::vector<std::pair<int, double>>& co, double lo, double up) {
        for (auto& p : co) {
            rr.push_back(r);
            cc.push_back(p.first);
            vv.push_back(p.second);
        }
        l_.push_back(lo);
        u_.push_back(up);
        ++r;
    };
    const double inf = INFINITY, T = oct_t();
    R.r_init = r;
    for (int d = 0; d < 6; ++d) add({{xi(0) + d, 1.0}}, 0.0, 0.0);
    for (int k = 0; k < N; ++k)
        for (int d = 0; d < 6; ++d) {
            std::vector<std::pair<int, double>> co{{xi(k + 1) + d, 1.0}};
            for (int dd = 0; dd < 6; ++dd)
                if (Ad_[d][dd] != 0.0) co.push_back({xi(k) + dd, -Ad_[d][dd]});
            for (int dd = 0; dd < 2; ++dd)
                if (Bd_[d][dd] != 0.0) co.push_back({ui(k) + dd, -Bd_[d][dd]});
            add_v(co, 0.0, 0.0);
        }
    R.r_speed0 = r;
    for (int k = 0; k <= N; ++k) {
        add({{xi(k) + 1, 1.0}}, 0.0, cfg.v_max);
        R.r_accel.push_back(r);
        add({{xi(k) + 2, 1.0}}, -5.0, cfg.a_max);
        R.r_lat_accel.push_back(r);
        add({{xi(k) + 5, 1.0}}, -c.a_budget, c.a_budget);
        for (int i = 0; i < 8; ++i) R.r_budget.push_back(r + i);
        for (double sa : {1.0, -1.0})
            for (double sl : {1.0, -1.0}) {
                add({{xi(k) + 2, sa}, {xi(k) + 5, T * sl}}, -inf, c.a_budget);
                add({{xi(k) + 2, T * sa}, {xi(k) + 5, sl}}, -inf, c.a_budget);
                R.budget_lcoef.push_back(T * sl);
                R.budget_lcoef.push_back(sl);
            }
        if (k == N) break;
        if (k == 0) R.r_first_lon_jerk = r;
        add({{ui(k) + 0, 1.0}}, -cfg.j_max, cfg.j_max);
        R.r_lat_jerk.push_back(r);
        add({{ui(k) + 1, 1.0}}, -cfg.jl_max, cfg.jl_max);
        R.r_lat_pos.push_back(r);
        add({{xi(k + 1) + 3, 1.0}}, c.lat_road_lo, c.lat_road_hi);
        R.r_head_p.push_back(r);
        add({{xi(k + 1) + 4, 1.0}, {xi(k + 1) + 1, -c.heading_tan}}, -inf, 0.0);
        R.r_head_n.push_back(r);
        add({{xi(k + 1) + 4, -1.0}, {xi(k + 1) + 1, -c.heading_tan}}, -inf, 0.0);
    }
    for (int k = 0; k < N; ++k) {
        if (k < kh_) {
            R.r_hard.push_back(r);
            add({{xi(k + 1) + 0, 1.0}}, 0.0, 0.0);
        } else {
            const int j = k - kh_;
            R.r_lo.push_back(r);
            add({{xi(k + 1) + 0, 1.0}, {si(j), 1.0}}, 0.0, inf);
            R.r_hi.push_back(r);
            add({{xi(k + 1) + 0, 1.0}, {si(j), -1.0}}, -inf, 0.0);
        }
    }
    for (int j = 0; j < M_; ++j) add({{si(j), 1.0}}, 0.0, inf);
    for (int k = kh_; k < N; ++k) {
        R.r_tail.push_back(r);
        add({{xi(k + 1) + 0, 1.0}}, -inf, inf);
    }
    m_ = r;
    for (auto& x : l_)
        if (std::isinf(x) && x < 0) x = -OSQP_INF;
    for (auto& x : u_)
        if (std::isinf(x) && x > 0) x = OSQP_INF;

    // CSC (row indices ascending within each column, as scipy builds them)
    Ap_.assign(n_ + 1, 0);
    for (int col : cc) ++Ap_[col + 1];
    for (int j = 0; j < n_; ++j) Ap_[j + 1] += Ap_[j];
    Ai_.assign(vv.size(), 0);
    Ax_.assign(vv.size(), 0.0);
    std::vector<long long> next(Ap_.begin(), Ap_.end() - 1);
    for (size_t t = 0; t < vv.size(); ++t) {   // triplets are in ascending row order
        const long long pos = next[cc[t]]++;
        Ai_[pos] = rr[t];
        Ax_[pos] = vv[t];
    }
    R.batch.reset(new Batch(N, dt));

    // OSQP setup with DirectCoupledOSQP's settings (the rest are OSQP defaults)
    std::vector<long long> Pp(n_ + 1), Pi;
    std::vector<double> Px;
    for (int j = 0; j < n_; ++j) {
        Pp[j] = static_cast<long long>(Pi.size());
        if (Pd_[j] != 0.0) {
            Pi.push_back(j);
            Px.push_back(Pd_[j]);
        }
    }
    Pp[n_] = static_cast<long long>(Pi.size());
    OSQPCscMatrix P, Am;
    OSQPCscMatrix_set_data(&P, n_, n_, static_cast<OSQPInt>(Px.size()), Px.data(),
                           reinterpret_cast<OSQPInt*>(Pi.data()), reinterpret_cast<OSQPInt*>(Pp.data()));
    OSQPCscMatrix_set_data(&Am, m_, n_, static_cast<OSQPInt>(Ax_.size()), Ax_.data(),
                           reinterpret_cast<OSQPInt*>(Ai_.data()), reinterpret_cast<OSQPInt*>(Ap_.data()));
    OSQPSettings s;
    osqp_set_default_settings(&s);
    s.verbose = 0;
    s.eps_abs = 5e-4;
    s.eps_rel = 5e-4;
    s.max_iter = cfg.max_iter;
    s.polishing = 1;
    s.eps_prim_inf = 1e-8;
    s.eps_dual_inf = 1e-8;
    s.warm_starting = 1;
    OSQPSolver* solver = nullptr;
    if (osqp_setup(&solver, &P, q_.data(), &Am, l_.data(), u_.data(), m_, n_, &s) != 0)
        throw std::runtime_error("osqp_setup failed");
    solver_ = solver;
    max_iter_now_ = cfg.max_iter;
    static_assert(sizeof(OSQPInt) == sizeof(long long), "OSQP built without OSQP_USE_LONG");
}

CoupledQP::~CoupledQP() {
    if (solver_) osqp_cleanup(static_cast<OSQPSolver*>(solver_));
}

// DirectCoupledOSQP._apply_rows (bounds = floor, ceil, budget, lat; each N+1)
void CoupledQP::apply_rows(std::vector<double>& l, std::vector<double>& u, const std::vector<double>* bounds) const {
    const Rows& R = *rows_;
    const int N1 = N_ + 1;
    const double* b = bounds->data();
    for (int k = 0; k < N1; ++k) {
        l[R.r_accel[k]] = b[k];
        u[R.r_accel[k]] = b[N1 + k];
        l[R.r_lat_accel[k]] = -b[3 * N1 + k];
        u[R.r_lat_accel[k]] = b[3 * N1 + k];
        for (int i = 0; i < 8; ++i)
            u[R.r_budget[8 * k + i]] = b[2 * N1 + k] - R.budget_lcoef[8 * k + i] * alat_offset_[k];
    }
}

// DirectCoupledOSQP._rollout
void CoupledQP::rollout(std::vector<double>& z, const double* x0, const std::vector<double>& s_lb,
                        const std::vector<double>& s_ub) const {
    const Rows& R = *rows_;
    const int N = N_, u0 = 6 * (N + 1);
    for (int k = 0; k < N; ++k) {
        double& jl = z[u0 + 2 * k];
        double& jt = z[u0 + 2 * k + 1];
        if (k == 0)
            jl = clip(jl, l_[R.r_first_lon_jerk], u_[R.r_first_lon_jerk]);
        else
            jl = clip(jl, -cfg_.j_max, cfg_.j_max);
        jt = clip(jt, l_[R.r_lat_jerk[k]], u_[R.r_lat_jerk[k]]);
    }
    double x[6];
    std::copy(x0, x0 + 6, x);
    std::copy(x, x + 6, z.begin());
    for (int k = 0; k < N; ++k) {
        double y[6];
        for (int d = 0; d < 6; ++d) {
            double a = 0, b = 0;
            for (int t = 0; t < 6; ++t) a += Ad_[d][t] * x[t];
            for (int t = 0; t < 2; ++t) b += Bd_[d][t] * z[u0 + 2 * k + t];
            y[d] = a + b;
        }
        std::copy(y, y + 6, x);
        std::copy(x, x + 6, z.begin() + 6 * (k + 1));
    }
    for (int j = 0; j < M_; ++j) {
        const double s = z[6 * (kh_ + 1 + j)];
        z[u0 + 2 * N + j] = std::max(0.0, std::max(s_lb[kh_ + j] - s, s - s_ub[kh_ + j]));
    }
}

// DirectCoupledOSQP._residual_ok (with the rolled-out iterate)
bool CoupledQP::residual_ok(const std::vector<double>& z, const std::vector<double>& s_lb,
                            const std::vector<double>& s_ub, const std::vector<double>* true_rows) const {
    const Rows& R = *rows_;
    std::vector<double> r(m_, 0.0);
    for (int j = 0; j < n_; ++j)   // scipy CSC matvec: column by column
        for (long long p = Ap_[j]; p < Ap_[j + 1]; ++p) r[Ai_[p]] += Ax_[p] * z[j];
    std::vector<double> lo(l_), hi(u_);
    apply_rows(lo, hi, true_rows);
    std::vector<char> soft(m_, 0);
    for (int i : R.r_lo) soft[i] = 1;
    for (int i : R.r_hi) soft[i] = 1;
    const double tol = c_.rollout_tol;
    for (int i = 0; i < m_; ++i)
        if (!soft[i] && (r[i] < lo[i] - tol || r[i] > hi[i] + tol)) return false;
    if (kh_ == 0) return true;
    double viol = -INFINITY, v1 = -INFINITY, v2 = -INFINITY;
    for (int k = 0; k < kh_; ++k) {
        const double s = z[6 * (k + 1)];
        v1 = std::max(v1, s - s_ub[k]);
        v2 = std::max(v2, s_lb[k] - s);
    }
    viol = std::max(v1, v2);
    return std::isfinite(viol) && viol <= 5e-3;
}

// coupled_planner.lateral_targets: the lane target, plus the map-derived offsets for the ego's own lane only
static std::vector<double> lateral_targets(const SolveRequest& r, int N) {
    std::vector<double> t(N, r.l_target);
    if (!r.target_offsets.empty() && std::fabs(r.l_target) <= 1e-9)
        for (int k = 0; k < N; ++k) t[k] += r.target_offsets[k];
    return t;
}

SolveResult CoupledQP::solve_once(const SolveRequest& req, bool backstop) {
    Rows& R = *rows_;
    const int N = N_, kh = kh_;
    const double dt = cfg_.dt;
    SolveResult res;
    const double* x0 = req.x0;
    std::vector<double> s_lb(N), s_ub(N), c_hae(N, 0.0);
    for (int k = 0; k < N; ++k) {
        s_lb[k] = std::max(req.s_lb[k], x0[0] - 80.0);
        s_ub[k] = std::min(req.s_ub[k], x0[0] + 240.0);
    }
    if (!req.c_hae.empty()) c_hae = req.c_hae;
    const double ref_v = std::max(0.0, req.ref_v), amin = std::min(0.0, req.amin);
    alat_offset_ = req.alat_offset.empty() ? std::vector<double>(N + 1, 0.0) : req.alat_offset;

    // q (tracking_speed: a scalar, or the rising reference per step)
    std::fill(q_.begin(), q_.end(), 0.0);
    std::vector<double> target_v(N, ref_v);
    const std::vector<double> targets = lateral_targets(req, N);
    const bool shifted = !req.target_offsets.empty() && std::fabs(req.l_target) <= 1e-9;
    double target_sq = 0;   // sum of the squared lateral targets (obj_constant), used with offsets only
    for (double t : targets) target_sq += t * t;
    if (cfg_.ref_rise)
        for (int k = 0; k < N; ++k)
            target_v[k] = std::min(ref_v, std::max(0.0, x0[1]) + *cfg_.ref_rise * dt * (k + 1));
    for (int k = 0; k < N; ++k) {
        q_[R.iq_v[k]] = -2 * cfg_.w_v * target_v[k];
        q_[R.iq_l[k]] = -2 * cfg_.w_l * targets[k];
        q_[R.iq_s[k]] = c_hae[k];
    }
    for (int j = 0; j < M_; ++j) q_[R.iq_sig[j]] = cfg_.w_slack;

    for (int d = 0; d < 6; ++d) l_[R.r_init + d] = u_[R.r_init + d] = x0[d];
    l_[R.r_speed0] = std::min(0.0, x0[1]);
    u_[R.r_speed0] = std::max(cfg_.v_max, x0[1]);
    double jlo, jhi;
    first_jerk_bounds(x0[2], dt, cfg_.j_max, req.sharp_braking, c_, &jlo, &jhi);
    l_[R.r_first_lon_jerk] = jlo;
    u_[R.r_first_lon_jerk] = jhi;
    const double* emergency_min = req.sharp_braking ? &jlo : nullptr;
    double alat_cap, jlat_cap;
    steering_caps(x0, cfg_.jl_max, amin, cfg_.j_max, dt, emergency_min, c_, &alat_cap, &jlat_cap);
    for (int k = 0; k < N; ++k) {
        l_[R.r_lat_jerk[k]] = -jlat_cap;
        u_[R.r_lat_jerk[k]] = jlat_cap;
    }
    const double first_cap = req.first_jlat_fraction * jlat_cap;
    l_[R.r_lat_jerk[0]] = -first_cap;
    u_[R.r_lat_jerk[0]] = first_cap;
    const std::vector<double> true_rows = dynamic_bounds(x0, amin, cfg_.a_max, cfg_.j_max, alat_cap, jlat_cap, dt,
                                                         N + 1, 0.0, nullptr, alat_offset_, c_.a_budget);
    const std::vector<double> tight = dynamic_bounds(x0, amin, cfg_.a_max, cfg_.j_max, alat_cap, jlat_cap, dt, N + 1,
                                                     c_.solve_margin, &true_rows, alat_offset_, c_.a_budget);
    apply_rows(l_, u_, &tight);
    std::vector<double> lat_lo, lat_hi, head_ex;
    lateral_entry_rows(x0, true_rows.data() + 3 * (N + 1), jlat_cap, dt, N, true_rows.data(), cfg_.j_max, c_, lat_lo,
                       lat_hi, head_ex);
    for (int k = 0; k < N; ++k) {
        l_[R.r_lat_pos[k]] = lat_lo[k];
        u_[R.r_lat_pos[k]] = lat_hi[k];
        u_[R.r_head_p[k]] = head_ex[k];
        u_[R.r_head_n[k]] = head_ex[k];
    }
    for (int k = 0; k < kh; ++k) {
        l_[R.r_hard[k]] = s_lb[k];
        u_[R.r_hard[k]] = s_ub[k];
    }
    for (int j = 0; j < M_; ++j) {
        l_[R.r_lo[j]] = s_lb[kh + j];
        u_[R.r_hi[j]] = s_ub[kh + j];
    }
    std::vector<double> tail(M_);
    for (int j = 0; j < M_; ++j) {   // hard_tail
        const double floor = x0[0] - 80.0;
        tail[j] = req.s_lb_hard.empty() ? floor : std::max(req.s_lb_hard[kh + j], floor);
        l_[R.r_tail[j]] = tail[j];
    }

    // inverted rows or a corridor the frozen model cannot reach (corridor_unreachable)
    bool reject = false;
    for (int i = 0; i < m_ && !reject; ++i) reject = l_[i] > u_[i];
    if (!reject) {
        std::vector<double> lo, hi;
        reach_envelope(*R.batch, x0, true_rows.data(), true_rows.data() + (N + 1), cfg_.j_max, dt, emergency_min, lo,
                       hi);
        const double tol = c_.rollout_tol;
        for (int k = 0; k < kh && !reject; ++k) reject = s_lb[k] > hi[k] + tol || s_ub[k] < lo[k] - tol;
        for (int j = 0; j < M_ && !reject; ++j) reject = tail[j] > hi[kh + j] + tol;
    }
    if (reject) {
        res.status = FastStatus::InfeasibleFast;
        res.prechecked_out = true;
        res.status_text = "infeasible_fast";
        return res;
    }

#ifdef HAE_HAVE_CLARABEL
    if (cfg_.clarabel_only) {   // experiment: Clarabel in place of OSQP, same acceptance
        std::vector<double> zc;
        std::string text;
        const auto tc = std::chrono::steady_clock::now();
        bool okc = exact_solve(zc, text);
        res.osqp_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - tc).count();
        res.exact = true;
        if (okc) {
            rollout(zc, x0, s_lb, s_ub);
            bool finite = true;
            for (int i = 0; i < 6 * (N + 1) && finite; ++i) finite = std::isfinite(zc[i]);
            okc = finite && residual_ok(zc, s_lb, s_ub, &true_rows);
        }
        if (!okc) {
            res.status = FastStatus::InfeasibleFast;
            res.status_text = text == "optimal" || text == "optimal_inaccurate" ? "residual_violation" : text;
            return res;
        }
        double quad = 0, lin = 0;
        for (int i = 0; i < n_; ++i) quad += zc[i] * (Pd_[i] * zc[i]);
        for (int i = 0; i < n_; ++i) lin += q_[i] * zc[i];
        double cst = N * (cfg_.w_v * p2(ref_v) + cfg_.w_l * p2(req.l_target));   // obj_constant
        if (shifted) cst = N * cfg_.w_v * p2(ref_v) + cfg_.w_l * target_sq;
        if (cfg_.ref_rise) {
            double vv = 0;
            for (double v : target_v) vv += v * v;
            cst = cfg_.w_v * vv + (shifted ? cfg_.w_l * target_sq : N * cfg_.w_l * p2(req.l_target));
        }
        res.obj_val = 0.5 * quad + lin + cst;
        res.status = FastStatus::Optimal;
        res.status_text = "optimal_clarabel";
        res.X.resize(6 * (N + 1));
        for (int k = 0; k <= N; ++k)
            for (int d = 0; d < 6; ++d) res.X[d * (N + 1) + k] = zc[6 * k + d];
        return res;
    }
#endif
    OSQPSolver* solver = static_cast<OSQPSolver*>(solver_);
    const long long cap = budget_ ? std::min<long long>(cfg_.max_iter, *budget_) : cfg_.max_iter;
    if (cap <= 0) {   // the cycle's iteration budget is spent
        budget_hit_ = true;
        res.status = FastStatus::InfeasibleFast;
        res.budget_out = true;
        res.status_text = "iteration_budget";
        return res;
    }
    if (cap != max_iter_now_) {
        OSQPSettings s = *solver->settings;
        s.max_iter = cap;
        osqp_update_settings(solver, &s);
        max_iter_now_ = cap;
    }
    const auto t_osqp = std::chrono::steady_clock::now();
    osqp_update_data_vec(solver, q_.data(), l_.data(), u_.data());
    osqp_solve(solver);
    res.osqp_ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t_osqp).count();
    const long long st = solver->info->status_val;
    res.osqp_status = st;
    res.osqp_iter = solver->info->iter;
    ++n_solves_;
    n_iters_ += res.osqp_iter;
    if (budget_) {
        *budget_ -= res.osqp_iter;
        // stopped at the budget's lowered cap without converging (OSQP may report an
        // inaccurate status there instead of max_iter_reached)
        if (cap < cfg_.max_iter && res.osqp_iter >= cap && st != 1) budget_hit_ = true;
    }
    const double* sx = solver->solution->x;
    const double* sy = solver->solution->y;
    bool have_x = (st == 1 || st == 2 || st == 7 || st == 8);
    if (have_x)
        for (int i = 0; i < n_ && have_x; ++i) have_x = std::isfinite(sx[i]);
    bool y_finite = true;
    for (int i = 0; i < m_ && y_finite; ++i) y_finite = std::isfinite(sy[i]);
    if (st == 1 && have_x && y_finite) {
        ws_x_.assign(sx, sx + n_);
        ws_y_.assign(sy, sy + m_);
        has_ws_ = true;
    }
    std::vector<double> z;
    if (have_x) z.assign(sx, sx + n_);
    if (!(st == 1 && have_x && y_finite) && has_ws_) osqp_warm_start(solver, ws_x_.data(), ws_y_.data());

    // the acceptance of a solver result (fast or exact): rollout of the clipped
    // jerks from x0, every row against the true limits, the hard corridor
    auto accept = [&](std::vector<double>& zz) {
        rollout(zz, x0, s_lb, s_ub);
        bool finite = true;
        for (int i = 0; i < 6 * (N + 1) && finite; ++i) finite = std::isfinite(zz[i]);
        return finite && residual_ok(zz, s_lb, s_ub, &true_rows);
    };
    bool ok = have_x && accept(z);
    std::string ok_text = "optimal";
#ifdef HAE_HAVE_CLARABEL
    if (!ok && backstop) {
        // DirectCoupledOSQP._backstop -> CoupledQP.prob_exact on Clarabel: the same QP
        // (current q, l, u with the tightened rows), equalities in the zero cone and
        // every finite bound as a nonnegative-cone row, default settings
        std::string text;
        ok = exact_solve(z, text) && accept(z);
        res.exact = true;
        if (!ok) {
            res.status = FastStatus::InfeasibleFast;
            res.status_text = text == "optimal" || text == "optimal_inaccurate" ? "residual_violation" : text;
            return res;
        }
        ok_text = "optimal_clarabel";
    }
#endif
    if (ok) {
        double quad = 0, lin = 0;
        for (int i = 0; i < n_; ++i) quad += z[i] * (Pd_[i] * z[i]);
        for (int i = 0; i < n_; ++i) lin += q_[i] * z[i];
        double cst = 0;   // obj_constant
        if (cfg_.ref_rise) {
            double vv = 0;
            for (double v : target_v) vv += v * v;
            cst = cfg_.w_v * vv + (shifted ? cfg_.w_l * target_sq : N * cfg_.w_l * p2(req.l_target));
        } else if (shifted) {
            cst = N * cfg_.w_v * p2(ref_v) + cfg_.w_l * target_sq;
        } else {
            cst = N * (cfg_.w_v * p2(ref_v) + cfg_.w_l * p2(req.l_target));
        }
        res.obj_val = 0.5 * quad + lin + cst;
        res.status = FastStatus::Optimal;
        res.status_text = ok_text;
        res.X.resize(6 * (N + 1));
        for (int k = 0; k <= N; ++k)
            for (int d = 0; d < 6; ++d) res.X[d * (N + 1) + k] = z[6 * k + d];
        return res;
    }
    res.status = backstop ? FastStatus::NeedsBackstop : FastStatus::InfeasibleFast;
    res.status_text = backstop ? "needs_backstop" : "infeasible_fast";
    return res;
}

#ifdef HAE_HAVE_CLARABEL
// Clarabel on the current QP data. Returns true with z = x when the solver reports a
// solution (CVXPY assigns values for optimal, optimal_inaccurate and user_limit);
// status: CVXPY's name for Clarabel's status.
bool CoupledQP::exact_solve(std::vector<double>& z, std::string& status) const {
    const int n_eq = 6 * (N_ + 1);          // x0 rows and dynamics rows
    const double big = 1e20;                // OSQP's 1e30 infinity
    std::vector<long long> up(m_, -1), lo(m_, -1);
    std::vector<double> b;
    int r = 0;
    for (int i = 0; i < n_eq; ++i) {
        up[i] = r++;
        b.push_back(u_[i]);
    }
    for (int i = n_eq; i < m_; ++i) {
        if (u_[i] < big) {
            up[i] = r++;
            b.push_back(u_[i]);
        }
        if (l_[i] > -big) {
            lo[i] = r++;
            b.push_back(-l_[i]);
        }
    }
    const int rows = r;
    std::vector<uintptr_t> Ap(n_ + 1, 0), Ai;
    std::vector<double> Ax;
    for (int j = 0; j < n_; ++j) {
        for (long long p = Ap_[j]; p < Ap_[j + 1]; ++p) {
            const long long i = Ai_[p];
            if (up[i] >= 0) {
                Ai.push_back(static_cast<uintptr_t>(up[i]));
                Ax.push_back(Ax_[p]);
            }
            if (lo[i] >= 0) {
                Ai.push_back(static_cast<uintptr_t>(lo[i]));
                Ax.push_back(-Ax_[p]);
            }
        }
        Ap[j + 1] = Ai.size();
    }
    std::vector<uintptr_t> Pp(n_ + 1, 0), Pi;
    std::vector<double> Px;
    for (int j = 0; j < n_; ++j) {
        if (Pd_[j] != 0.0) {
            Pi.push_back(static_cast<uintptr_t>(j));
            Px.push_back(Pd_[j]);
        }
        Pp[j + 1] = Pi.size();
    }
    ClarabelCscMatrix_f64 P, A;
    clarabel_CscMatrix_f64_init(&P, n_, n_, Pp.data(), Pi.data(), Px.data());
    clarabel_CscMatrix_f64_init(&A, rows, n_, Ap.data(), Ai.data(), Ax.data());
    ClarabelSupportedConeT_f64 cones[2];
    cones[0].tag = ClarabelZeroConeT_Tag;
    cones[0].zero_cone_t = static_cast<uintptr_t>(n_eq);
    cones[1].tag = ClarabelNonnegativeConeT_Tag;
    cones[1].nonnegative_cone_t = static_cast<uintptr_t>(rows - n_eq);
    ClarabelDefaultSettings_f64 settings = clarabel_DefaultSettings_f64_default();
    settings.verbose = false;
    ClarabelDefaultSolver_f64* solver =
        clarabel_DefaultSolver_f64_new(&P, q_.data(), &A, b.data(), 2, cones, &settings);
    clarabel_DefaultSolver_f64_solve(solver);
    const ClarabelDefaultSolution_f64 sol = clarabel_DefaultSolver_f64_solution(solver);
    bool values = false;
    switch (sol.status) {
        case ClarabelSolved: status = "optimal"; values = true; break;
        case ClarabelAlmostSolved: status = "optimal_inaccurate"; values = true; break;
        case ClarabelPrimalInfeasible: status = "infeasible"; break;
        case ClarabelDualInfeasible: status = "unbounded"; break;
        case ClarabelAlmostPrimalInfeasible: status = "infeasible_inaccurate"; break;
        case ClarabelAlmostDualInfeasible: status = "unbounded_inaccurate"; break;
        case ClarabelMaxIterations:
        case ClarabelMaxTime: status = "user_limit"; values = true; break;
        default: status = "solver_error"; break;   // CVXPY raises SolverError
    }
    if (values) z.assign(sol.x, sol.x + n_);
    clarabel_DefaultSolver_f64_free(solver);
    return values;
}
#endif

SolveResult CoupledQP::solve(SolveRequest r, bool backstop, std::string* status) {
    for (double fraction : {1., .5, 0.}) {
        r.first_jlat_fraction = fraction;
        SolveResult res = solve_once(r, backstop);
        if (res.status != FastStatus::Optimal) {
            if (status) *status = res.status_text;
            return res;
        }
        const int K = N_ + 1;
        const double* X = res.X.data();
        const double ls[3] = {X[0], X[K], X[2 * K]}, ts[3] = {X[3 * K], X[4 * K], X[5 * K]};
        const double le[3] = {X[1], X[K + 1], X[2 * K + 1]}, te[3] = {X[3 * K + 1], X[4 * K + 1], X[5 * K + 1]};
        if (first_step_steering_ok(ls, ts, le, te, cfg_.dt, c_)) {
            if (status) *status = res.status_text;
            return res;
        }
    }
    SolveResult none;
    none.status = FastStatus::InfeasibleFast;
    if (status) *status = "steering_violation";
    return none;
}

void reach_envelope_scalar(int N, double dt, const double* x0, double a_floor, double a_ceil, double j_max,
                           std::vector<double>& lo, std::vector<double>& hi) {
    static thread_local std::unique_ptr<Batch> batch;
    if (!batch || batch->N != N || batch->dt != dt) batch.reset(new Batch(N, dt));
    const std::vector<double> fl(N + 1, a_floor), cl(N + 1, a_ceil);
    reach_envelope(*batch, x0, fl.data(), cl.data(), j_max, dt, nullptr, lo, hi);
}

// coupled_planner.REST_SPEED: below this a speed or lateral state is at rest (one threshold since 2026-12-05)
constexpr double kRestSpeed = 0.01;

bool first_step_steering_ok(const double lon_start[3], const double lat_start[3], const double lon_end[3],
                            const double lat_end[3], double dt, const QPConstants& c) {
    if (std::max(std::max(std::fabs(lat_start[1]), std::fabs(lat_start[2])),
                 std::max(std::fabs(lat_end[1]), std::fabs(lat_end[2]))) < kRestSpeed)
        return true;
    const double jerk_s = (lon_end[2] - lon_start[2]) / dt;
    const double jerk_l = (lat_end[2] - lat_start[2]) / dt;
    double tangent[21], rate[21];
    for (int i = 0; i < 21; ++i) {
        // np.linspace(0, 1, 21): i * step, the last sample exactly 1
        const double e = dt * (i == 20 ? 1.0 : i * (1.0 / 20.0));
        const double speed_s = lon_start[1] + e * (lon_start[2] + .5 * e * jerk_s);
        const double speed_l = lat_start[1] + e * (lat_start[2] + .5 * e * jerk_l);
        const double accel_s = lon_start[2] + e * jerk_s;
        const double accel_l = lat_start[2] + e * jerk_l;
        const double sq = p2(speed_s) + p2(speed_l);
        if (sq <= kRestSpeed * kRestSpeed) return false;
        const double cross = speed_s * accel_l - speed_l * accel_s;
        const double curvature = cross / std::pow(sq, 1.5);
        const double curvature_rate = (speed_s * jerk_l - speed_l * jerk_s) / std::pow(sq, 1.5) -
                                      3. * curvature * (speed_s * accel_s + speed_l * accel_l) / sq;
        tangent[i] = c.wheelbase * curvature;
        rate[i] = c.wheelbase * curvature_rate;
    }
    for (int i = 0; i < 21; ++i)
        if (!(std::fabs(tangent[i]) <= std::tan(c.steer_max) + 1e-8)) return false;
    for (int i = 0; i < 21; ++i)
        if (!(std::fabs(rate[i]) <= c.steer_rate_max * (1. + p2(tangent[i])) + 1e-8)) return false;
    return true;
}

}  // namespace hae
