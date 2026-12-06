// The coupled QP's fast path: a C++ port of coupled_planner.DirectCoupledOSQP
// (_solve_once without the exact backstop) and of first_step_steering_ok, on the
// OSQP C library (1.0.0, the version the Python osqp wheel bundles).
//
// One CoupledQP is one fixed-structure QP: the matrices are assembled once, and
// every solve only updates q, l, u; OSQP keeps its factorization and warm start
// between solves, as in Python.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hae {

// Constants of coupled_planner.py, common.py and planners.py.
struct QPConstants {
    double a_budget = 8.0;          // common.A_BUDGET
    double solve_margin = 0.05;     // coupled_planner.SOLVE_MARGIN
    double rollout_tol = 5e-3;      // coupled_planner.ROLLOUT_TOL
    double heading_tan = 0.3;       // coupled_planner.HEADING_TAN
    double lat_road_lo = -4.5;      // coupled_planner.LAT_ROAD_LO
    double lat_road_hi = 1.0;       // coupled_planner.LAT_ROAD_HI
    double entry_lat_scale = 0.5;   // coupled_planner.ENTRY_LAT_SCALE
    double wheelbase = 2.8;         // coupled_planner.WHEELBASE
    double steer_max = 0.52;        // coupled_planner.STEER_MAX
    double steer_rate_max = 0.6;    // coupled_planner.STEER_RATE_MAX
    double steer_v_floor = 5.0;     // coupled_planner.STEER_V_FLOOR
    double aeb_release_request = -0.5;   // planners.AEB_RELEASE_REQUEST
    double aeb_first_jerk_min = -1000.0; // planners.AEB_FIRST_JERK_MIN
};

struct QPConfig {
    int N = 40;
    double dt = 0.2;
    int k_hard = 10;
    double v_max = 33.33, a_max = 3.0, j_max = 5.0, jl_max = 8.0;
    double w_v = 5.0, w_l = 4.0, w_j = 0.1, w_slack = 2.0e3;
    int max_iter = 6000;                 // HAE-async's primary: 500
    std::optional<double> ref_rise;      // opt-in rising speed reference
    bool clarabel_only = false;          // experiment: every solve on Clarabel instead of OSQP (needs HAE_CLARABEL)
};

struct SolveRequest {
    double x0[6] = {0, 0, 0, 0, 0, 0};   // s, v_s, a_s, l, v_l, a_l
    std::vector<double> s_lb, s_ub;      // (N,)
    double l_target = 0, ref_v = 0, amin = -5.0;
    std::vector<double> c_hae;           // (N,) or empty (zeros)
    std::vector<double> s_lb_hard;       // (N,) or empty (none)
    bool sharp_braking = false;
    double first_jlat_fraction = 1.0;    // set by the steering-check retries
    std::vector<double> alat_offset;     // (N+1,) centripetal offsets (set_centripetal)
    std::vector<double> target_offsets;  // (N,) map-derived shift of the own-lane lateral target (lateral_shift), or empty
};

enum class FastStatus { Optimal, InfeasibleFast, NeedsBackstop };

struct SolveResult {
    FastStatus status = FastStatus::InfeasibleFast;
    bool prechecked_out = false;         // rejected before OSQP (inverted rows or unreachable corridor)
    bool budget_out = false;             // not solved: the cycle's iteration budget is spent
    bool exact = false;                  // the exact backstop (Clarabel) ran
    std::string status_text;             // Python's status string (optimal, optimal_clarabel, infeasible_fast, ...)
    long long osqp_status = 0, osqp_iter = 0;
    double osqp_ns = 0;                  // time in osqp_update_data_vec + osqp_solve
    std::vector<double> X;               // 6 x (N+1), row-major (state d, step k) when Optimal
    double obj_val = 0;
};

class CoupledQP {
public:
    CoupledQP(const QPConfig& cfg, const QPConstants& c = QPConstants());
    ~CoupledQP();
    CoupledQP(const CoupledQP&) = delete;
    CoupledQP& operator=(const CoupledQP&) = delete;

    // _solve_once(..., backstop): the fast path. With backstop = true a failed
    // fast solve returns NeedsBackstop (Python then runs the exact solver).
    SolveResult solve_once(const SolveRequest& r, bool backstop);

    // DirectCoupledOSQP.solve: _solve_once wrapped in the steering-check retries
    // (first lateral-jerk fractions 1, 0.5, 0). `status` "steering_violation" when
    // every fraction gives a plan that fails first_step_steering_ok.
    SolveResult solve(SolveRequest r, bool backstop, std::string* status = nullptr);

    const QPConfig& config() const { return cfg_; }
    // coupled_planner.set_centripetal's acceleration cap: the nominal QP's a_max for the coming solves
    void set_a_max(double a_max) { cfg_.a_max = a_max; }
    // Per-cycle OSQP iteration budget (DirectCoupledOSQP.iter_budget): each solve
    // gets min(max_iter, what is left); at zero a solve reports infeasible without
    // running OSQP. nullopt: off.
    void set_iteration_budget(std::optional<long long> budget) { budget_ = budget; }
    void add_budget(long long n) {
        if (budget_) *budget_ += n;
    }
    // a solve was refused or stopped at the budget's cap since the last clear
    // (DirectCoupledOSQP.budget_hit)
    bool budget_hit() const { return budget_hit_; }
    void clear_budget_hit() { budget_hit_ = false; }

    // OSQP solves and iterations so far (for per-cycle accounting)
    long long solves() const { return n_solves_; }
    long long iterations() const { return n_iters_; }
    const QPConstants& constants() const { return c_; }

    // the constraint matrix, for checking against Python's
    int rows() const { return m_; }
    int cols() const { return n_; }
    const std::vector<long long>& A_p() const { return Ap_; }
    const std::vector<long long>& A_i() const { return Ai_; }
    const std::vector<double>& A_x() const { return Ax_; }

private:
    struct Rows;
    void apply_rows(std::vector<double>& l, std::vector<double>& u, const std::vector<double>* bounds) const;
    void rollout(std::vector<double>& z, const double* x0, const std::vector<double>& s_lb,
                 const std::vector<double>& s_ub) const;
    bool exact_solve(std::vector<double>& z, std::string& status) const;
    bool residual_ok(const std::vector<double>& z, const std::vector<double>& s_lb,
                     const std::vector<double>& s_ub, const std::vector<double>* true_rows) const;

    QPConfig cfg_;
    QPConstants c_;
    int N_, kh_, M_, n_, m_;
    double Ad_[6][6], Bd_[6][2];
    std::vector<double> Pd_, q_, l_, u_;
    std::vector<double> alat_offset_;    // (N+1,) of the current solve
    std::vector<long long> Ap_, Ai_;
    std::vector<double> Ax_;
    std::unique_ptr<Rows> rows_;
    std::vector<double> ws_x_, ws_y_;
    bool has_ws_ = false;
    long long n_solves_ = 0, n_iters_ = 0;
    std::optional<long long> budget_;
    bool budget_hit_ = false;
    long long max_iter_now_ = 0;
    void* solver_ = nullptr;             // OSQPSolver*
};

// TripleIntegrator.reach_envelope with scalar acceleration limits
void reach_envelope_scalar(int N, double dt, const double* x0, double a_floor, double a_ceil, double j_max,
                           std::vector<double>& lo, std::vector<double>& hi);

// coupled_planner.first_step_steering_ok
bool first_step_steering_ok(const double lon_start[3], const double lat_start[3], const double lon_end[3],
                            const double lat_end[3], double dt, const QPConstants& c = QPConstants());

}  // namespace hae
