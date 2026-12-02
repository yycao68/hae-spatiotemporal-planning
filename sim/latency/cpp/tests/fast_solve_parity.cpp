// HAE-async fast-solve parity and timing: replays the calls written by
// dump_fast_solve_cases.py (per planner, in call order, so the QP's warm starts
// follow the same sequence) and compares the chosen plan with Python's.
//
//   fast_solve_parity <cases.txt>
//
// Exit status 0 if every call returns a plan exactly when Python does, with the
// same AEB flag, and plans agree to 1e-6.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "hae/primary.hpp"

namespace {

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "parse error: " << msg << "\n";
    std::exit(2);
}

void expect(std::istream& in, const char* tag) {
    std::string t;
    if (!(in >> t) || t != tag) fail(std::string("expected ") + tag + ", got " + t);
}

std::vector<double> read_vec(std::istream& in, size_t n) {
    std::vector<double> v(n);
    for (auto& x : v)
        if (!(in >> x)) fail("vector");
    return v;
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(q * (v.size() - 1))];
}

struct Planner {
    std::unique_ptr<hae::CoupledQP> qp;
    std::unique_ptr<hae::FastSolver> solver;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: fast_solve_parity <cases.txt>\n";
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in) fail("cannot open cases");
    hae::CorridorConstants cc;
    expect(in, "KC");
    in >> cc.ego_half_w >> cc.obs_half_w >> cc.lat_buffer >> cc.lon_margin >> cc.lon_half >> cc.lane_width >>
        cc.pred_lat_t >> cc.v_cap;
    hae::QPConstants qc;
    int N;
    double dt;
    expect(in, "KQ");
    in >> N >> dt >> qc.solve_margin >> qc.rollout_tol >> qc.heading_tan >> qc.lat_road_lo >> qc.lat_road_hi >>
        qc.entry_lat_scale >> qc.wheelbase >> qc.steer_max >> qc.steer_rate_max >> qc.steer_v_floor >> qc.a_budget >>
        qc.aeb_release_request >> qc.aeb_first_jerk_min;

    std::map<int, Planner> planners;
    long long n = 0, same_presence = 0, same_flags = 0, close = 0;
    std::map<int, long long> per_mode, per_mode_same;
    std::vector<double> diffs, t_cpp, t_py;
    std::map<int, std::vector<double>> t_cpp_mode, t_py_mode;
    int shown = 0;
    std::string tag;
    while (in >> tag) {
        if (tag == "P") {
            int id, has_rise, sharp_aeb;
            double rise;
            hae::QPConfig cfg;
            hae::HAEParams hp;
            in >> id >> cfg.k_hard >> cfg.v_max >> cfg.a_max >> cfg.j_max >> cfg.jl_max >> cfg.w_v >> cfg.w_l >>
                cfg.w_j >> cfg.w_slack >> cfg.max_iter >> has_rise >> rise >> hp.l1_lambda >> hp.l1_vref >> sharp_aeb;
            cfg.N = N;
            cfg.dt = dt;
            if (has_rise) cfg.ref_rise = rise;
            hp.sharp_aeb = sharp_aeb;
            Planner& p = planners[id];
            p.qp.reset(new hae::CoupledQP(cfg, qc));
            p.solver.reset(new hae::FastSolver(*p.qp, cc, hp));
            continue;
        }
        if (tag != "F") fail("expected F, got " + tag);
        int id, mode, allow;
        double v_des, t0, x6[6];
        long long py_ns;
        in >> id >> mode >> v_des >> t0;
        for (double& x : x6) in >> x;
        in >> allow >> py_ns;
        expect(in, "OF");
        const std::vector<double> alat = read_vec(in, N + 1);
        hae::PlanningView view;
        view.allow_lane_change = allow;
        int M;
        expect(in, "O");
        in >> M;
        view.obstacles.resize(M);
        for (auto& ob : view.obstacles) {
            int kind, follows;
            in >> kind >> ob.s0 >> ob.v0 >> ob.a0 >> ob.l0 >> ob.ldot >> ob.t_now >> ob.sh >> ob.half_w >>
                ob.hold_length >> follows >> ob.s;
            ob.kind = kind ? hae::Obstacle::Kind::Stop : hae::Obstacle::Kind::Predicted;
            ob.follows = follows;
        }
        expect(in, "R");
        int has_x, sharp, brake;
        in >> has_x >> sharp >> brake;
        std::vector<double> X;
        if (has_x) X = read_vec(in, 6 * (N + 1));

        const auto ta = std::chrono::steady_clock::now();
        const hae::FastSolveResult r = planners.at(id).solver->fast_solve(view, x6, t0, mode, v_des, alat);
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - ta).count();
        t_cpp.push_back(ns);
        t_py.push_back(static_cast<double>(py_ns));
        t_cpp_mode[mode].push_back(ns);
        t_py_mode[mode].push_back(static_cast<double>(py_ns));
        ++n;
        ++per_mode[mode];
        const bool presence = r.X.has_value() == static_cast<bool>(has_x);
        same_presence += presence;
        same_flags += r.sharp == static_cast<bool>(sharp) && r.brake == static_cast<bool>(brake);
        double d = 0;
        if (presence && has_x) {
            for (size_t k = 0; k < X.size(); ++k) d = std::max(d, std::fabs((*r.X)[k] - X[k]));
            diffs.push_back(d);
        }
        const bool ok = presence && d <= 1e-6 && r.sharp == static_cast<bool>(sharp);
        close += ok;
        per_mode_same[mode] += ok;
        if (!ok && shown++ < 5)
            std::cerr << "call " << n << " (planner " << id << ", mode " << mode << "): Python plan " << has_x
                      << ", C++ " << r.X.has_value() << ", max diff " << d << "\n";
    }
    std::printf("planners %zu, fast solves %lld: same plan / no plan %lld, same AEB and brake flags %lld, "
                "agree within 1e-6 %lld (%.3f %%)\n",
                planners.size(), n, same_presence, same_flags, close, 100.0 * close / n);
    for (auto& [mode, cnt] : per_mode)
        std::printf("  mode %d: %lld calls, %lld agree; C++ p50 %.1f us p99 %.1f us max %.1f us | Python p50 %.1f us "
                    "p99 %.1f us max %.1f us\n",
                    mode, cnt, per_mode_same[mode], pct(t_cpp_mode[mode], .5) / 1e3, pct(t_cpp_mode[mode], .99) / 1e3,
                    pct(t_cpp_mode[mode], 1.) / 1e3, pct(t_py_mode[mode], .5) / 1e3, pct(t_py_mode[mode], .99) / 1e3,
                    pct(t_py_mode[mode], 1.) / 1e3);
    std::printf("plan max abs diff (both planned): p50 %.3g, p99 %.3g, max %.3g\n", pct(diffs, .5), pct(diffs, .99),
                pct(diffs, 1.));
    double sc = 0, sp = 0;
    for (double v : t_cpp) sc += v;
    for (double v : t_py) sp += v;
    std::printf("time per fast solve: C++ p50 %.1f us p99 %.1f us max %.1f us | Python p50 %.1f us p99 %.1f us max "
                "%.1f us; total C++ %.1f ms, Python %.1f ms (%.1fx)\n",
                pct(t_cpp, .5) / 1e3, pct(t_cpp, .99) / 1e3, pct(t_cpp, 1.) / 1e3, pct(t_py, .5) / 1e3,
                pct(t_py, .99) / 1e3, pct(t_py, 1.) / 1e3, sc / 1e6, sp / 1e6, sp / sc);
    return close == n ? 0 : 1;
}
