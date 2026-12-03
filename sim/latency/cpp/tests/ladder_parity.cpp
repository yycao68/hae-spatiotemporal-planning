// Escape-ladder parity and timing: replays the ladder calls written by
// dump_ladder_cases.py through EscapeLadder (one ladder per window, its watchdog
// reset before each call as CoupledAsyncHAE does) and compares level, status and
// plan with Python's.
//
//   ladder_parity <cases.txt>
//
// Exit status 0 if every call has the same escape level.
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

#include "hae/ladder.hpp"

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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: ladder_parity <cases.txt> [--clarabel]\n";
        return 2;
    }
    // --clarabel (experiment): the ladder's QP solves on Clarabel instead of OSQP
    const bool clarabel = argc > 2 && std::string(argv[2]) == "--clarabel";
    if (clarabel) std::printf("experiment: the ladder's QP on Clarabel instead of OSQP\n");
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
    hae::LadderParams lp;
    expect(in, "KD");
    in >> lp.stall_ds >> lp.stall_v >> lp.clear_range >> lp.clear_lat >> lp.stall_count >> lp.l2_ratio >> lp.l2_gain >>
        lp.max_escape_level >> lp.centripetal_max;

    std::unique_ptr<hae::EscapeLadder> ladder;
    long long n = 0, same_level = 0, same_status = 0, same_plan = 0, windows = 0;
    std::map<int, long long> level_count;
    std::map<std::string, long long> confusion;
    std::vector<double> diffs, t_cpp, t_py;
    int shown = 0;
    std::string tag;
    while (in >> tag) {
        if (tag == "W") {
            hae::QPConfig cfg;
            hae::HAEParams hp;
            int has_rise, sharp, nref;
            double rise, v_des;
            in >> cfg.k_hard >> cfg.v_max >> cfg.a_max >> cfg.j_max >> cfg.jl_max >> cfg.w_v >> cfg.w_l >> cfg.w_j >>
                cfg.w_slack >> cfg.max_iter >> has_rise >> rise >> hp.l1_lambda >> hp.l1_vref >> sharp >> v_des >> nref;
            cfg.N = N;
            cfg.dt = dt;
            if (has_rise) cfg.ref_rise = rise;
            cfg.clarabel_only = clarabel;
            hp.sharp_aeb = sharp;
            expect(in, "RS");
            std::vector<double> ref_s = read_vec(in, nref);
            expect(in, "KA");
            std::vector<double> kappa = read_vec(in, nref);
            ladder.reset(new hae::EscapeLadder(cfg, qc, cc, hp, lp, v_des, ref_s, kappa));
            ++windows;
            continue;
        }
        if (tag != "Y") fail("expected Y, got " + tag);
        double t, X_lon[3], X_lat[3], desired;
        int allow;
        long long py_ns;
        in >> t >> X_lon[0] >> X_lon[1] >> X_lon[2] >> X_lat[0] >> X_lat[1] >> X_lat[2] >> allow >> desired >> py_ns;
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
        expect(in, "Z");
        int level, rows;
        std::string status;
        in >> level >> status >> rows;
        const std::vector<double> lon = read_vec(in, 3 * rows), lat = read_vec(in, 3 * rows);

        ladder->reset_watchdog();
        const auto ta = std::chrono::steady_clock::now();
        const hae::LadderResult r = ladder->plan(view, desired, X_lon, X_lat, t);
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - ta).count();
        t_cpp.push_back(ns);
        t_py.push_back(static_cast<double>(py_ns));
        ++n;
        ++level_count[level];
        same_level += r.escape_level == level;
        same_status += r.status == status;
        ++confusion["L" + std::to_string(level) + "->L" + std::to_string(r.escape_level)];
        double d = INFINITY;
        if (r.X && status != "shared_budget_brake") {
            const int K = N + 1;
            d = 0;
            for (int k = 0; k < rows; ++k)
                for (int j = 0; j < 3; ++j) {
                    d = std::max(d, std::fabs((*r.X)[j * K + k + 1] - lon[3 * k + j]));
                    d = std::max(d, std::fabs((*r.X)[(3 + j) * K + k + 1] - lat[3 * k + j]));
                }
            diffs.push_back(d);
        }
        same_plan += (!r.X && status == "shared_budget_brake") || d <= 1e-6;
        if ((r.escape_level != level || r.status != status) && shown++ < 8)
            std::cerr << "window " << windows << " t=" << t << ": Python L" << level << " " << status << " | C++ L"
                      << r.escape_level << " " << r.status << "\n";
    }
    std::printf("windows %lld, ladder calls %lld: same level %lld (%.2f %%), same status %lld, plan within 1e-6 %lld\n",
                windows, n, same_level, 100.0 * same_level / n, same_status, same_plan);
    std::printf("levels (Python -> C++):");
    for (auto& [k, c] : confusion) std::printf(" %s %lld", k.c_str(), c);
    std::printf("\nplan max abs diff (both planned): p50 %.3g, p99 %.3g, max %.3g\n", pct(diffs, .5), pct(diffs, .99),
                pct(diffs, 1.));
    double sc = 0, sp = 0;
    for (double v : t_cpp) sc += v;
    for (double v : t_py) sp += v;
    std::printf("time per ladder call: C++ p50 %.2f ms p99 %.2f ms max %.2f ms | Python p50 %.2f ms p99 %.2f ms max "
                "%.2f ms; total C++ %.0f ms, Python %.0f ms (%.1fx)\n",
                pct(t_cpp, .5) / 1e6, pct(t_cpp, .99) / 1e6, pct(t_cpp, 1.) / 1e6, pct(t_py, .5) / 1e6,
                pct(t_py, .99) / 1e6, pct(t_py, 1.) / 1e6, sc / 1e6, sp / 1e6, sp / sc);
    long long over100 = 0, over200 = 0, py100 = 0;
    for (double v : t_cpp) over100 += v > 100e6, over200 += v > 200e6;
    for (double v : t_py) py100 += v > 100e6;
    std::printf("ladder calls above 100 ms: C++ %lld (%.1f %%), above 200 ms %lld; Python above 100 ms %lld\n", over100,
                100.0 * over100 / n, over200, py100);
    return same_level == n || clarabel ? 0 : 1;
}
