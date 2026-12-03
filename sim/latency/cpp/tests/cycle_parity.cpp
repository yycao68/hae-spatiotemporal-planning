// End-to-end HAE-async primary loop: replays the cycles written by
// dump_cycle_cases.py through AsyncPrimaryLoop (a fresh loop per window, the
// off-loop ladder's recorded level supplied at each launch) and compares every
// cycle's output with Python's, then times the C++ cycle against Python's
// primary-loop latency.
//
//   cycle_parity <cases.txt>
//
// Exit status 0 if every cycle has the same status, level, hold flag, number of
// rows and a trajectory within 1e-6.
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
        std::cerr << "usage: cycle_parity <cases.txt> [--ladder]\n";
        return 2;
    }
    // --ladder: the escape level comes from the C++ ladder (EscapeLadder) instead of
    // the recorded Python one; every launch is checked against the recorded level
    const bool use_ladder = argc > 2 && (std::string(argv[2]) == "--ladder" || std::string(argv[2]) == "--ladder-clarabel");
    // --ladder-clarabel (experiment): the C++ ladder's QP on Clarabel instead of OSQP;
    // the launched levels are compared with Python's, the cycles after a different
    // level are expected to differ
    const bool ladder_clarabel = argc > 2 && std::string(argv[2]) == "--ladder-clarabel";
    std::unique_ptr<hae::EscapeLadder> ladder;
    long long ladder_calls = 0, ladder_same = 0;
    std::vector<double> ladder_ns;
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
    hae::LoopParams lp;
    expect(in, "KL");
    in >> lp.stall_v >> lp.clear_range >> lp.clear_lat >> lp.l2_ratio >> lp.clear_cycles >> lp.clear_cycles_l3 >>
        lp.l4_relaunch >> lp.cooldown >> lp.escape_ms >> lp.centripetal_max >> lp.cycle_iters;
    if (lp.cycle_iters > 0) std::printf("per-cycle OSQP iteration budget %lld\n", lp.cycle_iters);

    std::unique_ptr<hae::AsyncPrimaryLoop> loop;
    long long windows = 0, n = 0, agree = 0, same_status = 0, launch_mismatch = 0, bad_windows = 0;
    bool window_bad = false;
    std::map<std::string, long long> status_count;
    std::vector<double> diffs, t_cpp, t_py;
    std::map<std::string, std::vector<double>> t_cpp_status, t_py_status;
    std::vector<double> solves_per_cycle, iters_per_cycle, ns_osqp_cycles, ns_cycles;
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
            hp.sharp_aeb = sharp;
            expect(in, "RS");
            std::vector<double> ref_s = read_vec(in, nref);
            expect(in, "KA");
            std::vector<double> kappa = read_vec(in, nref);
            loop.reset(new hae::AsyncPrimaryLoop(cfg, qc, cc, hp, lp, v_des, ref_s, kappa));
            if (use_ladder) {
                hae::QPConfig lcfg = cfg;
                lcfg.max_iter = 6000;              // the ladder's QP: the synchronous planner's cap
                lcfg.clarabel_only = ladder_clarabel;
                hae::LadderParams ld;              // the class defaults; the shared ones from KL
                ld.stall_v = lp.stall_v, ld.clear_range = lp.clear_range, ld.clear_lat = lp.clear_lat;
                ld.l2_ratio = lp.l2_ratio, ld.centripetal_max = lp.centripetal_max;
                ladder.reset(new hae::EscapeLadder(lcfg, qc, cc, hp, ld, v_des, ref_s, kappa));
            }
            bad_windows += window_bad;
            window_bad = false;
            ++windows;
            continue;
        }
        if (tag != "Y") fail("expected Y, got " + tag);
        hae::LoopInput li;
        int allow, n_launch, level = 4;
        long long py_ns;
        in >> li.t >> li.X_lon[0] >> li.X_lon[1] >> li.X_lon[2] >> li.X_lat[0] >> li.X_lat[1] >> li.X_lat[2] >> allow >>
            li.desired_speed >> py_ns >> n_launch;
        if (n_launch) in >> level;
        li.view.allow_lane_change = allow;
        int M;
        expect(in, "O");
        in >> M;
        li.view.obstacles.resize(M);
        for (auto& ob : li.view.obstacles) {
            int kind, follows;
            in >> kind >> ob.s0 >> ob.v0 >> ob.a0 >> ob.l0 >> ob.ldot >> ob.t_now >> ob.sh >> ob.half_w >>
                ob.hold_length >> follows >> ob.s;
            ob.kind = kind ? hae::Obstacle::Kind::Stop : hae::Obstacle::Kind::Predicted;
            ob.follows = follows;
        }
        expect(in, "Z");
        int rows, lvl, hold;
        std::string status;
        in >> rows >> status >> lvl >> hold;
        const std::vector<double> lon = read_vec(in, 3 * rows), lat = read_vec(in, 3 * rows);

        bool asked = false;
        const long long s0 = loop->qp().solves(), i0 = loop->qp().iterations();
        const auto ta = std::chrono::steady_clock::now();
        const hae::LoopOutput o = loop->plan(li, [&]() {
            asked = true;
            if (!use_ladder) return level;
            ladder->reset_watchdog();
            const auto tl = std::chrono::steady_clock::now();
            const hae::LadderResult lr = ladder->plan(li.view, li.desired_speed, li.X_lon.data(), li.X_lat.data(), li.t);
            ladder_ns.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - tl).count());
            ++ladder_calls;
            ladder_same += n_launch && lr.escape_level == level;
            return lr.escape_level;
        });
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - ta).count();
        if (use_ladder && asked) ns -= ladder_ns.back();   // the primary loop's own time
        solves_per_cycle.push_back(static_cast<double>(loop->qp().solves() - s0));
        iters_per_cycle.push_back(static_cast<double>(loop->qp().iterations() - i0));
        ns_cycles.push_back(ns);
        ++n;
        ++status_count[status];
        t_cpp.push_back(ns);
        t_py.push_back(static_cast<double>(py_ns));
        t_cpp_status[status].push_back(ns);
        t_py_status[status].push_back(static_cast<double>(py_ns));
        launch_mismatch += asked != static_cast<bool>(n_launch);
        double d = INFINITY;
        if (static_cast<int>(o.lon.size()) == rows) {
            d = 0;
            for (int k = 0; k < rows; ++k)
                for (int j = 0; j < 3; ++j) {
                    d = std::max(d, std::fabs(o.lon[k][j] - lon[3 * k + j]));
                    d = std::max(d, std::fabs(o.lat[k][j] - lat[3 * k + j]));
                }
            diffs.push_back(d);
        }
        same_status += o.status == status;
        const bool ok = o.status == status && o.escape_level == lvl && o.hold_brake == static_cast<bool>(hold) &&
                        d <= 1e-6 && asked == static_cast<bool>(n_launch);
        agree += ok;
        if (!ok) {
            window_bad = true;
            if (shown++ < 8)
                std::cerr << "window " << windows << " cycle t=" << li.t << ": Python " << status << " L" << lvl
                          << " hold " << hold << " rows " << rows << " launch " << n_launch << " | C++ " << o.status
                          << " L" << o.escape_level << " hold " << o.hold_brake << " rows " << o.lon.size()
                          << " launch " << asked << " | max diff " << d << "\n";
        }
    }
    bad_windows += window_bad;
    std::printf("windows %lld, cycles %lld: agree %lld (%.3f %%); same status %lld; launch mismatches %lld; windows "
                "with any difference %lld\n",
                windows, n, agree, 100.0 * agree / n, same_status, launch_mismatch, bad_windows);
    std::printf("trajectory max abs diff (same row count): p50 %.3g, p99 %.3g, max %.3g\n", pct(diffs, .5),
                pct(diffs, .99), pct(diffs, 1.));
    for (auto& [st, cnt] : status_count)
        std::printf("  %-16s %6lld cycles: C++ p50 %8.1f us p99 %8.1f us max %8.1f us | Python p50 %8.1f us p99 %8.1f "
                    "us max %8.1f us\n",
                    st.c_str(), cnt, pct(t_cpp_status[st], .5) / 1e3, pct(t_cpp_status[st], .99) / 1e3,
                    pct(t_cpp_status[st], 1.) / 1e3, pct(t_py_status[st], .5) / 1e3, pct(t_py_status[st], .99) / 1e3,
                    pct(t_py_status[st], 1.) / 1e3);
    // cycle time against OSQP iterations: least-squares time = a + b * iterations
    {
        double mx = 0, my = 0;
        const size_t m = iters_per_cycle.size();
        for (size_t i = 0; i < m; ++i) mx += iters_per_cycle[i], my += ns_cycles[i];
        mx /= m, my /= m;
        double sxy = 0, sxx = 0;
        for (size_t i = 0; i < m; ++i)
            sxy += (iters_per_cycle[i] - mx) * (ns_cycles[i] - my), sxx += (iters_per_cycle[i] - mx) * (iters_per_cycle[i] - mx);
        const double b = sxy / sxx, a = my - b * mx;
        double worst_rest = 0;   // largest cycle time not explained by its iterations
        for (size_t i = 0; i < m; ++i) worst_rest = std::max(worst_rest, ns_cycles[i] - b * iters_per_cycle[i]);
        std::printf("QP solves per cycle: p50 %.0f p99 %.0f max %.0f; OSQP iterations per cycle: p50 %.0f p99 %.0f max "
                    "%.0f\n",
                    pct(solves_per_cycle, .5), pct(solves_per_cycle, .99), pct(solves_per_cycle, 1.),
                    pct(iters_per_cycle, .5), pct(iters_per_cycle, .99), pct(iters_per_cycle, 1.));
        std::printf("cycle time ~ %.1f us + %.2f us per OSQP iteration (least squares); largest time beyond the "
                    "iteration term %.2f ms\n",
                    a / 1e3, b / 1e3, worst_rest / 1e6);
    }
    if (use_ladder)
    {
        long long over100 = 0;
        for (double v : ladder_ns) over100 += v > 100e6;
        std::printf("C++ ladder%s: %lld launches, same level as Python %lld; time p50 %.2f ms p99 %.2f ms max %.2f ms; "
                    "above 100 ms %lld\n",
                    ladder_clarabel ? " (Clarabel)" : "", ladder_calls, ladder_same, pct(ladder_ns, .5) / 1e6,
                    pct(ladder_ns, .99) / 1e6, pct(ladder_ns, 1.) / 1e6, over100);
    }
    double sc = 0, sp = 0;
    for (double v : t_cpp) sc += v;
    for (double v : t_py) sp += v;
    std::printf("primary-loop cycle: C++ p50 %.2f ms p95 %.2f ms p99 %.2f ms max %.2f ms | Python p50 %.2f ms p95 %.2f "
                "ms p99 %.2f ms max %.2f ms; total C++ %.0f ms, Python %.0f ms (%.1fx)\n",
                pct(t_cpp, .5) / 1e6, pct(t_cpp, .95) / 1e6, pct(t_cpp, .99) / 1e6, pct(t_cpp, 1.) / 1e6,
                pct(t_py, .5) / 1e6, pct(t_py, .95) / 1e6, pct(t_py, .99) / 1e6, pct(t_py, 1.) / 1e6, sc / 1e6,
                sp / 1e6, sp / sc);
    return agree == n || ladder_clarabel ? 0 : 1;
}
