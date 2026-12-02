// Corridor parity and timing: reads the cases written by dump_corridor_cases.py,
// rebuilds every corridor in C++, compares it with Python's output and times it.
//
//   corridor_parity <cases.txt> [repeats]
//
// Exit status 0 only if every case matches bit for bit.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "hae/corridor.hpp"

namespace {

struct Case {
    hae::CorridorRequest req;
    std::vector<hae::Obstacle> obstacles;
    std::vector<double> lb, ub, hard;
    bool has_hard = false;
    double gap = 0;
    long long python_ns = 0;
};

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "parse error: " << msg << "\n";
    std::exit(2);
}

void expect(std::istream& in, const char* tag) {
    std::string t;
    if (!(in >> t) || t != tag) fail(std::string("expected ") + tag + ", got " + t);
}

std::vector<double> read_vec(std::istream& in, int n) {
    std::vector<double> v(n);
    for (auto& x : v)
        if (!(in >> x)) fail("vector");
    return v;
}

bool same(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0 || (a == b); }

double max_diff(const std::vector<double>& a, const std::vector<double>& b, int* n_diff) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (!same(a[i], b[i])) {
            ++*n_diff;
            d = std::max(d, std::fabs(a[i] - b[i]));
        }
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: corridor_parity <cases.txt> [repeats]\n";
        return 2;
    }
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 20;
    std::ifstream in(argv[1]);
    if (!in) fail("cannot open cases");
    hae::CorridorConstants c;
    int N;
    double dt;
    expect(in, "K");
    in >> c.ego_half_w >> c.obs_half_w >> c.lat_buffer >> c.lon_margin >> c.lon_half >> c.lane_width >>
        c.pred_lat_t >> c.v_cap >> N >> dt;

    std::vector<Case> cases;
    std::string tag;
    while (in >> tag) {
        if (tag != "C") fail("expected C, got " + tag);
        Case k;
        auto& r = k.req;
        r.N = N;
        r.dt = dt;
        int merge, swept, has_rear, has_path, has_ego_l;
        double rear_l, ego_l;
        in >> r.ego_s >> r.t0 >> r.l_target >> r.current_lane >> merge >> r.big >> swept >> has_rear >> rear_l >>
            has_path >> has_ego_l >> ego_l >> k.python_ns;
        r.swept = swept;
        if (merge >= 0) r.merge_step = merge;
        if (has_ego_l) r.ego_l = ego_l;
        if (has_rear) {
            r.rear_l = rear_l;
            expect(in, "R");
            r.rear_reach = read_vec(in, N);
        }
        if (has_path) {
            expect(in, "P");
            r.ego_l_path = read_vec(in, N);
        }
        int M;
        expect(in, "O");
        in >> M;
        k.obstacles.resize(M);
        for (auto& ob : k.obstacles) {
            int kind, follows;
            in >> kind >> ob.s0 >> ob.v0 >> ob.a0 >> ob.l0 >> ob.ldot >> ob.t_now >> ob.sh >> ob.half_w >>
                ob.hold_length >> follows >> ob.s;
            ob.kind = kind ? hae::Obstacle::Kind::Stop : hae::Obstacle::Kind::Predicted;
            ob.follows = follows;
        }
        expect(in, "LB");
        k.lb = read_vec(in, N);
        expect(in, "UB");
        k.ub = read_vec(in, N);
        expect(in, "H");
        int hh;
        in >> hh;
        k.has_hard = hh;
        if (hh) k.hard = read_vec(in, N);
        expect(in, "G");
        in >> k.gap;
        cases.push_back(std::move(k));
    }

    // parity
    int mismatched_cases = 0, n_diff = 0;
    double worst = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& k = cases[i];
        const hae::Corridor h = hae::build_corridor(k.obstacles, k.req, c);
        int d = 0;
        worst = std::max(worst, max_diff(h.s_lb, k.lb, &d));
        worst = std::max(worst, max_diff(h.s_ub, k.ub, &d));
        if (h.s_lb_hard.has_value() != k.has_hard)
            ++d;
        else if (k.has_hard)
            worst = std::max(worst, max_diff(*h.s_lb_hard, k.hard, &d));
        if (!same(h.forward_gap0, k.gap)) {
            ++d;
            worst = std::max(worst, std::fabs(h.forward_gap0 - k.gap));
        }
        if (d) {
            if (mismatched_cases < 5) std::cerr << "case " << i << ": " << d << " values differ\n";
            ++mismatched_cases;
            n_diff += d;
        }
    }

    // timing: each case repeated, median of the per-case means
    std::vector<double> per_case_ns(cases.size());
    double sink = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < repeats; ++rep) {
            const hae::Corridor h = hae::build_corridor(cases[i].obstacles, cases[i].req, c);
            sink += h.s_ub[0];
        }
        const auto t1 = std::chrono::steady_clock::now();
        per_case_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / repeats;
    }
    std::vector<double> py(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) py[i] = static_cast<double>(cases[i].python_ns);
    auto pct = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        return v[static_cast<size_t>(q * (v.size() - 1))];
    };
    double sum_cpp = 0, sum_py = 0, sum_obs = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        sum_cpp += per_case_ns[i];
        sum_py += py[i];
        sum_obs += cases[i].obstacles.size();
    }
    std::printf("cases %zu (mean %.1f obstacles), mismatched cases %d, differing values %d, max abs diff %.3g\n",
                cases.size(), sum_obs / cases.size(), mismatched_cases, n_diff, worst);
    std::printf("C++    per call: p50 %.2f us, p99 %.2f us, max %.2f us, total %.1f ms\n", pct(per_case_ns, .5) / 1e3,
                pct(per_case_ns, .99) / 1e3, pct(per_case_ns, 1.) / 1e3, sum_cpp / 1e6);
    std::printf("Python per call: p50 %.2f us, p99 %.2f us, max %.2f us, total %.1f ms\n", pct(py, .5) / 1e3,
                pct(py, .99) / 1e3, pct(py, 1.) / 1e3, sum_py / 1e6);
    std::printf("speed-up (total) %.0fx%s\n", sum_py / sum_cpp, sink == 0.123 ? " " : "");
    return mismatched_cases == 0 ? 0 : 1;
}
