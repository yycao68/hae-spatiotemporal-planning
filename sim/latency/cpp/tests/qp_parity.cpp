// QP fast-path parity and timing: replays the attempts written by dump_qp_cases.py
// on C++ CoupledQP instances (per instance, in call order, so OSQP's warm starts
// follow the same sequence), and compares with Python.
//
//   qp_parity <cases.txt>
//
// OSQP's iterations amplify last-bit differences (NumPy's BLAS products, the
// wheel's compiler flags), so the comparison is by decision and tolerance, not
// bit for bit. Exit status 0 if every accept / reject decision agrees.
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

#include "hae/qp.hpp"

namespace {

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "parse error: " << msg << "\n";
    std::exit(2);
}

void expect(std::istream& in, const char* tag) {
    std::string t;
    if (!(in >> t) || t != tag) fail(std::string("expected ") + tag + ", got " + t);
}

template <class T>
std::vector<T> read_vec(std::istream& in, size_t n) {
    std::vector<T> v(n);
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
        std::cerr << "usage: qp_parity <cases.txt> [--clarabel]\n";
        return 2;
    }
    // --clarabel (experiment): every solve on Clarabel instead of OSQP; compared with
    // Python's final outcome (the fast path, or the backstop where Python used it)
    const bool clarabel_only = argc > 2 && std::string(argv[2]) == "--clarabel";
    long long cl_n = 0, cl_same = 0, cl_py_acc = 0, cl_acc = 0;
    std::vector<double> cl_ns, cl_osqp_ns, cl_diff;
    std::ifstream in(argv[1]);
    if (!in) fail("cannot open cases");
    hae::QPConstants c;
    int N;
    double dt;
    expect(in, "K");
    in >> N >> dt >> c.solve_margin >> c.rollout_tol >> c.heading_tan >> c.lat_road_lo >> c.lat_road_hi >>
        c.entry_lat_scale >> c.wheelbase >> c.steer_max >> c.steer_rate_max >> c.steer_v_floor >> c.a_budget >>
        c.aeb_release_request >> c.aeb_first_jerk_min;

    std::map<int, std::unique_ptr<hae::CoupledQP>> qps;
    std::map<int, int> cap_of;                            // QP id -> OSQP iteration cap
    std::map<int, std::vector<double>> osqp_by_cap, iter_by_cap, total_by_cap;
    std::unique_ptr<hae::CoupledQP> last_new;
    long long n = 0, same_outcome = 0, same_accept = 0, same_precheck = 0, same_osqp = 0, both_optimal = 0,
              matrix_checked = 0, matrix_ok = 0, steering_checked = 0, steering_same = 0, steering_rejected = 0;
    long long confusion[3][3] = {{0}};
    std::vector<double> xdiff, objrel, t_cpp, t_py, t_cpp_solved, t_py_solved, t_osqp, t_around;
    int shown = 0, bk_shown = 0;
    long long bk_n = 0, bk_same = 0;
    std::vector<double> bk_diff, bk_ns, bk_py_ns;
    std::string tag;
    hae::CoupledQP* latest = nullptr;
    while (in >> tag) {
        if (tag == "Q") {
            int id, has_rise;
            hae::QPConfig cfg;
            double rise;
            in >> id >> cfg.k_hard >> cfg.v_max >> cfg.a_max >> cfg.j_max >> cfg.jl_max >> cfg.w_v >> cfg.w_l >>
                cfg.w_j >> cfg.w_slack >> cfg.max_iter >> has_rise >> rise;
            cfg.N = N;
            cfg.dt = dt;
            if (has_rise) cfg.ref_rise = rise;
            cfg.clarabel_only = clarabel_only;
            qps[id].reset(new hae::CoupledQP(cfg, c));
            cap_of[id] = cfg.max_iter;
            latest = qps[id].get();
        } else if (tag == "A") {
            long long m, nn, nnz;
            in >> m >> nn >> nnz;
            expect(in, "AP");
            const auto p = read_vec<long long>(in, nn + 1);
            expect(in, "AI");
            const auto i = read_vec<long long>(in, nnz);
            expect(in, "AX");
            const auto x = read_vec<double>(in, nnz);
            ++matrix_checked;
            const bool ok = latest && latest->rows() == m && latest->cols() == nn && latest->A_p() == p &&
                            latest->A_i() == i && latest->A_x() == x;
            matrix_ok += ok;
            if (!ok) std::cerr << "constraint matrix differs from Python's\n";
        } else if (tag == "S") {
            int id, backstop, sharp, has_c, has_hard;
            long long py_ns;
            hae::SolveRequest r;
            in >> id >> backstop >> sharp >> r.first_jlat_fraction;
            for (double& v : r.x0) in >> v;
            in >> r.l_target >> r.ref_v >> r.amin >> has_c >> has_hard >> py_ns;
            r.sharp_braking = sharp;
            expect(in, "LB");
            r.s_lb = read_vec<double>(in, N);
            expect(in, "UB");
            r.s_ub = read_vec<double>(in, N);
            if (has_c) {
                expect(in, "C");
                r.c_hae = read_vec<double>(in, N);
            }
            if (has_hard) {
                expect(in, "H");
                r.s_lb_hard = read_vec<double>(in, N);
            }
            expect(in, "OF");
            r.alat_offset = read_vec<double>(in, N + 1);
            expect(in, "X");
            int outcome, prechecked;
            long long st, iters;
            double obj;
            in >> outcome >> prechecked >> st >> iters >> obj;
            std::vector<double> X;
            int steering_py = -1;
            if (outcome == 0) {
                in >> steering_py;
                X = read_vec<double>(in, 6 * (N + 1));
                // the steering check on Python's own plan: exact agreement expected
                const int K = N + 1;
                const double ls[3] = {X[0 * K], X[1 * K], X[2 * K]}, ts[3] = {X[3 * K], X[4 * K], X[5 * K]};
                const double le[3] = {X[0 * K + 1], X[1 * K + 1], X[2 * K + 1]},
                             te[3] = {X[3 * K + 1], X[4 * K + 1], X[5 * K + 1]};
                ++steering_checked;
                steering_same += hae::first_step_steering_ok(ls, ts, le, te, dt, c) == static_cast<bool>(steering_py);
                steering_rejected += !steering_py;
            }

            std::string bk_status;
            int bk_has = 0;
            std::vector<double> bkX;
            if (outcome == 2) {
                expect(in, "B");
                in >> bk_status >> bk_has;
                if (bk_has) bkX = read_vec<double>(in, 6 * (N + 1));
            }
            const auto t0 = std::chrono::steady_clock::now();
            const hae::SolveResult res = qps.at(id)->solve_once(r, backstop);
            if (clarabel_only) {
                const auto t1c = std::chrono::steady_clock::now();
                // Python's final outcome of this attempt: accepted by the fast path, or by its backstop
                const bool py_acc = outcome == 0 || (outcome == 2 && bk_has);
                if (!res.prechecked_out) {
                    ++cl_n;
                    cl_ns.push_back(res.osqp_ns);
                    cl_py_acc += py_acc;
                    const bool acc = res.status == hae::FastStatus::Optimal;
                    cl_acc += acc;
                    cl_same += acc == py_acc;
                    const std::vector<double>& ref = outcome == 0 ? X : bkX;
                    if (acc && py_acc) {
                        double d = 0;
                        for (size_t k = 0; k < ref.size(); ++k) d = std::max(d, std::fabs(res.X[k] - ref[k]));
                        cl_diff.push_back(d);
                    }
                }
                (void)t1c;
                continue;
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            t_cpp.push_back(ns);
            t_py.push_back(static_cast<double>(py_ns));
            total_by_cap[cap_of[id]].push_back(ns);
            if (!res.prechecked_out) {
                osqp_by_cap[cap_of[id]].push_back(res.osqp_ns);
                iter_by_cap[cap_of[id]].push_back(static_cast<double>(res.osqp_iter));
                t_osqp.push_back(res.osqp_ns);
                t_around.push_back(ns - res.osqp_ns);
                t_cpp_solved.push_back(ns);
                t_py_solved.push_back(static_cast<double>(py_ns));
            }
            int mine = static_cast<int>(res.status);
            if (res.exact) {
                // the C++ build ran the exact backstop: compare with Python's backstop result
                ++bk_n;
                bk_ns.push_back(ns);
                bk_py_ns.push_back(static_cast<double>(py_ns));
                const bool has = res.status == hae::FastStatus::Optimal;
                bk_same += has == static_cast<bool>(bk_has) && res.status_text == bk_status;
                if (has && bk_has) {
                    double d = 0;
                    for (size_t k = 0; k < bkX.size(); ++k) d = std::max(d, std::fabs(res.X[k] - bkX[k]));
                    bk_diff.push_back(d);
                }
                if ((has != static_cast<bool>(bk_has) || res.status_text != bk_status) && bk_shown++ < 5)
                    std::cerr << "backstop attempt " << n + 1 << ": Python " << bk_status << " plan " << bk_has
                              << " | C++ " << res.status_text << " plan " << has << "\n";
                mine = 2;   // the fast path failed as in Python
            }
            ++n;
            ++confusion[outcome][mine];
            same_outcome += mine == outcome;
            same_accept += (mine == 0) == (outcome == 0);
            same_precheck += res.prechecked_out == static_cast<bool>(prechecked);
            same_osqp += prechecked || (res.osqp_status == st && res.osqp_iter == iters);
            if (mine == 0 && outcome == 0) {
                ++both_optimal;
                double d = 0;
                for (size_t k = 0; k < X.size(); ++k) d = std::max(d, std::fabs(res.X[k] - X[k]));
                xdiff.push_back(d);
                objrel.push_back(std::fabs(res.obj_val - obj) / std::max(1.0, std::fabs(obj)));
            }
            if ((mine == 0) != (outcome == 0) && shown++ < 5)
                std::cerr << "attempt " << n << " (QP " << id << "): Python outcome " << outcome << ", C++ " << mine
                          << "; OSQP status/iter Python " << st << "/" << iters << ", C++ " << res.osqp_status << "/"
                          << res.osqp_iter << "\n";
        } else {
            fail("unknown tag " + tag);
        }
    }
    if (clarabel_only) {
        std::printf("Clarabel in place of OSQP: %lld attempts reach the solver; accepted %lld (Python %lld), same "
                    "accept/reject as Python %lld (%.2f %%)\n",
                    cl_n, cl_acc, cl_py_acc, cl_same, 100.0 * cl_same / cl_n);
        std::printf("  plan vs Python's accepted plan: p50 %.3g, p99 %.3g, max %.3g\n", pct(cl_diff, .5),
                    pct(cl_diff, .99), pct(cl_diff, 1.));
        double s = 0;
        for (double v : cl_ns) s += v;
        std::printf("  Clarabel solve: p50 %.2f ms, p99 %.2f ms, max %.2f ms, total %.0f ms\n", pct(cl_ns, .5) / 1e6,
                    pct(cl_ns, .99) / 1e6, pct(cl_ns, 1.) / 1e6, s / 1e6);
        return 0;
    }
    std::printf("QP instances %zu; constraint matrices identical to Python's: %lld of %lld\n", qps.size(), matrix_ok,
                matrix_checked);
    std::printf("attempts %lld: same accept/reject %lld (%.3f %%), same outcome %lld, same pre-check %lld, "
                "same OSQP status and iterations %lld (%.2f %%)\n",
                n, same_accept, 100.0 * same_accept / n, same_outcome, same_precheck, same_osqp,
                100.0 * same_osqp / n);
    std::printf("outcome matrix (rows Python, columns C++; optimal, infeasible_fast, needs_backstop):\n");
    for (auto& row : confusion) std::printf("   %8lld %8lld %8lld\n", row[0], row[1], row[2]);
    std::printf("both accepted %lld: plan max abs diff p50 %.3g, p99 %.3g, max %.3g; objective rel diff max %.3g\n",
                both_optimal, pct(xdiff, .5), pct(xdiff, .99), pct(xdiff, 1.), pct(objrel, 1.));
    if (bk_n)
        std::printf("exact backstop (Clarabel): %lld solves, same status and plan/no plan %lld; plan max abs diff p50 "
                    "%.3g, max %.3g; C++ attempt with backstop p50 %.1f us max %.1f us | Python (fast part only) p50 "
                    "%.1f us\n",
                    bk_n, bk_same, pct(bk_diff, .5), pct(bk_diff, 1.), pct(bk_ns, .5) / 1e3, pct(bk_ns, 1.) / 1e3,
                    pct(bk_py_ns, .5) / 1e3);
    std::printf("steering check on Python's accepted plans: same result %lld of %lld (Python rejects %lld)\n",
                steering_same, steering_checked, steering_rejected);
    std::printf("time per attempt  C++ p50 %.1f us p99 %.1f us max %.1f us | Python p50 %.1f us p99 %.1f us max %.1f us\n",
                pct(t_cpp, .5) / 1e3, pct(t_cpp, .99) / 1e3, pct(t_cpp, 1.) / 1e3, pct(t_py, .5) / 1e3,
                pct(t_py, .99) / 1e3, pct(t_py, 1.) / 1e3);
    std::printf("  attempts reaching OSQP: C++ p50 %.1f us p99 %.1f us | Python p50 %.1f us p99 %.1f us\n",
                pct(t_cpp_solved, .5) / 1e3, pct(t_cpp_solved, .99) / 1e3, pct(t_py_solved, .5) / 1e3,
                pct(t_py_solved, .99) / 1e3);
    double so = 0, sa = 0;
    for (double v : t_osqp) so += v;
    for (double v : t_around) sa += v;
    std::printf("  of which OSQP (update + solve): p50 %.1f us p99 %.1f us, total %.1f ms; C++ around it: p50 %.1f us "
                "p99 %.1f us, total %.1f ms\n",
                pct(t_osqp, .5) / 1e3, pct(t_osqp, .99) / 1e3, so / 1e6, pct(t_around, .5) / 1e3,
                pct(t_around, .99) / 1e3, sa / 1e6);
    for (auto& [cap, v] : osqp_by_cap)
        std::printf("  OSQP iteration cap %d: %zu attempts (%zu reach OSQP); C++ attempt p50 %.1f us p99 %.1f us max "
                    "%.1f us; OSQP p50 %.1f us p99 %.1f us max %.1f us; iterations p50 %.0f p99 %.0f max %.0f\n",
                    cap, total_by_cap[cap].size(), v.size(), pct(total_by_cap[cap], .5) / 1e3,
                    pct(total_by_cap[cap], .99) / 1e3, pct(total_by_cap[cap], 1.) / 1e3, pct(v, .5) / 1e3,
                    pct(v, .99) / 1e3, pct(v, 1.) / 1e3, pct(iter_by_cap[cap], .5), pct(iter_by_cap[cap], .99),
                    pct(iter_by_cap[cap], 1.));
    double sc = 0, sp = 0;
    for (double v : t_cpp) sc += v;
    for (double v : t_py) sp += v;
    std::printf("total C++ %.1f ms, Python %.1f ms (%.1fx)\n", sc / 1e6, sp / 1e6, sp / sc);
    return same_accept == n && steering_same == steering_checked && bk_same == bk_n ? 0 : 1;
}
