// Python binding of the C++ HAE-async primary loop (pybind11), so that the nuPlan
// replay can run it in closed loop (sim/latency/cpp_planner.py).
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>

#include "hae/ladder.hpp"

namespace py = pybind11;

namespace {

template <class T>
T get(const py::dict& d, const char* key) {
    return d[key].cast<T>();
}

hae::CorridorConstants corridor_constants(const py::dict& d) {
    hae::CorridorConstants c;
    c.ego_half_w = get<double>(d, "ego_half_w");
    c.obs_half_w = get<double>(d, "obs_half_w");
    c.lat_buffer = get<double>(d, "lat_buffer");
    c.lon_margin = get<double>(d, "lon_margin");
    c.lon_half = get<double>(d, "lon_half");
    c.lane_width = get<double>(d, "lane_width");
    c.pred_lat_t = get<double>(d, "pred_lat_t");
    c.v_cap = get<double>(d, "v_cap");
    return c;
}

hae::QPConstants qp_constants(const py::dict& d) {
    hae::QPConstants c;
    c.solve_margin = get<double>(d, "solve_margin");
    c.rollout_tol = get<double>(d, "rollout_tol");
    c.heading_tan = get<double>(d, "heading_tan");
    c.lat_road_lo = get<double>(d, "lat_road_lo");
    c.lat_road_hi = get<double>(d, "lat_road_hi");
    c.entry_lat_scale = get<double>(d, "entry_lat_scale");
    c.wheelbase = get<double>(d, "wheelbase");
    c.steer_max = get<double>(d, "steer_max");
    c.steer_rate_max = get<double>(d, "steer_rate_max");
    c.steer_v_floor = get<double>(d, "steer_v_floor");
    c.a_budget = get<double>(d, "a_budget");
    c.aeb_release_request = get<double>(d, "aeb_release_request");
    c.aeb_first_jerk_min = get<double>(d, "aeb_first_jerk_min");
    return c;
}

hae::QPConfig qp_config(const py::dict& d) {
    hae::QPConfig c;
    c.N = get<int>(d, "N");
    c.dt = get<double>(d, "dt");
    c.k_hard = get<int>(d, "k_hard");
    c.v_max = get<double>(d, "v_max");
    c.a_max = get<double>(d, "a_max");
    c.j_max = get<double>(d, "j_max");
    c.jl_max = get<double>(d, "jl_max");
    c.w_v = get<double>(d, "w_v");
    c.w_l = get<double>(d, "w_l");
    c.w_j = get<double>(d, "w_j");
    c.w_slack = get<double>(d, "w_slack");
    c.max_iter = get<int>(d, "max_iter");
    if (!d["ref_rise"].is_none()) c.ref_rise = get<double>(d, "ref_rise");
    if (d.contains("clarabel_only")) c.clarabel_only = get<bool>(d, "clarabel_only");
    return c;
}

hae::HAEParams hae_params(const py::dict& d) {
    hae::HAEParams p;
    p.l1_lambda = get<double>(d, "l1_lambda");
    p.l1_vref = get<double>(d, "l1_vref");
    p.sharp_aeb = get<bool>(d, "sharp_aeb");
    return p;
}

hae::LoopParams loop_params(const py::dict& d) {
    hae::LoopParams p;
    p.stall_v = get<double>(d, "stall_v");
    p.clear_range = get<double>(d, "clear_range");
    p.clear_lat = get<double>(d, "clear_lat");
    p.l2_ratio = get<double>(d, "l2_ratio");
    p.clear_cycles = get<int>(d, "clear_cycles");
    p.clear_cycles_l3 = get<int>(d, "clear_cycles_l3");
    p.l4_relaunch = get<int>(d, "l4_relaunch");
    p.cooldown = get<int>(d, "cooldown");
    p.escape_ms = get<double>(d, "escape_ms");
    p.centripetal_max = get<double>(d, "centripetal_max");
    if (d.contains("cycle_iters")) p.cycle_iters = get<long long>(d, "cycle_iters");
    return p;
}

hae::LadderParams ladder_params(const py::dict& d) {
    hae::LadderParams p;
    p.stall_ds = get<double>(d, "stall_ds");
    p.stall_v = get<double>(d, "stall_v");
    p.clear_range = get<double>(d, "clear_range");
    p.clear_lat = get<double>(d, "clear_lat");
    p.stall_count = get<int>(d, "stall_count");
    p.l2_ratio = get<double>(d, "l2_ratio");
    p.l2_gain = get<double>(d, "l2_gain");
    p.max_escape_level = get<int>(d, "max_escape_level");
    p.centripetal_max = get<double>(d, "centripetal_max");
    return p;
}

std::vector<hae::Obstacle> obstacles_of(const std::vector<std::vector<double>>& obstacles) {
    std::vector<hae::Obstacle> out(obstacles.size());
    for (size_t i = 0; i < obstacles.size(); ++i) {
        const auto& o = obstacles[i];
        if (o.size() != 12) throw std::invalid_argument("obstacle tuples have 12 fields");
        hae::Obstacle& ob = out[i];
        ob.kind = o[0] != 0.0 ? hae::Obstacle::Kind::Stop : hae::Obstacle::Kind::Predicted;
        ob.s0 = o[1], ob.v0 = o[2], ob.a0 = o[3], ob.l0 = o[4], ob.ldot = o[5], ob.t_now = o[6];
        ob.sh = o[7], ob.half_w = o[8], ob.hold_length = o[9], ob.follows = o[10] != 0.0, ob.s = o[11];
    }
    return out;
}

py::array_t<double> rows_array(const hae::Rows& rows) {
    py::array_t<double> a({static_cast<py::ssize_t>(rows.size()), static_cast<py::ssize_t>(3)});
    auto m = a.mutable_unchecked<2>();
    for (size_t k = 0; k < rows.size(); ++k)
        for (int j = 0; j < 3; ++j) m(k, j) = rows[k][j];
    return a;
}

}  // namespace

PYBIND11_MODULE(hae_cpp, m) {
    m.doc() = "C++ HAE-async primary loop";
#ifdef HAE_HAVE_CLARABEL
    m.attr("has_clarabel") = true;   // the exact backstop is built in
#else
    m.attr("has_clarabel") = false;
#endif
    py::class_<hae::AsyncPrimaryLoop>(m, "AsyncPrimaryLoop")
        .def(py::init([](const py::dict& qp_cfg, const py::dict& qc, const py::dict& cc, const py::dict& hp,
                         const py::dict& lp, double v_des, std::vector<double> ref_s, std::vector<double> kappa,
                         const py::dict& comfort_qp, double nominal_amin) {
                 std::optional<hae::QPConfig> comfort;
                 if (py::len(comfort_qp)) comfort = qp_config(comfort_qp);
                 return new hae::AsyncPrimaryLoop(qp_config(qp_cfg), qp_constants(qc), corridor_constants(cc),
                                                  hae_params(hp), loop_params(lp), v_des, std::move(ref_s),
                                                  std::move(kappa), comfort, nominal_amin);
             }),
             py::arg("qp_config"), py::arg("qp_constants"), py::arg("corridor_constants"), py::arg("hae_params"),
             py::arg("loop_params"), py::arg("v_des"), py::arg("ref_s"), py::arg("kappa"),
             py::arg("comfort_qp") = py::dict(), py::arg("nominal_amin") = -5.0)
        // obstacles: (kind, s0, v0, a0, l0, ldot, t_now, sh, half_w, hold_length, follows, s) per obstacle,
        // kind 0 predicted, 1 stop line. Returns (lon, lat, status, escape_level, hold_brake, launched,
        // cycle_ns, oracle_ns): cycle_ns is the loop's own time, oracle_ns the time spent in the callback.
        .def("plan",
             [](hae::AsyncPrimaryLoop& loop, const std::vector<std::vector<double>>& obstacles, bool allow_lc,
                double desired_speed, std::array<double, 3> X_lon, std::array<double, 3> X_lat, double t,
                const std::function<int()>& oracle_level, double ego_extra, std::vector<double> target_offsets,
                double accel_cap) {
                 hae::LoopInput in;
                 in.ego_extra = ego_extra;
                 in.target_offsets = std::move(target_offsets);
                 if (std::isfinite(accel_cap)) in.accel_cap = accel_cap;
                 in.view.allow_lane_change = allow_lc;
                 in.desired_speed = desired_speed;
                 in.X_lon = X_lon;
                 in.X_lat = X_lat;
                 in.t = t;
                 in.view.obstacles = obstacles_of(obstacles);
                 const long long iters0 = loop.iterations();
                 double oracle_ns = 0;
                 auto timed_oracle = [&]() {
                     const auto t0 = std::chrono::steady_clock::now();
                     const int level = oracle_level();
                     oracle_ns += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                     return level;
                 };
                 const auto t0 = std::chrono::steady_clock::now();
                 const hae::LoopOutput out = loop.plan(in, timed_oracle);
                 const double total =
                     std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                 return py::make_tuple(rows_array(out.lon), rows_array(out.lat), out.status, out.escape_level,
                                       out.hold_brake, out.launched, total - oracle_ns, oracle_ns,
                                       loop.iterations() - iters0);
             },
             py::arg("obstacles"), py::arg("allow_lane_change"), py::arg("desired_speed"), py::arg("X_lon"), py::arg("X_lat"),
             py::arg("t"), py::arg("oracle_level"), py::arg("ego_extra") = 0.0,
             py::arg("target_offsets") = std::vector<double>(), py::arg("accel_cap") = std::numeric_limits<double>::quiet_NaN());
    // the escape ladder (CoupledSingleStageHAE.plan up to its level); plan() resets the
    // stall watchdog first, as CoupledAsyncHAE does before each launch, and returns
    // (escape_level, status)
    py::class_<hae::EscapeLadder>(m, "EscapeLadder")
        .def(py::init([](const py::dict& qp_cfg, const py::dict& qc, const py::dict& cc, const py::dict& hp,
                         const py::dict& lp, double v_des, std::vector<double> ref_s, std::vector<double> kappa) {
                 return new hae::EscapeLadder(qp_config(qp_cfg), qp_constants(qc), corridor_constants(cc),
                                              hae_params(hp), ladder_params(lp), v_des, std::move(ref_s),
                                              std::move(kappa));
             }))
        .def("plan", [](hae::EscapeLadder& ladder, const std::vector<std::vector<double>>& obstacles, bool allow_lc,
                        double desired_speed, std::array<double, 3> X_lon, std::array<double, 3> X_lat, double t) {
            hae::PlanningView view;
            view.allow_lane_change = allow_lc;
            view.obstacles = obstacles_of(obstacles);
            ladder.reset_watchdog();
            const hae::LadderResult r = ladder.plan(view, desired_speed, X_lon.data(), X_lat.data(), t);
            return py::make_tuple(r.escape_level, r.status);
        });
}
