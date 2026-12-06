// Time-aware corridor construction: a C++ port of scenarios.build_homotopy and
// of the obstacle predictions the nuPlan replay gives the planners
// (nuplan_replay.Predicted, nuplan_replay.HeldStop).
//
// The port keeps Python's order of floating-point operations so that, on the
// same inputs, it returns the same doubles (checked by tests/corridor_parity.cpp
// on corridor calls dumped from the planners).
#pragma once

#include <optional>
#include <vector>

namespace hae {

// Geometry and margin constants. In Python these are module globals that the
// nuPlan harness sets at start-up (scenarios.EGO_HALF_W, LAT_BUFFER, LON_MARGIN).
struct CorridorConstants {
    double ego_half_w = 1.0;     // scenarios.EGO_HALF_W
    double obs_half_w = 1.0;     // scenarios.OBS_HALF_W (obstacles without half_w)
    double lat_buffer = 0.5;     // scenarios.LAT_BUFFER
    double lon_margin = 6.5;     // scenarios.LON_MARGIN (centre distance)
    double ego_extra = 0.0;      // scenarios.EGO_EXTRA: extra ego half-width of the lane-membership tests (heading_extent)
    double lon_half = 4.5;       // common.LON_HALF (obstacles without hold_length)
    double lane_width = 3.5;     // common.LANE_WIDTH: lanes at 0 and -lane_width
    double pred_lat_t = 1.0;     // nuplan_replay.PRED_LAT_T
    double v_cap = 25.0;         // nuplan_replay.Predicted.V_CAP
};

// One obstacle as the planner sees it.
struct Obstacle {
    enum class Kind { Predicted, Stop } kind = Kind::Predicted;
    // Predicted: constant-velocity / constant-acceleration extrapolation
    double s0 = 0, v0 = 0, a0 = 0, l0 = 0, ldot = 0, t_now = 0;
    double sh = 0;               // facing-end shift (subtracted from the station)
    double half_w = 1.0;         // lateral half width
    double hold_length = 4.5;    // ego + obstacle half-lengths
    bool follows = true;         // a follower behind the ego sets a lower bound
    // Stop: a line at station s across every lane
    double s = 0;

    bool all_lanes() const { return kind == Kind::Stop; }
};

struct ObstacleState {
    double s, l, v;
};

// nuplan_replay.Predicted.state / HeldStop.state
ObstacleState obstacle_state(const Obstacle& ob, double t, const CorridorConstants& c);

struct CorridorRequest {
    double ego_s = 0, t0 = 0, l_target = 0, current_lane = 0;
    int N = 40;
    double dt = 0.2;
    double big = 1e4;
    bool swept = false;
    std::optional<int> merge_step;            // L2: only the target lane constrains from this step
    std::optional<double> rear_l;             // rear = (ego_l, reach): own-lane followers capped at reach
    std::vector<double> rear_reach;           // (N,) when rear_l is set
    std::vector<double> ego_l_path;           // (N,) planned lateral path, or empty
    std::optional<double> ego_l;              // ego lateral position at t0 (defaults to rear_l)
};

struct Corridor {
    std::vector<double> s_lb, s_ub;
    std::optional<std::vector<double>> s_lb_hard;
    double forward_gap0 = 0;
};

Corridor build_corridor(const std::vector<Obstacle>& obstacles, const CorridorRequest& req,
                        const CorridorConstants& c);

}  // namespace hae
