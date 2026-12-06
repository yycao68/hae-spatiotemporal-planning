"""Local, map-constrained reference paths around observed stationary obstacles."""

import numpy as np
import osqp
import shapely
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from nuplan.common.maps.maps_datatypes import SemanticMapLayer


LOOKAHEAD = 45.
MAX_OFFSET = 4.5
MAX_CURVATURE = .16
BODY_MARGIN = .18
OBJECT_MARGIN = .30
MAP_JOIN_TOL = 1e-6
LAST_FAIL = {}


def reference_xy(ref, stations):
    return np.column_stack([np.interp(stations, ref.s, axis) for axis in ref.P.T])


def swept_footprints(path, *, length, width, headings=None):
    steps = np.diff(path, axis=0)
    if len(steps) < 1:
        raise ValueError('A swept path needs at least two poses')
    if headings is None:
        tangents = np.gradient(path, axis=0)
        headings = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
    headings = np.unwrap(headings)
    radius = np.hypot(length, width) / 2.
    margin = BODY_MARGIN + radius * np.max(np.diff(headings) ** 2) / 8.
    forward = (length / 2. + margin) * np.column_stack([np.cos(headings), np.sin(headings)])
    left = (width / 2. + margin) * np.column_stack([-np.sin(headings), np.cos(headings)])
    corners = np.stack([path + forward + left, path + forward - left,
                        path - forward - left, path - forward + left], axis=1)
    return shapely.convex_hull(shapely.multipoints(np.concatenate([corners[:-1], corners[1:]], axis=1)))


def corridor_offsets(stations, nominal, normal, obstacles, permitted, center_area, length, width, max_offset,
                     headings=None, *, turn_room=False, slope=.4):
    grid = np.linspace(stations[0], stations[-1], int(np.ceil(stations[-1] - stations[0])) + 1)
    count = len(grid)
    spacing = grid[1] - grid[0]
    indices = np.arange(-int(max_offset * 10), int(max_offset * 10) + 1)
    offsets = .1 * indices
    origin = len(indices) // 2
    centerline = np.column_stack([np.interp(grid, stations, axis) for axis in nominal.T])
    left = np.column_stack([np.interp(grid, stations, axis) for axis in normal.T])
    left /= np.linalg.norm(left, axis=1)[:, None]
    centers = centerline[:, None] + left[:, None] * offsets[None, :, None]
    angle = np.arctan2(-left[:, 0], left[:, 1]) if headings is None else np.interp(grid, stations, headings)
    clearance = BODY_MARGIN if headings is None else BODY_MARGIN + .065
    forward = np.column_stack([np.cos(angle), np.sin(angle)]) * (length / 2. + clearance)
    across = np.column_stack([-np.sin(angle), np.cos(angle)]) * (width / 2. + clearance)
    corners = np.stack([centers + edge[:, None] for edge in (forward + across, forward - across,
                                                              -forward - across, -forward + across)], axis=2)
    bodies = shapely.polygons(corners)
    covered = shapely.covers(permitted, bodies)
    free = shapely.disjoint(obstacles, bodies)
    allowed = covered & free
    if center_area is not None:
        inside = shapely.covers(center_area, shapely.points(centers))
        allowed &= inside
    allowed[[0, -1]] &= indices == 0
    if not np.all(np.any(allowed, axis=1)):
        row = int(np.argmin(np.any(allowed, axis=1)))
        LAST_FAIL.clear()
        def runs(mask):
            idx = np.flatnonzero(mask)
            if not len(idx):
                return []
            cuts = np.flatnonzero(np.diff(idx) > 1)
            starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
            return [(round(float(offsets[a]), 1), round(float(offsets[b]), 1)) for a, b in zip(starts, ends)]
        LAST_FAIL.update(kind='row', ahead=round(float(grid[row] - grid[0]), 1), cover=runs(covered[row]), free=runs(free[row]),
                         center=runs(inside[row]) if center_area is not None else None)
        return None
    difference = offsets[:, None] - offsets[None, :]
    transition = np.where(abs(difference) <= slope * spacing, 12. * difference ** 2, np.inf)
    cost = np.where(allowed[0], 0., np.inf)
    parents = []
    for row in allowed[1:]:
        choices = cost[:, None] + transition
        parents.append(choices.argmin(axis=0))
        cost = np.where(row, choices.min(axis=0) + offsets ** 2, np.inf)
    if not np.isfinite(cost[origin]):
        LAST_FAIL.clear()
        LAST_FAIL.update(kind='dp')
        return None
    column = origin
    selected = [column]
    for parent in reversed(parents):
        column = int(parent[column])
        selected.append(column)
    selected = selected[::-1]
    lower, upper = [], []
    for row, column in zip(allowed, selected):
        low = high = column
        while low and row[low - 1]:
            low -= 1
        while high + 1 < len(row) and row[high + 1]:
            high += 1
        lower.append(offsets[low]); upper.append(offsets[high])
    if any(not lower[index] <= 0. <= upper[index] for index in (1, -2)):
        return None
    lower[1] = upper[1] = lower[-2] = upper[-2] = 0.
    first = sparse.diags([-1., 1.], [0, 1], shape=(count - 1, count)) / spacing
    second = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(count - 2, count)) / spacing ** 2
    third = sparse.diags([-1., 3., -3., 1.], [0, 1, 2, 3], shape=(count - 3, count)) / spacing ** 3
    identity = sparse.eye(count)
    hessian = identity + 10. * (first.T @ first) + 120. * (second.T @ second) + 500. * (third.T @ third)
    caps = np.r_[np.full(count - 1, slope), np.full(count - 2, MAX_CURVATURE)]
    matrices = [identity, first, second]
    floor, ceiling = np.r_[lower, -caps], np.r_[upper, caps]
    if turn_room:
        slope = sparse.diags([-.5, .5], [-1, 1], shape=(count, count)) / spacing
        arm = (length / 2. + BODY_MARGIN) * slope
        matrices.extend((identity + arm, identity - arm))
        floor, ceiling = np.r_[floor, lower, lower], np.r_[ceiling, upper, upper]
    constraints = sparse.vstack(matrices, format='csc')
    solver = osqp.OSQP()
    solver.setup(P=sparse.triu(hessian, format='csc'), q=-.1 * offsets[selected], A=constraints,
                 l=floor, u=ceiling, eps_abs=1e-5, eps_rel=1e-5, max_iter=5000, verbose=False)
    solution = solver.solve()
    if solution.info.status_val not in (1, 2) or solution.x is None or not np.isfinite(solution.x).all():
        return None
    lateral = np.clip(solution.x, lower, upper)
    return CubicSpline(grid, lateral, bc_type='clamped')(stations)


def _no(why, key):
    if why is not None:
        why[key] = why.get(key, 0) + 1
    return None


def find_bypass(ref, station, blockers, permitted, *, length, width, occupied=(), center_area=None, max_offset=MAX_OFFSET,
                why=None, slope=.4, min_run=4.):
    """Return a center path in world coordinates, or None when no complete pass and return fits."""
    if not blockers or permitted is None or permitted.is_empty:
        return _no(why, 'no_surface')
    spans = []
    for polygon in blockers:
        along, lateral, _ = ref.project(np.asarray(polygon.exterior.coords))
        if (along.min() > station + .5 * length and along.min() <= station + LOOKAHEAD
                and lateral.min() < .5 * width + OBJECT_MARGIN and lateral.max() > -.5 * width - OBJECT_MARGIN):
            spans.append((float(along.min()), float(along.max())))
    if not spans:
        return _no(why, 'not_in_path')
    spans.sort()
    near, far = spans[0]
    for start, end in spans[1:]:
        if start > far + 24.:
            break
        far = max(far, end)
    enter = near - length / 2. - OBJECT_MARGIN
    leave = far + length / 2. + OBJECT_MARGIN
    run_in = min(20., enter - station)
    if run_in < min_run or leave + 20. > ref.s[-1]:
        return _no(why, 'no_run_in' if run_in < min_run else 'route_ends')
    stations = np.linspace(station, leave + 20., int(np.ceil((leave + 20. - station) / .5)) + 1)
    nominal = reference_xy(ref, stations)
    tangent = np.gradient(nominal, axis=0)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]]) / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)

    def smoothstep(value):
        part = np.clip(value, 0., 1.)
        return part ** 3 * (10. - 15. * part + 6. * part ** 2)

    profile = smoothstep((stations - enter + run_in) / run_in) * (1. - smoothstep((stations - leave) / 20.))
    obstacles = shapely.union_all([*blockers, *occupied]).buffer(OBJECT_MARGIN)
    def checked(path):
        delta = np.diff(path, axis=0)
        arc = np.linalg.norm(delta, axis=1)
        if arc.min() < 1e-5:
            return None
        turn = np.diff(np.unwrap(np.arctan2(delta[:, 1], delta[:, 0])))
        if np.any(np.abs(turn) > MAX_CURVATURE * .5 * (arc[:-1] + arc[1:])):
            return None
        if center_area is not None and not center_area.covers(shapely.LineString(path)):
            return None
        swept = swept_footprints(path, length=length, width=width)
        return path if shapely.covers(permitted, swept).all() and shapely.disjoint(obstacles, swept).all() else None

    for magnitude in np.arange(.5, max_offset + .01, .25):
        for offset in (magnitude, -magnitude):
            path = checked(nominal + (offset * profile)[:, None] * normal)
            if path is not None:
                return path
    angle = None
    for attempt in range(3):
        lateral = corridor_offsets(stations, nominal, normal, obstacles, permitted, center_area, length, width, max_offset,
                                   angle if attempt == 2 else None, turn_room=attempt == 1, slope=slope)
        if lateral is None:
            if attempt == 0:
                break
            continue
        path = nominal + lateral[:, None] * normal
        candidate = checked(path)
        if candidate is not None:
            return candidate
        smoothed = gaussian_filter1d(path, 2., axis=0, mode='nearest')
        blend = np.minimum(smoothstep((stations - station) / 4.), smoothstep((stations[-1] - stations) / 4.))
        path += blend[:, None] * (smoothed - path)
        candidate = checked(path)
        if candidate is not None:
            return candidate
        tangents = np.gradient(path, axis=0)
        angle = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
    if why is not None and LAST_FAIL:
        why['detail'] = dict(LAST_FAIL)
    return _no(why, 'no_corridor')


def lane_direction(lane):
    path = lane.baseline_path.discrete_path
    vector = np.array([path[-1].x - path[0].x, path[-1].y - path[0].y])
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-6 else None


def nudge_surface(map_api, center, route_edges, width, *, oncoming=False):
    from .road_departure_audit import road_union
    radius = 95.
    _, drivable = road_union(map_api, center, radius)
    edges = list(route_edges)
    for edge in route_edges:
        for neighbor in edge.adjacent_edges:
            if (neighbor is not None and neighbor.get_roadblock_id() == edge.get_roadblock_id()
                    and edge.polygon.boundary.intersection(neighbor.polygon.boundary).length > width):
                edges.append(neighbor)
    route = shapely.union_all([edge.polygon for edge in edges])
    route_ids = {edge.id for edge in edges}
    others = map_api.get_proximal_map_objects(center, radius, [SemanticMapLayer.LANE])[SemanticMapLayer.LANE]
    if oncoming:
        # lanes that touch the route and run against it (the other side of the center line) become permitted
        directions = [(edge, lane_direction(edge)) for edge in edges]
        opposite = []
        for lane in others:
            if lane.id in route_ids or lane.polygon.distance(route) > .5:
                continue
            heading = lane_direction(lane)
            near = min((pair for pair in directions if pair[1] is not None), default=None,
                       key=lambda pair: pair[0].polygon.distance(lane.polygon))
            if heading is not None and near is not None and float(heading @ near[1]) < -.5:
                opposite.append(lane)
        edges = edges + opposite
        route = shapely.union_all([edge.polygon for edge in edges])
        route_ids = {edge.id for edge in edges}
    foreign = shapely.union_all([edge.polygon for edge in others if edge.id not in route_ids]).difference(route)
    if oncoming:
        # the opposite lane ends where an intersection begins: keep the drivable area within one car width of the route
        surface = drivable.intersection(route.buffer(width)).difference(foreign)
        return surface.buffer(MAP_JOIN_TOL), surface
    return route.buffer(MAP_JOIN_TOL), drivable.intersection(route.buffer(width / 2.)).difference(foreign)


def update_stationary(table, observation, time_us):
    """Remember since when each tracked object has not moved (needed for dwell times beyond the history window)."""
    for obj in observation.tracked_objects:
        velocity = getattr(obj, 'velocity', None)
        speed = float(np.hypot(velocity.x, velocity.y)) if velocity is not None else np.inf
        entry = table.get(obj.track_token)
        if speed < .3 and entry is not None and np.hypot(obj.center.x - entry[1], obj.center.y - entry[2]) <= .15:
            continue
        if speed < .3:
            table[obj.track_token] = (time_us, obj.center.x, obj.center.y)
        else:
            table.pop(obj.track_token, None)


QUEUE_GAP = 12.        # [m] centre to centre: a vehicle this close ahead or behind in the lane belongs to the same group
QUEUE_MIN = 3          # a group of this many stopped vehicles is a queue (an accident site rarely involves more than two)
JUNCTION_GAP = 20.     # [m] a group whose front is this close before an intersection entry is waiting to enter
FLOW_SPAN = 25.        # [m] a moving vehicle this far ahead of the group's front means the group belongs to traffic


def in_traffic(objects, ref, along, ego_width, token, junctions=()):
    """Whether a stopped vehicle at station `along` belongs to traffic rather than to a blockage.

    Its group is the run of vehicles in its lane spaced at most QUEUE_GAP apart, followed forward and backward. The
    vehicle is in traffic if the group reaches a moving vehicle ahead, has QUEUE_MIN or more stopped vehicles, has a
    moving vehicle within FLOW_SPAN ahead of its front, or has its front within JUNCTION_GAP before an intersection entry
    (a stop sign or a queue waiting to enter; red lights already suppress the bypass). Only a group that is none of these,
    such as a broken-down car or an accident site in mid-block, is a blockage."""
    band = ego_width / 2. + 1.5
    lane = [(float(along), 0., True)]
    for other in objects:
        if other.track_token == token or other.tracked_object_type.name != 'VEHICLE':
            continue
        velocity = getattr(other, 'velocity', None)
        speed = float(np.hypot(velocity.x, velocity.y)) if velocity is not None else 0.
        station, side, _ = ref.project(np.array([other.center.x, other.center.y]))
        if abs(side[0]) < band:
            lane.append((float(station[0]), speed, False))
    lane.sort(key=lambda item: (item[0], not item[2]))
    me = next(i for i, item in enumerate(lane) if item[2])
    size, front = 1, me
    while front + 1 < len(lane) and lane[front + 1][0] - lane[front][0] <= QUEUE_GAP:
        if lane[front + 1][1] >= .3:
            return True                       # the group runs into moving traffic
        front, size = front + 1, size + 1
    back = me
    while back > 0 and lane[back][0] - lane[back - 1][0] <= QUEUE_GAP and lane[back - 1][1] < .3:
        back, size = back - 1, size + 1
    if size >= QUEUE_MIN:
        return True
    front_station = lane[front][0]
    if any(front_station < station <= front_station + FLOW_SPAN and speed >= .3 for station, speed, _ in lane):
        return True
    return any(front_station - 2. <= s <= front_station + JUNCTION_GAP for s in junctions)


def observed_boxes(history, ref, station, ego_width, *, dwell=None, stationary=None, horizon=4., junctions=()):
    """Use only current and previously observed boxes; a centered stopped lead is not evidence of parking.

    With `dwell` (seconds), a vehicle that has not moved for that long counts as a blocker wherever it stands in the lane,
    unless it belongs to traffic (in_traffic: a queue, flowing traffic ahead, or waiting before an intersection entry at
    a station in `junctions`); `stationary` is the table kept by update_stationary."""
    observations = history.observations
    if not observations:
        return [], []
    stamps = [state.time_us for state in history.ego_states]
    if len(stamps) != len(observations) or np.any(np.diff(stamps) <= 0):
        return [], []
    first = np.searchsorted(stamps, stamps[-1] - 600_000)
    earlier = {}
    for sample, stamp in zip(observations[first:-1], stamps[first:-1]):
        for obj in sample.tracked_objects:
            earlier.setdefault(obj.track_token, []).append((stamp, obj.center.x, obj.center.y))
    blockers, occupied = [], []
    for obj in observations[-1].tracked_objects:
        center = np.array([obj.center.x, obj.center.y])
        if not np.isfinite(center).all():
            return [], []
        along, lateral, _ = ref.project(center)
        if not station - 65. <= along[0] <= station + LOOKAHEAD + 65. or abs(lateral[0]) > 15.:
            continue
        cat = obj.tracked_object_type.name
        velocity = getattr(obj, 'velocity', None)
        motion = np.array([velocity.x, velocity.y]) if velocity is not None else np.zeros(2)
        box = obj.box.geometry
        if not np.isfinite(motion).all() or box.is_empty or not box.is_valid:
            return [], []
        seen = earlier.get(obj.track_token, [])
        parked = (cat == 'VEHICLE' and abs(lateral[0]) >= ego_width / 2. and np.linalg.norm(motion) < .3
                  and seen and stamps[-1] - seen[0][0] >= 350_000
                  and all(np.hypot(pos_x - center[0], pos_y - center[1]) <= .15 for _, pos_x, pos_y in seen))
        if dwell is not None and not parked and cat == 'VEHICLE' and np.linalg.norm(motion) < .3 and stationary is not None:
            entry = stationary.get(obj.track_token)
            parked = (entry is not None and stamps[-1] - entry[0] >= 1e6 * dwell
                      and np.hypot(entry[1] - center[0], entry[2] - center[1]) <= .15
                      and not in_traffic(observations[-1].tracked_objects, ref, along[0], ego_width, obj.track_token,
                                         junctions))
        if (cat in ('TRAFFIC_CONE', 'BARRIER', 'CZONE_SIGN') or parked) and station < along[0] <= station + LOOKAHEAD:
            blockers.append(box)
        else:
            vertices = np.asarray(box.exterior.coords)
            occupied.append(shapely.MultiPoint(np.vstack([vertices, vertices + horizon * motion])).convex_hull)
    return blockers, occupied


def splice_reference(base, path):
    from nuplan_replay import RefLine
    ends, _, _ = base.project(path[[0, -1]])
    xy = np.vstack([base.P[base.s < ends[0] - .25], path, base.P[base.s > ends[1] + .25]])
    yaw = np.arctan2(base.T[:, 1], base.T[:, 0])
    detour = RefLine(xy, yaw[0], yaw[-1], back=0., fwd_min=0.)
    detour.s += base.s[0]
    return detour, float(ends[1])


def executable_step(ego, next_ego, permitted, objects, *, center_area=None, intermediate_ego=None):
    poses = np.array([list(ego.center), list(next_ego.center)])
    seconds = (next_ego.time_us - ego.time_us) * 1e-6
    if not np.isfinite(poses).all() or not 0. < seconds <= .21:
        return False
    endpoints = poses
    if intermediate_ego is not None:
        middle = np.asarray(list(intermediate_ego.center))
        if not ego.time_us < intermediate_ego.time_us < next_ego.time_us or not np.isfinite(middle).all():
            return False
        poses = np.vstack((poses[0], middle, poses[1]))
    if center_area is not None and not center_area.covers(shapely.MultiPoint(poses[:, :2]).convex_hull):
        return False
    dimensions = dict(length=ego.car_footprint.length, width=ego.car_footprint.width)
    swept = swept_footprints(endpoints[:, :2], headings=endpoints[:, 2], **dimensions)[0]
    if intermediate_ego is not None:
        segments = swept_footprints(poses[:, :2], headings=poses[:, 2], **dimensions)
        swept = shapely.union_all([swept, *segments])
    if not permitted.covers(swept):
        return False
    for obj in objects:
        velocity = getattr(obj, 'velocity', None)
        motion = np.array([velocity.x, velocity.y]) if velocity is not None else np.zeros(2)
        box = obj.box.geometry
        if not np.isfinite(motion).all() or box.is_empty or not box.is_valid:
            return False
        if swept.distance(box) > OBJECT_MARGIN + seconds * np.linalg.norm(motion):
            continue
        corners = np.asarray(box.exterior.coords)
        occupied = shapely.MultiPoint(np.vstack([corners, corners + motion * seconds])).convex_hull
        if swept.distance(occupied) <= OBJECT_MARGIN:
            return False
    return True