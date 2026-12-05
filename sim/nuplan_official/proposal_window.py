"""Causal two-second feasibility checks for the matched proposal experiment."""

from dataclasses import dataclass

import numpy as np
import shapely

from .static_bypass import OBJECT_MARGIN, executable_step, swept_footprints


class TrafficWindow:
    def __init__(self, objects, horizons):
        self.objects = tuple(objects)
        self.horizons = tuple(horizons)
        times = np.r_[0., self.horizons] * 1e-6
        if not self.objects:
            return
        vertices, velocities = [], []
        for actor in self.objects:
            box = actor.box.geometry
            coords = np.asarray(box.exterior.coords)[:-1]
            velocity = getattr(actor, 'velocity', None)
            motion = (velocity.x, velocity.y) if velocity is not None else (0., 0.)
            if coords.shape != (4, 2) or not box.is_valid or not np.isfinite(coords).all() or not np.isfinite(motion).all():
                raise ValueError('Unknown observed footprint or velocity')
            vertices.append(coords)
            velocities.append(motion)
        self.poses = np.asarray(vertices)[None] + times[:, None, None, None] * np.asarray(velocities)[None, :, None, :]
        low, high = self.poses.min(axis=2), self.poses.max(axis=2)
        self.low = np.minimum(low[:-1], low[1:])
        self.high = np.maximum(high[:-1], high[1:])

    def room(self, swept):
        if not self.objects:
            return 1.
        bounds = shapely.bounds(swept)[:, None, :]
        radius = OBJECT_MARGIN + 1.
        near = np.all((self.low <= bounds[:, :, 2:] + radius) & (self.high >= bounds[:, :, :2] - radius), axis=2)
        steps, actors = np.nonzero(near)
        if not len(steps):
            return 1.
        vertices = np.concatenate((self.poses[steps, actors], self.poses[steps+1, actors]), axis=1)
        occupied = shapely.convex_hull(shapely.multipoints(vertices))
        distance = float(np.min(shapely.distance(swept[steps], occupied)))
        if not np.isfinite(distance):
            raise ValueError('Unknown predicted traffic clearance')
        return min(1., distance - OBJECT_MARGIN)


@dataclass(frozen=True)
class Window:
    road: float
    traffic: float
    progress: float
    map_ok: bool
    step_ok: bool

    @property
    def headroom(self):
        return min(self.road, self.traffic, 1. if self.map_ok and self.step_ok else 0.)

    def available(self, nominal, road_floor, progress_ratio):
        return (self.map_ok and self.step_ok and self.road >= road_floor and self.traffic > 0.
                and self.progress >= progress_ratio * max(0., nominal.progress))


def evaluate_sweeps(ego, forecast, surface, traffic, road_margin, progress):
    map_ok, step_ok, traffic_margin = True, True, 1.
    first, second = traffic.horizons[:2]
    for kind in ('plan', 'actuator'):
        poses = np.asarray([list(ego.center), *(list(forecast[stamp][kind].center) for stamp in traffic.horizons)])
        swept = swept_footprints(poses[:, :2], headings=poses[:, 2], length=ego.car_footprint.length,
                                 width=ego.car_footprint.width)
        map_ok = bool(shapely.covers(surface, swept).all()) and map_ok
        traffic_margin = min(traffic_margin, traffic.room(swept))
        step_ok = executable_step(ego, forecast[second][kind], surface, traffic.objects,
                                  intermediate_ego=forecast[first][kind]) and step_ok
    return Window(road_margin, traffic_margin, progress, map_ok, step_ok)