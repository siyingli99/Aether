"""Rotate a sensor-relative plan into vehicle axes before tracking it."""
import math
import numpy as np

from .base import Plan


def plan_in_vehicle_axes(plan: Plan, mount: np.ndarray, sensor_axes: str) -> Plan:
    """Keep the frame origin; rotate directions with measured sensor calibration.

    ``Plan.axes`` describes the plan's logical right/forward or forward/left
    layout. The mount describes the physical sensor's native axes, which may
    be slightly rotated relative to the vehicle. Translation remains the
    tracker's responsibility so the sensor offset rotates along the path.
    """
    if sensor_axes == 'rfu':
        native_from_flu = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    elif sensor_axes == 'opencv':
        native_from_flu = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    else:
        raise ValueError('sensor_axes must be rfu or opencv')
    body_from_flu = np.asarray(mount)[:3, :3] @ native_from_flu
    points = plan.waypoints.copy()
    points[:, :2] = plan.forward_left() @ body_from_flu[:2, :2].T
    if points.shape[1] >= 3 and plan.extra.get('has_heading'):
        points[:, 2] += math.atan2(body_from_flu[1, 0], body_from_flu[0, 0])
    return Plan(points, plan.dt, plan.frame, 'flu', dict(plan.extra))
