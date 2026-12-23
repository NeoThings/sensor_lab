"""Fit the two corner walls in a single-line lidar scan and recover d_a, d_b and theta.

Points are expressed in base_link. The lidar pose in lidar.yaml is the laser frame relative to
base_link, with the same rpy convention as the camera mounts.
"""

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import yaml

from cloud_common.camera import rpy_to_matrix


@dataclass
class LidarConfig:
    topic: str
    frame: str
    xyz: np.ndarray
    rpy: np.ndarray
    frames: int = 5
    timeout: float = 3.0
    range_min: float = 0.15
    range_max: float = 8.0
    line_distance: float = 0.02
    min_inliers: int = 25
    max_rms: float = 0.025
    max_corner_error_deg: float = 15.0
    body_margin: float = 0.03
    angle_min_deg: float = -90.0
    angle_max_deg: float = 90.0
    ransac_iterations: int = 250


@dataclass
class WallLine:
    normal: np.ndarray
    offset: float
    inliers: np.ndarray
    rms: float


@dataclass
class LidarMeasurement:
    ok: bool
    reason: str = ""
    d_a: float = float("nan")
    d_b: float = float("nan")
    theta_deg: float = float("nan")
    rms_a: float = float("nan")
    rms_b: float = float("nan")
    corner_deg: float = float("nan")
    points: Optional[np.ndarray] = None
    dropped: Optional[np.ndarray] = None
    inliers_a: Optional[np.ndarray] = None
    inliers_b: Optional[np.ndarray] = None


def default_lidar_path() -> str:
    source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "config", "lidar.yaml"))
    if os.path.isfile(source):
        return source
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("sensor_lab_gui"), "config", "lidar.yaml")


def load_lidar(path: Optional[str] = None) -> LidarConfig:
    path = path or default_lidar_path()
    with open(path) as stream:
        node = yaml.safe_load(stream) or {}
    return LidarConfig(
        topic=str(node.get("topic", "")),
        frame=str(node.get("frame", "laser")),
        xyz=np.array(node.get("xyz", [0.0, 0.0, 0.0]), float),
        rpy=np.array(node.get("rpy", [0.0, 0.0, 0.0]), float),
        frames=int(node.get("frames", 5)),
        timeout=float(node.get("timeout", 3.0)),
        range_min=float(node.get("range_min", 0.15)),
        range_max=float(node.get("range_max", 8.0)),
        line_distance=float(node.get("line_distance", 0.02)),
        min_inliers=max(3, int(node.get("min_inliers", 25))),
        max_rms=float(node.get("max_rms", 0.025)),
        max_corner_error_deg=float(node.get("max_corner_error_deg", 15.0)),
        body_margin=float(node.get("body_margin", 0.03)),
        angle_min_deg=float(node.get("angle_min_deg", -90.0)),
        angle_max_deg=float(node.get("angle_max_deg", 90.0)),
        ransac_iterations=int(node.get("ransac_iterations", 250)),
    )


def lidar_params_from_config(config: LidarConfig) -> dict:
    return {
        "frames": int(config.frames),
        "timeout": float(config.timeout),
        "range_min": float(config.range_min),
        "range_max": float(config.range_max),
        "angle_min_deg": float(config.angle_min_deg),
        "angle_max_deg": float(config.angle_max_deg),
        "line_distance": float(config.line_distance),
        "min_inliers": int(config.min_inliers),
        "max_rms": float(config.max_rms),
        "max_corner_error_deg": float(config.max_corner_error_deg),
        "body_margin": float(config.body_margin),
    }


def apply_lidar_params(raw: dict, params: dict):
    raw["frames"] = int(params["frames"])
    raw["timeout"] = round(float(params["timeout"]), 2)
    raw["range_min"] = round(float(params["range_min"]), 4)
    raw["range_max"] = round(float(params["range_max"]), 4)
    raw["angle_min_deg"] = round(float(params["angle_min_deg"]), 1)
    raw["angle_max_deg"] = round(float(params["angle_max_deg"]), 1)
    raw["line_distance"] = round(float(params["line_distance"]), 4)
    raw["min_inliers"] = max(3, int(params["min_inliers"]))
    raw["max_rms"] = round(float(params["max_rms"]), 4)
    raw["max_corner_error_deg"] = round(float(params["max_corner_error_deg"]), 1)
    raw["body_margin"] = round(float(params["body_margin"]), 4)


def save_lidar_params(path: str, params: dict, template_path: Optional[str] = None):
    """Patch GUI-exposed fields; keep topic / frame / xyz / rpy and any other keys."""
    source = path if os.path.isfile(path) else (template_path or default_lidar_path())
    with open(source) as stream:
        raw = yaml.safe_load(stream) or {}
    apply_lidar_params(raw, params)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as stream:
        yaml.safe_dump(raw, stream, sort_keys=False, allow_unicode=True)
    os.replace(temporary, path)


def keep_bearing(points: np.ndarray, angle_min_deg: float, angle_max_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Split base_link xy into points inside / outside the heading window. 0 deg is +x."""
    if len(points) == 0:
        empty = np.zeros((0, 2))
        return empty, empty
    angles = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    keep = (angles >= angle_min_deg) & (angles <= angle_max_deg)
    return points[keep], points[~keep]


def scan_to_laser_xy(ranges: Sequence[float], angle_min: float, angle_increment: float,
                     range_min: float, range_max: float) -> np.ndarray:
    """LaserScan ranges to xy in the laser frame. x forward, y left."""
    ranges = np.asarray(ranges, float)
    if ranges.size == 0:
        return np.zeros((0, 2))
    angles = angle_min + np.arange(ranges.size) * angle_increment
    valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
    ranges = ranges[valid]
    angles = angles[valid]
    return np.stack([ranges * np.cos(angles), ranges * np.sin(angles)], axis=1)


def laser_to_base(points_xy: np.ndarray, xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    """Laser-frame xy to base_link xy. The scan plane is z = 0 in the laser frame."""
    if len(points_xy) == 0:
        return np.zeros((0, 2))
    rotation = rpy_to_matrix(rpy)
    points = np.column_stack([points_xy, np.zeros(len(points_xy))])
    base = points @ rotation.T + np.asarray(xyz, float)
    return base[:, :2]


def drop_body(points: np.ndarray, shape: str, size: Sequence[float], margin: float) -> np.ndarray:
    """Remove returns that landed on the robot footprint."""
    if len(points) == 0:
        return points
    if shape == "cylinder":
        keep = np.hypot(points[:, 0], points[:, 1]) >= float(size[0]) + margin
    else:
        half_length = float(size[0]) / 2.0 + margin
        half_width = float(size[1]) / 2.0 + margin
        keep = (np.abs(points[:, 0]) > half_length) | (np.abs(points[:, 1]) > half_width)
    return points[keep]


def _fit_line(points: np.ndarray) -> Tuple[np.ndarray, float, float]:
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    normal = axes[-1]
    normal = normal / np.linalg.norm(normal)
    offset = float(normal @ center)
    residual = np.abs(points @ normal - offset)
    return normal, offset, float(np.sqrt(np.mean(residual ** 2)))


def _finish_wall(points: np.ndarray, mask: np.ndarray, distance: float, min_inliers: int) -> Optional[WallLine]:
    chosen = points[mask]
    if len(chosen) < min_inliers:
        return None
    normal, offset, _ = _fit_line(chosen)
    inliers = np.abs(points @ normal - offset) <= distance
    if int(inliers.sum()) < min_inliers:
        return None
    chosen = points[inliers]
    normal, offset, rms = _fit_line(chosen)
    if offset > 0.0:
        normal = -normal
        offset = -offset
    return WallLine(normal, offset, chosen, rms)


def fit_wall(points: np.ndarray, distance: float, min_inliers: int, rng: np.random.Generator,
             iterations: int = 250) -> Optional[WallLine]:
    """RANSAC line, then a least-squares refit on the inliers."""
    if len(points) < max(min_inliers, 2):
        return None
    best = 0
    best_mask = None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 2, replace=False)]
        direction = sample[1] - sample[0]
        length = np.linalg.norm(direction)
        if length < 1e-6:
            continue
        normal = np.array([-direction[1], direction[0]]) / length
        offset = float(normal @ sample[0])
        inliers = np.abs(points @ normal - offset) <= distance
        count = int(inliers.sum())
        if count < min_inliers or count <= best:
            continue
        best = count
        best_mask = inliers
    if best_mask is None:
        return None
    return _finish_wall(points, best_mask, distance, min_inliers)


def _intersection(first: WallLine, second: WallLine) -> Optional[np.ndarray]:
    matrix = np.stack([first.normal, second.normal])
    if abs(np.linalg.det(matrix)) < 1e-6:
        return None
    return np.linalg.solve(matrix, [first.offset, second.offset])


def _theta_deg(normal_a: np.ndarray, corner: np.ndarray) -> float:
    """theta from wall A toward the corner to base x.

    The lidar frame uses toward-robot wall normals and puts the robot in the +x+y quadrant of that
    frame, so yaw = pi + theta.
    """
    axis_y = normal_a
    axis_x = np.array([axis_y[1], -axis_y[0]])
    # The robot origin must lie in the room, x > 0 and y > 0.
    origin = -corner
    if axis_x @ origin < 0.0:
        axis_x = -axis_x
    base_x = np.array([axis_x[0], axis_y[0]])
    yaw = math.atan2(base_x[1], base_x[0])
    theta = (yaw - math.pi + math.pi) % (2.0 * math.pi) - math.pi
    return math.degrees(theta)


def measure_corner(points_base: np.ndarray, config: LidarConfig, shape: str, size: Sequence[float],
                   distance_range: Tuple[float, float] = (0.6, 2.0),
                   seed: int = 0) -> LidarMeasurement:
    """Recover the manual corner measurements from base_link points."""
    points = np.asarray(points_base, float)
    if len(points):
        dist = np.linalg.norm(points, axis=1)
        points = points[(dist >= config.range_min) & (dist <= config.range_max)]
    points = drop_body(points, shape, size, config.body_margin)
    points, dropped = keep_bearing(points, config.angle_min_deg, config.angle_max_deg)
    result = LidarMeasurement(False, points=points, dropped=dropped)
    if len(points) < 2 * config.min_inliers:
        result.reason = "雷达点太少，墙角两侧都要扫到"
        return result
    rng = np.random.default_rng(seed)
    first = fit_wall(points, config.line_distance, config.min_inliers, rng, config.ransac_iterations)
    if first is None:
        result.reason = "没有拟合出第一面墙"
        return result
    rest = points[np.abs(points @ first.normal - first.offset) > config.line_distance]
    second = fit_wall(rest, config.line_distance, config.min_inliers, rng, config.ransac_iterations)
    if second is None:
        result.reason = "没有拟合出第二面墙"
        return result
    if first.rms > config.max_rms or second.rms > config.max_rms:
        result.reason = "墙面不直，残差 %.3f m / %.3f m" % (first.rms, second.rms)
        return result
    corner = _intersection(first, second)
    if corner is None:
        result.reason = "两面墙接近平行，没有墙角"
        return result
    if corner[0] <= 0.0:
        result.reason = "墙角交点不在机器人前方"
        return result
    inward_angle = math.degrees(math.acos(float(np.clip(first.normal @ second.normal, -1.0, 1.0))))
    if abs(inward_angle - 90.0) > config.max_corner_error_deg:
        result.reason = "两面墙夹角 %.1f°，偏离 90° 太多" % inward_angle
        return result
    look = corner / np.linalg.norm(corner)

    def on_left(wall: WallLine) -> float:
        center = wall.inliers.mean(axis=0)
        return look[0] * center[1] - look[1] * center[0]

    wall_a, wall_b = (first, second) if on_left(first) >= on_left(second) else (second, first)
    d_a = float(-wall_a.offset)
    d_b = float(-wall_b.offset)
    low, high = distance_range
    in_range = low <= d_a <= high and low <= d_b <= high
    result.corner_deg = inward_angle
    if not in_range:
        low, high = distance_range
        result.reason = "d_a = %.3f m、d_b = %.3f m 超出 %.1f ~ %.1f m" % (d_a, d_b, low, high)
        result.d_a, result.d_b = d_a, d_b
        return result
    theta = _theta_deg(wall_a.normal, corner)
    result.ok = True
    result.d_a = d_a
    result.d_b = d_b
    result.theta_deg = theta
    result.rms_a = wall_a.rms
    result.rms_b = wall_b.rms
    result.inliers_a = wall_a.inliers
    result.inliers_b = wall_b.inliers
    result.reason = "d_a %.3f m，d_b %.3f m，theta %.2f°，残差 %.3f / %.3f m" % (
        d_a, d_b, theta, wall_a.rms, wall_b.rms)
    return result
