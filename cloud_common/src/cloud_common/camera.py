"""Camera optical model shared by the lab GUIs.

The camera frame has z forward, x right and y down. fov_deg is (horizontal, vertical) along camera x and y.
A portrait mount is a rotation in the mount pose, not a swap of these two angles.
"""

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import yaml


@dataclass
class Camera:
    """One camera brand / model. Instance names and mount poses live with the robot."""

    name: str
    fov_deg: Tuple[float, float]
    description: str = ""


def default_cameras_path() -> str:
    source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "cameras.yaml"))
    if os.path.isfile(source):
        return source
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("cloud_common"), "config", "cameras.yaml")


def load_cameras(path: Optional[str] = None) -> List[Camera]:
    path = path or default_cameras_path()
    with open(path) as stream:
        document = yaml.safe_load(stream) or {}
    default = tuple(float(value) for value in document.get("default_fov_deg", [100.0, 50.0]))
    cameras = []
    for node in document.get("cameras") or []:
        fov = node.get("fov_deg", default)
        cameras.append(Camera(
            name=str(node["name"]),
            fov_deg=tuple(float(value) for value in fov),
            description=str(node.get("description", "")),
        ))
    return cameras


def find_camera(cameras: List[Camera], name: str) -> Optional[Camera]:
    return next((camera for camera in cameras if camera.name == name), None)


def default_fov(path: Optional[str] = None) -> Tuple[float, float]:
    path = path or default_cameras_path()
    with open(path) as stream:
        document = yaml.safe_load(stream) or {}
    return tuple(float(value) for value in document.get("default_fov_deg", [100.0, 50.0]))


def rpy_to_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def camera_rays(fov_deg, columns=48, rows=24) -> Tuple[np.ndarray, np.ndarray]:
    """Unit rays of a pinhole camera (z forward, x right, y down) and the solid angle of each ray."""
    horizontal, vertical = math.radians(fov_deg[0]), math.radians(fov_deg[1])
    u_edges = np.linspace(-math.tan(horizontal / 2), math.tan(horizontal / 2), columns + 1)
    v_edges = np.linspace(-math.tan(vertical / 2), math.tan(vertical / 2), rows + 1)
    u = 0.5 * (u_edges[1:] + u_edges[:-1])
    v = 0.5 * (v_edges[1:] + v_edges[:-1])
    uu, vv = np.meshgrid(u, v)
    rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], axis=1)
    norm = np.linalg.norm(rays, axis=1)
    solid = (u_edges[1] - u_edges[0]) * (v_edges[1] - v_edges[0]) / norm ** 3
    return rays / norm[:, None], solid


def frustum_corners(origin, rotation, fov_deg, length) -> List[np.ndarray]:
    """Four corners of the field-of-view rectangle at `length` metres along the optical axis.

    Order is (-x,-y), (+x,-y), (-x,+y), (+x,+y) in the camera frame, with y down.
    """
    origin = np.asarray(origin, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    forward, right, down = rotation[:, 2], rotation[:, 0], rotation[:, 1]
    half_width = length * math.tan(math.radians(float(fov_deg[0])) / 2.0)
    half_height = length * math.tan(math.radians(float(fov_deg[1])) / 2.0)
    center = origin + forward * length
    return [center + sx * half_width * right + sy * half_height * down
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
