"""Robot shape and camera mount poses from config/mounts.yaml.

Capture modes and guidance stay in calibration_gui.yaml and are joined by the calibration GUI.
"""

import math
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import yaml


@dataclass
class Mount:
    """One camera installation on the robot. Capture fields are filled by the calibration GUI."""

    name: str
    label: str
    xyz: np.ndarray
    rpy: np.ndarray
    camera_topic: str = ""
    camera_joint: str = ""
    camera_frame: str = ""
    camera: str = ""
    description: str = ""
    modes: List[str] = field(default_factory=lambda: ["corner", "sphere"])
    corner_guidance: str = ""
    sphere_guidance: str = ""
    ground_guidance: str = ""
    recommended_corner_poses: List[tuple] = field(default_factory=list)

    @property
    def camera_name(self) -> str:
        """Instance name written into cloud_calibration; same as the mount name."""
        return self.name


def default_mounts_path() -> str:
    source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "config", "mounts.yaml"))
    if os.path.isfile(source):
        return source
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("sensor_lab_gui"), "config", "mounts.yaml")


def load_document(path: Optional[str] = None) -> dict:
    path = path or default_mounts_path()
    with open(path) as stream:
        return yaml.safe_load(stream) or {}


def robot_spec(path: Optional[str] = None) -> dict:
    """Current shape name and the box / cylinder sizes, in metres."""
    robot = load_document(path).get("robot") or {}
    shape = str(robot.get("shape", "cylinder"))
    if shape not in ("box", "cylinder"):
        shape = "cylinder"
    return {
        "shape": shape,
        "box": [float(value) for value in robot.get("box", [0.70, 0.50, 0.30])],
        "cylinder": [float(value) for value in robot.get("cylinder", robot.get("size", [0.35, 0.70]))],
    }


def _parse_mount(node: dict) -> Mount:
    xyz = node.get("initial_xyz", node.get("xyz"))
    rpy = node.get("initial_rpy", node.get("rpy"))
    return Mount(
        name=str(node["name"]),
        label=str(node.get("label", node["name"])),
        xyz=np.array(xyz, float),
        rpy=np.array(rpy, float),
        camera_topic=str(node.get("camera_topic", node.get("topic", ""))),
        camera_joint=str(node.get("camera_joint", node.get("joint", ""))),
        camera_frame=str(node.get("camera_frame", node.get("frame", ""))),
        camera=str(node.get("camera", "")),
        description=str(node.get("description", "")),
    )


def load_mounts(path: Optional[str] = None, shape: Optional[str] = None) -> List[Mount]:
    """Mounts for one robot shape. `mounts` is shape -> list, or a flat list."""
    root = load_document(path).get("mounts") or {}
    if isinstance(root, dict):
        chosen = shape or robot_spec(path)["shape"]
        nodes = root.get(chosen) or root.get("cylinder") or root.get("box") or []
    else:
        nodes = root
    return [_parse_mount(node) for node in nodes]


def find_mount(mounts: List[Mount], name: str) -> Optional[Mount]:
    return next((mount for mount in mounts if mount.name == name), None)


def nearest_mount(mounts: List[Mount], x: float, y: float, plane: str, tolerance=0.12) -> Optional[Mount]:
    """Closest typical mount to a click in the xy (top) or xz (side) view."""
    best, best_distance = None, tolerance
    for mount in mounts:
        point = mount.xyz[:2] if plane == "xy" else mount.xyz[[0, 2]]
        distance = math.hypot(x - float(point[0]), y - float(point[1]))
        if distance <= best_distance:
            best, best_distance = mount, distance
    return best


def robot_footprint(shape: str, size) -> np.ndarray:
    """Top-view outline in base_link. box size is (length, width, height); cylinder size is (radius, height)."""
    if shape == "cylinder":
        radius = float(size[0])
        angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    if shape == "box":
        length, width = float(size[0]), float(size[1])
        return np.array([[length / 2, width / 2], [length / 2, -width / 2],
                         [-length / 2, -width / 2], [-length / 2, width / 2]])
    raise ValueError("robot shape must be box or cylinder, got %s" % shape)


def robot_height(shape: str, size) -> float:
    return float(size[1] if shape == "cylinder" else size[2])
