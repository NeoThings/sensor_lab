"""Calibration session data and geometry for the GUI, independent of Qt and ROS.

Conventions follow cloud_calibration: the corner frame W has its origin on the corner line at
base_link height, wall A (left when facing the corner) is the plane y = 0 and wall B passes through
the corner line at angle phi from +x. theta is the angle from "along wall A towards the corner" to
base x, so the base yaw in W is pi + theta.
"""

import math
import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from cloud_common.camera import (Camera as LibraryCamera, camera_rays, default_fov, find_camera, load_cameras,
                                 rpy_to_matrix)
from sensor_lab_gui.mounts.model import (Mount, default_mounts_path, find_mount, load_mounts as load_mount_poses,
                                         nearest_mount, robot_footprint, robot_height, robot_spec)

CORNER = "corner"
SPHERE = "sphere"
GROUND = "ground"
MEASUREMENT_FILE = "measurements.yaml"
CORNER_RESULT_FILE = "calibration_result.yaml"
HEIGHT_RESULT_FILE = "height_result.yaml"
GROUND_RESULT_FILE = "ground_result.yaml"
SETUP_FILE = "session_setup.yaml"
CAMERA_CONFIG_FILE = "calibration_config.yaml"
ROBOT_FILE = "robot.yaml"
ROBOT_RESULT_FILE = "robot_result.yaml"
CAMERAS_DIR = "cameras"

MEASUREMENT_HEADER = (
    "# type: corner 为墙角位姿，sphere 为标定球位姿。enable: false 可排除某个位姿。\n"
    "# corner: d_a / d_b 为 base_link 原点到左墙 A / 右墙 B 的垂直距离 (m)；\n"
    "#   theta_deg 为 base_link x 轴与墙 A 的夹角，0 = 平行墙 A 朝向墙角，90 = 正对墙 A，\n"
    "#   也可以写 theta_from: {front, rear, baseline}。\n"
    "#   source: lidar 表示这三个数来自单线雷达拟合，lidar_rms 是两面墙的残差 (m)。\n"
    "# sphere: sphere_top_height 为球顶离地高度 (m)。\n"
    "# ground: 地面位姿，只保存点云，不需要手工测量。\n"
)

OK, WARN, ERROR = "ok", "warn", "error"


def nan_if_none(value):
    return float("nan") if value is None else float(value)


def none_if_nan(value):
    return None if value is None or not math.isfinite(value) else float(value)


# ---------------------------------------------------------------- rotations
# rpy_to_matrix lives in cloud_common. rot_z stays here: it is the corner-frame yaw.


def rot_z(angle) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Extrinsic:
    xyz: np.ndarray
    rpy: np.ndarray

    @property
    def rotation(self) -> np.ndarray:
        return rpy_to_matrix(self.rpy)

    def to_base(self, points_c: np.ndarray) -> np.ndarray:
        return points_c @ self.rotation.T + self.xyz


# ---------------------------------------------------------------- configuration


def default_config_path() -> str:
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("cloud_calibration"), "config", "corner_calibration.yaml")


def default_gui_config_path() -> str:
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("sensor_lab_gui"), "config", "calibration_gui.yaml")


@dataclass
class CameraInfo:
    name: str
    topic: str
    joint: str
    frame: str
    initial: Extrinsic
    fov_deg: Tuple[float, float]


def load_camera_library(gui=None) -> List[LibraryCamera]:
    """Brand library from cloud_common. The argument is accepted so older callers keep working."""
    return load_cameras()


def _apply_capture(mount: Mount, node: dict):
    """Copy one installation's capture block from calibration_gui.yaml onto a mount."""
    if not node:
        return
    corner = node.get("corner") or {}
    sphere = node.get("sphere") or {}
    ground = node.get("ground") or {}
    mount.modes = [str(mode) for mode in node.get("modes", [CORNER, SPHERE])]
    mount.corner_guidance = str(corner.get("guidance", ""))
    mount.sphere_guidance = str(sphere.get("guidance", ""))
    mount.ground_guidance = str(ground.get("guidance", ""))
    mount.recommended_corner_poses = [tuple(pose) for pose in corner.get("recommended_poses") or []]


def load_mounts(gui=None, shape: Optional[str] = None, mounts_path: Optional[str] = None) -> List[Mount]:
    """Poses from mounts.yaml, capture guidance from the calibration GUI document, joined by name."""
    mounts = load_mount_poses(mounts_path, shape)
    capture = (gui or {}).get("capture") or {} if isinstance(gui, dict) else {}
    for mount in mounts:
        _apply_capture(mount, capture.get(mount.name) or {})
    return mounts


def calibration_params_from_raw(raw: Optional[dict] = None) -> dict:
    """Key solver/capture fields. Missing keys fall back to cloud_calibration defaults."""
    raw = raw or {}
    capture = raw.get("capture") or {}
    seg = raw.get("segmentation") or {}
    solver = raw.get("solver") or {}
    sphere = raw.get("sphere") or {}
    height = list(seg.get("height_range") or [-0.15, 2.0])
    if len(height) != 2:
        height = [-0.15, 2.0]
    return {
        "base_link_height": float(raw.get("base_link_height", 0.0)),
        "frames": int(capture.get("frames", 30)),
        "min_range": float(capture.get("min_range", 0.2)),
        "max_range": float(capture.get("max_range", 2.5)),
        "corner_margin": float(seg.get("corner_margin", 0.15)),
        "min_points": int(seg.get("min_points", 300)),
        "height_min": float(height[0]),
        "height_max": float(height[1]),
        "fix_corner_angle": bool(solver.get("fix_corner_angle", True)),
        "corner_angle_prior_deg": float(solver.get("corner_angle_prior_deg", 90.0)),
        "sphere_radius": float(sphere.get("radius", 0.10)),
    }


def load_calibration_params(path: str) -> dict:
    with open(path) as stream:
        return calibration_params_from_raw(yaml.safe_load(stream) or {})


def apply_calibration_params(raw: dict, params: dict):
    """Overwrite the GUI-exposed fields; other template keys stay as they are."""
    raw["base_link_height"] = round(float(params["base_link_height"]), 4)
    capture = raw.setdefault("capture", {})
    capture["frames"] = int(params["frames"])
    capture["min_range"] = round(float(params["min_range"]), 4)
    capture["max_range"] = round(float(params["max_range"]), 4)
    seg = raw.setdefault("segmentation", {})
    seg["corner_margin"] = round(float(params["corner_margin"]), 4)
    seg["min_points"] = int(params["min_points"])
    seg["height_range"] = [round(float(params["height_min"]), 4), round(float(params["height_max"]), 4)]
    solver = raw.setdefault("solver", {})
    solver["fix_corner_angle"] = bool(params["fix_corner_angle"])
    solver["corner_angle_prior_deg"] = round(float(params["corner_angle_prior_deg"]), 4)
    sphere = raw.setdefault("sphere", {})
    sphere["radius"] = round(float(params["sphere_radius"]), 4)


def save_calibration_params(path: str, params: dict):
    """Patch GUI-exposed fields in an existing camera config, leave cameras and other keys."""
    with open(path) as stream:
        raw = yaml.safe_load(stream) or {}
    apply_calibration_params(raw, params)
    temporary = path + ".tmp"
    with open(temporary, "w") as stream:
        yaml.safe_dump(raw, stream, sort_keys=False, allow_unicode=True)
    os.replace(temporary, path)


def calibration_params_equal(left: dict, right: dict) -> bool:
    for key in ("base_link_height", "frames", "min_range", "max_range", "corner_margin", "min_points",
                "height_min", "height_max", "fix_corner_angle", "corner_angle_prior_deg", "sphere_radius"):
        a, b = left[key], right[key]
        if key in ("frames", "fix_corner_angle", "min_points"):
            if a != b:
                return False
        elif abs(float(a) - float(b)) > 1e-4:
            return False
    return True


def write_camera_config(template_path: str, destination: str, camera: LibraryCamera, mount: Mount,
                        params: Optional[dict] = None):
    """Algorithm parameters from the template (then params); instance fields come from the mount."""
    with open(template_path) as stream:
        raw = yaml.safe_load(stream)
    raw["cameras"] = [{
        "name": mount.camera_name,
        "topic": mount.camera_topic,
        "joint": mount.camera_joint,
        "frame": mount.camera_frame,
        # Mount pose becomes cloud_calibration's extrinsic initial value.
        "initial_xyz": [round(float(value), 6) for value in mount.xyz],
        "initial_rpy": [round(float(value), 6) for value in mount.rpy],
    }]
    if params:
        apply_calibration_params(raw, params)
    temporary = destination + ".tmp"
    with open(temporary, "w") as stream:
        stream.write("# Written by calibration_gui. brand=%s mount=%s\n" % (camera.name, mount.name))
        yaml.safe_dump(raw, stream, sort_keys=False, allow_unicode=True)
    os.replace(temporary, destination)


class CalibrationConfig:
    """The calibration config of cloud_calibration plus the GUI settings."""

    def __init__(self, path: str, gui_path: str, fov_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
                 mounts_path: Optional[str] = None):
        self.path = path
        self.gui_path = gui_path
        with open(path) as stream:
            self.raw = yaml.safe_load(stream)
        with open(gui_path) as stream:
            self.gui = yaml.safe_load(stream)
        self.mounts_path = mounts_path or os.path.join(os.path.dirname(os.path.abspath(gui_path)), "mounts.yaml")
        if not os.path.isfile(self.mounts_path):
            self.mounts_path = default_mounts_path()
        brand_fov = {item.name: item.fov_deg for item in load_cameras()}
        fallback = default_fov()
        overrides = fov_overrides or {}
        self.cameras: List[CameraInfo] = []
        for node in self.raw.get("cameras") or []:
            name = node["name"]
            brand = str(node.get("camera", node.get("camera_model", "")))
            if name in overrides:
                fov_deg = tuple(overrides[name])
            elif brand and brand in brand_fov:
                fov_deg = brand_fov[brand]
            else:
                fov_deg = fallback
            self.cameras.append(CameraInfo(
                name=name,
                topic=node.get("topic", ""),
                joint=node.get("joint", name + "_joint"),
                frame=node.get("frame", name + "_link"),
                initial=Extrinsic(np.array(node["initial_xyz"], float), np.array(node["initial_rpy"], float)),
                fov_deg=fov_deg,
            ))
        self.base_frame = self.raw.get("base_frame", "base_link")
        self.base_link_height = float(self.raw.get("base_link_height", 0.0))
        capture = self.raw.get("capture", {})
        self.frames = int(capture.get("frames", 30))
        self.min_range = float(capture.get("min_range", 0.2))
        self.max_range = float(capture.get("max_range", 2.5))
        self.voxel_leaf_size = float(capture.get("voxel_leaf_size", 0.01))
        seg = self.raw.get("segmentation", {})
        self.corner_margin = float(seg.get("corner_margin", 0.15))
        self.height_range = tuple(seg.get("height_range", [-0.15, 2.0]))
        self.max_incidence_deg = float(seg.get("max_incidence_deg", 65.0))
        self.min_wall_points = int(seg.get("min_points", 300))
        solver = self.raw.get("solver") or {}
        self.corner_angle_prior_deg = float(solver.get("corner_angle_prior_deg", 90.0))
        self.fix_corner_angle = bool(solver.get("fix_corner_angle", True))
        sphere = self.raw.get("sphere", {})
        self.sphere_radius = float(sphere.get("radius", 0.10))
        self.sphere_search_margin = float(sphere.get("search_margin", 0.15))
        self.sphere_max_forward = float(sphere.get("max_forward_distance", 2.0))
        self.sphere_max_lateral = float(sphere.get("max_lateral_offset", 0.6))
        spec = robot_spec(self.mounts_path)
        self.robot_box_size = list(spec["box"])
        self.robot_cylinder_size = list(spec["cylinder"])
        shape = spec["shape"]
        if shape == "box":
            self.set_robot(shape, self.robot_box_size)
        else:
            self.set_robot("cylinder", self.robot_cylinder_size)

    def size_for_shape(self, shape: str):
        if shape == "box":
            return list(self.robot_box_size)
        return list(self.robot_cylinder_size)

    def set_robot(self, shape: str, size):
        self.robot_shape = shape
        self.robot_size = [float(value) for value in size]
        self.robot_height = robot_height(shape, self.robot_size)
        self.footprint = robot_footprint(shape, self.robot_size)
        if shape == "box":
            self.robot_box_size = list(self.robot_size)
        else:
            self.robot_cylinder_size = list(self.robot_size)

    def camera(self, name: str) -> CameraInfo:
        for camera in self.cameras:
            if camera.name == name:
                return camera
        raise KeyError(name)

    def initial_extrinsics(self) -> Dict[str, Extrinsic]:
        return {camera.name: camera.initial for camera in self.cameras}

    def sphere_center_height(self, top_height: float) -> float:
        """Sphere center height in base_link."""
        return top_height - self.sphere_radius - self.base_link_height


# ---------------------------------------------------------------- session


@dataclass
class PoseRecord:
    name: str
    type: str = CORNER
    enable: bool = True
    corner: str = "corner0"
    d_a: float = float("nan")
    d_b: float = float("nan")
    theta_deg: float = float("nan")
    front: float = float("nan")
    rear: float = float("nan")
    baseline: float = float("nan")
    sphere_top_height: float = float("nan")
    source: str = ""
    lidar_rms_a: float = float("nan")
    lidar_rms_b: float = float("nan")
    clouds: Dict[str, str] = field(default_factory=dict)

    def theta(self) -> Optional[float]:
        """theta in radians, from theta_deg or from the front / rear distances; None when unmeasured."""
        return resolve_theta(self.theta_deg, self.front, self.rear, self.baseline)

    def has_measurements(self) -> bool:
        if self.type == GROUND:
            return bool(self.clouds)
        if self.type == SPHERE:
            return math.isfinite(self.sphere_top_height)
        return math.isfinite(self.d_a) and math.isfinite(self.d_b) and self.theta() is not None


def resolve_theta(theta_deg, front, rear, baseline) -> Optional[float]:
    if math.isfinite(theta_deg):
        return math.radians(theta_deg)
    if math.isfinite(front) and math.isfinite(rear) and math.isfinite(baseline) and baseline > 0.0:
        # front/rear are ranges along base y, perpendicular to the baseline, so the angle is atan.
        return math.atan((rear - front) / baseline)
    return None


def urdf_joint(joint: str, frame: str, base_frame: str, xyz, rpy) -> str:
    xyz = np.asarray(xyz, float)
    rpy = np.asarray(rpy, float)
    return ("<joint name=\"%s\" type=\"fixed\">\n"
            "    <origin xyz=\"%.4f %.4f %.4f\" rpy=\"%.5f %.5f %.5f\" />\n"
            "    <child link=\"%s\" />\n"
            "    <parent link=\"%s\"/>\n"
            "</joint>\n\n" % (joint, xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2], frame, base_frame))


class Session:
    """A robot calibration project. Each camera has a subdirectory for cloud_calibration.

    New projects write robot.yaml and cameras/<name>/. A directory that only has
    session_setup.yaml is opened as a one-camera legacy session until a second camera is added.
    """

    def __init__(self, directory: str):
        self.root = os.path.abspath(os.path.expanduser(directory))
        self.current = ""
        self._refresh_current()

    @property
    def directory(self) -> str:
        """Working directory passed to capture_corner / calibrate_* for the current camera."""
        if self.is_robot_project() and self.current:
            return self.camera_dir(self.current)
        return self.root

    @directory.setter
    def directory(self, value: str):
        self.root = os.path.abspath(os.path.expanduser(value))
        self._refresh_current()

    def path(self, name: str) -> str:
        return os.path.join(self.directory, name)

    def root_path(self, name: str) -> str:
        return os.path.join(self.root, name)

    def camera_dir(self, name: str) -> str:
        return os.path.join(self.root, CAMERAS_DIR, name)

    def is_robot_project(self) -> bool:
        return os.path.isfile(self.root_path(ROBOT_FILE))

    def is_legacy(self) -> bool:
        return (not self.is_robot_project()) and os.path.isfile(self.root_path(SETUP_FILE))

    def _read_yaml(self, path: str) -> Optional[dict]:
        if not os.path.exists(path):
            return None
        with open(path) as stream:
            return yaml.safe_load(stream) or {}

    def _write_yaml(self, path: str, document: dict):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w") as stream:
            yaml.safe_dump(document, stream, sort_keys=False, allow_unicode=True)
        os.replace(temporary, path)

    def robot_document(self) -> dict:
        return self._read_yaml(self.root_path(ROBOT_FILE)) or {}

    def camera_entries(self) -> List[dict]:
        if self.is_robot_project():
            return [dict(node) for node in (self.robot_document().get("cameras") or []) if node.get("camera")]
        setup = self._read_yaml(self.root_path(SETUP_FILE))
        return [setup] if setup and setup.get("camera") else []

    def camera_names(self) -> List[str]:
        return [str(entry["camera"]) for entry in self.camera_entries()]

    def _refresh_current(self):
        names = self.camera_names()
        if self.is_robot_project():
            current = str(self.robot_document().get("current") or "")
            self.current = current if current in names else (names[0] if names else "")
        elif names:
            self.current = names[0]
        else:
            self.current = ""

    def set_current(self, name: str):
        if name not in self.camera_names():
            raise KeyError(name)
        self.current = name
        if self.is_robot_project():
            document = self.robot_document()
            document["current"] = name
            self._write_yaml(self.root_path(ROBOT_FILE), document)

    def _migrate_root_to_camera(self, name: str):
        destination = self.camera_dir(name)
        os.makedirs(destination, exist_ok=True)
        for entry in os.listdir(self.root):
            if entry in (CAMERAS_DIR, ROBOT_FILE):
                continue
            source = os.path.join(self.root, entry)
            target = os.path.join(destination, entry)
            if os.path.exists(target):
                continue
            shutil.move(source, target)

    def _camera_entry(self, camera: LibraryCamera, mount: Mount) -> dict:
        return {
            "camera": mount.camera_name,
            "camera_model": camera.name,
            "mount": mount.name,
            "topic": mount.camera_topic,
            "joint": mount.camera_joint,
            "frame": mount.camera_frame,
            "fov_deg": [float(value) for value in camera.fov_deg],
        }

    def load_records(self) -> List[PoseRecord]:
        path = self.path(MEASUREMENT_FILE)
        if not os.path.exists(path):
            return []
        with open(path) as stream:
            root = yaml.safe_load(stream) or {}
        records = []
        for node in root.get("poses") or []:
            record = PoseRecord(name=str(node["name"]), type=node.get("type", CORNER),
                                enable=bool(node.get("enable", True)))
            if record.type == SPHERE:
                record.sphere_top_height = nan_if_none(node.get("sphere_top_height"))
            elif record.type != GROUND:
                record.corner = str(node.get("corner", "corner0"))
                record.d_a = nan_if_none(node.get("d_a"))
                record.d_b = nan_if_none(node.get("d_b"))
                record.theta_deg = nan_if_none(node.get("theta_deg"))
                theta_from = node.get("theta_from") or {}
                record.front = nan_if_none(theta_from.get("front"))
                record.rear = nan_if_none(theta_from.get("rear"))
                record.baseline = nan_if_none(theta_from.get("baseline"))
                record.source = str(node.get("source", "") or "")
                rms = node.get("lidar_rms") or {}
                record.lidar_rms_a = nan_if_none(rms.get("a"))
                record.lidar_rms_b = nan_if_none(rms.get("b"))
            record.clouds = {str(k): str(v) for k, v in (node.get("clouds") or {}).items()}
            records.append(record)
        return records

    def save_records(self, records: List[PoseRecord]):
        poses = []
        for record in records:
            node = {"name": record.name, "type": record.type, "enable": bool(record.enable)}
            if record.type == SPHERE:
                node["sphere_top_height"] = none_if_nan(record.sphere_top_height)
            elif record.type != GROUND:
                node["corner"] = record.corner
                node["d_a"] = none_if_nan(record.d_a)
                node["d_b"] = none_if_nan(record.d_b)
                if math.isfinite(record.front) or math.isfinite(record.rear):
                    node["theta_from"] = {"front": none_if_nan(record.front), "rear": none_if_nan(record.rear),
                                          "baseline": none_if_nan(record.baseline)}
                else:
                    node["theta_deg"] = none_if_nan(record.theta_deg)
                if record.source:
                    node["source"] = record.source
                if math.isfinite(record.lidar_rms_a) or math.isfinite(record.lidar_rms_b):
                    node["lidar_rms"] = {"a": none_if_nan(record.lidar_rms_a), "b": none_if_nan(record.lidar_rms_b)}
            node["clouds"] = dict(record.clouds)
            poses.append(node)
        text = yaml.safe_dump({"poses": poses}, sort_keys=False, allow_unicode=True, default_flow_style=False)
        temporary = self.path(MEASUREMENT_FILE + ".tmp")
        with open(temporary, "w") as stream:
            stream.write(MEASUREMENT_HEADER + text)
        os.replace(temporary, self.path(MEASUREMENT_FILE))

    def delete_pose(self, records: List[PoseRecord], name: str) -> List[PoseRecord]:
        """Removes a pose from measurements.yaml together with its clouds."""
        remaining = []
        for record in records:
            if record.name != name:
                remaining.append(record)
                continue
            for file_name in record.clouds.values():
                path = self.path(file_name)
                if os.path.exists(path):
                    os.remove(path)
                if file_name.endswith(".pcd"):
                    ply = os.path.splitext(path)[0] + ".ply"
                    if os.path.exists(ply):
                        os.remove(ply)
            lidar = self.path(record.name + "_lidar.csv")
            if os.path.exists(lidar):
                os.remove(lidar)
        self.save_records(remaining)
        return remaining

    def load_setup(self) -> Optional[dict]:
        """Current camera as the old session_setup.yaml document."""
        if self.is_robot_project():
            document = self.robot_document()
            for entry in document.get("cameras") or []:
                if entry.get("camera") == self.current:
                    setup = dict(entry)
                    setup["robot"] = document.get("robot") or {}
                    return setup
            return None
        return self._read_yaml(self.root_path(SETUP_FILE))

    def save_setup(self, camera: LibraryCamera, mount: Mount, shape: str, size):
        """Add or update one camera in the robot project and make it current."""
        name = mount.camera_name
        robot = {"shape": shape, "size": [round(float(value), 4) for value in size]}
        kept = []
        if self.is_legacy():
            previous_setup = self._read_yaml(self.root_path(SETUP_FILE)) or {}
            previous = str(previous_setup.get("camera") or "")
            self._migrate_root_to_camera(previous or name)
            if previous and previous != name:
                kept.append({key: value for key, value in previous_setup.items() if key != "robot"})
        elif not self.is_robot_project():
            leftover = [entry for entry in os.listdir(self.root)
                        if entry not in (CAMERAS_DIR, ROBOT_FILE) and not entry.startswith(".")]
            if leftover:
                self._migrate_root_to_camera(name)
        os.makedirs(self.camera_dir(name), exist_ok=True)
        names = {name}
        entries = []
        for entry in kept + self.camera_entries():
            camera_name = str(entry.get("camera") or "")
            if not camera_name or camera_name in names:
                continue
            names.add(camera_name)
            entries.append(entry)
        entries.append(self._camera_entry(camera, mount))
        self._write_yaml(self.root_path(ROBOT_FILE), {"robot": robot, "cameras": entries, "current": name})
        self.current = name
        setup_path = os.path.join(self.camera_dir(name), SETUP_FILE)
        self._write_yaml(setup_path, {**self._camera_entry(camera, mount), "robot": robot})

    def camera_config_path(self, name: Optional[str] = None) -> str:
        name = name or self.current
        if self.is_robot_project() and name:
            return os.path.join(self.camera_dir(name), CAMERA_CONFIG_FILE)
        return self.root_path(CAMERA_CONFIG_FILE)

    def load_result(self, file_name: str) -> Optional[dict]:
        return self._read_yaml(self.path(file_name))

    def load_result_for(self, camera: str, file_name: str) -> Optional[dict]:
        if self.is_robot_project():
            return self._read_yaml(os.path.join(self.camera_dir(camera), file_name))
        if camera and camera != self.current:
            return None
        return self._read_yaml(self.root_path(file_name))

    def result_time(self, file_name: str) -> float:
        path = self.path(file_name)
        return os.path.getmtime(path) if os.path.exists(path) else 0.0

    def result_time_for(self, camera: str, file_name: str) -> float:
        loaded = self.load_result_for(camera, file_name)
        if loaded is None:
            return 0.0
        path = (os.path.join(self.camera_dir(camera), file_name) if self.is_robot_project()
                else self.root_path(file_name))
        return os.path.getmtime(path) if os.path.exists(path) else 0.0


def result_extrinsics(result: Optional[dict]) -> Dict[str, Extrinsic]:
    if not result:
        return {}
    return {node["name"]: Extrinsic(np.array(node["xyz"], float), np.array(node["rpy"], float))
            for node in result.get("cameras", [])}


# One row per calibration method: capture mode, result file, short name for reminders.
# A new method is another row. Corner solves x, y and rpy; the sphere solves z.
# Ground solves roll, pitch and z, and is only used by mounts that list it.
CALIBRATION_METHODS = (
    (CORNER, CORNER_RESULT_FILE, "墙角"),
    (SPHERE, HEIGHT_RESULT_FILE, "z"),
    (GROUND, GROUND_RESULT_FILE, "地面"),
)


def _copy_extrinsic(extrinsic: Extrinsic) -> Extrinsic:
    return Extrinsic(np.array(extrinsic.xyz, float), np.array(extrinsic.rpy, float))


def calibrated_extrinsics(initial: Dict[str, Extrinsic], corner: Optional[dict],
                          height: Optional[dict], ground: Optional[dict] = None) -> Dict[str, Extrinsic]:
    """One pose per camera from whatever calibration results exist.

    Corner replaces x, y and rpy and leaves z alone. Height replaces z. Height alone also
    keeps the x, y and rpy stored in that result, because those are the values z was solved with.
    Ground replaces roll, pitch and z, and leaves x, y and yaw from the corner result.
    """
    merged = {name: _copy_extrinsic(extrinsic) for name, extrinsic in initial.items()}
    corner_poses = result_extrinsics(corner)
    height_poses = result_extrinsics(height)
    ground_poses = result_extrinsics(ground)
    for name, solved in corner_poses.items():
        base = merged.get(name)
        xyz = np.array(solved.xyz, float)
        if base is not None:
            xyz[2] = base.xyz[2]
        merged[name] = Extrinsic(xyz, np.array(solved.rpy, float))
    for name, solved in height_poses.items():
        if name in corner_poses and name in merged:
            xyz = np.array(merged[name].xyz, float)
            xyz[2] = float(solved.xyz[2])
            merged[name] = Extrinsic(xyz, np.array(merged[name].rpy, float))
        else:
            merged[name] = _copy_extrinsic(solved)
    for name, solved in ground_poses.items():
        base = merged.get(name)
        if base is None:
            merged[name] = _copy_extrinsic(solved)
            continue
        xyz = np.array(base.xyz, float)
        xyz[2] = float(solved.xyz[2])
        rpy = np.array(base.rpy, float)
        rpy[0] = float(solved.rpy[0])
        rpy[1] = float(solved.rpy[1])
        merged[name] = Extrinsic(xyz, rpy)
    return merged


def load_camera_session_config(session: Session, gui_path: str, name: str) -> Optional[CalibrationConfig]:
    entry = next((item for item in session.camera_entries() if item.get("camera") == name), None)
    path = session.camera_config_path(name)
    if not entry or not os.path.isfile(path):
        return None
    fov = tuple(entry.get("fov_deg") or default_fov())
    return CalibrationConfig(path, gui_path, {name: fov})


def camera_method_labels(session: Session, name: str) -> List[str]:
    return [label for _mode, filename, label in CALIBRATION_METHODS
            if session.result_time_for(name, filename) > 0]


def camera_has_result(session: Session, name: str) -> bool:
    return bool(camera_method_labels(session, name))


def camera_calibrated_extrinsics(session: Session, gui_path: str, name: str) -> Dict[str, Extrinsic]:
    """Merged extrinsics of one camera in a robot project (or the legacy session)."""
    config = load_camera_session_config(session, gui_path, name)
    if config is None:
        return {}
    return calibrated_extrinsics(config.initial_extrinsics(),
                                 session.load_result_for(name, CORNER_RESULT_FILE),
                                 session.load_result_for(name, HEIGHT_RESULT_FILE),
                                 session.load_result_for(name, GROUND_RESULT_FILE))


def robot_urdf(session: Session, gui_path: str, base_frame: str = "base_link") -> str:
    parts = []
    for entry in session.camera_entries():
        name = str(entry["camera"])
        if not camera_has_result(session, name):
            continue
        pose = camera_calibrated_extrinsics(session, gui_path, name).get(name)
        if pose is None:
            continue
        parts.append(urdf_joint(entry.get("joint", name + "_joint"), entry.get("frame", name + "_link"),
                                base_frame, pose.xyz, pose.rpy))
    return "".join(parts)


def write_robot_result(session: Session, gui_path: str, base_frame: str = "base_link") -> dict:
    cameras = []
    for entry in session.camera_entries():
        name = str(entry["camera"])
        if not camera_has_result(session, name):
            continue
        pose = camera_calibrated_extrinsics(session, gui_path, name).get(name)
        if pose is None:
            continue
        cameras.append({
            "name": name,
            "joint": entry.get("joint", name + "_joint"),
            "frame": entry.get("frame", name + "_link"),
            "xyz": [round(float(value), 6) for value in pose.xyz],
            "rpy": [round(float(value), 6) for value in pose.rpy],
        })
    document = {"cameras": cameras, "urdf": robot_urdf(session, gui_path, base_frame)}
    if session.is_robot_project():
        session._write_yaml(session.root_path(ROBOT_RESULT_FILE), document)
    return document


def corner_result_changes(result: Optional[dict], records: List[PoseRecord]) -> List[str]:
    """Differences between the corner poses used by calibration_result.yaml and the current measurements."""
    if not result:
        return []
    used = {pose["name"]: pose for pose in result.get("poses") or []}
    current = {r.name: r for r in records if r.type == CORNER and r.enable and r.has_measurements()}
    changes = ["新增 " + name for name in sorted(set(current) - set(used))]
    changes += ["移除或停用 " + name for name in sorted(set(used) - set(current))]
    for name in sorted(set(used) & set(current)):
        pose, record = used[name], current[name]
        if (pose["corner"] != record.corner
                or abs(pose["d_a"][0] - record.d_a) > 1e-4
                or abs(pose["d_b"][0] - record.d_b) > 1e-4
                or abs(pose["theta_deg"][0] - math.degrees(record.theta())) > 1e-3):
            changes.append("修改 " + name)
    return changes


def height_result_changes(result: Optional[dict], records: List[PoseRecord]) -> List[str]:
    """Differences between the sphere poses used by height_result.yaml and the current measurements."""
    if not result or "poses" not in result:
        return []
    used = {pose["name"]: pose["sphere_top_height"] for pose in result["poses"] or []}
    current = {r.name: r.sphere_top_height for r in records if r.type == SPHERE and r.enable and r.has_measurements()}
    changes = ["新增 " + name for name in sorted(set(current) - set(used))]
    changes += ["移除或停用 " + name for name in sorted(set(used) - set(current))]
    changes += ["修改 " + name for name in sorted(set(used) & set(current)) if abs(used[name] - current[name]) > 1e-5]
    return changes


def corner_angles(result: Optional[dict]) -> Dict[str, float]:
    """Calibrated corner angles in degrees from calibration_result.yaml."""
    if not result:
        return {}
    return {str(name): float(node["angle_deg"]) for name, node in (result.get("corners") or {}).items()}


# ---------------------------------------------------------------- corner geometry


def wall_normals(phi: float) -> np.ndarray:
    """Inward normals of walls A and B in W."""
    return np.array([[0.0, 1.0, 0.0], [math.sin(phi), -math.cos(phi), 0.0]])


def base_in_corner(d_a: float, d_b: float, theta: float, phi: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation and translation of base_link in W."""
    translation = np.array([(d_b + math.cos(phi) * d_a) / math.sin(phi), d_a, 0.0])
    return rot_z(math.pi + theta), translation


def facing_theta(d_a: float, d_b: float, phi: float) -> float:
    """theta that points base x exactly at the corner line."""
    _, t = base_in_corner(d_a, d_b, 0.0, phi)
    return wrap_angle(math.atan2(-t[1], -t[0]) - math.pi)


@dataclass
class WallView:
    area: float = 0.0
    points: float = 0.0
    hits: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def predict_corner_view(config: CalibrationConfig, camera: CameraInfo, extrinsic: Extrinsic, d_a: float,
                        d_b: float, theta: float, phi: float) -> List[WallView]:
    """Visible area of walls A and B for one camera, after the same filters as the segmentation."""
    rotation_wb, translation_wb = base_in_corner(d_a, d_b, theta, phi)
    rays_c, solid = camera_rays(camera.fov_deg)
    rays = rays_c @ (rotation_wb @ extrinsic.rotation).T
    origin = rotation_wb @ extrinsic.xyz + translation_wb
    normals = wall_normals(phi)
    best = np.full(len(rays), np.inf)
    wall = np.full(len(rays), -1)
    for index in (0, 1):
        normal = normals[index]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(normal @ origin) / (rays @ normal)
        hit = origin + t[:, None] * rays
        valid = np.isfinite(t) & (t > 0) & (hit @ normals[1 - index] >= -1e-9)
        closer = valid & (t < best)
        best = np.where(closer, t, best)
        wall = np.where(closer, index, wall)
    floor = -config.base_link_height
    views = []
    for index in (0, 1):
        t = best[wall == index]
        r = rays[wall == index]
        hit = origin + t[:, None] * r
        cos_incidence = np.abs(r @ normals[index])
        keep = ((t >= config.min_range) & (t <= config.max_range) & (hit[:, 2] >= config.height_range[0])
                & (hit[:, 2] <= config.height_range[1]) & (hit[:, 2] >= floor)
                & (np.hypot(hit[:, 0], hit[:, 1]) > config.corner_margin)
                & (cos_incidence >= math.cos(math.radians(config.max_incidence_deg))))
        area = float(np.sum(t[keep] ** 2 * solid[wall == index][keep] / cos_incidence[keep]))
        views.append(WallView(area=area, points=area / config.voxel_leaf_size ** 2, hits=hit[keep]))
    return views


@dataclass
class Check:
    level: str
    text: str


def corner_pose_checks(config: CalibrationConfig, extrinsics: Dict[str, Extrinsic], d_a: float, d_b: float,
                       theta: Optional[float], phi: float) -> Tuple[List[Check], Dict[str, List[WallView]]]:
    """Plausibility of a corner pose, and the predicted wall view of each camera."""
    checks: List[Check] = []
    views: Dict[str, List[WallView]] = {}
    gui = config.gui.get("corner_check", {})
    if not (math.isfinite(d_a) and math.isfinite(d_b)):
        checks.append(Check(ERROR, "需要测量d_a和d_b"))
        return checks, views
    if theta is None:
        checks.append(Check(ERROR, "需要theta(直接测量角度或通过前后距离换算)"))
        return checks, views
    low, high = gui.get("distance_range", [0.6, 2.0])
    for label, value in (("d_a", d_a), ("d_b", d_b)):
        if value < low or value > high:
            checks.append(Check(WARN, "%s = %.2f m 超出推荐范围 %.1f ~ %.1f m" % (label, value, low, high)))
    theta_low, theta_high = gui.get("theta_range_deg", [35.0, 55.0])
    theta_deg = math.degrees(theta)
    if theta_deg < theta_low or theta_deg > theta_high:
        checks.append(Check(WARN, "theta = %.1f° 超出推荐范围 %.0f° ~ %.0f°，有一面墙会接近掠射"
                            % (theta_deg, theta_low, theta_high)))
    facing_error = math.degrees(wrap_angle(theta - facing_theta(d_a, d_b, phi)))
    if abs(facing_error) > gui.get("max_facing_error_deg", 15.0):
        checks.append(Check(WARN, "机器人朝向偏离墙角方向 %.1f°（正对墙角时 theta = %.1f°）"
                            % (facing_error, theta_deg - facing_error)))
    rotation, translation = base_in_corner(d_a, d_b, theta, phi)
    footprint = config.footprint @ rotation[:2, :2].T + translation[:2]
    normals = wall_normals(phi)[:, :2]
    if np.any(footprint @ normals[0] < 0.0) or np.any(footprint @ normals[1] < 0.0):
        checks.append(Check(ERROR, "按测量值底盘会穿过墙面，检查 d_a / d_b / theta 是否量错或填反"))
    point_margin = gui.get("point_margin", 2.0)
    for camera in config.cameras:
        extrinsic = extrinsics.get(camera.name, camera.initial)
        views[camera.name] = predict_corner_view(config, camera, extrinsic, d_a, d_b, theta, phi)
        for label, view in zip("AB", views[camera.name]):
            if view.points < config.min_wall_points * point_margin:
                checks.append(Check(WARN, "%s 预计只能看到墙 %s 约 %.2f m²（约 %d 点，需要 %d）"
                                    % (camera.name, label, view.area, view.points, config.min_wall_points)))
    if not checks:
        checks.append(Check(OK, "位姿合理，两个相机都能看到两面墙"))
    return checks, views


def matched_recommendations(recommended: List[tuple], records: List[PoseRecord],
                            tolerance: Optional[dict] = None) -> List[Optional[str]]:
    """For each recommended corner pose, the name of a captured pose that matches it."""
    tolerance = tolerance or {}
    distance = tolerance.get("distance", 0.25)
    angle = tolerance.get("theta_deg", 6.0)
    matches = []
    for d_a, d_b, theta_deg in recommended:
        match = None
        for record in records:
            theta = record.theta()
            if (record.type == CORNER and record.enable and record.has_measurements()
                    and abs(record.d_a - d_a) < distance and abs(record.d_b - d_b) < distance
                    and abs(math.degrees(theta) - theta_deg) < angle):
                match = record.name
                break
        matches.append(match)
    return matches


def corner_progress(config: CalibrationConfig, records: List[PoseRecord]) -> List[Check]:
    gui = config.gui.get("corner_check", {})
    poses = [r for r in records if r.type == CORNER and r.enable and r.has_measurements()]
    corners = sorted({r.corner for r in poses})
    checks = []
    min_poses = gui.get("min_poses", 4)
    min_corners = gui.get("min_corners", 2)
    checks.append(Check(OK if len(poses) >= min_poses else WARN,
                        "有效墙角位姿 %d / 建议 %d" % (len(poses), min_poses)))
    checks.append(Check(OK if len(corners) >= min_corners else WARN,
                        "墙角数 %d / 建议 %d（%s）" % (len(corners), min_corners, ", ".join(corners) or "无")))
    if poses:
        thetas = [math.degrees(r.theta()) for r in poses]
        distances = [math.hypot(r.d_a, r.d_b) for r in poses]
        checks.append(Check(OK if max(thetas) - min(thetas) >= 8.0 else WARN,
                            "theta 范围 %.1f° ~ %.1f°（建议跨度 ≥ 8°）" % (min(thetas), max(thetas))))
        checks.append(Check(OK if max(distances) - min(distances) >= 0.4 else WARN,
                            "到墙角距离 %.2f ~ %.2f m（建议跨度 ≥ 0.4 m）" % (min(distances), max(distances))))
    missing = [r.name for r in records if r.type == CORNER and r.enable and not r.has_measurements()]
    if missing:
        checks.append(Check(ERROR, "缺少测量值: " + ", ".join(missing)))
    return checks


# ---------------------------------------------------------------- sphere geometry


def sphere_visible(config: CalibrationConfig, camera: CameraInfo, extrinsic: Extrinsic,
                   centers: np.ndarray, radius: Optional[float] = None) -> np.ndarray:
    """Whether a sphere at each base_link center lies fully inside the camera view and the search window."""
    radius = config.sphere_radius if radius is None else radius
    local = (centers - extrinsic.xyz) @ extrinsic.rotation
    distance = np.linalg.norm(local, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = np.arcsin(np.clip(radius / distance, 0.0, 1.0))
        azimuth = np.abs(np.arctan2(local[..., 0], local[..., 2]))
        elevation = np.abs(np.arctan2(local[..., 1], local[..., 2]))
    h, v = math.radians(camera.fov_deg[0]) / 2, math.radians(camera.fov_deg[1]) / 2
    return ((local[..., 2] > 0) & (distance > radius) & (azimuth + alpha <= h) & (elevation + alpha <= v)
            & (distance - radius >= config.min_range) & (distance + radius <= config.max_range)
            & (centers[..., 0] > 0) & (centers[..., 0] < config.sphere_max_forward)
            & (np.abs(centers[..., 1]) < config.sphere_max_lateral))


def sphere_zone_grid(config: CalibrationConfig, camera: CameraInfo, extrinsic: Extrinsic, plane: str,
                     fixed: float, extent: Tuple[float, float, float, float], step=0.02,
                     radius: Optional[float] = None):
    """Visibility on a grid: plane 'xy' at height fixed, or 'xz' at lateral offset fixed."""
    a = np.arange(extent[0], extent[1] + step / 2, step)
    b = np.arange(extent[2], extent[3] + step / 2, step)
    aa, bb = np.meshgrid(a, b)
    if plane == "xy":
        centers = np.stack([aa, bb, np.full_like(aa, fixed)], axis=-1)
    else:
        centers = np.stack([aa, np.full_like(aa, fixed), bb], axis=-1)
    return a, b, sphere_visible(config, camera, extrinsic, centers, radius)


def sphere_hint(config: CalibrationConfig, camera: CameraInfo, extrinsic: Extrinsic,
                center_height: float, radius: Optional[float] = None) -> Optional[Tuple[float, float]]:
    """Forward distance range in which a sphere on the base x axis is fully visible."""
    x = np.arange(0.05, config.sphere_max_forward, 0.01)
    centers = np.stack([x, np.zeros_like(x), np.full_like(x, center_height)], axis=-1)
    visible = sphere_visible(config, camera, extrinsic, centers, radius)
    if not visible.any():
        return None
    return float(x[visible].min()), float(x[visible].max())


def recommended_sphere_plan(config: CalibrationConfig, camera: CameraInfo, extrinsic: Extrinsic,
                            base_link_height: float, diameter: float = 0.2):
    """Center height above the floor and three (x, y) positions from the FOV and mount pose.

    The reference center is the middle of the optical-axis segment where a sphere of this diameter is
    fully visible. The three positions spread across the forward range at that height.
    """
    radius = diameter / 2.0
    axis = extrinsic.rotation[:, 2]
    origin = np.asarray(extrinsic.xyz, dtype=float)
    travel = np.arange(0.05, config.max_range, 0.01)
    points = origin + travel[:, None] * axis
    visible = sphere_visible(config, camera, extrinsic, points, radius)
    if not np.any(visible):
        return None
    mid = float(travel[visible][len(travel[visible]) // 2])
    center = origin + mid * axis
    height = float(center[2] + base_link_height)
    hint = sphere_hint(config, camera, extrinsic, float(center[2]), radius)
    positions = []
    if hint:
        positions = recommended_sphere_positions(
            config, [camera], {camera.name: extrinsic}, float(center[2]), radius, *hint)
    return height, positions


def recommended_sphere_positions(config: CalibrationConfig, cameras: List[CameraInfo],
                                 extrinsics: Dict[str, Extrinsic], center_height: float, radius: float,
                                 near: float, far: float) -> List[Tuple[float, float]]:
    """Three sphere centers spread across the visible forward range, with a small lateral offset."""
    span = max(0.0, far - near)
    proposals = (
        (near + 0.25 * span, 0.0),
        (near + 0.50 * span, 0.12),
        (near + 0.75 * span, -0.12),
    )
    positions = []
    for forward, lateral in proposals:
        chosen = None
        for offset in (lateral, 0.0):
            point = np.array([[forward, offset, center_height]])
            if all(bool(sphere_visible(config, camera, extrinsics.get(camera.name, camera.initial), point, radius)[0])
                   for camera in cameras):
                chosen = (float(forward), float(offset))
                break
        if chosen is not None:
            positions.append(chosen)
    return positions


# ---------------------------------------------------------------- tool command lines


def capture_command(config_path: str, session: Session, mode: str, record: PoseRecord,
                    extrinsics_path: Optional[str] = None) -> List[str]:
    args = ["rosrun", "cloud_calibration", "capture_corner", "--once", "--mode", mode, "--config", config_path,
            "--output", session.directory]
    if mode == SPHERE:
        args += ["--top-height", repr(record.sphere_top_height)]
        if extrinsics_path:
            args += ["--extrinsics", extrinsics_path]
        return args
    if mode == GROUND:
        return args
    args += ["--corner", record.corner, "--d-a", repr(record.d_a), "--d-b", repr(record.d_b)]
    if math.isfinite(record.front):
        args += ["--theta-from", repr(record.front), repr(record.rear), repr(record.baseline)]
    else:
        args += ["--theta", repr(record.theta_deg)]
    return args
