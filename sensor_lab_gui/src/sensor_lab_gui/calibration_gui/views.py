"""Matplotlib views of the robot, the calibration targets and the live clouds."""

import math
from typing import Dict, List, Optional

import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Polygon
import numpy as np

from .lidar_measure import LidarMeasurement
from .model import (CalibrationConfig, Extrinsic, PoseRecord, WallView, base_in_corner, sphere_zone_grid,
                    wall_normals)

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

CAMERA_COLORS = ["tab:blue", "tab:orange", "tab:purple", "tab:brown"]
WALL_COLOR = "#555555"


def camera_color(index: int) -> str:
    return CAMERA_COLORS[index % len(CAMERA_COLORS)]


def draw_camera_marker(axes, origin, direction, color, label=None, length=0.35):
    """Camera as a disc at the mount, with an arrow along the optical axis in this view."""
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    axes.plot(origin[0], origin[1], "o", color=color, ms=8, zorder=7, label=label)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return
    tip = origin + direction / norm * length
    axes.annotate("", xy=tip, xytext=origin, arrowprops=dict(arrowstyle="->", color=color, lw=1.5), zorder=6)


def draw_footprint(axes, config: CalibrationConfig, rotation, translation, **style):
    corners = config.footprint @ rotation[:2, :2].T + translation[:2]
    axes.add_patch(Polygon(corners, closed=True, **style))


def draw_axes(axes, rotation, translation, length=0.25):
    origin = translation[:2]
    for column, color in ((0, "red"), (1, "green")):
        tip = rotation[:2, column] * length
        axes.annotate("", xy=origin + tip, xytext=origin,
                      arrowprops=dict(arrowstyle="->", color=color, lw=2), zorder=6)
    axes.plot(*origin, "ko", ms=4, zorder=7)


def dimension(axes, start, end, label, color, offset=(0.0, 0.0)):
    axes.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="<->", color=color, lw=1.4), zorder=5)
    middle = (np.asarray(start) + np.asarray(end)) / 2 + np.asarray(offset)
    axes.text(middle[0], middle[1], label, color=color, fontsize=10, ha="center", va="center", zorder=8,
              bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def _to_corner(points: np.ndarray, rotation, translation) -> np.ndarray:
    return np.asarray(points, float) @ rotation[:2, :2].T + translation[:2]


def _draw_lidar_fit(axes, lidar: LidarMeasurement, rotation, translation):
    """Wall inliers and the fitted span. Left wall red, right wall green."""
    for inliers, color, name in ((lidar.inliers_a, "tab:red", "左墙激光点"),
                                 (lidar.inliers_b, "tab:green", "右墙激光点")):
        if inliers is None or len(inliers) == 0:
            continue
        pts = _to_corner(inliers, rotation, translation)
        axes.plot(pts[:, 0], pts[:, 1], ".", ms=5, color=color, zorder=6)
        # Dummy handle so the legend dot stays small (markerscale is for the tiny live cloud).
        axes.plot([], [], ".", ms=1.5, color=color, label=name)
        segment = _span_line(pts)
        if segment is not None:
            axes.plot(segment[:, 0], segment[:, 1], "-", color=color, lw=2.0, zorder=6)


def _span_line(points: np.ndarray) -> Optional[np.ndarray]:
    if points is None or len(points) < 2:
        return None
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    direction = axes[0]
    proj = (points - center) @ direction
    return np.vstack([center + proj.min() * direction, center + proj.max() * direction])


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, rows=1, columns=1):
        self.figure = Figure(figsize=(6, 5), tight_layout=True)
        super().__init__(self.figure)
        self.axes = [self.figure.add_subplot(rows, columns, i + 1) for i in range(rows * columns)]


class CornerView(PlotCanvas):
    """Top view of the corner frame W: walls, captured and recommended poses, the current pose with
    the measured quantities, the predicted wall coverage and the live clouds."""

    def __init__(self):
        super().__init__()
        self.figure.set_size_inches(6, 6)

    def draw_scene(self, config: CalibrationConfig, phi: float, current: Optional[PoseRecord],
                   views: Dict[str, List[WallView]], records: List[PoseRecord], selected: Optional[str],
                   recommended: List[tuple], matches: List[Optional[str]], live: Dict[str, np.ndarray],
                   extrinsics: Dict[str, Extrinsic], lidar: Optional[LidarMeasurement] = None):
        axes = self.axes[0]
        axes.clear()
        length = 3.0
        direction_b = np.array([math.cos(phi), math.sin(phi)])
        room = np.array([[0, 0], [length, 0], [length, length * 0.0] + direction_b * length,
                         direction_b * length])
        axes.add_patch(Polygon(room, closed=True, fc="#f4f4f0", ec="none", zorder=0))
        axes.plot([0, length], [0, 0], color=WALL_COLOR, lw=5, solid_capstyle="butt", zorder=2)
        axes.plot([0, direction_b[0] * length], [0, direction_b[1] * length], color=WALL_COLOR, lw=5,
                  solid_capstyle="butt", zorder=2)
        axes.text(2.2, -0.08, "墙 A（左）", ha="center", va="top", fontsize=11)
        tip_b = direction_b * 2.2 + np.array([-direction_b[1], direction_b[0]]) * 0.08
        axes.text(tip_b[0], tip_b[1], "墙 B（右）", ha="right", va="center", fontsize=11, rotation=90)
        axes.add_patch(Circle((0, 0), config.corner_margin, fc="none", ec="#bbbbbb", ls=":", zorder=1))
        axes.text(0.04, 0.04, "墙角", fontsize=9, color="#777777")

        for index, ((d_a, d_b, theta_deg), match) in enumerate(zip(recommended, matches)):
            rotation, translation = base_in_corner(d_a, d_b, math.radians(theta_deg), phi)
            color = "#2e9e44" if match else "#999999"
            draw_footprint(axes, config, rotation, translation, fc="none", ec=color, ls="--", lw=1.0, zorder=1)
            origin = translation[:2]
            heading = rotation[:2, 0]
            axes.annotate("", xy=origin + heading * 0.45, xytext=origin,
                          arrowprops=dict(arrowstyle="->", color=color, lw=1.6), zorder=2)
            side = np.array([-heading[1], heading[0]])
            label_at = origin + side * 0.16
            axes.text(label_at[0], label_at[1], "推荐%d%s" % (index + 1, " ✓" if match else ""),
                      color=color, fontsize=8, ha="center", va="center", zorder=2)

        for record in records:
            theta = record.theta()
            if record.type != "corner" or not record.has_measurements() or record is current:
                continue
            rotation, translation = base_in_corner(record.d_a, record.d_b, theta, phi)
            highlight = record.name == selected
            draw_footprint(axes, config, rotation, translation, fc="#ffcc66" if highlight else "#cfd8e8",
                           ec="#cc8800" if highlight else "#8899bb", alpha=0.9 if highlight else 0.5,
                           lw=1.5 if highlight else 0.8, zorder=3)
            axes.text(translation[0], translation[1] - 0.05, record.name, fontsize=7, ha="center",
                      color="#445577", zorder=3)

        if current is not None and current.has_measurements():
            theta = current.theta()
            rotation, translation = base_in_corner(current.d_a, current.d_b, theta, phi)
            for index, camera in enumerate(config.cameras):
                for view in views.get(camera.name, []):
                    if len(view.hits):
                        axes.plot(view.hits[:, 0], view.hits[:, 1], ".", ms=2, color=camera_color(index),
                                  alpha=0.25, zorder=2)
                points = live.get(camera.name)
                if points is not None and len(points):
                    extrinsic = extrinsics.get(camera.name, camera.initial)
                    world = extrinsic.to_base(points) @ rotation.T + translation
                    band = (world[:, 2] > config.height_range[0]) & (world[:, 2] < config.height_range[1])
                    axes.plot(world[band, 0], world[band, 1], ".", ms=1.5, color=camera_color(index), zorder=4,
                              label="%s 实时点云" % camera.name)
            draw_footprint(axes, config, rotation, translation, fc="#ffe9a8", ec="#aa7700", lw=1.5, zorder=5)
            draw_axes(axes, rotation, translation)
            origin = translation[:2]
            dimension(axes, origin, [origin[0], 0.0], "d_a = %.3f" % current.d_a, "#c0392b", offset=(0.18, 0))
            normal_b = wall_normals(phi)[1, :2]
            foot_b = origin - (origin @ normal_b) * normal_b
            dimension(axes, origin, foot_b, "d_b = %.3f" % current.d_b, "#2471a3", offset=(0, 0.1))
            radius = 0.35
            axes.plot([origin[0], origin[0] - radius * 1.3], [origin[1], origin[1]], color="#7d3c98", ls="--",
                      lw=1, zorder=5)
            axes.add_patch(Arc(origin, 2 * radius, 2 * radius, theta1=180.0, theta2=180.0 + math.degrees(theta),
                               color="#7d3c98", lw=1.5, zorder=5))
            middle = math.pi + theta / 2
            axes.text(origin[0] + (radius + 0.12) * math.cos(middle), origin[1] + (radius + 0.12) * math.sin(middle),
                      "θ = %.1f°" % math.degrees(theta), color="#7d3c98", fontsize=10, ha="center", va="center",
                      zorder=8, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            if lidar is not None:
                _draw_lidar_fit(axes, lidar, rotation, translation)
            has_lidar = lidar is not None and ((lidar.inliers_a is not None and len(lidar.inliers_a))
                                               or (lidar.inliers_b is not None and len(lidar.inliers_b)))
            if live or has_lidar:
                axes.legend(loc="upper right", fontsize=8, markerscale=6)
        else:
            axes.text(1.25, 2.25, "填写 d_a、d_b、theta 后\n显示机器人位姿、测量量和实时点云", ha="center",
                      va="center", fontsize=9, color="#666666")

        axes.set_aspect("equal")
        axes.set_xlim(-0.4, 2.6)
        axes.set_ylim(-0.4, 2.6)
        axes.grid(True, alpha=0.3)
        axes.set_xlabel("墙角坐标系 x (m)，沿墙 A")
        axes.set_ylabel("y (m)，离开墙 A")
        title = "俯视图：墙角坐标系"
        if lidar is not None and lidar.ok:
            title += "（雷达拟合）"
        else:
            title += "（点为预测覆盖 / 实时点云）"
        axes.set_title(title, fontsize=10)
        self.draw_idle()


def _side_zone_mid_x(side, center_height):
    """Midpoint of the forward distances where the side-view zone is visible at the sphere height."""
    near, far = None, None
    for forward, height, mask in side:
        if len(height) == 0 or not mask.any():
            continue
        row = int(np.argmin(np.abs(height - center_height)))
        visible = forward[mask[row]]
        if len(visible) == 0:
            continue
        low, high = float(visible.min()), float(visible.max())
        near = low if near is None else min(near, low)
        far = high if far is None else max(far, high)
    if near is None:
        return None
    return (near + far) / 2.0


class SphereView(PlotCanvas):
    """Top and side views in base_link with the region where the sphere is fully seen by each camera."""

    def __init__(self):
        super().__init__(1, 2)
        self._zones = {}

    def zones(self, config, extrinsics, center_height, radius):
        key = (center_height, radius, tuple(
            (name, tuple(e.xyz), tuple(e.rpy)) for name, e in sorted(extrinsics.items())))
        if key not in self._zones:
            top, side = [], []
            for camera in config.cameras:
                extrinsic = extrinsics.get(camera.name, camera.initial)
                top.append(sphere_zone_grid(config, camera, extrinsic, "xy", center_height, (0.0, 2.2, -1.0, 1.0),
                                            radius=radius))
                side.append(sphere_zone_grid(config, camera, extrinsic, "xz", 0.0, (0.0, 2.2, -0.2, 2.0),
                                             radius=radius))
            self._zones = {key: (top, side)}
        return self._zones[key]

    def draw_scene(self, config: CalibrationConfig, extrinsics: Dict[str, Extrinsic], center_height: Optional[float],
                   live: Dict[str, np.ndarray], centers: List[np.ndarray], radius: Optional[float] = None,
                   recommended: Optional[List[tuple]] = None):
        """centers: fitted sphere centers (x, y) in base_link from the last z calibration."""
        top_axes, side_axes = self.axes
        top_axes.clear()
        side_axes.clear()
        identity = np.eye(3)
        draw_footprint(top_axes, config, identity, np.zeros(3), fc="#ffe9a8", ec="#aa7700", lw=1.5, zorder=3)
        draw_axes(top_axes, identity, np.zeros(3))
        floor = -config.base_link_height
        side_axes.axhline(floor, color=WALL_COLOR, lw=3)
        side_axes.text(2.1, floor + 0.02, "地面", ha="right", va="bottom", fontsize=9)
        x_min, x_max = config.footprint[:, 0].min(), config.footprint[:, 0].max()
        side_axes.add_patch(Polygon([[x_min, 0.0], [x_max, 0.0], [x_max, config.robot_height], [x_min, config.robot_height]],
                                    fc="#ffe9a8", ec="#aa7700", zorder=3))

        radius = config.sphere_radius if radius is None else radius
        if center_height is not None:
            top, side = self.zones(config, extrinsics, center_height, radius)
            for index, camera in enumerate(config.cameras):
                color = camera_color(index)
                for axes, (a, b, mask) in ((top_axes, top[index]), (side_axes, side[index])):
                    if mask.any():
                        axes.contourf(a, b, mask.astype(float), levels=[0.5, 1.5], colors=[color], alpha=0.22)
                        axes.contour(a, b, mask.astype(float), levels=[0.5], colors=[color], linewidths=1)
            side_axes.axhline(center_height, color="#c0392b", ls="--", lw=1)
            side_axes.text(0.02, center_height + 0.02, "球心高度 %.3f m" % center_height, color="#c0392b",
                           fontsize=9)
            rod_x = _side_zone_mid_x(side, center_height)
            if rod_x is not None:
                side_axes.plot([rod_x, rod_x], [floor, center_height - radius], color="#333333", lw=3)
                side_axes.add_patch(Circle((rod_x, center_height), radius, fc="#e8e8e8", ec="#333333", zorder=4))
                side_axes.text(rod_x + radius + 0.03, center_height + radius, "示意：球 + 深色直杆", fontsize=8)

        for index, camera in enumerate(config.cameras):
            color = camera_color(index)
            extrinsic = extrinsics.get(camera.name, camera.initial)
            optical = extrinsic.rotation[:, 2]
            draw_camera_marker(top_axes, extrinsic.xyz[[0, 1]], optical[[0, 1]], color, label=camera.name)
            draw_camera_marker(side_axes, extrinsic.xyz[[0, 2]], optical[[0, 2]], color, label=camera.name)
            points = live.get(camera.name)
            if points is not None and len(points):
                base = extrinsic.to_base(points)
                if center_height is not None:
                    band = np.abs(base[:, 2] - center_height) < radius + config.sphere_search_margin
                else:
                    band = np.ones(len(base), bool)
                top_axes.plot(base[band, 0], base[band, 1], ".", ms=1.5, color=color, zorder=4)
                lateral = np.abs(base[:, 1]) < config.sphere_max_lateral
                side_axes.plot(base[lateral, 0], base[lateral, 2], ".", ms=1.5, color=color, zorder=4)
        for index, center in enumerate(centers):
            top_axes.plot(center[0], center[1], "x", color="black", ms=7, zorder=7,
                          label="已拟合的球心" if index == 0 else None)
        for index, (forward, lateral) in enumerate(recommended or [], 1):
            top_axes.plot(forward, lateral, "o", ms=9, mfc="none", mec="#1a7f37", mew=1.6, zorder=8,
                          label="推荐位置" if index == 1 else None)
            top_axes.text(forward + 0.04, lateral + 0.04, str(index), color="#1a7f37", fontsize=9, zorder=8)
        if config.cameras or centers or recommended:
            top_axes.legend(loc="upper right", fontsize=8)
        top_axes.set_aspect("equal")
        top_axes.set_xlim(-0.4, 2.2)
        top_axes.set_ylim(-1.0, 1.0)
        top_axes.grid(True, alpha=0.3)
        top_axes.set_xlabel("base_link x (m)")
        top_axes.set_ylabel("y (m)")
        top_axes.set_title("俯视图（球心高度处）：圆点为相机，箭头为光轴", fontsize=10)
        side_axes.set_aspect("equal")
        side_axes.set_xlim(-0.4, 2.2)
        side_axes.set_ylim(floor - 0.1, 2.0)
        side_axes.grid(True, alpha=0.3)
        side_axes.set_xlabel("base_link x (m)")
        side_axes.set_ylabel("z (m)")
        side_axes.set_title("侧视图（y = 0 处）：圆点为相机，箭头为光轴", fontsize=10)
        side_axes.legend(loc="upper right", fontsize=8)
        self.draw_idle()
