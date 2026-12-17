"""Matplotlib views of the robot, the calibration targets and the live clouds."""

import math
from typing import Dict, List, Optional

import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Polygon
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .model import (CalibrationConfig, Extrinsic, Mount, PoseRecord, WallView, base_in_corner, robot_height,
                    rpy_to_matrix, sphere_zone_grid, wall_normals)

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


def _box_faces(length, width, height):
    x, y = length / 2.0, width / 2.0
    vertices = np.array([[-x, -y, 0.0], [x, -y, 0.0], [x, y, 0.0], [-x, y, 0.0],
                         [-x, -y, height], [x, -y, height], [x, y, height], [-x, y, height]])
    quads = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    return [vertices[quad] for quad in quads]


def _cylinder_faces(radius, height, segments=32):
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    bottom = np.stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(segments)], axis=1)
    top = bottom + np.array([0.0, 0.0, height])
    faces = [bottom, top]
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append(np.vstack([bottom[index], bottom[nxt], top[nxt], top[index]]))
    return faces


def _frustum(origin, rotation, fov_deg, length):
    """Four corners of the field-of-view rectangle at `length` along the optical axis."""
    forward, right, down = rotation[:, 2], rotation[:, 0], rotation[:, 1]
    half_width = length * math.tan(math.radians(fov_deg[0]) / 2.0)
    half_height = length * math.tan(math.radians(fov_deg[1]) / 2.0)
    center = origin + forward * length
    return [center + sx * half_width * right + sy * half_height * down for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, rows=1, columns=1):
        self.figure = Figure(figsize=(6, 5), tight_layout=True)
        super().__init__(self.figure)
        self.axes = [self.figure.add_subplot(rows, columns, i + 1) for i in range(rows * columns)]


class SetupView(FigureCanvasQTAgg):
    """3D robot body. Drag to orbit, click a numbered mount to select it."""

    def __init__(self):
        self.figure = Figure(figsize=(7, 6))
        super().__init__(self.figure)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.mounts: List[Mount] = []
        self.on_select = None
        self._pressed = None
        # 画布上的鼠标事件接到一个函数上
        self.mpl_connect("button_press_event", self._press)
        self.mpl_connect("button_release_event", self._release)

    def draw_scene(self, config: CalibrationConfig, mounts: List[Mount], selected: Optional[str],
                   fov_deg: Optional[tuple], shape: str, size):
        self.mounts = list(mounts)
        axes = self.axes
        elev, azim = axes.elev, axes.azim
        axes.cla()
        shape = shape or config.robot_shape
        if not size or not all(math.isfinite(value) and value > 0 for value in size):
            size = list(config.robot_size)
            shape = config.robot_shape
        height = robot_height(shape, size)
        if shape == "cylinder":
            faces = _cylinder_faces(size[0], height)
            half_x = half_y = float(size[0])
        else:
            faces = _box_faces(size[0], size[1], height)
            half_x, half_y = float(size[0]) / 2.0, float(size[1]) / 2.0
        # mplot3d depth-sorts filled faces against lines poorly, so front mounts/FOV get hidden.
        # Draw a light fill plus explicit edge lines, disable depth zorder, and paint mounts last.
        axes.computed_zorder = False
        body = Poly3DCollection(faces, facecolors="#ffe9a8", edgecolors="none", linewidths=0, alpha=0.16)
        body.set_zorder(1)
        axes.add_collection3d(body)
        for face in faces:
            loop = np.vstack([face, face[0]])
            axes.plot(loop[:, 0], loop[:, 1], loop[:, 2], color="#aa7700", lw=0.8, alpha=0.7, zorder=2)
        axis_length = max(0.15, 0.35 * max(half_x, half_y, height))
        axes.quiver(0, 0, 0, axis_length, 0, 0, color="red", arrow_length_ratio=0.18, linewidth=1.5, zorder=3)
        axes.quiver(0, 0, 0, 0, axis_length, 0, color="green", arrow_length_ratio=0.18, linewidth=1.5, zorder=3)
        axes.quiver(0, 0, 0, 0, 0, axis_length, color="blue", arrow_length_ratio=0.18, linewidth=1.5, zorder=3)
        legend = []
        points = []
        colors = []
        for index, mount in enumerate(self.mounts, 1):
            chosen = mount.name == selected
            color = "#c0392b" if chosen else "#2471a3"
            rotation = rpy_to_matrix(mount.rpy)
            # Nudge the marker outward along the optical axis so it clears the body surface.
            origin = mount.xyz + 0.03 * rotation[:, 2]
            points.append(origin)
            colors.append(color)
            axes.quiver(*origin, *rotation[:, 2], length=0.28, color=color, arrow_length_ratio=0.18,
                        linewidth=1.8, zorder=20)
            axes.text(*(origin + np.array([0.0, 0.0, 0.045])), str(index), color=color, fontsize=9,
                      fontweight="bold", ha="center", zorder=22)
            if chosen and fov_deg:
                corners = _frustum(origin, rotation, fov_deg, 0.5)
                for corner in corners:
                    axes.plot(*np.vstack([origin, corner]).T, color=color, lw=1.2, alpha=0.95, zorder=21)
                loop = corners[0:1] + [corners[1], corners[3], corners[2], corners[0]]
                axes.plot(*np.array(loop).T, color=color, lw=1.2, alpha=0.95, zorder=21)
            legend.append("%d  %s" % (index, mount.label))
        if points:
            stacked = np.vstack(points)
            axes.scatter(stacked[:, 0], stacked[:, 1], stacked[:, 2], c=colors, s=90,
                         depthshade=False, zorder=22)
        axes.text2D(0.02, 0.98, "\n".join(legend), transform=axes.transAxes, va="top", ha="left", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))
        span = max(half_x, half_y, 0.35) + 0.35
        axes.set_xlim(-span, span + 0.2)
        axes.set_ylim(-span, span)
        axes.set_zlim(0.0, max(height + 0.35, 0.8))
        axes.set_box_aspect((2.0 * span + 0.2, 2.0 * span, max(height + 0.35, 0.8)))
        axes.set_xlabel("x (m)")
        axes.set_ylabel("y (m)")
        axes.set_zlabel("z (m)")
        axes.set_title("外形 %s  %s    拖动旋转，单击编号选择安装位置" % (
            "圆柱" if shape == "cylinder" else "长方体",
            ("r=%.2f h=%.2f" % (size[0], height)) if shape == "cylinder" else
            ("%.2f×%.2f×%.2f" % (size[0], size[1], height))), fontsize=10)
        axes.view_init(elev=elev if elev is not None else 22, azim=azim if azim is not None else -60)
        self.figure.subplots_adjust(left=0.0, right=0.98, bottom=0.02, top=0.94)
        self.draw_idle()

    def _press(self, event):
        self._pressed = (event.x, event.y) if event.button == 1 and event.x is not None else None

    def _release(self, event):
        pressed = self._pressed
        self._pressed = None
        if self.on_select is None or pressed is None or event.x is None or event.y is None:
            return
        # Left-drag orbits the view. A click still moves a few pixels.
        if max(abs(event.x - pressed[0]), abs(event.y - pressed[1])) > 10:
            return
        index = self._nearest_mount(pressed[0], pressed[1])
        if index is not None:
            self.on_select(self.mounts[index].name)

    def _nearest_mount(self, x, y):
        """Index of the mount whose marker, number or optical axis is nearest, in pixels.

        The two mounts sit a few centimetres apart, so on screen their markers are often
        closer than a picker radius. Matplotlib then reports every nearby marker and the
        first index wins, which keeps the click on the earlier camera.
        """
        try:
            matrix = self.axes.get_proj()
        except ValueError:
            return None
        best_index = None
        best_distance = 18.0
        for index, mount in enumerate(self.mounts):
            for point in self._click_points(mount):
                px, py, _ = proj3d.proj_transform(float(point[0]), float(point[1]), float(point[2]), matrix)
                dx, dy = self.axes.transData.transform((px, py))
                distance = math.hypot(x - dx, y - dy)
                if distance <= best_distance:
                    best_distance = distance
                    best_index = index
        return best_index

    @staticmethod
    def _click_points(mount):
        rotation = rpy_to_matrix(mount.rpy)
        origin = np.asarray(mount.xyz, dtype=float) + 0.03 * rotation[:, 2]
        axis = rotation[:, 2]
        # 0.045 是编号的位置，0.28 是光轴箭头长度
        # 0.35, 0.7, 1.0 是箭头上三处标记的位置
        return [origin, origin + np.array([0.0, 0.0, 0.045])] + [
            origin + 0.28 * fraction * axis for fraction in (0.35, 0.7, 1.0)]


class CornerView(PlotCanvas):
    """Top view of the corner frame W: walls, captured and recommended poses, the current pose with
    the measured quantities, the predicted wall coverage and the live clouds."""

    def __init__(self):
        super().__init__()
        self.figure.set_size_inches(6, 6)

    def draw_scene(self, config: CalibrationConfig, phi: float, current: Optional[PoseRecord],
                   views: Dict[str, List[WallView]], records: List[PoseRecord], selected: Optional[str],
                   recommended: List[tuple], matches: List[Optional[str]], live: Dict[str, np.ndarray],
                   extrinsics: Dict[str, Extrinsic]):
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
            if live:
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
        axes.set_title("俯视图：墙角坐标系（点为预测覆盖 / 实时点云）", fontsize=10)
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
