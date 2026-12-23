"""3D robot body and the field of view of every mounted camera.

The calibration prepare page and the coverage window both use SetupView.
"""

import math
from typing import Dict, List, Optional

import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from cloud_common.camera import frustum_corners, rpy_to_matrix
from sensor_lab_gui.mounts.model import Mount, robot_height
from sensor_lab_gui.scene.coverage import PLANE_X, PLANE_Y, coverage_quads, mount_color

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

DEFAULT_FRUSTUM_LENGTH = 1.0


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


class SetupView(FigureCanvasQTAgg):
    """3D robot body. Drag to orbit, click a numbered mount to select it."""

    def __init__(self):
        self.figure = Figure(figsize=(7, 6))
        super().__init__(self.figure)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.mounts: List[Mount] = []
        self.on_select = None
        self._pressed = None
        self._plane_artists = []
        self._coverage_state = None
        self.mpl_connect("button_press_event", self._press)
        self.mpl_connect("button_release_event", self._release)

    def draw_scene(self, mounts: List[Mount], selected: Optional[str], fov_by_name: Optional[Dict[str, tuple]],
                   shape: str, size, enabled: Optional[set] = None, length: float = DEFAULT_FRUSTUM_LENGTH,
                   plane_z: Optional[float] = None, show_wire: bool = True, show_fill: bool = True):
        """Draw every mount. `enabled` limits which frustums are drawn; None draws all that have a fov.

        `plane_z` paints a horizontal slice in this same view. Coloured cells are seen by a
        selected camera; light gray cells are not.
        """
        self.mounts = list(mounts)
        axes = self.axes
        elev, azim = axes.elev, axes.azim
        axes.cla()
        self._plane_artists = []
        self._coverage_state = None
        fov_by_name = fov_by_name or {}
        if not size or not all(math.isfinite(value) and value > 0 for value in size):
            shape, size = "cylinder", [0.25, 0.70]
        height = robot_height(shape, size)
        if shape == "cylinder":
            faces = _cylinder_faces(size[0], height)
            half_x = half_y = float(size[0])
        else:
            faces = _box_faces(size[0], size[1], height)
            half_x, half_y = float(size[0]) / 2.0, float(size[1]) / 2.0
        # mplot3d depth-sorts filled faces against lines poorly, so mounts and frustums are drawn as lines.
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
        extent = [np.zeros(3), np.array([half_x, half_y, height])]
        for index, mount in enumerate(self.mounts, 1):
            chosen = mount.name == selected
            color = mount_color(index - 1)
            rotation = rpy_to_matrix(mount.rpy)
            origin = mount.xyz + 0.03 * rotation[:, 2]
            points.append(origin)
            colors.append(color)
            extent.append(origin)
            axes.quiver(*origin, *rotation[:, 2], length=0.28, color=color,
                        arrow_length_ratio=0.25 if chosen else 0.18,
                        linewidth=2.4 if chosen else 1.4, zorder=20)
            axes.text(*(origin + np.array([0.0, 0.0, 0.045])), str(index), color=color, fontsize=9,
                      fontweight="bold", ha="center", zorder=22)
            show = mount.name in fov_by_name and (enabled is None or mount.name in enabled)
            if show:
                corners = frustum_corners(origin, rotation, fov_by_name[mount.name], length)
                extent.extend(corners)
                far = [corners[0], corners[1], corners[3], corners[2]]
                if show_fill:
                    sides = [[origin, far[i], far[(i + 1) % 4]] for i in range(4)]
                    fill = Poly3DCollection(sides + [far], facecolors=color, edgecolors="none",
                                            alpha=0.18, shade=False)
                    fill.set_zorder(8)
                    axes.add_collection3d(fill)
                if show_wire:
                    width = 2.0 if chosen else 1.0
                    for corner in corners:
                        axes.plot(*np.vstack([origin, corner]).T, color=color, lw=width, alpha=0.95, zorder=21)
                    axes.plot(*np.vstack(far + far[:1]).T, color=color, lw=width, alpha=0.95, zorder=21)
            legend.append("%d  %s" % (index, mount.label))
        if points:
            stacked = np.vstack(points)
            sizes = [120 if mount.name == selected else 70 for mount in self.mounts]
            axes.scatter(stacked[:, 0], stacked[:, 1], stacked[:, 2], c=colors, s=sizes,
                         depthshade=False, zorder=22)
        axes.text2D(0.02, 0.98, "\n".join(legend), transform=axes.transAxes, va="top", ha="left", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))
        if plane_z is not None:
            self._draw_coverage_plane(axes, fov_by_name, enabled, shape, size, length, plane_z, extent)
        stacked_extent = np.vstack(extent)
        low = stacked_extent.min(axis=0) - 0.08
        high = stacked_extent.max(axis=0) + 0.08
        low[2] = min(low[2], 0.0)
        if plane_z is not None:
            high[2] = max(high[2], 2.0)
            self._coverage_state = (fov_by_name, enabled, shape, size, length)
        axes.set_xlim(low[0], high[0])
        axes.set_ylim(low[1], high[1])
        axes.set_zlim(low[2], max(high[2], 0.4))
        axes.set_box_aspect((high[0] - low[0], high[1] - low[1], max(high[2] - low[2], 0.4)))
        axes.set_xlabel("x (m)")
        axes.set_ylabel("y (m)")
        axes.set_zlabel("z (m)")
        if plane_z is None:
            title = "外形 %s  %s    拖动旋转，单击编号选择安装位置" % (
                "圆柱" if shape == "cylinder" else "长方体",
                ("r=%.2f h=%.2f" % (size[0], height)) if shape == "cylinder" else
                ("%.2f×%.2f×%.2f" % (size[0], size[1], height)))
        else:
            title = "截面 z = %.2f m    拖动旋转。色块为覆盖，浅灰为盲区" % plane_z
        axes.set_title(title, fontsize=10)
        axes.view_init(elev=elev if elev is not None else 22, azim=azim if azim is not None else -60)
        self.figure.subplots_adjust(left=0.0, right=0.98, bottom=0.02, top=0.94)
        self.draw_idle()

    def update_coverage_plane(self, height: float):
        """Move the slice without rebuilding the robot or the frustum lines."""
        if not self._coverage_state:
            return
        fov_by_name, enabled, shape, size, length = self._coverage_state
        for artist in self._plane_artists:
            artist.remove()
        self._plane_artists = []
        self._draw_coverage_plane(self.axes, fov_by_name, enabled, shape, size, length, height, [])
        self.axes.set_title("截面 z = %.2f m    拖动旋转。色块为覆盖，浅灰为盲区" % height, fontsize=10)
        self.draw_idle()

    def _draw_coverage_plane(self, axes, fov_by_name, enabled, shape, size, length, height, extent):
        vertices, colors = coverage_quads(
            self.mounts, fov_by_name, enabled, shape, size, length, height)
        surface = Poly3DCollection(vertices, facecolors=colors, edgecolors="none", shade=False)
        surface.set_zorder(4)
        axes.add_collection3d(surface)
        border_x = [PLANE_X[0], PLANE_X[1], PLANE_X[1], PLANE_X[0], PLANE_X[0]]
        border_y = [PLANE_Y[0], PLANE_Y[0], PLANE_Y[1], PLANE_Y[1], PLANE_Y[0]]
        border, = axes.plot(border_x, border_y, [height] * 5, color="#888888", lw=0.8, zorder=5)
        self._plane_artists = [surface, border]
        for x, y in ((PLANE_X[0], PLANE_Y[0]), (PLANE_X[0], PLANE_Y[1]),
                     (PLANE_X[1], PLANE_Y[0]), (PLANE_X[1], PLANE_Y[1])):
            extent.append(np.array([x, y, height]))

    def _press(self, event):
        self._pressed = (event.x, event.y) if event.button == 1 and event.x is not None else None

    def _release(self, event):
        pressed = self._pressed
        self._pressed = None
        if self.on_select is None or pressed is None or event.x is None or event.y is None:
            return
        if max(abs(event.x - pressed[0]), abs(event.y - pressed[1])) > 10:
            return
        index = self._nearest_mount(pressed[0], pressed[1])
        if index is not None:
            self.on_select(self.mounts[index].name)

    def _nearest_mount(self, x, y):
        """Index of the mount whose marker, number or optical axis is nearest, in pixels."""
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
        return [origin, origin + np.array([0.0, 0.0, 0.045])] + [
            origin + 0.28 * fraction * axis for fraction in (0.35, 0.7, 1.0)]
