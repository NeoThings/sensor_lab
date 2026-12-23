"""Colour a horizontal slice by which cameras see each cell.

Used inside the 3D coverage view. An empty cell stays light gray: that part of the slice
is outside every selected frustum.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from cloud_common.camera import rpy_to_matrix
from sensor_lab_gui.mounts.model import Mount

MOUNT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b", "#e377c2", "#17becf"]


def mount_color(index: int) -> str:
    return MOUNT_COLORS[index % len(MOUNT_COLORS)]

PLANE_X = (-0.6, 1.3)
PLANE_Y = (-1.4, 1.4)
PLANE_STEP = 0.02
EMPTY = np.array([0.90, 0.90, 0.90, 0.45])
BODY = np.array([0.93, 0.85, 0.62, 0.95])


def _hex_rgb(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def points_in_frustum(origin, rotation, fov_deg, length, points: np.ndarray) -> np.ndarray:
    """True where each row of `points` lies inside the camera frustum."""
    local = (points - np.asarray(origin, dtype=float)) @ np.asarray(rotation, dtype=float)
    depth = local[:, 2]
    half_horizontal = math.tan(math.radians(float(fov_deg[0])) / 2.0)
    half_vertical = math.tan(math.radians(float(fov_deg[1])) / 2.0)
    return ((depth > 1e-3) & (depth <= length)
            & (np.abs(local[:, 0]) <= depth * half_horizontal)
            & (np.abs(local[:, 1]) <= depth * half_vertical))


def coverage_plane(mounts: List[Mount], fov_by_name: Optional[Dict[str, tuple]], enabled: Optional[set],
                   shape: str, size, length: float, height: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell-edge grids X, Y and an RGBA colour per cell, for a slice at `height` metres."""
    fov_by_name = fov_by_name or {}
    x_edges = np.arange(PLANE_X[0], PLANE_X[1] + PLANE_STEP * 0.5, PLANE_STEP)
    y_edges = np.arange(PLANE_Y[0], PLANE_Y[1] + PLANE_STEP * 0.5, PLANE_STEP)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    xx, yy = np.meshgrid(x_centers, y_centers)
    points = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, height)], axis=1)
    colors = []
    hits = []
    for index, mount in enumerate(mounts):
        if mount.name not in fov_by_name:
            continue
        if enabled is not None and mount.name not in enabled:
            continue
        rotation = rpy_to_matrix(mount.rpy)
        hits.append(points_in_frustum(mount.xyz, rotation, fov_by_name[mount.name], length, points))
        colors.append(_hex_rgb(mount_color(index)))
    rgba = np.tile(EMPTY, (points.shape[0], 1))
    if hits:
        stacked = np.stack(hits, axis=0)
        count = stacked.sum(axis=0)
        acc = np.zeros((points.shape[0], 3))
        for mask, color in zip(hits, colors):
            acc[mask] += color
        seen = count > 0
        rgba[seen, :3] = acc[seen] / count[seen, None]
        overlap = count >= 2
        darken = np.clip(1.0 - 0.28 * (count - 1), 0.35, 1.0)
        rgba[overlap, :3] *= darken[overlap, None]
        rgba[seen, 3] = 0.92
    robot_top = float(size[1] if shape == "cylinder" else size[2])
    if 0.0 <= height <= robot_top:
        if shape == "cylinder":
            inside = np.hypot(points[:, 0], points[:, 1]) <= float(size[0])
        else:
            inside = ((np.abs(points[:, 0]) <= float(size[0]) / 2.0)
                      & (np.abs(points[:, 1]) <= float(size[1]) / 2.0))
        rgba[inside] = BODY
    return x_edges, y_edges, rgba.reshape(yy.shape + (4,))


def coverage_quads(mounts: List[Mount], fov_by_name: Optional[Dict[str, tuple]], enabled: Optional[set],
                   shape: str, size, length: float, height: float):
    """Rectangles of equal colour on the slice. Adjacent 2 cm cells are merged so the 3D view
    does not build one polygon per cell."""
    x_edges, y_edges, rgba = coverage_plane(mounts, fov_by_name, enabled, shape, size, length, height)
    key = np.round(rgba * 255.0).astype(np.int16)
    used = np.zeros(key.shape[:2], dtype=bool)
    vertices = []
    colors = []
    rows, columns = used.shape
    for row in range(rows):
        column = 0
        while column < columns:
            if used[row, column]:
                column += 1
                continue
            end_column = column + 1
            while (end_column < columns and not used[row, end_column]
                   and np.array_equal(key[row, end_column], key[row, column])):
                end_column += 1
            end_row = row + 1
            while (end_row < rows and not used[end_row, column:end_column].any()
                   and np.all(key[end_row, column:end_column] == key[row, column])):
                end_row += 1
            used[row:end_row, column:end_column] = True
            x0, x1 = x_edges[column], x_edges[end_column]
            y0, y1 = y_edges[row], y_edges[end_row]
            vertices.append([[x0, y0, height], [x1, y0, height], [x1, y1, height], [x0, y1, height]])
            colors.append(rgba[row, column])
            column = end_column
    return vertices, colors
