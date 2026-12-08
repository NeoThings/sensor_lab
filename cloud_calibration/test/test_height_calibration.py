#!/usr/bin/env python3
"""Synthetic end-to-end check of calibrate_height.

A sphere on a vertical rod is ray-cast from both cameras with known extrinsics. The extrinsics
given to calibrate_height carry the true rotation and x/y but the config z, as after
calibrate_corner; the test checks that the true z is recovered.
"""

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from test_corner_calibration import CONFIG, camera_rays, rpy_to_matrix, write_pcd  # noqa: E402

RADIUS = 0.10
ROD_RADIUS = 0.01


def find_binary():
    if os.environ.get("CALIBRATE_HEIGHT"):
        return os.environ["CALIBRATE_HEIGHT"]
    output = subprocess.check_output(["catkin_find", "--first-only", "cloud_calibration", "calibrate_height"])
    return output.decode().strip()


def render_sphere(rotation_bc, translation_bc, center, rng, noise=0.002, max_range=2.5):
    """Camera-frame points of a sphere on a rod from the floor, in front of a wall."""
    rays_c = camera_rays(columns=640, rows=320)
    rays = rays_c @ rotation_bc.T
    origin = translation_bc
    hits = np.full(len(rays), np.inf)

    offset = origin - center
    b = rays @ offset
    disc = b ** 2 - (offset @ offset - RADIUS ** 2)
    t = -b - np.sqrt(np.where(disc > 0, disc, np.nan))
    hits = np.where((disc > 0) & (t > 0), np.minimum(hits, t), hits)

    planar = offset[:2]
    a = np.sum(rays[:, :2] ** 2, axis=1)
    b = rays[:, :2] @ planar
    disc = b ** 2 - a * (planar @ planar - ROD_RADIUS ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (-b - np.sqrt(np.where(disc > 0, disc, np.nan))) / a
    z = origin[2] + t * rays[:, 2]
    rod = (disc > 0) & (t > 0) & (z > 0.0) & (z < center[2] - RADIUS * 0.9)
    hits = np.where(rod, np.minimum(hits, t), hits)

    wall_x = center[0] + 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wall_x - origin[0]) / rays[:, 0]
    hits = np.where((t > 0) & np.isfinite(t), np.minimum(hits, t), hits)

    keep = hits < max_range
    distance = hits[keep] + rng.normal(0.0, noise, keep.sum())
    return rays_c[keep] * distance[:, None]


class HeightCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="height_calib_test_")

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_recovers_z(self):
        with open(CONFIG) as stream:
            config = yaml.safe_load(stream)
        cameras = config["cameras"]
        rng = np.random.default_rng(2)
        truth = []
        # Single-camera calibration: one extrinsic perturbation for the only configured camera.
        for camera, (angles, shift) in zip(cameras, [([1.0, -1.5, 2.0], [0.010, -0.006, 0.012])]):
            rotation = Rotation.from_rotvec(np.radians(angles)).as_matrix() @ rpy_to_matrix(camera["initial_rpy"])
            truth.append((rotation, np.array(camera["initial_xyz"]) + np.array(shift)))

        top_height = 0.65
        center_z = top_height - RADIUS - config["base_link_height"]
        # Far centers match bottom_front (camera3-like) view.
        centers = [(1.25, 0.0), (1.50, 0.15), (1.70, -0.15)]
        poses = []
        for index, (forward, lateral) in enumerate(centers):
            name = "sphere_%02d" % index
            clouds = {}
            for camera, (rotation, translation) in zip(cameras, truth):
                points = render_sphere(rotation, translation, np.array([forward, lateral, center_z]), rng)
                if len(points) == 0:
                    continue
                clouds[camera["name"]] = "%s_%s.pcd" % (name, camera["name"])
                write_pcd(os.path.join(self.directory, clouds[camera["name"]]), points)
            poses.append({"name": name, "type": "sphere", "sphere_top_height": top_height, "clouds": clouds})
        with open(os.path.join(self.directory, "measurements.yaml"), "w") as stream:
            yaml.safe_dump({"poses": poses}, stream)

        extrinsics = {"cameras": []}
        for camera, (rotation, translation) in zip(cameras, truth):
            rpy = Rotation.from_matrix(rotation).as_euler("xyz").tolist()
            xyz = [float(translation[0]), float(translation[1]), float(camera["initial_xyz"][2])]
            extrinsics["cameras"].append({"name": camera["name"], "xyz": xyz, "rpy": rpy})
        extrinsics_path = os.path.join(self.directory, "calibration_result.yaml")
        with open(extrinsics_path, "w") as stream:
            yaml.safe_dump(extrinsics, stream)

        result_path = os.path.join(self.directory, "height_result.yaml")
        log = subprocess.run([find_binary(), self.directory, "--config", CONFIG, "--output", result_path],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print(log.stdout)
        self.assertEqual(log.returncode, 0)
        with open(result_path) as stream:
            result = yaml.safe_load(stream)

        for camera, (_, translation) in zip(result["cameras"], truth):
            self.assertGreaterEqual(camera["observations"], 3, camera["name"])
            self.assertLess(abs(camera["xyz"][2] - translation[2]), 0.001, camera["name"])
        self.assertEqual(result["warnings"], [])


if __name__ == "__main__":
    unittest.main()
