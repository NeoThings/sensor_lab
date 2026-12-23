#!/usr/bin/env python3
"""Synthetic end-to-end check of calibrate_corner.

Ray-casts both cameras into a corner room with known extrinsics, writes a capture directory
(PCD + measurements.yaml) and checks that calibrate_corner recovers the extrinsics.
"""

import math
import os
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

PACKAGE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
CONFIG = os.path.join(PACKAGE, "config", "corner_calibration.yaml")


def rpy_to_matrix(rpy):
    return Rotation.from_euler("xyz", rpy).as_matrix()


def corner_normals(phi):
    return np.array([[0.0, 1.0, 0.0], [math.sin(phi), -math.cos(phi), 0.0]])


def base_in_corner(d_a, d_b, theta, phi):
    yaw = math.pi + theta
    rotation = Rotation.from_euler("z", yaw).as_matrix()
    return rotation, np.array([(d_b + math.cos(phi) * d_a) / math.sin(phi), d_a, 0.0])


def camera_rays(h_fov_deg=100.0, v_fov_deg=50.0, columns=160, rows=80):
    u = np.tan(np.radians(np.linspace(-h_fov_deg / 2, h_fov_deg / 2, columns)))
    v = np.tan(np.radians(np.linspace(-v_fov_deg / 2, v_fov_deg / 2, rows)))
    uu, vv = np.meshgrid(u, v)
    rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], axis=1)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def render(rotation_wc, translation_wc, phi, ceiling, floor, rng, noise=0.003, max_range=2.5):
    """Depth points in the camera frame for walls A, B, a ceiling and a floor."""
    normals = corner_normals(phi)
    up = np.array([0.0, 0.0, 1.0])
    planes = [(normals[0], 0.0, 1), (normals[1], 0.0, 0), (up, -ceiling, None), (up, floor, None)]
    rays_c = camera_rays()
    rays_w = rays_c @ rotation_wc.T
    best = np.full(len(rays_w), np.inf)
    for normal, offset, other in planes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -(normal @ translation_wc + offset) / (rays_w @ normal)
        hit = translation_wc + t[:, None] * rays_w
        valid = (t > 0) & np.isfinite(t)
        if other is not None:
            valid &= hit @ normals[other] >= 0.0
        best = np.where(valid & (t < best), t, best)
    keep = best < max_range
    return rays_c[keep] * (best[keep] + rng.normal(0.0, noise, keep.sum()))[:, None]


def write_pcd(path, points):
    with open(path, "w") as stream:
        stream.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n")
        stream.write("WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA ascii\n" % (len(points), len(points)))
        np.savetxt(stream, points, fmt="%.6f")


def find_binary():
    if os.environ.get("CALIBRATE_CORNER"):
        return os.environ["CALIBRATE_CORNER"]
    output = subprocess.check_output(["catkin_find", "--first-only", "cloud_calibration", "calibrate_corner"])
    return output.decode().strip()


class CornerCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="corner_calib_test_")

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_recovers_extrinsics(self):
        with open(CONFIG) as stream:
            cameras = yaml.safe_load(stream)["cameras"]
        rng = np.random.default_rng(1)
        perturbations = [([1.5, -2.0, 2.5], [0.012, -0.008])]
        truth = []
        for camera, (angles, shift) in zip(cameras, perturbations):
            rotation = Rotation.from_rotvec(np.radians(angles)).as_matrix() @ rpy_to_matrix(camera["initial_rpy"])
            truth.append((rotation, np.array(camera["initial_xyz"]) + np.array(shift + [0.0])))

        phi = math.radians(90.0)
        poses = []
        for index, (d_a, d_b, theta_deg) in enumerate([(1.2, 1.2, 45.0), (1.6, 1.3, 50.0), (2.0, 2.1, 42.0),
                                                       (1.0, 1.4, 38.0)]):
            rotation_wb, translation_wb = base_in_corner(d_a, d_b, math.radians(theta_deg), phi)
            name = "pose_%02d" % index
            clouds = {}
            for camera, (rotation_bc, translation_bc) in zip(cameras, truth):
                points = render(rotation_wb @ rotation_bc, rotation_wb @ translation_bc + translation_wb, phi,
                                ceiling=2.3, floor=0.3, rng=rng)
                clouds[camera["name"]] = "%s_%s.pcd" % (name, camera["name"])
                write_pcd(os.path.join(self.directory, clouds[camera["name"]]), points)
            poses.append({"name": name, "corner": "c0", "d_a": d_a + float(rng.normal(0, 0.002)),
                          "d_b": d_b + float(rng.normal(0, 0.002)),
                          "theta_deg": theta_deg + float(rng.normal(0, 0.2)), "clouds": clouds})
        with open(os.path.join(self.directory, "measurements.yaml"), "w") as stream:
            yaml.safe_dump({"poses": poses}, stream)

        result_path = os.path.join(self.directory, "result.yaml")
        log = subprocess.run([find_binary(), self.directory, "--config", CONFIG, "--output", result_path],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print(log.stdout)
        self.assertEqual(log.returncode, 0)
        with open(result_path) as stream:
            result = yaml.safe_load(stream)

        for camera, (rotation, translation) in zip(result["cameras"], truth):
            error = Rotation.from_matrix(rpy_to_matrix(camera["rpy"]) @ rotation.T).magnitude()
            self.assertLess(math.degrees(error), 0.4, camera["name"])
            self.assertLess(np.linalg.norm(np.array(camera["xyz"][:2]) - translation[:2]), 0.006, camera["name"])
        self.assertAlmostEqual(result["corners"]["c0"]["angle_deg"], 90.0, delta=1e-6)
        self.assertAlmostEqual(result["corners"]["c0"]["std_deg"], 0.0, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
