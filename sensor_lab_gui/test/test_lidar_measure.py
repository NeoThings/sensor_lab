#!/usr/bin/env python3
"""Synthetic checks of the lidar corner measurement."""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "cloud_common", "src"))
from sensor_lab_gui.calibration_gui.lidar_measure import (  # noqa: E402
    LidarConfig, default_lidar_path, keep_bearing, laser_to_base, lidar_params_from_config, load_lidar,
    measure_corner, save_lidar_params, scan_to_laser_xy)
from sensor_lab_gui.calibration_gui.model import base_in_corner  # noqa: E402


def wall_points(d_a, d_b, theta, phi, rng, length_a=1.6, length_b=1.6, count_a=40, count_b=40):
    """Points on both walls, in base_link."""
    rotation, translation = base_in_corner(d_a, d_b, theta, phi)
    samples = []
    for along in np.linspace(0.05, length_a, count_a):
        samples.append([along, 0.0])
    for along in np.linspace(0.05, length_b, count_b):
        samples.append([0.0, along])
    corner = np.asarray(samples)
    base = (corner - translation[:2]) @ rotation[:2, :2]
    return base + rng.normal(0.0, 0.004, base.shape)


class LidarMeasureTest(unittest.TestCase):
    def setUp(self):
        self.config = LidarConfig(topic="/scan", frame="laser", xyz=np.zeros(3), rpy=np.zeros(3),
                                  min_inliers=15, body_margin=0.0)

    def test_recovers_the_manual_measurements(self):
        rng = np.random.default_rng(2)
        d_a, d_b, theta = 0.90, 1.10, math.radians(42.0)
        points = wall_points(d_a, d_b, theta, math.pi / 2, rng)
        result = measure_corner(points, self.config, "cylinder", [0.05, 0.4], (0.6, 2.0), seed=1)
        self.assertTrue(result.ok, result.reason)
        self.assertAlmostEqual(result.d_a, d_a, delta=0.015)
        self.assertAlmostEqual(result.d_b, d_b, delta=0.015)
        self.assertAlmostEqual(result.theta_deg, math.degrees(theta), delta=0.8)

    def test_laser_extrinsic_is_removed(self):
        rng = np.random.default_rng(3)
        d_a, d_b, theta = 1.0, 0.85, math.radians(50.0)
        base = wall_points(d_a, d_b, theta, math.pi / 2, rng)
        xyz = np.array([0.12, -0.04, 0.20])
        rpy = np.array([0.0, 0.0, 0.3])
        rotation = __import__("cloud_common.camera", fromlist=["rpy_to_matrix"]).rpy_to_matrix(rpy)
        laser = (np.column_stack([base, np.zeros(len(base))]) - xyz) @ rotation
        recovered = laser_to_base(laser[:, :2], xyz, rpy)
        result = measure_corner(recovered, self.config, "cylinder", [0.05, 0.4], (0.6, 2.0), seed=1)
        self.assertTrue(result.ok, result.reason)
        self.assertAlmostEqual(result.d_a, d_a, delta=0.015)
        self.assertAlmostEqual(result.theta_deg, math.degrees(theta), delta=0.8)

    def test_one_wall_is_rejected(self):
        points = np.stack([np.linspace(-0.8, 0.8, 40), np.full(40, 1.0)], axis=1)
        result = measure_corner(points, self.config, "cylinder", [0.05, 0.4], (0.6, 2.0))
        self.assertFalse(result.ok)

    def test_scan_angles(self):
        xy = scan_to_laser_xy([1.0, 1.0], 0.0, math.pi / 2, 0.1, 2.0)
        np.testing.assert_allclose(xy, [[1.0, 0.0], [0.0, 1.0]], atol=1e-9)

    def test_front_bearing_keeps_plus_minus_90(self):
        points = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [0.5, 0.5]])
        keep, drop = keep_bearing(points, -90.0, 90.0)
        np.testing.assert_allclose(keep, [[1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.5, 0.5]])
        np.testing.assert_allclose(drop, [[-1.0, 0.0]])

    def test_rear_points_are_ignored(self):
        rng = np.random.default_rng(4)
        d_a, d_b, theta = 0.90, 1.10, math.radians(42.0)
        front = wall_points(d_a, d_b, theta, math.pi / 2, rng)
        rear = np.stack([np.full(80, -2.0), np.linspace(-1.5, 1.5, 80)], axis=1)
        result = measure_corner(np.vstack([front, rear]), self.config, "cylinder", [0.05, 0.4],
                                (0.6, 2.0), seed=1)
        self.assertTrue(result.ok, result.reason)
        self.assertAlmostEqual(result.d_a, d_a, delta=0.015)
        self.assertAlmostEqual(result.theta_deg, math.degrees(theta), delta=0.8)
        self.assertGreater(len(result.dropped), 0)
        self.assertIsNotNone(result.inliers_a)
        self.assertIsNotNone(result.inliers_b)

    def test_load_lidar_yaml(self):
        config = load_lidar(default_lidar_path())
        self.assertGreaterEqual(config.min_inliers, 3)
        self.assertGreater(config.range_max, config.range_min)

    def test_save_lidar_params_keeps_extrinsic(self):
        original = load_lidar(default_lidar_path())
        params = lidar_params_from_config(original)
        params["range_min"] = 0.3
        params["angle_max_deg"] = 60.0
        params["min_inliers"] = 40
        destination = os.path.join(tempfile.mkdtemp(prefix="lidar_params_"), "lidar.yaml")
        save_lidar_params(destination, params, default_lidar_path())
        written = load_lidar(destination)
        self.assertEqual(written.topic, original.topic)
        np.testing.assert_allclose(written.xyz, original.xyz)
        np.testing.assert_allclose(written.rpy, original.rpy)
        self.assertAlmostEqual(written.range_min, 0.3)
        self.assertAlmostEqual(written.angle_max_deg, 60.0)
        self.assertEqual(written.min_inliers, 40)


if __name__ == "__main__":
    unittest.main()
