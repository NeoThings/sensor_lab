#!/usr/bin/env python3
"""Checks of the calibration GUI model: session files, corner geometry and view predictions."""

import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "cloud_common", "src"))
from sensor_lab_gui.calibration_gui import model  # noqa: E402
from sensor_lab_gui.calibration_gui.model import (LibraryCamera, find_camera, load_camera_library, load_mounts,  # noqa: E402
                                                  nearest_mount)
from sensor_lab_gui.calibration_gui.clouds import cloud_to_xyz  # noqa: E402

PACKAGE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
GUI_CONFIG = os.path.join(PACKAGE, "config", "calibration_gui.yaml")
CONFIG = os.path.join(PACKAGE, "..", "cloud_calibration", "config", "corner_calibration.yaml")

CPP_MEASUREMENTS = """# header written by capture_corner
poses:
  - name: pose_00
    type: corner
    enable: true
    corner: corner0
    d_a: 1.2
    d_b: 1.1
    theta_from: {front: 0.9, rear: 1.25, baseline: 0.5}
    clouds:
      camera3: pose_00_camera3.pcd
      camera4: pose_00_camera4.pcd
  - name: sphere_00
    type: sphere
    enable: false
    sphere_top_height: 0.65
    clouds:
      camera3: sphere_00_camera3.pcd
"""


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.config = model.CalibrationConfig(CONFIG, GUI_CONFIG)
        self.directory = tempfile.mkdtemp(prefix="calibration_gui_test_")
        self.session = model.Session(self.directory)

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_reads_capture_corner_measurements_and_round_trips(self):
        with open(self.session.path(model.MEASUREMENT_FILE), "w") as stream:
            stream.write(CPP_MEASUREMENTS)
        records = self.session.load_records()
        self.assertEqual([r.name for r in records], ["pose_00", "sphere_00"])
        self.assertAlmostEqual(math.degrees(records[0].theta()), math.degrees(math.atan(0.7)))
        self.assertTrue(records[0].has_measurements())
        self.assertFalse(records[1].enable)
        self.assertEqual(records[1].sphere_top_height, 0.65)

        records[0].d_a = float("nan")
        self.session.save_records(records)
        again = self.session.load_records()
        self.assertFalse(again[0].has_measurements())
        self.assertEqual(again[0].clouds, records[0].clouds)
        self.assertEqual(again[0].baseline, 0.5)
        with open(self.session.path(model.MEASUREMENT_FILE)) as stream:
            self.assertTrue(stream.read().startswith("# type: corner"))

    def test_delete_pose_removes_clouds(self):
        with open(self.session.path(model.MEASUREMENT_FILE), "w") as stream:
            stream.write(CPP_MEASUREMENTS)
        for name in ("pose_00_camera3.pcd", "pose_00_camera3.ply", "pose_00_camera4.pcd", "sphere_00_camera3.pcd",
                     "sphere_00_camera3.ply"):
            open(self.session.path(name), "w").close()
        remaining = self.session.delete_pose(self.session.load_records(), "pose_00")
        self.assertEqual([r.name for r in remaining], ["sphere_00"])
        self.assertFalse(os.path.exists(self.session.path("pose_00_camera3.pcd")))
        self.assertFalse(os.path.exists(self.session.path("pose_00_camera3.ply")))
        self.assertTrue(os.path.exists(self.session.path("sphere_00_camera3.pcd")))
        self.assertTrue(os.path.exists(self.session.path("sphere_00_camera3.ply")))

    def test_corner_geometry(self):
        phi = math.pi / 2
        self.assertAlmostEqual(math.degrees(model.facing_theta(1.0, 1.0, phi)), 45.0)
        self.assertAlmostEqual(math.degrees(model.facing_theta(1.0, 1.25, phi)), math.degrees(math.atan(0.8)))
        rotation, translation = model.base_in_corner(1.0, 1.25, math.radians(40), phi)
        np.testing.assert_allclose(translation, [1.25, 1.0, 0.0])
        heading = rotation[:, 0]
        self.assertLess(heading[0], 0)
        self.assertLess(heading[1], 0)
        np.testing.assert_allclose(model.wall_normals(phi)[0], [0.0, 1.0, 0.0])

    def test_recommended_poses_see_both_walls(self):
        mounts = load_mounts(self.config.gui, self.config.robot_shape)
        camera_name = self.config.cameras[0].name
        for mount in mounts:
            extrinsics = {camera_name: model.Extrinsic(mount.xyz, mount.rpy)}
            for d_a, d_b, theta_deg in mount.recommended_corner_poses:
                checks, views = model.corner_pose_checks(self.config, extrinsics, d_a, d_b,
                                                         math.radians(theta_deg), math.pi / 2)
                self.assertEqual([c.level for c in checks], [model.OK],
                                 mount.name + ": " + "; ".join(c.text for c in checks))
                for camera in self.config.cameras:
                    for view in views[camera.name]:
                        self.assertGreater(view.points, 2 * self.config.min_wall_points, mount.name)

    def test_bad_poses_are_flagged(self):
        extrinsics = self.config.initial_extrinsics()
        checks, views = model.corner_pose_checks(self.config, extrinsics, 1.0, 1.0, math.radians(5.0), math.pi / 2)
        levels = {c.level for c in checks}
        self.assertIn(model.WARN, levels)
        self.assertLess(min(v.points for v in views["camera3"]), 2 * self.config.min_wall_points)
        checks, _ = model.corner_pose_checks(self.config, extrinsics, 0.1, 1.0, math.radians(45.0), math.pi / 2)
        self.assertIn(model.ERROR, {c.level for c in checks})
        checks, _ = model.corner_pose_checks(self.config, extrinsics, float("nan"), 1.0, None, math.pi / 2)
        self.assertEqual(checks[0].level, model.ERROR)

    def test_sphere_zones_match_the_camera_views(self):
        mounts = {mount.name: mount for mount in load_mounts(self.config.gui, "cylinder")}
        center = self.config.sphere_center_height(0.65)
        front = self.config.camera("camera3")
        front_hint = model.sphere_hint(self.config, front, front.initial, center)
        self.assertLess(front_hint[0], 1.0)
        self.assertGreater(front_hint[1], 1.5)
        upward = model.CameraInfo("up", "/u", "uj", "uf",
                                  model.Extrinsic(mounts["bottom_upward"].xyz, mounts["bottom_upward"].rpy),
                                  (100.0, 50.0))
        up_hint = model.sphere_hint(self.config, upward, upward.initial, center)
        self.assertLess(up_hint[0], 0.45)
        self.assertGreater(up_hint[1], 0.45)
        self.assertLess(up_hint[1], 0.8)

    def test_recommended_sphere_follows_fov_and_mount(self):
        mounts = {mount.name: mount for mount in load_mounts(self.config.gui, "cylinder")}
        heights = {}
        for name, mount in mounts.items():
            camera = model.CameraInfo(name, "", "", "", model.Extrinsic(mount.xyz, mount.rpy), (100.0, 50.0))
            plan = model.recommended_sphere_plan(self.config, camera, camera.initial, self.config.base_link_height, 0.2)
            if "sphere" not in mount.modes:
                continue
            self.assertIsNotNone(plan, name)
            height, positions = plan
            self.assertGreaterEqual(len(positions), 1)
            center_z = height - self.config.base_link_height
            for forward, lateral in positions:
                visible = model.sphere_visible(self.config, camera, camera.initial,
                                               np.array([[forward, lateral, center_z]]), 0.1)
                self.assertTrue(bool(visible[0]), name)
            heights[name] = height
        self.assertGreater(heights["bottom_upward"], heights["bottom_front"] + 0.3)

    def test_capture_command(self):
        record = model.PoseRecord(name="", corner="corner1", d_a=1.0, d_b=1.2, front=0.9, rear=1.2, baseline=0.5)
        args = model.capture_command("/c.yaml", self.session, model.CORNER, record)
        self.assertEqual(args[:4], ["rosrun", "cloud_calibration", "capture_corner", "--once"])
        self.assertIn("--theta-from", args)
        self.assertNotIn("--theta", args)
        record = model.PoseRecord(name="", type=model.SPHERE, sphere_top_height=0.65)
        args = model.capture_command("/c.yaml", self.session, model.SPHERE, record, "/e.yaml")
        self.assertEqual(args[args.index("--top-height") + 1], "0.65")
        self.assertEqual(args[args.index("--extrinsics") + 1], "/e.yaml")
        record = model.PoseRecord(name="", type=model.GROUND)
        args = model.capture_command("/c.yaml", self.session, model.GROUND, record)
        self.assertEqual(args[args.index("--mode") + 1], "ground")
        self.assertNotIn("--d-a", args)
        self.assertNotIn("--top-height", args)

    def test_one_camera_config_and_robot_shape(self):
        library = load_camera_library(self.config.gui)
        self.assertEqual([camera.name for camera in library], ["sunny_tof_camera"])
        self.assertEqual(library[0].fov_deg, (100.0, 50.0))
        self.assertIsNotNone(find_camera(library, "sunny_tof_camera"))
        for shape in ("box", "cylinder"):
            mounts = load_mounts(self.config.gui, shape)
            self.assertEqual([mount.name for mount in mounts],
                             ["bottom_front", "bottom_upward", "top_downward", "left_downward", "right_downward"])
            self.assertEqual(mounts[2].modes, ["corner", "ground"])
            axis = model.rpy_to_matrix(mounts[2].rpy)[:, 2]
            elevation = math.degrees(math.atan2(axis[2], math.hypot(axis[0], axis[1])))
            self.assertAlmostEqual(elevation, -67.5, delta=1.0)
            self.assertGreater(axis[0], 0.3)
            self.assertEqual(mounts[3].modes, ["corner", "ground"])
            self.assertEqual(mounts[4].modes, ["corner", "ground"])
            for mount, bearing in ((mounts[3], 30.36), (mounts[4], -30.36)):
                rotation = model.rpy_to_matrix(mount.rpy)
                axis = rotation[:, 2]
                elevation = math.degrees(math.atan2(axis[2], math.hypot(axis[0], axis[1])))
                yaw = math.degrees(math.atan2(axis[1], axis[0]))
                self.assertAlmostEqual(elevation, -40.79, delta=0.2)
                self.assertAlmostEqual(yaw, bearing, delta=0.2)
                self.assertGreater(-rotation[2, 1], 0.2)
            self.assertEqual(mounts[0].camera, "sunny_tof_camera")
            self.assertEqual(mounts[0].camera_name, "bottom_front")
            self.assertEqual(mounts[0].camera_topic, "/camera3/points")
            self.assertEqual(mounts[0].camera_joint, "camera3_joint")
            self.assertEqual(mounts[0].camera_frame, "camera3_link")
            self.assertEqual(mounts[1].camera_name, "bottom_upward")
            self.assertIn("corner", mounts[0].modes)
            self.assertGreaterEqual(len(mounts[0].recommended_corner_poses), 3)
        cylinder_mounts = load_mounts(self.config.gui, "cylinder")
        clicked = nearest_mount(cylinder_mounts, 0.25, -0.03, "xy")
        self.assertEqual(clicked.name, "bottom_front")
        self.assertIsNone(nearest_mount(cylinder_mounts, 2.0, 2.0, "xy"))
        box_mounts = load_mounts(self.config.gui, "box")
        self.assertAlmostEqual(box_mounts[0].xyz[0], 0.15)
        self.assertAlmostEqual(cylinder_mounts[0].xyz[0], 0.25)

        box = model.robot_footprint("box", [0.70, 0.50, 0.30])
        self.assertEqual(len(box), 4)
        self.assertAlmostEqual(box[:, 0].max(), 0.35)
        cylinder = model.robot_footprint("cylinder", [0.25, 0.30])
        self.assertTrue(np.allclose(np.linalg.norm(cylinder, axis=1), 0.25))
        self.assertEqual(self.config.robot_box_size, [0.30, 0.30, 0.70])
        self.assertEqual(self.config.robot_cylinder_size, [0.25, 0.70])
        self.assertEqual(self.config.size_for_shape("box"), [0.30, 0.30, 0.70])
        self.config.set_robot("cylinder", [0.25, 0.40])
        self.assertAlmostEqual(self.config.robot_height, 0.40)
        self.assertEqual(self.config.robot_cylinder_size, [0.25, 0.40])

        camera = LibraryCamera("sunny_tof_camera", (100.0, 50.0), description="舜宇 ToF")
        destination = self.session.path(model.CAMERA_CONFIG_FILE)
        model.write_camera_config(CONFIG, destination, camera, cylinder_mounts[0])
        written = model.CalibrationConfig(destination, GUI_CONFIG, {"bottom_front": (100.0, 50.0)})
        self.assertEqual([item.name for item in written.cameras], ["bottom_front"])
        self.assertEqual(written.cameras[0].topic, "/camera3/points")
        self.assertEqual(written.cameras[0].frame, "camera3_link")
        np.testing.assert_allclose(written.cameras[0].initial.xyz, cylinder_mounts[0].xyz)
        np.testing.assert_allclose(written.cameras[0].initial.rpy, cylinder_mounts[0].rpy)
        self.assertEqual(written.cameras[0].fov_deg, (100.0, 50.0))
        self.assertAlmostEqual(written.sphere_radius, self.config.sphere_radius)
        self.session.save_setup(camera, cylinder_mounts[0], "cylinder", [0.25, 0.4])
        setup = self.session.load_setup()
        self.assertEqual(setup["camera"], "bottom_front")
        self.assertEqual(setup["camera_model"], "sunny_tof_camera")
        self.assertEqual(setup["mount"], "bottom_front")
        self.assertEqual(setup["robot"]["shape"], "cylinder")

    def test_write_camera_config_keeps_template_and_applies_params(self):
        mounts = load_mounts(self.config.gui, "cylinder")
        camera = LibraryCamera("sunny_tof_camera", (100.0, 50.0), description="舜宇 ToF")
        defaults = model.load_calibration_params(CONFIG)
        self.assertTrue(defaults["fix_corner_angle"])
        self.assertAlmostEqual(defaults["corner_angle_prior_deg"], 90.0)
        destination = os.path.join(self.directory, "overridden.yaml")
        params = dict(defaults)
        params["fix_corner_angle"] = False
        params["corner_angle_prior_deg"] = 97.0
        params["sphere_radius"] = 0.12
        params["base_link_height"] = 0.05
        params["frames"] = 10
        params["corner_margin"] = 0.2
        params["min_points"] = 200
        params["height_min"] = -0.2
        params["height_max"] = 1.5
        model.write_camera_config(CONFIG, destination, camera, mounts[0], params)
        written = model.CalibrationConfig(destination, GUI_CONFIG, {"bottom_front": (100.0, 50.0)})
        self.assertFalse(written.fix_corner_angle)
        self.assertAlmostEqual(written.corner_angle_prior_deg, 97.0)
        self.assertAlmostEqual(written.sphere_radius, 0.12)
        self.assertAlmostEqual(written.base_link_height, 0.05)
        self.assertEqual(written.frames, 10)
        self.assertAlmostEqual(written.corner_margin, 0.2)
        self.assertEqual(written.min_wall_points, 200)
        np.testing.assert_allclose(written.height_range, [-0.2, 1.5])
        params["min_range"] = 0.3
        params["max_range"] = 2.0
        model.save_calibration_params(destination, params)
        patched = model.CalibrationConfig(destination, GUI_CONFIG, {"bottom_front": (100.0, 50.0)})
        self.assertAlmostEqual(patched.min_range, 0.3)
        self.assertAlmostEqual(patched.max_range, 2.0)
        self.assertEqual(patched.cameras[0].name, written.cameras[0].name)
        again = model.load_calibration_params(CONFIG)
        self.assertTrue(model.calibration_params_equal(defaults, again))

    def test_robot_project_keeps_cameras_separate(self):
        mounts = load_mounts(self.config.gui, "cylinder")
        camera = LibraryCamera("sunny_tof_camera", (100.0, 50.0), description="舜宇 ToF")
        self.session.save_setup(camera, mounts[0], "cylinder", [0.25, 0.4])
        model.write_camera_config(CONFIG, self.session.camera_config_path(), camera, mounts[0])
        self.assertTrue(self.session.is_robot_project())
        self.assertEqual(self.session.current, "bottom_front")
        self.assertTrue(os.path.isfile(os.path.join(self.session.camera_dir("bottom_front"),
                                                    model.CAMERA_CONFIG_FILE)))
        self.assertFalse(os.path.isfile(os.path.join(self.session.root, model.CAMERA_CONFIG_FILE)))

        self.session.save_setup(camera, mounts[1], "cylinder", [0.25, 0.4])
        model.write_camera_config(CONFIG, self.session.camera_config_path(), camera, mounts[1])
        self.assertEqual(self.session.camera_names(), ["bottom_front", "bottom_upward"])
        self.assertEqual(self.session.current, "bottom_upward")
        self.assertEqual(os.path.basename(self.session.directory), "bottom_upward")

        self.session.set_current("bottom_front")
        self.assertEqual(self.session.load_setup()["camera"], "bottom_front")
        front_result = os.path.join(self.session.camera_dir("bottom_front"), model.CORNER_RESULT_FILE)
        with open(front_result, "w") as stream:
            stream.write("cameras:\n  - name: bottom_front\n    xyz: [0.2, 0.0, 0.1]\n    rpy: [0.0, 0.0, 0.1]\n")
        self.assertIsNotNone(self.session.load_result_for("bottom_front", model.CORNER_RESULT_FILE))
        self.assertIsNone(self.session.load_result_for("bottom_upward", model.CORNER_RESULT_FILE))
        poses = model.camera_calibrated_extrinsics(self.session, GUI_CONFIG, "bottom_front")
        np.testing.assert_allclose(poses["bottom_front"].xyz[:2], [0.2, 0.0])
        text = model.robot_urdf(self.session, GUI_CONFIG)
        self.assertIn("camera3_joint", text)
        self.assertIn("camera3_link", text)
        self.assertNotIn("camera4_joint", text)
        document = model.write_robot_result(self.session, GUI_CONFIG)
        self.assertEqual([item["name"] for item in document["cameras"]], ["bottom_front"])
        self.assertTrue(os.path.isfile(self.session.root_path(model.ROBOT_RESULT_FILE)))

    def test_calibrated_extrinsics_keeps_each_method(self):
        initial = {"cam": model.Extrinsic(np.array([0.1, 0.2, 0.25]), np.array([0.4, 0.5, 0.6]))}
        corner = {"cameras": [{"name": "cam", "xyz": [1.0, 2.0, 0.3], "rpy": [0.1, 0.2, 0.3]}]}
        height = {"cameras": [{"name": "cam", "xyz": [9.0, 9.0, 1.5], "rpy": [0.0, 0.0, 0.0]}]}
        only_corner = model.calibrated_extrinsics(initial, corner, None)
        np.testing.assert_allclose(only_corner["cam"].xyz, [1.0, 2.0, 0.25])
        np.testing.assert_allclose(only_corner["cam"].rpy, [0.1, 0.2, 0.3])
        only_height = model.calibrated_extrinsics(initial, None, height)
        np.testing.assert_allclose(only_height["cam"].xyz, [9.0, 9.0, 1.5])
        np.testing.assert_allclose(only_height["cam"].rpy, [0.0, 0.0, 0.0])
        both = model.calibrated_extrinsics(initial, corner, height)
        np.testing.assert_allclose(both["cam"].xyz, [1.0, 2.0, 1.5])
        np.testing.assert_allclose(both["cam"].rpy, [0.1, 0.2, 0.3])
        ground = {"cameras": [{"name": "cam", "xyz": [8.0, 8.0, 0.8], "rpy": [1.2, -0.7, 9.0]}]}
        with_ground = model.calibrated_extrinsics(initial, corner, None, ground)
        np.testing.assert_allclose(with_ground["cam"].xyz, [1.0, 2.0, 0.8])
        np.testing.assert_allclose(with_ground["cam"].rpy, [1.2, -0.7, 0.3])

    def test_cloud_conversion(self):
        from sensor_msgs import point_cloud2
        from std_msgs.msg import Header
        points = np.random.default_rng(0).normal(size=(5000, 3))
        points[3] = np.nan
        message = point_cloud2.create_cloud_xyz32(Header(frame_id="camera3_link"), points.tolist())
        xyz = cloud_to_xyz(message, 1000)
        self.assertLessEqual(len(xyz), 1000)
        self.assertTrue(np.isfinite(xyz).all())
        full = cloud_to_xyz(message, 10000)
        self.assertEqual(len(full), 4999)
        np.testing.assert_allclose(full[:3], points[:3], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
