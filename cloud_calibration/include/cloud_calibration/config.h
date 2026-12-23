#pragma once

#include <string>
#include <vector>

#include <Eigen/Core>

namespace cloud_calibration {

struct CameraConfig {
  std::string name;
  std::string topic;
  std::string joint;
  // Point cloud frame, z forward. It is the child link of the joint.
  std::string frame;
  Eigen::Vector3d initial_xyz = Eigen::Vector3d::Zero();
  Eigen::Vector3d initial_rpy = Eigen::Vector3d::Zero();
};

struct CaptureConfig {
  int frames = 30;
  double timeout = 15.0;
  double voxel_leaf_size = 0.01;
  double min_range = 0.2;
  double max_range = 4.0;
};

struct SegmentationConfig {
  // One outer iteration per gate.
  std::vector<double> gates{0.30, 0.08, 0.04};
  std::vector<double> max_normal_deviation_deg{20.0, 6.0, 3.0};
  double corner_margin = 0.15;
  double height_min = -0.15;
  double height_max = 2.0;
  double max_incidence_deg = 65.0;
  double ransac_threshold = 0.015;
  int ransac_iterations = 300;
  int min_points = 300;
  int max_points_per_wall = 3000;
  unsigned int seed = 0;
};

struct SolverConfig {
  double point_sigma = 0.005;
  double effective_points_per_wall = 100.0;
  double distance_sigma = 0.003;
  double theta_sigma_deg = 0.3;
  double corner_angle_prior_deg = 90.0;
  double corner_angle_sigma_deg = 3.0;
  // When true, phi stays at corner_angle_prior_deg and the point cloud cannot change it.
  bool fix_corner_angle = true;
  double extrinsic_rot_sigma_deg = 10.0;
  double extrinsic_xy_sigma = 0.05;
  bool fix_z = true;
};

struct SphereConfig {
  double radius = 0.10;
  double radius_tolerance = 0.01;
  double voxel_leaf_size = 0.005;
  double distance_threshold = 0.008;
  int ransac_iterations = 1000;
  int min_points = 80;
  double max_incidence_deg = 60.0;
  // Cone around base_link -z (the support rod) excluded from the fit.
  double support_exclusion_deg = 35.0;
  // Search window in base_link: |z - expected| < radius + margin, forward and lateral limits.
  double search_margin = 0.15;
  double refine_margin = 0.04;
  double max_forward_distance = 2.0;
  double max_lateral_offset = 0.6;
  // Per-camera spread of z above this is reported as a warning.
  double max_z_spread = 0.003;
};

struct CalibrationConfig {
  std::string base_frame = "base_link";
  // Height of the base_link origin above the floor.
  double base_link_height = 0.0;
  std::vector<CameraConfig> cameras;
  CaptureConfig capture;
  SegmentationConfig segmentation;
  SolverConfig solver;
  SphereConfig sphere;
};

CalibrationConfig loadConfig(const std::string& path);

// $(find cloud_calibration)/config/corner_calibration.yaml
std::string defaultConfigPath();

}  // namespace cloud_calibration
