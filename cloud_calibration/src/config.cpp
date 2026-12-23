#include "cloud_calibration/config.h"

#include <stdexcept>

#include <ros/package.h>
#include <yaml-cpp/yaml.h>

namespace cloud_calibration {
namespace {

template <typename T>
void read(const YAML::Node& node, const char* key, T* value) {
  if (node && node[key]) {
    *value = node[key].as<T>();
  }
}

Eigen::Vector3d readVector3(const YAML::Node& node, const char* key) {
  const YAML::Node value = node[key];
  if (!value || !value.IsSequence() || value.size() != 3) {
    throw std::runtime_error(std::string("camera needs a 3-element ") + key);
  }
  return Eigen::Vector3d(value[0].as<double>(), value[1].as<double>(), value[2].as<double>());
}

}  // namespace

CalibrationConfig loadConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  CalibrationConfig config;
  read(root, "base_frame", &config.base_frame);
  read(root, "base_link_height", &config.base_link_height);

  const YAML::Node cameras = root["cameras"];
  if (!cameras || !cameras.IsSequence() || cameras.size() == 0) {
    throw std::runtime_error("config has no cameras: " + path);
  }
  if (cameras.size() != 1) {
    throw std::runtime_error("config must list exactly one camera, got " + std::to_string(cameras.size()) +
                             ": " + path);
  }
  for (const auto& node : cameras) {
    CameraConfig camera;
    read(node, "name", &camera.name);
    if (camera.name.empty()) {
      throw std::runtime_error("every camera needs a name");
    }
    camera.joint = camera.name + "_joint";
    camera.frame = camera.name + "_link";
    read(node, "topic", &camera.topic);
    read(node, "joint", &camera.joint);
    read(node, "frame", &camera.frame);
    camera.initial_xyz = readVector3(node, "initial_xyz");
    camera.initial_rpy = readVector3(node, "initial_rpy");
    config.cameras.push_back(camera);
  }

  const YAML::Node capture = root["capture"];
  read(capture, "frames", &config.capture.frames);
  read(capture, "timeout", &config.capture.timeout);
  read(capture, "voxel_leaf_size", &config.capture.voxel_leaf_size);
  read(capture, "min_range", &config.capture.min_range);
  read(capture, "max_range", &config.capture.max_range);

  const YAML::Node segmentation = root["segmentation"];
  SegmentationConfig& seg = config.segmentation;
  read(segmentation, "gates", &seg.gates);
  read(segmentation, "max_normal_deviation_deg", &seg.max_normal_deviation_deg);
  read(segmentation, "corner_margin", &seg.corner_margin);
  if (segmentation && segmentation["height_range"]) {
    const auto range = segmentation["height_range"].as<std::vector<double>>();
    if (range.size() != 2) {
      throw std::runtime_error("segmentation.height_range needs [min, max]");
    }
    seg.height_min = range[0];
    seg.height_max = range[1];
  }
  read(segmentation, "max_incidence_deg", &seg.max_incidence_deg);
  read(segmentation, "ransac_threshold", &seg.ransac_threshold);
  read(segmentation, "ransac_iterations", &seg.ransac_iterations);
  read(segmentation, "min_points", &seg.min_points);
  read(segmentation, "max_points_per_wall", &seg.max_points_per_wall);
  read(segmentation, "seed", &seg.seed);
  if (seg.gates.empty() || seg.max_normal_deviation_deg.empty()) {
    throw std::runtime_error("segmentation.gates and max_normal_deviation_deg must not be empty");
  }

  const YAML::Node solver = root["solver"];
  SolverConfig& sol = config.solver;
  read(solver, "point_sigma", &sol.point_sigma);
  read(solver, "effective_points_per_wall", &sol.effective_points_per_wall);
  read(solver, "distance_sigma", &sol.distance_sigma);
  read(solver, "theta_sigma_deg", &sol.theta_sigma_deg);
  read(solver, "corner_angle_prior_deg", &sol.corner_angle_prior_deg);
  read(solver, "corner_angle_sigma_deg", &sol.corner_angle_sigma_deg);
  read(solver, "fix_corner_angle", &sol.fix_corner_angle);
  read(solver, "extrinsic_rot_sigma_deg", &sol.extrinsic_rot_sigma_deg);
  read(solver, "extrinsic_xy_sigma", &sol.extrinsic_xy_sigma);
  read(solver, "fix_z", &sol.fix_z);

  const YAML::Node sphere_node = root["sphere"];
  SphereConfig& sphere = config.sphere;
  read(sphere_node, "radius", &sphere.radius);
  read(sphere_node, "radius_tolerance", &sphere.radius_tolerance);
  read(sphere_node, "voxel_leaf_size", &sphere.voxel_leaf_size);
  read(sphere_node, "distance_threshold", &sphere.distance_threshold);
  read(sphere_node, "ransac_iterations", &sphere.ransac_iterations);
  read(sphere_node, "min_points", &sphere.min_points);
  read(sphere_node, "max_incidence_deg", &sphere.max_incidence_deg);
  read(sphere_node, "support_exclusion_deg", &sphere.support_exclusion_deg);
  read(sphere_node, "search_margin", &sphere.search_margin);
  read(sphere_node, "refine_margin", &sphere.refine_margin);
  read(sphere_node, "max_forward_distance", &sphere.max_forward_distance);
  read(sphere_node, "max_lateral_offset", &sphere.max_lateral_offset);
  read(sphere_node, "max_z_spread", &sphere.max_z_spread);
  if (sphere.radius <= 0.0) {
    throw std::runtime_error("sphere.radius must be positive");
  }
  return config;
}

std::string defaultConfigPath() {
  const std::string package = ros::package::getPath("cloud_calibration");
  if (package.empty()) {
    throw std::runtime_error("cannot find package cloud_calibration; pass --config");
  }
  return package + "/config/corner_calibration.yaml";
}

}  // namespace cloud_calibration
