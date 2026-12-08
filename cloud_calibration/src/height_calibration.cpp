#include "cloud_calibration/height_calibration.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include <cloud_features/sphere_fitter.h>

namespace cloud_calibration {
namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;

std::string format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return buffer;
}

const Extrinsic& findExtrinsic(const ExtrinsicMap& extrinsics, const std::string& name) {
  const auto found = extrinsics.find(name);
  if (found == extrinsics.end()) {
    throw std::runtime_error("no extrinsics for camera " + name);
  }
  return found->second;
}

double expectedCenterHeight(const CalibrationConfig& config, const SpherePose& pose) {
  return pose.top_height - config.sphere.radius - config.base_link_height;
}

// Fits the sphere in one camera cloud. translation.z() is the current guess of the camera height,
// used only to crop the search window around the expected center height.
bool fitObservation(const CalibrationConfig& config, const Eigen::Matrix3d& rotation,
                    const Eigen::Vector3d& translation, const Cloud& cloud, double center_height, double margin,
                    cloud_features::Sphere* sphere, std::string* note) {
  const SphereConfig& options = config.sphere;
  Cloud window;
  for (const auto& point : cloud.points) {
    const Eigen::Vector3d base = rotation * point.getVector3fMap().cast<double>() + translation;
    if (std::fabs(base.z() - center_height) < options.radius + margin && base.x() > 0.0 &&
        base.x() < options.max_forward_distance && std::fabs(base.y()) < options.max_lateral_offset) {
      window.push_back(point);
    }
  }
  if (static_cast<int>(window.size()) < options.min_points) {
    *note = format("%zu points in the search window", window.size());
    return false;
  }

  cloud_features::SphereFitOptions fit;
  fit.radius = options.radius;
  fit.radius_tolerance = options.radius_tolerance;
  fit.distance_threshold = options.distance_threshold;
  fit.max_iterations = options.ransac_iterations;
  fit.min_inliers = options.min_points;
  fit.max_incidence_deg = options.max_incidence_deg;
  fit.excluded_direction = rotation.transpose() * Eigen::Vector3d(0.0, 0.0, -1.0);
  fit.exclusion_angle_deg = options.support_exclusion_deg;
  if (!cloud_features::fitSphereKnownRadius(window, fit, sphere, nullptr)) {
    *note = format("no sphere among %zu points", window.size());
    return false;
  }
  return true;
}

bool observe(const CalibrationConfig& config, const CameraConfig& camera, const Extrinsic& extrinsic,
             const SpherePose& pose, SphereObservation* observation, std::string* note) {
  const auto found = pose.clouds.find(camera.name);
  if (found == pose.clouds.end() || !found->second || found->second->empty()) {
    *note = "no cloud";
    return false;
  }
  const Eigen::Matrix3d rotation = rpyToMatrix(extrinsic.rpy);
  const double center_height = expectedCenterHeight(config, pose);
  Eigen::Vector3d translation = extrinsic.xyz;
  cloud_features::Sphere sphere;
  // The second pass recenters the window on the first estimate and narrows it.
  const double margins[] = {config.sphere.search_margin, config.sphere.refine_margin};
  for (double margin : margins) {
    if (!fitObservation(config, rotation, translation, *found->second, center_height, margin, &sphere, note)) {
      return false;
    }
    translation.z() = center_height - (rotation * sphere.center).z();
  }

  const Eigen::Vector3d offset = rotation * sphere.center;
  const Eigen::Vector3d up = rotation.transpose() * Eigen::Vector3d::UnitZ();
  observation->pose = pose.name;
  observation->camera = camera.name;
  observation->inliers = static_cast<int>(sphere.inlier_count);
  observation->rejected = static_cast<int>(sphere.rejected_count);
  observation->rms = sphere.rms;
  observation->free_radius = sphere.free_radius;
  observation->forward = offset.x();
  observation->lateral = offset.y();
  observation->elevation_deg = std::atan2(offset.z(), offset.head<2>().norm()) * 180.0 / M_PI;
  observation->center_std_z = std::sqrt(std::max(0.0, up.dot(sphere.center_covariance * up)));
  observation->z = translation.z();
  *note = format("%d inliers (%d rejected), rms %.4f, free radius %.4f, center %.2f m ahead, "
                 "elevation %.1f deg, z %.4f",
                 observation->inliers, observation->rejected, observation->rms, observation->free_radius,
                 observation->forward, observation->elevation_deg, observation->z);
  return true;
}

void emitVector(YAML::Emitter* out, const char* key, const Eigen::Vector3d& value) {
  *out << YAML::Key << key << YAML::Value << YAML::Flow << YAML::BeginSeq << value.x() << value.y()
       << value.z() << YAML::EndSeq;
}

}  // namespace

ExtrinsicMap initialExtrinsics(const CalibrationConfig& config) {
  ExtrinsicMap extrinsics;
  for (const auto& camera : config.cameras) {
    extrinsics[camera.name] = {camera.initial_xyz, camera.initial_rpy};
  }
  return extrinsics;
}

ExtrinsicMap loadExtrinsics(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  ExtrinsicMap extrinsics;
  for (const auto& node : root["cameras"]) {
    const auto xyz = node["xyz"].as<std::vector<double>>();
    const auto rpy = node["rpy"].as<std::vector<double>>();
    if (xyz.size() != 3 || rpy.size() != 3) {
      throw std::runtime_error("bad xyz / rpy in " + path);
    }
    extrinsics[node["name"].as<std::string>()] = {Eigen::Vector3d(xyz[0], xyz[1], xyz[2]),
                                                  Eigen::Vector3d(rpy[0], rpy[1], rpy[2])};
  }
  if (extrinsics.empty()) {
    throw std::runtime_error("no cameras in " + path);
  }
  return extrinsics;
}

HeightReport calibrateHeight(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                             const std::vector<SpherePose>& poses, const Logger& log) {
  HeightReport report;
  for (const auto& pose : poses) {
    report.poses.emplace_back(pose.name, pose.top_height);
  }
  for (const auto& camera : config.cameras) {
    const Extrinsic& extrinsic = findExtrinsic(extrinsics, camera.name);
    std::vector<double> heights;
    for (const auto& pose : poses) {
      SphereObservation observation;
      std::string note;
      if (observe(config, camera, extrinsic, pose, &observation, &note)) {
        heights.push_back(observation.z);
        report.observations.push_back(observation);
        if (std::fabs(observation.free_radius - config.sphere.radius) > 0.002) {
          report.warnings.push_back(format("%s / %s: free radius %.4f differs from %.4f by more than 2 mm",
                                           pose.name.c_str(), camera.name.c_str(), observation.free_radius,
                                           config.sphere.radius));
        }
      }
      log("  " + pose.name + " / " + camera.name + ": " + note);
    }

    HeightCameraResult result;
    result.name = camera.name;
    result.joint = camera.joint;
    result.frame = camera.frame;
    result.xyz = extrinsic.xyz;
    result.rpy = extrinsic.rpy;
    result.z_initial = extrinsic.xyz.z();
    result.count = static_cast<int>(heights.size());
    if (heights.empty()) {
      report.warnings.push_back(camera.name + " never sees the sphere; z keeps the input value");
    } else {
      double mean = 0.0;
      for (double z : heights) {
        mean += z;
      }
      mean /= static_cast<double>(heights.size());
      double squared = 0.0;
      for (double z : heights) {
        squared += (z - mean) * (z - mean);
      }
      result.xyz.z() = mean;
      result.z_std = heights.size() > 1 ? std::sqrt(squared / static_cast<double>(heights.size() - 1)) : 0.0;
      result.z_min = *std::min_element(heights.begin(), heights.end());
      result.z_max = *std::max_element(heights.begin(), heights.end());
      if (result.z_max - result.z_min > config.sphere.max_z_spread) {
        report.warnings.push_back(format("%s: z spread %.4f m exceeds %.4f m; check the observations",
                                         camera.name.c_str(), result.z_max - result.z_min,
                                         config.sphere.max_z_spread));
      }
      if (heights.size() < 3) {
        report.warnings.push_back(camera.name + " has fewer than 3 sphere observations");
      }
    }
    report.cameras.push_back(result);
  }
  return report;
}

std::vector<std::string> inspectSphere(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                                       const SpherePose& pose) {
  std::vector<std::string> lines;
  for (const auto& camera : config.cameras) {
    SphereObservation observation;
    std::string note;
    observe(config, camera, findExtrinsic(extrinsics, camera.name), pose, &observation, &note);
    lines.push_back(pose.name + " / " + camera.name + ": " + note);
  }
  return lines;
}

std::string formatHeightReport(const HeightReport& report) {
  std::string text = "\n=== camera z from the sphere ===\n";
  for (const auto& camera : report.cameras) {
    text += format("%s: z %.4f m (input %.4f, change %+.4f), %d observations, std %.4f, range [%.4f, %.4f]\n",
                   camera.name.c_str(), camera.xyz.z(), camera.z_initial, camera.xyz.z() - camera.z_initial,
                   camera.count, camera.z_std, camera.z_min, camera.z_max);
  }
  text += "\n=== sphere observations ===\n";
  text += "  pose / camera: inliers, rejected, rms, free radius, forward, lateral, elevation, center std z, z\n";
  for (const auto& obs : report.observations) {
    text += format("  %s / %s: %d, %d, %.4f, %.4f, %.3f m, %+.3f m, %.1f deg, %.4f, %.4f\n", obs.pose.c_str(),
                   obs.camera.c_str(), obs.inliers, obs.rejected, obs.rms, obs.free_radius, obs.forward,
                   obs.lateral, obs.elevation_deg, obs.center_std_z, obs.z);
  }
  for (const auto& warning : report.warnings) {
    text += "WARNING: " + warning + "\n";
  }
  return text;
}

std::string heightUrdfSnippet(const HeightReport& report, const std::string& base_frame) {
  std::string text;
  for (const auto& camera : report.cameras) {
    text += urdfJoint(camera.joint, camera.frame, base_frame, camera.xyz, camera.rpy);
  }
  return text;
}

void saveHeightReport(const std::string& path, const HeightReport& report, const std::string& base_frame) {
  YAML::Emitter out;
  out << YAML::BeginMap;
  out << YAML::Key << "cameras" << YAML::Value << YAML::BeginSeq;
  for (const auto& camera : report.cameras) {
    out << YAML::BeginMap;
    out << YAML::Key << "name" << YAML::Value << camera.name;
    out << YAML::Key << "joint" << YAML::Value << camera.joint;
    out << YAML::Key << "frame" << YAML::Value << camera.frame;
    emitVector(&out, "xyz", camera.xyz);
    emitVector(&out, "rpy", camera.rpy);
    out << YAML::Key << "z_input" << YAML::Value << camera.z_initial;
    out << YAML::Key << "observations" << YAML::Value << camera.count;
    out << YAML::Key << "z_std" << YAML::Value << camera.z_std;
    out << YAML::Key << "z_range" << YAML::Value << YAML::Flow << YAML::BeginSeq << camera.z_min << camera.z_max
        << YAML::EndSeq;
    out << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "poses" << YAML::Value << YAML::BeginSeq;
  for (const auto& pose : report.poses) {
    out << YAML::Flow << YAML::BeginMap << YAML::Key << "name" << YAML::Value << pose.first << YAML::Key
        << "sphere_top_height" << YAML::Value << pose.second << YAML::EndMap;
  }
  out << YAML::EndSeq;
  // forward / lateral: sphere center relative to the camera origin, along base x / y.
  out << YAML::Key << "observations" << YAML::Value << YAML::BeginSeq;
  for (const auto& obs : report.observations) {
    out << YAML::Flow << YAML::BeginMap << YAML::Key << "pose" << YAML::Value << obs.pose << YAML::Key << "camera"
        << YAML::Value << obs.camera << YAML::Key << "inliers" << YAML::Value << obs.inliers << YAML::Key
        << "rejected" << YAML::Value << obs.rejected << YAML::Key << "rms" << YAML::Value << obs.rms << YAML::Key
        << "free_radius" << YAML::Value << obs.free_radius << YAML::Key << "forward" << YAML::Value
        << obs.forward << YAML::Key << "lateral" << YAML::Value << obs.lateral << YAML::Key << "elevation_deg"
        << YAML::Value << obs.elevation_deg << YAML::Key << "center_std_z" << YAML::Value << obs.center_std_z
        << YAML::Key << "z" << YAML::Value << obs.z << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "warnings" << YAML::Value << YAML::BeginSeq;
  for (const auto& warning : report.warnings) {
    out << warning;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "urdf" << YAML::Value << YAML::Literal << heightUrdfSnippet(report, base_frame);
  out << YAML::EndMap;

  std::ofstream stream(path);
  stream << out.c_str() << "\n";
  if (!stream) {
    throw std::runtime_error("cannot write " + path);
  }
}

}  // namespace cloud_calibration
