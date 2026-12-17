#include "cloud_calibration/ground_calibration.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

#include "cloud_features/ground_plane.h"

namespace cloud_calibration {
namespace {

const cloud_features::GroundPlaneOptions kGroundOptions{};
const int kMinObservations = 3;
const double kDistanceSpread = 0.03;
const double kNormalSpreadDeg = 5.0;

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
    throw std::runtime_error("no extrinsic for camera " + name);
  }
  return found->second;
}

double stddev(const std::vector<double>& values) {
  if (values.size() < 2) {
    return 0.0;
  }
  const double mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
  double sum = 0.0;
  for (double value : values) {
    sum += (value - mean) * (value - mean);
  }
  return std::sqrt(sum / static_cast<double>(values.size() - 1));
}

// Inverse of n = R^T * ez for |pitch| < 90 deg. Yaw is not observable from the floor.
Eigen::Vector2d rollPitchFromUp(const Eigen::Vector3d& up) {
  const Eigen::Vector3d n = up.normalized();
  const double pitch = std::atan2(-n.x(), std::hypot(n.y(), n.z()));
  const double roll = std::atan2(n.y(), n.z());
  return Eigen::Vector2d(roll, pitch);
}

bool observe(const CameraConfig& camera, const Extrinsic& extrinsic, const GroundPose& pose,
             GroundObservation* observation, Eigen::Vector3d* normal, std::string* note) {
  const auto cloud = pose.clouds.find(camera.name);
  if (cloud == pose.clouds.end() || !cloud->second || cloud->second->empty()) {
    *note = "no cloud";
    return false;
  }
  const Eigen::Vector3d expected = rpyToMatrix(extrinsic.rpy).transpose() * Eigen::Vector3d::UnitZ();
  cloud_features::GroundPlane plane;
  if (!cloud_features::fitGroundPlane(*cloud->second, expected, kGroundOptions, &plane)) {
    *note = "no floor near the expected up direction";
    return false;
  }
  if (normal) {
    *normal = plane.normal;
  }
  observation->pose = pose.name;
  observation->camera = camera.name;
  observation->inliers = plane.inliers;
  observation->rms = plane.rms;
  observation->distance = plane.distance;
  observation->z = plane.distance;
  *note = format("%d inliers, rms %.4f, distance %.4f m", plane.inliers, plane.rms, plane.distance);
  return true;
}

void emitVector(YAML::Emitter* out, const char* key, const Eigen::Vector3d& value) {
  *out << YAML::Key << key << YAML::Value << YAML::Flow << YAML::BeginSeq << value.x() << value.y() << value.z()
       << YAML::EndSeq;
}

}  // namespace

GroundReport calibrateGround(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                             const std::vector<GroundPose>& poses, const Logger& log) {
  if (poses.empty()) {
    throw std::runtime_error("no ground poses");
  }
  GroundReport report;
  for (const auto& pose : poses) {
    report.poses.push_back(pose.name);
  }
  for (const auto& camera : config.cameras) {
    const Extrinsic& extrinsic = findExtrinsic(extrinsics, camera.name);
    std::vector<GroundObservation> observations;
    std::vector<Eigen::Vector3d> normals;
    for (const auto& pose : poses) {
      GroundObservation observation;
      Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
      std::string note;
      if (!observe(camera, extrinsic, pose, &observation, &normal, &note)) {
        report.warnings.push_back(pose.name + " / " + camera.name + ": " + note);
        log("  " + pose.name + " / " + camera.name + ": " + note);
        continue;
      }
      normals.push_back(normal);
      observations.push_back(observation);
      log(format("  %s / %s: %s", pose.name.c_str(), camera.name.c_str(), note.c_str()));
    }
    if (observations.empty()) {
      throw std::runtime_error(camera.name + " has no floor observations");
    }
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    std::vector<double> distances;
    for (size_t i = 0; i < observations.size(); ++i) {
      mean += normals[i];
      distances.push_back(observations[i].distance);
    }
    mean.normalize();
    const double distance = std::accumulate(distances.begin(), distances.end(), 0.0) /
                            static_cast<double>(distances.size());
    std::vector<double> angles;
    for (size_t i = 0; i < observations.size(); ++i) {
      const double cosine = std::max(-1.0, std::min(1.0, normals[i].dot(mean)));
      observations[i].normal_error_deg = std::acos(cosine) * 180.0 / M_PI;
      observations[i].z = observations[i].distance - config.base_link_height;
      angles.push_back(observations[i].normal_error_deg);
      report.observations.push_back(observations[i]);
    }
    const Eigen::Vector2d roll_pitch = rollPitchFromUp(mean);
    GroundCameraResult result;
    result.name = camera.name;
    result.joint = camera.joint;
    result.frame = camera.frame;
    result.xyz = extrinsic.xyz;
    result.xyz.z() = distance - config.base_link_height;
    result.rpy = Eigen::Vector3d(roll_pitch.x(), roll_pitch.y(), extrinsic.rpy.z());
    result.z_initial = extrinsic.xyz.z();
    result.roll_initial = extrinsic.rpy.x();
    result.pitch_initial = extrinsic.rpy.y();
    result.count = static_cast<int>(observations.size());
    result.distance_std = stddev(distances);
    result.normal_std_deg = stddev(angles);
    const Eigen::Vector3d rebuilt = rpyToMatrix(result.rpy).transpose() * Eigen::Vector3d::UnitZ();
    if (rebuilt.dot(mean) < 0.999) {
      throw std::runtime_error(camera.name + ": floor normal does not match the solved roll and pitch");
    }
    if (result.count < kMinObservations) {
      report.warnings.push_back(camera.name + " has fewer than 3 floor observations");
    }
    const auto span = std::minmax_element(distances.begin(), distances.end());
    if (*span.second - *span.first > kDistanceSpread) {
      report.warnings.push_back(format("%s: floor distance span %.3f m is larger than %.2f m", camera.name.c_str(),
                                       *span.second - *span.first, kDistanceSpread));
    }
    if (!angles.empty() && *std::max_element(angles.begin(), angles.end()) > kNormalSpreadDeg) {
      report.warnings.push_back(format("%s: floor normals differ by %.1f deg", camera.name.c_str(),
                                       *std::max_element(angles.begin(), angles.end())));
    }
    report.cameras.push_back(result);
  }
  return report;
}

std::vector<std::string> inspectGround(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                                       const GroundPose& pose) {
  std::vector<std::string> lines;
  for (const auto& camera : config.cameras) {
    GroundObservation observation;
    std::string note;
    observe(camera, findExtrinsic(extrinsics, camera.name), pose, &observation, nullptr, &note);
    lines.push_back(pose.name + " / " + camera.name + ": " + note);
  }
  return lines;
}

std::string formatGroundReport(const GroundReport& report) {
  std::string text = "\n=== camera roll, pitch and z from the floor ===\n";
  for (const auto& camera : report.cameras) {
    text += format("%s: roll %.4f (input %.4f), pitch %.4f (input %.4f), z %.4f (input %.4f), %d observations, "
                   "distance std %.4f\n",
                   camera.name.c_str(), camera.rpy.x(), camera.roll_initial, camera.rpy.y(), camera.pitch_initial,
                   camera.xyz.z(), camera.z_initial, camera.count, camera.distance_std);
  }
  for (const auto& obs : report.observations) {
    text += format("  %s / %s: %d inliers, rms %.4f, distance %.4f, z %.4f, normal error %.2f deg\n",
                   obs.pose.c_str(), obs.camera.c_str(), obs.inliers, obs.rms, obs.distance, obs.z,
                   obs.normal_error_deg);
  }
  for (const auto& warning : report.warnings) {
    text += "WARNING: " + warning + "\n";
  }
  return text;
}

std::string groundUrdfSnippet(const GroundReport& report, const std::string& base_frame) {
  std::string text;
  for (const auto& camera : report.cameras) {
    text += urdfJoint(camera.joint, camera.frame, base_frame, camera.xyz, camera.rpy);
  }
  return text;
}

void saveGroundReport(const std::string& path, const GroundReport& report, const std::string& base_frame) {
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
    out << YAML::Key << "roll_input" << YAML::Value << camera.roll_initial;
    out << YAML::Key << "pitch_input" << YAML::Value << camera.pitch_initial;
    out << YAML::Key << "observations" << YAML::Value << camera.count;
    out << YAML::Key << "distance_std" << YAML::Value << camera.distance_std;
    out << YAML::Key << "normal_std_deg" << YAML::Value << camera.normal_std_deg;
    out << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "poses" << YAML::Value << YAML::BeginSeq;
  for (const auto& pose : report.poses) {
    out << YAML::Flow << YAML::BeginMap << YAML::Key << "name" << YAML::Value << pose << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "observations" << YAML::Value << YAML::BeginSeq;
  for (const auto& obs : report.observations) {
    out << YAML::Flow << YAML::BeginMap << YAML::Key << "pose" << YAML::Value << obs.pose << YAML::Key << "camera"
        << YAML::Value << obs.camera << YAML::Key << "inliers" << YAML::Value << obs.inliers << YAML::Key << "rms"
        << YAML::Value << obs.rms << YAML::Key << "distance" << YAML::Value << obs.distance << YAML::Key << "z"
        << YAML::Value << obs.z << YAML::Key << "normal_error_deg" << YAML::Value << obs.normal_error_deg
        << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "warnings" << YAML::Value << YAML::BeginSeq;
  for (const auto& warning : report.warnings) {
    out << warning;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "urdf" << YAML::Value << YAML::Literal << groundUrdfSnippet(report, base_frame);
  out << YAML::EndMap;
  std::ofstream stream(path);
  stream << out.c_str() << "\n";
  if (!stream) {
    throw std::runtime_error("cannot write " + path);
  }
}

}  // namespace cloud_calibration
