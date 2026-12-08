#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "cloud_calibration/config.h"
#include "cloud_calibration/corner_calibration.h"
#include "cloud_calibration/session.h"

// z of each camera from a sphere of known radius whose top height above the floor is measured.
// Rotation and x/y come from the corner calibration; for every observation
//   z = (sphere_top_height - radius - base_link_height) - (R_bc * center_in_camera).z

namespace cloud_calibration {

struct Extrinsic {
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
};

using ExtrinsicMap = std::map<std::string, Extrinsic>;

ExtrinsicMap initialExtrinsics(const CalibrationConfig& config);
// cameras[].{name, xyz, rpy} of a calibrate_corner result file.
ExtrinsicMap loadExtrinsics(const std::string& path);

struct SphereObservation {
  std::string pose;
  std::string camera;
  int inliers = 0;
  int rejected = 0;
  double rms = 0.0;
  double free_radius = 0.0;
  // Sphere center relative to the camera, in base_link axes.
  double forward = 0.0;
  double lateral = 0.0;
  double elevation_deg = 0.0;
  // 1-sigma of the fitted center height from point noise only.
  double center_std_z = 0.0;
  double z = 0.0;
};

struct HeightCameraResult {
  std::string name;
  std::string joint;
  std::string frame;
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
  double z_initial = 0.0;
  int count = 0;
  double z_std = 0.0;
  double z_min = 0.0;
  double z_max = 0.0;
};

struct HeightReport {
  // Name and sphere_top_height of every pose used.
  std::vector<std::pair<std::string, double>> poses;
  std::vector<HeightCameraResult> cameras;
  std::vector<SphereObservation> observations;
  std::vector<std::string> warnings;
};

HeightReport calibrateHeight(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                             const std::vector<SpherePose>& poses, const Logger& log);

// Sphere fit of one pose with the given extrinsics, one line per camera.
std::vector<std::string> inspectSphere(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                                       const SpherePose& pose);

std::string formatHeightReport(const HeightReport& report);
std::string heightUrdfSnippet(const HeightReport& report, const std::string& base_frame);
void saveHeightReport(const std::string& path, const HeightReport& report, const std::string& base_frame);

}  // namespace cloud_calibration
