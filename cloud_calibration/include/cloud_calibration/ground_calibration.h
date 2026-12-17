#pragma once

#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "cloud_calibration/config.h"
#include "cloud_calibration/corner_calibration.h"
#include "cloud_calibration/height_calibration.h"
#include "cloud_calibration/session.h"

// Roll, pitch and camera height from the floor.
// The floor normal in the camera is n = R^T * ez, which does not depend on yaw:
//   n = (-sin(pitch), cos(pitch) sin(roll), cos(pitch) cos(roll))
// so the floor fixes roll and pitch. Its distance from the camera fixes
//   z = distance - base_link_height.
// x, y and yaw stay at the values in the supplied extrinsics (the corner result).

namespace cloud_calibration {

struct GroundObservation {
  std::string pose;
  std::string camera;
  int inliers = 0;
  double rms = 0.0;
  double distance = 0.0;
  double z = 0.0;
  // Angle between this view's floor normal and the averaged normal.
  double normal_error_deg = 0.0;
};

struct GroundCameraResult {
  std::string name;
  std::string joint;
  std::string frame;
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
  double z_initial = 0.0;
  double roll_initial = 0.0;
  double pitch_initial = 0.0;
  int count = 0;
  double distance_std = 0.0;
  double normal_std_deg = 0.0;
};

struct GroundReport {
  std::vector<GroundCameraResult> cameras;
  std::vector<std::string> poses;
  std::vector<GroundObservation> observations;
  std::vector<std::string> warnings;
};

GroundReport calibrateGround(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                             const std::vector<GroundPose>& poses, const Logger& log);

std::vector<std::string> inspectGround(const CalibrationConfig& config, const ExtrinsicMap& extrinsics,
                                       const GroundPose& pose);

std::string formatGroundReport(const GroundReport& report);
std::string groundUrdfSnippet(const GroundReport& report, const std::string& base_frame);
void saveGroundReport(const std::string& path, const GroundReport& report, const std::string& base_frame);

}  // namespace cloud_calibration
