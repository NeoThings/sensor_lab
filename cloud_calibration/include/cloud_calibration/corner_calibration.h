#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "cloud_calibration/config.h"
#include "cloud_calibration/session.h"

namespace cloud_calibration {

using Logger = std::function<void(const std::string&)>;

struct CameraResult {
  std::string name;
  std::string joint;
  std::string frame;
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
  Eigen::Vector3d delta_xyz = Eigen::Vector3d::Zero();
  double delta_rotation_deg = 0.0;
  // 1-sigma of the small rotation about base_link x / y / z.
  Eigen::Vector3d rotation_std_deg = Eigen::Vector3d::Zero();
  Eigen::Vector3d translation_std = Eigen::Vector3d::Zero();
  bool z_fixed = true;
};

struct CornerResult {
  std::string name;
  double angle_deg = 0.0;
  double std_deg = 0.0;
};

struct PoseResult {
  std::string name;
  std::string corner;
  double d_a_measured = 0.0;
  double d_a = 0.0;
  double d_b_measured = 0.0;
  double d_b = 0.0;
  double theta_measured_deg = 0.0;
  double theta_deg = 0.0;
};

struct ObservationResult {
  std::string pose;
  std::string camera;
  std::string wall;
  int inliers = 0;
  double fit_rms = 0.0;
  double residual_rms = 0.0;
  // Signed distance of the fitted points' centroid from the wall model.
  double centroid_offset = 0.0;
  double normal_error_deg = 0.0;
  // Angle between the fitted wall normal (in base_link) and the horizontal plane.
  double tilt_in_base_deg = 0.0;
};

struct CalibrationReport {
  std::vector<CameraResult> cameras;
  std::vector<CornerResult> corners;
  std::vector<PoseResult> poses;
  std::vector<ObservationResult> observations;
  std::vector<std::string> warnings;
};

CalibrationReport calibrate(const CalibrationConfig& config, const std::vector<PoseData>& poses,
                            const Logger& log);

// Wall segmentation of one pose with the initial extrinsics, one line per camera.
std::vector<std::string> inspectPose(const CalibrationConfig& config, const PoseData& pose);

std::string formatReport(const CalibrationReport& report);
std::string urdfSnippet(const CalibrationReport& report, const std::string& base_frame);
std::string urdfJoint(const std::string& joint, const std::string& frame, const std::string& base_frame,
                      const Eigen::Vector3d& xyz, const Eigen::Vector3d& rpy);
void saveReport(const std::string& path, const CalibrationReport& report, const std::string& base_frame);

// URDF convention: R = Rz(yaw) * Ry(pitch) * Rx(roll).
Eigen::Matrix3d rpyToMatrix(const Eigen::Vector3d& rpy);
Eigen::Vector3d matrixToRpy(const Eigen::Matrix3d& rotation);

}  // namespace cloud_calibration
