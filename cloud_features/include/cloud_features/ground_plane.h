#pragma once

#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace cloud_features {

// Floor plane in the cloud frame: normal · x + distance = 0.
// normal is a unit vector pointing the same way as the expected up direction.
// distance is positive when the cloud origin (the camera) is on the up side of the plane,
// so it is the camera's height above the floor along that normal.
struct GroundPlane {
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  double distance = 0.0;
  int inliers = 0;
  double rms = 0.0;
};

struct GroundPlaneOptions {
  double distance_threshold = 0.02;
  int max_iterations = 800;
  // Wide enough that a rough initial extrinsic still accepts the floor.
  double max_normal_deviation_deg = 25.0;
  int min_inliers = 200;
};

// Fits the floor. expected_up is the up direction in the cloud frame, R_base_camera^T * ez.
// Returns false when the cloud has no plane near that direction.
bool fitGroundPlane(const pcl::PointCloud<pcl::PointXYZ>& cloud, const Eigen::Vector3d& expected_up,
                    const GroundPlaneOptions& options, GroundPlane* plane);

}  // namespace cloud_features
