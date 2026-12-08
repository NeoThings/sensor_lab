#pragma once

#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace cloud_features {

// The cloud frame origin is the sensor: incidence is measured against the ray from the origin.
struct SphereFitOptions {
  double radius = 0.1;
  // RANSAC accepts radii within radius +- radius_tolerance.
  double radius_tolerance = 0.01;
  double distance_threshold = 0.008;
  int max_iterations = 1000;
  int min_inliers = 50;
  // Drop surface points seen at more than this angle between the ray and the surface normal.
  double max_incidence_deg = 60.0;
  // Drop surface points whose direction from the center is within exclusion_angle_deg of
  // excluded_direction, e.g. where a support rod meets the sphere. Zero vector disables it.
  Eigen::Vector3d excluded_direction = Eigen::Vector3d::Zero();
  double exclusion_angle_deg = 0.0;
  int refine_iterations = 3;
};

struct Sphere {
  // Least-squares center with the radius fixed to SphereFitOptions::radius.
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Matrix3d center_covariance = Eigen::Matrix3d::Zero();
  // Same points with the radius free, for checking the fixed-radius result.
  Eigen::Vector3d free_center = Eigen::Vector3d::Zero();
  double free_radius = 0.0;
  uint32_t inlier_count = 0;
  // Surface points dropped by the exclusion cone or the incidence limit.
  uint32_t rejected_count = 0;
  double rms = 0.0;
};

bool fitSphereKnownRadius(const pcl::PointCloud<pcl::PointXYZ>& cloud, const SphereFitOptions& options,
                          Sphere* sphere, std::vector<int>* inliers);

}  // namespace cloud_features
