#include "cloud_features/ground_plane.h"

#include "cloud_features/plane_extractor.h"

namespace cloud_features {

bool fitGroundPlane(const pcl::PointCloud<pcl::PointXYZ>& cloud, const Eigen::Vector3d& expected_up,
                    const GroundPlaneOptions& options, GroundPlane* plane) {
  if (plane == nullptr || expected_up.norm() < 1e-6) {
    return false;
  }
  ConstrainedPlaneOptions constrained;
  constrained.distance_threshold = options.distance_threshold;
  constrained.max_iterations = options.max_iterations;
  constrained.max_normal_deviation_deg = options.max_normal_deviation_deg;
  constrained.min_inliers = options.min_inliers;

  Plane fitted;
  const Eigen::Vector3f axis = expected_up.cast<float>();
  if (!fitPlaneNearNormal(cloud, axis, constrained, &fitted, nullptr)) {
    return false;
  }
  plane->normal = Eigen::Vector3d(fitted.a, fitted.b, fitted.c).normalized();
  if (plane->normal.dot(expected_up) < 0.0) {
    plane->normal = -plane->normal;
    fitted.d = -fitted.d;
  }
  plane->distance = fitted.d;
  plane->inliers = static_cast<int>(fitted.inlier_count);
  plane->rms = fitted.rms;
  return plane->distance > 0.0 && plane->inliers >= options.min_inliers;
}

}  // namespace cloud_features
