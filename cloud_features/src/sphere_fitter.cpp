#include "cloud_features/sphere_fitter.h"

#include <algorithm>
#include <cmath>

#include <Eigen/Cholesky>
#include <pcl/segmentation/sac_segmentation.h>

namespace cloud_features {
namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;

// Gauss-Newton on |p - c| - r. With fit_radius false the radius stays fixed.
bool refine(const Cloud& cloud, const std::vector<int>& indices, bool fit_radius, Eigen::Vector3d* center,
            double* radius, Eigen::Matrix3d* center_information) {
  for (int iteration = 0; iteration < 20; ++iteration) {
    Eigen::Matrix4d normal = Eigen::Matrix4d::Zero();
    Eigen::Vector4d gradient = Eigen::Vector4d::Zero();
    for (int index : indices) {
      const Eigen::Vector3d delta = cloud.points[index].getVector3fMap().cast<double>() - *center;
      const double length = delta.norm();
      if (length < 1e-9) {
        continue;
      }
      Eigen::Vector4d jacobian;
      jacobian << -delta / length, -1.0;
      normal += jacobian * jacobian.transpose();
      gradient += jacobian * (length - *radius);
    }
    const int size = fit_radius ? 4 : 3;
    const Eigen::VectorXd step =
        normal.topLeftCorner(size, size).ldlt().solve(-gradient.head(size));
    if (!step.allFinite()) {
      return false;
    }
    *center += step.head<3>();
    if (fit_radius) {
      *radius += step(3);
    }
    if (center_information) {
      *center_information = normal.topLeftCorner<3, 3>();
    }
    if (step.norm() < 1e-8) {
      break;
    }
  }
  return true;
}

}  // namespace

bool fitSphereKnownRadius(const Cloud& cloud, const SphereFitOptions& options, Sphere* sphere,
                          std::vector<int>* inliers) {
  const int min_inliers = std::max(4, options.min_inliers);
  if (static_cast<int>(cloud.size()) < min_inliers || options.radius <= 0.0) {
    return false;
  }

  Cloud::Ptr input(new Cloud(cloud));
  pcl::SACSegmentation<pcl::PointXYZ> seg;
  seg.setOptimizeCoefficients(false);
  seg.setModelType(pcl::SACMODEL_SPHERE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setRadiusLimits(options.radius - options.radius_tolerance, options.radius + options.radius_tolerance);
  seg.setDistanceThreshold(options.distance_threshold);
  seg.setMaxIterations(std::max(1, options.max_iterations));
  seg.setProbability(0.99);
  seg.setInputCloud(input);
  pcl::PointIndices found;
  pcl::ModelCoefficients coeff;
  seg.segment(found, coeff);
  if (coeff.values.size() < 4 || static_cast<int>(found.indices.size()) < min_inliers) {
    return false;
  }

  Eigen::Vector3d center(coeff.values[0], coeff.values[1], coeff.values[2]);
  const double radius = options.radius;
  const double cos_incidence = std::cos(options.max_incidence_deg * M_PI / 180.0);
  const bool exclude = options.exclusion_angle_deg > 0.0 && options.excluded_direction.norm() > 1e-9;
  const Eigen::Vector3d excluded = exclude ? options.excluded_direction.normalized() : Eigen::Vector3d::Zero();
  const double cos_exclusion = std::cos(options.exclusion_angle_deg * M_PI / 180.0);

  std::vector<int> selected;
  uint32_t rejected = 0;
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  for (int iteration = 0; iteration < std::max(1, options.refine_iterations); ++iteration) {
    selected.clear();
    rejected = 0;
    for (size_t i = 0; i < cloud.size(); ++i) {
      const Eigen::Vector3d point = cloud.points[i].getVector3fMap().cast<double>();
      const Eigen::Vector3d offset = point - center;
      const double length = offset.norm();
      if (std::fabs(length - radius) >= options.distance_threshold || length < 1e-9) {
        continue;
      }
      const Eigen::Vector3d normal = offset / length;
      const bool grazing = -normal.dot(point) / std::max(point.norm(), 1e-9) < cos_incidence;
      const bool near_support = exclude && normal.dot(excluded) > cos_exclusion;
      if (grazing || near_support) {
        ++rejected;
        continue;
      }
      selected.push_back(static_cast<int>(i));
    }
    if (static_cast<int>(selected.size()) < min_inliers) {
      return false;
    }
    double fixed_radius = radius;
    if (!refine(cloud, selected, false, &center, &fixed_radius, &information)) {
      return false;
    }
  }

  double squared = 0.0;
  for (int index : selected) {
    squared += std::pow((cloud.points[index].getVector3fMap().cast<double>() - center).norm() - radius, 2);
  }
  const double rms = std::sqrt(squared / static_cast<double>(selected.size()));

  sphere->free_center = center;
  sphere->free_radius = radius;
  if (!refine(cloud, selected, true, &sphere->free_center, &sphere->free_radius, nullptr)) {
    sphere->free_radius = 0.0;
  }
  sphere->center = center;
  sphere->center_covariance = rms * rms * information.inverse();
  sphere->inlier_count = static_cast<uint32_t>(selected.size());
  sphere->rejected_count = rejected;
  sphere->rms = rms;
  if (inliers) {
    *inliers = std::move(selected);
  }
  return true;
}

}  // namespace cloud_features
