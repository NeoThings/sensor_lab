#include "cloud_features/plane_extractor.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

#include <Eigen/Eigenvalues>

#include <pcl/common/centroid.h>
#include <pcl/filters/crop_box.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/segmentation/sac_segmentation.h>

namespace cloud_features {
namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using CloudPtr = Cloud::Ptr;

struct Accumulated {
  Plane plane;
  CloudPtr points;
};

std::string formatEquation(float a, float b, float c, float d) {
  const char* names[] = {"x", "y", "z"};
  const float coeffs[] = {a, b, c, d};
  std::ostringstream text;
  text << std::fixed << std::setprecision(4);
  bool first = true;
  for (int i = 0; i < 4; ++i) {
    float value = coeffs[i];
    if (std::fabs(value) < 5e-5f) {
      value = 0.f;
    }
    const float magnitude = std::fabs(value);
    if (!first) {
      text << (value < 0.f ? " - " : " + ");
    } else if (value < 0.f) {
      text << "-";
    }
    text << magnitude;
    if (i < 3) {
      text << " " << names[i];
    }
    first = false;
  }
  text << " = 0";
  return text.str();
}

void sanitize(PlaneFitOptions* options) {
  if (options->fit_method != "direct" && options->fit_method != "ransac") {
    options->fit_method = "ransac";
  }
  if (options->distance_threshold <= 0.0) {
    options->distance_threshold = 0.02;
  }
  if (options->max_planes < 1) {
    options->max_planes = 1;
  }
  if (options->min_inliers < 3) {
    options->min_inliers = 3;
  }
  if (options->max_iterations < 1) {
    options->max_iterations = 1;
  }
  if (options->normal_reference_axis != "x" && options->normal_reference_axis != "y" &&
      options->normal_reference_axis != "z") {
    options->normal_reference_axis = "z";
  }
}

PlaneFitOptions effectiveOptions(const PlaneFitOptions& base, const Roi& roi) {
  PlaneFitOptions options = base;
  if (!roi.fit_method.empty()) {
    options.fit_method = roi.fit_method;
  }
  if (roi.max_planes > 0) {
    options.max_planes = roi.max_planes;
  }
  sanitize(&options);
  if (options.fit_method == "direct") {
    options.max_planes = 1;
  }
  return options;
}

void normalizeRoi(Roi* roi) {
  const double mins[] = {roi->min_x, roi->min_y, roi->min_z};
  double maxs[] = {roi->max_x, roi->max_y, roi->max_z};
  double ordered_min[] = {mins[0], mins[1], mins[2]};
  for (int axis = 0; axis < 3; ++axis) {
    if (ordered_min[axis] > maxs[axis]) {
      std::swap(ordered_min[axis], maxs[axis]);
    }
  }
  roi->min_x = ordered_min[0];
  roi->min_y = ordered_min[1];
  roi->min_z = ordered_min[2];
  roi->max_x = maxs[0];
  roi->max_y = maxs[1];
  roi->max_z = maxs[2];
}

CloudPtr cleanCloud(const Cloud& raw, bool remove_zero_points) {
  CloudPtr cleaned(new Cloud);
  cleaned->header = raw.header;
  cleaned->reserve(raw.size());
  for (const auto& point : raw.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
      continue;
    }
    if (remove_zero_points && std::fabs(point.x) < 1e-6f && std::fabs(point.y) < 1e-6f &&
        std::fabs(point.z) < 1e-6f) {
      continue;
    }
    cleaned->push_back(point);
  }
  cleaned->width = static_cast<uint32_t>(cleaned->size());
  cleaned->height = 1;
  cleaned->is_dense = true;
  return cleaned;
}

CloudPtr cropToRoi(const CloudPtr& cloud, const Roi& roi) {
  pcl::CropBox<pcl::PointXYZ> crop;
  crop.setInputCloud(cloud);
  crop.setMin(Eigen::Vector4f(static_cast<float>(roi.min_x), static_cast<float>(roi.min_y),
                              static_cast<float>(roi.min_z), 1.f));
  crop.setMax(Eigen::Vector4f(static_cast<float>(roi.max_x), static_cast<float>(roi.max_y),
                              static_cast<float>(roi.max_z), 1.f));
  CloudPtr ranged(new Cloud);
  crop.filter(*ranged);
  ranged->header = cloud->header;
  return ranged;
}

CloudPtr downsample(const CloudPtr& cloud, double leaf_size) {
  if (leaf_size <= 1e-6 || cloud->empty()) {
    return cloud;
  }
  pcl::VoxelGrid<pcl::PointXYZ> voxel;
  voxel.setInputCloud(cloud);
  const float leaf = static_cast<float>(leaf_size);
  voxel.setLeafSize(leaf, leaf, leaf);
  CloudPtr working(new Cloud);
  voxel.filter(*working);
  working->header = cloud->header;
  return working;
}

void orientNormal(const PlaneFitOptions& options, Eigen::Vector3f* normal, float* d,
                  const Eigen::Vector3f& centroid) {
  bool flip = false;
  if (options.normal_direction == "none") {
    flip = false;
  } else if (options.normal_direction == "x") {
    flip = normal->x() < 0.f;
  } else if (options.normal_direction == "y") {
    flip = normal->y() < 0.f;
  } else if (options.normal_direction == "z") {
    flip = normal->z() < 0.f;
  } else {
    flip = centroid.norm() > 1e-3f && normal->dot(centroid) > 0.f;
  }
  if (flip) {
    *normal = -(*normal);
    *d = -(*d);
  }
}

void buildBasis(const Eigen::Vector3f& normal, Eigen::Vector3f* axis_u, Eigen::Vector3f* axis_v) {
  const Eigen::Vector3f helper =
      std::fabs(normal.z()) < 0.9f ? Eigen::Vector3f::UnitZ() : Eigen::Vector3f::UnitX();
  *axis_u = normal.cross(helper).normalized();
  *axis_v = normal.cross(*axis_u).normalized();
}

void alignAxesToSpread(const Cloud& cloud, const std::vector<int>& indices,
                       const Eigen::Vector3f& centroid, Eigen::Vector3f* axis_u,
                       Eigen::Vector3f* axis_v) {
  double cuu = 0.0;
  double cvv = 0.0;
  double cuv = 0.0;
  for (int index : indices) {
    const auto& point = cloud.points[index];
    const Eigen::Vector3f delta(point.x - centroid.x(), point.y - centroid.y(), point.z - centroid.z());
    const double u = delta.dot(*axis_u);
    const double v = delta.dot(*axis_v);
    cuu += u * u;
    cvv += v * v;
    cuv += u * v;
  }
  if (cuu + cvv < 1e-12) {
    return;
  }
  const double trace = cuu + cvv;
  const double det = cuu * cvv - cuv * cuv;
  const double disc = std::max(0.0, 0.25 * trace * trace - det);
  const double lambda = 0.5 * trace + std::sqrt(disc);
  Eigen::Vector2f major_axis(static_cast<float>(cuv), static_cast<float>(lambda - cuu));
  if (major_axis.norm() < 1e-8f) {
    major_axis = Eigen::Vector2f(1.f, 0.f);
  } else {
    major_axis.normalize();
  }
  const Eigen::Vector2f minor_axis(-major_axis.y(), major_axis.x());
  const Eigen::Vector3f u = (*axis_u) * major_axis.x() + (*axis_v) * major_axis.y();
  const Eigen::Vector3f v = (*axis_u) * minor_axis.x() + (*axis_v) * minor_axis.y();
  *axis_u = u.normalized();
  *axis_v = v.normalized();
}

void fillAxisAngle(const PlaneFitOptions& options, Plane* plane) {
  Eigen::Vector3f reference = Eigen::Vector3f::UnitZ();
  if (options.normal_reference_axis == "x") {
    reference = Eigen::Vector3f::UnitX();
  } else if (options.normal_reference_axis == "y") {
    reference = Eigen::Vector3f::UnitY();
  }
  const Eigen::Vector3f normal(plane->a, plane->b, plane->c);
  const float cos_theta = std::max(-1.f, std::min(1.f, reference.dot(normal)));
  const float angle = std::acos(cos_theta);
  Eigen::Vector3f axis = reference.cross(normal);
  if (axis.norm() < 1e-6f) {
    const Eigen::Vector3f helper =
        std::fabs(reference.z()) < 0.9f ? Eigen::Vector3f::UnitZ() : Eigen::Vector3f::UnitX();
    axis = reference.cross(helper).normalized();
  } else {
    axis.normalize();
  }

  plane->rax = axis.x();
  plane->ray = axis.y();
  plane->raz = axis.z();
  plane->rot_angle = angle;
  plane->reference_axis = options.normal_reference_axis == "x" || options.normal_reference_axis == "y"
                              ? options.normal_reference_axis
                              : "z";

  std::ostringstream text;
  text << std::fixed << std::setprecision(3);
  text << "from +" << plane->reference_axis << " axis=(" << plane->rax << ", " << plane->ray << ", "
       << plane->raz << ") angle=" << std::setprecision(2) << (angle * 180.f / std::acos(-1.f))
       << " deg";
  plane->axis_angle = text.str();
}

bool buildPlane(const PlaneFitOptions& options, const Cloud& cloud, const std::vector<int>& indices,
                float a, float b, float c, float d, Plane* plane) {
  Eigen::Vector3f normal(a, b, c);
  const float norm = normal.norm();
  if (norm < 1e-6f || indices.size() < 3) {
    return false;
  }
  normal /= norm;
  d /= norm;

  Eigen::Vector4f centroid4;
  pcl::PointIndices pcl_indices;
  pcl_indices.indices = indices;
  if (pcl::compute3DCentroid(cloud, pcl_indices, centroid4) <= 0) {
    return false;
  }
  Eigen::Vector3f centroid = centroid4.head<3>();
  orientNormal(options, &normal, &d, centroid);

  const float signed_distance = normal.dot(centroid) + d;
  centroid -= normal * signed_distance;

  Eigen::Vector3f axis_u;
  Eigen::Vector3f axis_v;
  buildBasis(normal, &axis_u, &axis_v);
  alignAxesToSpread(cloud, indices, centroid, &axis_u, &axis_v);

  float min_u = std::numeric_limits<float>::infinity();
  float max_u = -std::numeric_limits<float>::infinity();
  float min_v = std::numeric_limits<float>::infinity();
  float max_v = -std::numeric_limits<float>::infinity();
  double residual_sq = 0.0;
  for (int index : indices) {
    const auto& point = cloud.points[index];
    const Eigen::Vector3f p(point.x, point.y, point.z);
    const Eigen::Vector3f delta = p - centroid;
    const float u = delta.dot(axis_u);
    const float v = delta.dot(axis_v);
    min_u = std::min(min_u, u);
    max_u = std::max(max_u, u);
    min_v = std::min(min_v, v);
    max_v = std::max(max_v, v);
    const float dist = normal.dot(p) + d;
    residual_sq += static_cast<double>(dist) * static_cast<double>(dist);
  }

  plane->a = normal.x();
  plane->b = normal.y();
  plane->c = normal.z();
  plane->d = d;
  plane->cx = centroid.x();
  plane->cy = centroid.y();
  plane->cz = centroid.z();
  plane->ux = axis_u.x();
  plane->uy = axis_u.y();
  plane->uz = axis_u.z();
  plane->vx = axis_v.x();
  plane->vy = axis_v.y();
  plane->vz = axis_v.z();
  plane->min_u = min_u;
  plane->max_u = max_u;
  plane->min_v = min_v;
  plane->max_v = max_v;
  plane->inlier_count = static_cast<uint32_t>(indices.size());
  plane->rms = std::sqrt(residual_sq / static_cast<double>(indices.size()));
  plane->equation = formatEquation(plane->a, plane->b, plane->c, plane->d);
  fillAxisAngle(options, plane);
  return true;
}

void refitPlane(const PlaneFitOptions& options, Plane* plane, const CloudPtr& cloud) {
  if (!cloud || cloud->size() < 3) {
    return;
  }
  Eigen::Vector4f centroid;
  if (pcl::compute3DCentroid(*cloud, centroid) <= 0) {
    return;
  }
  Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
  for (const auto& point : cloud->points) {
    const Eigen::Vector3f delta(point.x - centroid[0], point.y - centroid[1], point.z - centroid[2]);
    covariance += delta * delta.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
  if (solver.info() != Eigen::Success) {
    return;
  }
  const Eigen::Vector3f normal = solver.eigenvectors().col(0);
  std::vector<int> indices(cloud->size());
  std::iota(indices.begin(), indices.end(), 0);
  Plane refit;
  if (buildPlane(options, *cloud, indices, normal.x(), normal.y(), normal.z(),
                 -normal.dot(centroid.head<3>()), &refit)) {
    *plane = refit;
  }
}

std::vector<Plane> fitDirect(const CloudPtr& cloud, const PlaneFitOptions& options) {
  Plane plane;
  refitPlane(options, &plane, cloud);
  if (plane.inlier_count < 3) {
    return {};
  }
  return {plane};
}

int findSimilarPlane(const PlaneFitOptions& options, const std::vector<Accumulated>& accumulated,
                     const Plane& candidate) {
  if (options.merge_angle_deg <= 0.0 || options.merge_offset <= 0.0) {
    return -1;
  }
  const float angle_limit = static_cast<float>(options.merge_angle_deg * std::acos(-1.0) / 180.0);
  const Eigen::Vector3f candidate_normal(candidate.a, candidate.b, candidate.c);
  const Eigen::Vector3f candidate_centroid(candidate.cx, candidate.cy, candidate.cz);
  for (size_t i = 0; i < accumulated.size(); ++i) {
    const Plane& plane = accumulated[i].plane;
    const Eigen::Vector3f normal(plane.a, plane.b, plane.c);
    const float dot = std::max(-1.f, std::min(1.f, normal.dot(candidate_normal)));
    if (std::acos(dot) > angle_limit) {
      continue;
    }
    const float candidate_to_plane = std::fabs(normal.dot(candidate_centroid) + plane.d);
    const Eigen::Vector3f centroid(plane.cx, plane.cy, plane.cz);
    const float plane_to_candidate = std::fabs(candidate_normal.dot(centroid) + candidate.d);
    if (candidate_to_plane <= options.merge_offset && plane_to_candidate <= options.merge_offset) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

std::vector<Plane> extractPlanes(const CloudPtr& cloud, const PlaneFitOptions& options) {
  std::vector<Accumulated> accumulated;
  CloudPtr remaining = cloud;

  pcl::SACSegmentation<pcl::PointXYZ> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setDistanceThreshold(options.distance_threshold);
  seg.setMaxIterations(options.max_iterations);
  seg.setProbability(0.99);

  // Keep searching after a merge. Noise just outside distance_threshold would
  // otherwise be reported again as another copy of the same surface.
  while (static_cast<int>(accumulated.size()) < options.max_planes &&
         static_cast<int>(remaining->size()) >= options.min_inliers) {
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    pcl::ModelCoefficients::Ptr coeff(new pcl::ModelCoefficients);
    seg.setInputCloud(remaining);
    seg.segment(*inliers, *coeff);
    if (coeff->values.size() < 4 || static_cast<int>(inliers->indices.size()) < options.min_inliers) {
      break;
    }

    Plane plane;
    if (!buildPlane(options, *remaining, inliers->indices, coeff->values[0], coeff->values[1],
                    coeff->values[2], coeff->values[3], &plane)) {
      break;
    }

    CloudPtr inlier_cloud(new Cloud);
    CloudPtr leftover(new Cloud);
    pcl::ExtractIndices<pcl::PointXYZ> extract;
    extract.setInputCloud(remaining);
    extract.setIndices(inliers);
    extract.setNegative(false);
    extract.filter(*inlier_cloud);
    extract.setNegative(true);
    extract.filter(*leftover);
    remaining = leftover;

    const int match = findSimilarPlane(options, accumulated, plane);
    if (match >= 0) {
      auto& points = *accumulated[match].points;
      points.points.reserve(points.points.size() + inlier_cloud->points.size());
      points.points.insert(points.points.end(), inlier_cloud->points.begin(),
                           inlier_cloud->points.end());
      points.width = static_cast<uint32_t>(points.points.size());
      points.height = 1;
      points.is_dense = true;
      refitPlane(options, &accumulated[match].plane, accumulated[match].points);
    } else {
      accumulated.push_back(Accumulated{plane, inlier_cloud});
    }
  }

  std::vector<Plane> planes;
  planes.reserve(accumulated.size());
  for (const auto& item : accumulated) {
    planes.push_back(item.plane);
  }
  return planes;
}

bool fitLeastSquares(const Cloud& cloud, const std::vector<int>& indices, Eigen::Vector3f* normal, float* d) {
  if (indices.size() < 3) {
    return false;
  }
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  for (int index : indices) {
    centroid += cloud.points[index].getVector3fMap().cast<double>();
  }
  centroid /= static_cast<double>(indices.size());
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  for (int index : indices) {
    const Eigen::Vector3d delta = cloud.points[index].getVector3fMap().cast<double>() - centroid;
    covariance += delta * delta.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
  if (solver.info() != Eigen::Success) {
    return false;
  }
  const Eigen::Vector3d fitted = solver.eigenvectors().col(0);
  *normal = fitted.cast<float>();
  *d = static_cast<float>(-fitted.dot(centroid));
  return true;
}

std::vector<int> selectWithin(const Cloud& cloud, const Eigen::Vector3f& normal, float d, double threshold) {
  std::vector<int> indices;
  for (size_t i = 0; i < cloud.size(); ++i) {
    if (std::fabs(normal.dot(cloud.points[i].getVector3fMap()) + d) < threshold) {
      indices.push_back(static_cast<int>(i));
    }
  }
  return indices;
}

void stampRoi(const Roi& roi, int index, const std::string& name, const PlaneFitOptions& options,
              Plane* plane) {
  plane->fit_method = options.fit_method;
  plane->roi_index = index;
  plane->roi_name = name;
  plane->roi_bounded = roi.bounded;
  if (!roi.bounded) {
    return;
  }
  plane->roi_min_x = static_cast<float>(roi.min_x);
  plane->roi_min_y = static_cast<float>(roi.min_y);
  plane->roi_min_z = static_cast<float>(roi.min_z);
  plane->roi_max_x = static_cast<float>(roi.max_x);
  plane->roi_max_y = static_cast<float>(roi.max_y);
  plane->roi_max_z = static_cast<float>(roi.max_z);
}

}  // namespace

bool fitPlaneNearNormal(const Cloud& cloud, const Eigen::Vector3f& expected_normal,
                        const ConstrainedPlaneOptions& options, Plane* plane, std::vector<int>* inliers) {
  const int min_inliers = std::max(3, options.min_inliers);
  if (static_cast<int>(cloud.size()) < min_inliers || expected_normal.norm() < 1e-6f) {
    return false;
  }
  const Eigen::Vector3f axis = expected_normal.normalized();
  const double max_angle = options.max_normal_deviation_deg * std::acos(-1.0) / 180.0;

  CloudPtr input(new Cloud(cloud));
  pcl::SACSegmentation<pcl::PointXYZ> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setAxis(axis);
  seg.setEpsAngle(max_angle);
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

  Eigen::Vector3f normal(coeff.values[0], coeff.values[1], coeff.values[2]);
  float d = coeff.values[3];
  std::vector<int> selected = found.indices;
  for (int iteration = 0; iteration < 2; ++iteration) {
    if (!fitLeastSquares(cloud, selected, &normal, &d)) {
      return false;
    }
    selected = selectWithin(cloud, normal, d, options.distance_threshold);
  }
  if (normal.dot(axis) < 0.f) {
    normal = -normal;
    d = -d;
  }
  // The least-squares refit is not bounded by the RANSAC angle limit.
  if (normal.dot(axis) < std::cos(max_angle) || static_cast<int>(selected.size()) < min_inliers) {
    return false;
  }

  PlaneFitOptions build_options;
  build_options.normal_direction = "none";
  if (!buildPlane(build_options, cloud, selected, normal.x(), normal.y(), normal.z(), d, plane)) {
    return false;
  }
  plane->fit_method = "constrained";
  if (inliers) {
    *inliers = std::move(selected);
  }
  return true;
}

void PlaneExtractor::configure(const CloudFilterOptions& filter, std::vector<Roi> rois,
                               const PlaneFitOptions& options) {
  filter_ = filter;
  rois_ = std::move(rois);
  options_ = options;
}

PlaneExtractionResult PlaneExtractor::extract(const Cloud& cloud) const {
  PlaneExtractionResult result;
  result.roi_cloud.reset(new Cloud);
  result.roi_cloud->header = cloud.header;

  const CloudPtr cleaned = cleanCloud(cloud, filter_.remove_zero_points);
  std::vector<Roi> rois = rois_;
  if (rois.empty()) {
    Roi whole;
    whole.name = "cloud";
    whole.bounded = false;
    rois.push_back(whole);
  }

  for (size_t index = 0; index < rois.size(); ++index) {
    Roi roi = rois[index];
    if (!roi.enable) {
      continue;
    }
    if (roi.bounded) {
      normalizeRoi(&roi);
    }
    const PlaneFitOptions options = effectiveOptions(options_, roi);
    const CloudPtr cropped = roi.bounded ? cropToRoi(cleaned, roi) : cleaned;
    *result.roi_cloud += *cropped;

    const CloudPtr working = downsample(cropped, filter_.voxel_leaf_size);
    RoiSummary summary;
    summary.name = roi.name.empty() ? "roi" + std::to_string(index) : roi.name;
    summary.index = static_cast<int>(index);
    summary.fit_method = options.fit_method;
    summary.point_count = static_cast<uint32_t>(working->size());

    std::vector<Plane> fitted;
    if (static_cast<int>(working->size()) >= options.min_inliers) {
      fitted = options.fit_method == "direct" ? fitDirect(working, options) : extractPlanes(working, options);
    }
    for (auto& plane : fitted) {
      stampRoi(roi, summary.index, summary.name, options, &plane);
      result.planes.push_back(std::move(plane));
    }
    summary.plane_count = static_cast<uint32_t>(fitted.size());
    result.rois.push_back(summary);
  }

  result.roi_cloud->width = static_cast<uint32_t>(result.roi_cloud->size());
  result.roi_cloud->height = 1;
  result.roi_cloud->is_dense = true;
  return result;
}

}  // namespace cloud_features
