#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace cloud_features {

// Axis-aligned region in the cloud frame. bounded=false uses the whole cloud.
// fit_method "" and max_planes < 0 inherit PlaneFitOptions.
struct Roi {
  std::string name;
  bool enable = true;
  bool bounded = true;
  double min_x = -2.0;
  double min_y = -2.0;
  double min_z = -2.0;
  double max_x = 2.0;
  double max_y = 2.0;
  double max_z = 2.0;
  std::string fit_method;
  int max_planes = -1;
};

// fit_method "direct": one least-squares plane for every point in the ROI.
// fit_method "ransac": up to max_planes planes inside the ROI.
struct PlaneFitOptions {
  std::string fit_method = "ransac";
  double distance_threshold = 0.02;
  int max_iterations = 1000;
  int min_inliers = 100;
  int max_planes = 3;
  double merge_angle_deg = 10.0;
  double merge_offset = 0.05;
  std::string normal_direction = "camera";
  std::string normal_reference_axis = "z";
};

struct CloudFilterOptions {
  double voxel_leaf_size = 0.0;
  bool remove_zero_points = true;
};

// Model: a*x + b*y + c*z + d = 0, with (a, b, c) a unit normal.
struct Plane {
  float a = 0.f;
  float b = 0.f;
  float c = 0.f;
  float d = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  float cz = 0.f;
  float ux = 1.f;
  float uy = 0.f;
  float uz = 0.f;
  float vx = 0.f;
  float vy = 1.f;
  float vz = 0.f;
  float min_u = 0.f;
  float max_u = 0.f;
  float min_v = 0.f;
  float max_v = 0.f;
  uint32_t inlier_count = 0;
  float rms = 0.f;
  std::string equation;
  float rax = 1.f;
  float ray = 0.f;
  float raz = 0.f;
  float rot_angle = 0.f;
  std::string reference_axis = "z";
  std::string axis_angle;
  int roi_index = -1;
  std::string roi_name;
  std::string fit_method;
  bool roi_bounded = false;
  float roi_min_x = 0.f;
  float roi_min_y = 0.f;
  float roi_min_z = 0.f;
  float roi_max_x = 0.f;
  float roi_max_y = 0.f;
  float roi_max_z = 0.f;
};

struct RoiSummary {
  std::string name;
  int index = -1;
  std::string fit_method;
  uint32_t point_count = 0;
  uint32_t plane_count = 0;
};

struct PlaneExtractionResult {
  pcl::PointCloud<pcl::PointXYZ>::Ptr roi_cloud;
  std::vector<Plane> planes;
  std::vector<RoiSummary> rois;
};

struct ConstrainedPlaneOptions {
  double distance_threshold = 0.015;
  int max_iterations = 300;
  double max_normal_deviation_deg = 10.0;
  int min_inliers = 100;
};

// RANSAC plane whose normal stays within max_normal_deviation_deg of expected_normal, refined by
// least squares on its inliers. The returned normal points the same way as expected_normal.
bool fitPlaneNearNormal(const pcl::PointCloud<pcl::PointXYZ>& cloud, const Eigen::Vector3f& expected_normal,
                        const ConstrainedPlaneOptions& options, Plane* plane, std::vector<int>* inliers);

// Configurable plane extraction. Each enabled ROI is fitted on its own.
// direct fits one plane per ROI. ransac searches that ROI for several planes.
class PlaneExtractor {
 public:
  void configure(const CloudFilterOptions& filter, std::vector<Roi> rois, const PlaneFitOptions& options);
  PlaneExtractionResult extract(const pcl::PointCloud<pcl::PointXYZ>& cloud) const;

 private:
  CloudFilterOptions filter_;
  std::vector<Roi> rois_;
  PlaneFitOptions options_;
};

}  // namespace cloud_features
