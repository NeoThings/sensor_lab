#pragma once

#include <limits>
#include <map>
#include <string>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace cloud_calibration {

using CloudMap = std::map<std::string, pcl::PointCloud<pcl::PointXYZ>::Ptr>;

const char kCornerPose[] = "corner";
const char kSpherePose[] = "sphere";
const char kGroundPose[] = "ground";

// One robot pose in measurements.yaml. Unmeasured values are NaN.
struct PoseRecord {
  std::string name;
  // kCornerPose, kSpherePose or kGroundPose.
  std::string type = kCornerPose;
  bool enable = true;
  std::string corner = "corner0";
  double d_a = std::numeric_limits<double>::quiet_NaN();
  double d_b = std::numeric_limits<double>::quiet_NaN();
  double theta_deg = std::numeric_limits<double>::quiet_NaN();
  // theta_from: two points on a chassis line parallel to base x. front/rear are laser ranges
  // to wall A taken perpendicular to that line (along base y).
  double front = std::numeric_limits<double>::quiet_NaN();
  double rear = std::numeric_limits<double>::quiet_NaN();
  double baseline = std::numeric_limits<double>::quiet_NaN();
  // Sphere poses: height of the sphere top above the floor.
  double sphere_top_height = std::numeric_limits<double>::quiet_NaN();
  // "lidar" when d_a, d_b and theta came from the single-line scan. Empty for a manual measurement.
  std::string source;
  double lidar_rms_a = std::numeric_limits<double>::quiet_NaN();
  double lidar_rms_b = std::numeric_limits<double>::quiet_NaN();
  // Camera name -> PCD file name relative to the session directory.
  std::map<std::string, std::string> clouds;
};

// theta in radians from theta_deg, or atan((rear - front) / baseline). Throws when missing.
double resolveTheta(const PoseRecord& record);
bool hasMeasurements(const PoseRecord& record);

std::vector<PoseRecord> loadMeasurements(const std::string& directory);
void saveMeasurements(const std::string& directory, const std::vector<PoseRecord>& records);

struct PoseData {
  std::string name;
  std::string corner;
  double d_a = 0.0;
  double d_b = 0.0;
  double theta = 0.0;
  CloudMap clouds;
};

struct SpherePose {
  std::string name;
  double top_height = 0.0;
  CloudMap clouds;
};

struct GroundPose {
  std::string name;
  CloudMap clouds;
};

// Loads the record's PCD files from directory.
PoseData toPoseData(const PoseRecord& record, const std::string& directory);
SpherePose toSpherePose(const PoseRecord& record, const std::string& directory);
// Enabled poses of one type with their clouds loaded. Throws when a pose lacks measurements
// or there is no such pose.
std::vector<PoseData> loadSession(const std::string& directory);
std::vector<SpherePose> loadSpherePoses(const std::string& directory);
std::vector<GroundPose> loadGroundPoses(const std::string& directory);

}  // namespace cloud_calibration
