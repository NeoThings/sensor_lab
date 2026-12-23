#include "cloud_calibration/session.h"

#include <cmath>
#include <fstream>
#include <stdexcept>

#include <boost/filesystem.hpp>
#include <pcl/io/pcd_io.h>
#include <yaml-cpp/yaml.h>

namespace cloud_calibration {
namespace {

const char kMeasurementFile[] = "measurements.yaml";

double readOptional(const YAML::Node& node, const char* key) {
  if (!node[key] || node[key].IsNull()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return node[key].as<double>();
}

void emitOptional(YAML::Emitter* out, const char* key, double value) {
  *out << YAML::Key << key << YAML::Value;
  if (std::isfinite(value)) {
    *out << value;
  } else {
    *out << YAML::Null;
  }
}

CloudMap loadClouds(const PoseRecord& record, const std::string& directory) {
  CloudMap clouds;
  for (const auto& entry : record.clouds) {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    const std::string path = directory + "/" + entry.second;
    if (pcl::io::loadPCDFile(path, *cloud) < 0) {
      throw std::runtime_error("cannot read " + path);
    }
    clouds[entry.first] = cloud;
  }
  return clouds;
}

}  // namespace

double resolveTheta(const PoseRecord& record) {
  if (std::isfinite(record.theta_deg)) {
    return record.theta_deg * M_PI / 180.0;
  }
  if (std::isfinite(record.front) && std::isfinite(record.rear) && std::isfinite(record.baseline) &&
      record.baseline > 0.0) {
    // front/rear are ranges along base y, perpendicular to the baseline.
    return std::atan((record.rear - record.front) / record.baseline);
  }
  throw std::runtime_error("pose " + record.name + " needs theta_deg or theta_from");
}

bool hasMeasurements(const PoseRecord& record) {
  if (record.type == kGroundPose) {
    return !record.clouds.empty();
  }
  if (record.type == kSpherePose) {
    return std::isfinite(record.sphere_top_height);
  }
  if (!std::isfinite(record.d_a) || !std::isfinite(record.d_b)) {
    return false;
  }
  try {
    resolveTheta(record);
  } catch (const std::runtime_error&) {
    return false;
  }
  return true;
}

std::vector<PoseRecord> loadMeasurements(const std::string& directory) {
  const std::string path = directory + "/" + kMeasurementFile;
  std::vector<PoseRecord> records;
  if (!boost::filesystem::exists(path)) {
    return records;
  }
  const YAML::Node root = YAML::LoadFile(path);
  for (const auto& node : root["poses"]) {
    PoseRecord record;
    record.name = node["name"].as<std::string>();
    if (node["type"]) {
      record.type = node["type"].as<std::string>();
    }
    if (record.type != kCornerPose && record.type != kSpherePose && record.type != kGroundPose) {
      throw std::runtime_error("pose " + record.name + " has unknown type " + record.type);
    }
    if (node["enable"]) {
      record.enable = node["enable"].as<bool>();
    }
    if (node["corner"]) {
      record.corner = node["corner"].as<std::string>();
    }
    record.d_a = readOptional(node, "d_a");
    record.d_b = readOptional(node, "d_b");
    record.theta_deg = readOptional(node, "theta_deg");
    if (node["theta_from"] && node["theta_from"].IsMap()) {
      record.front = readOptional(node["theta_from"], "front");
      record.rear = readOptional(node["theta_from"], "rear");
      record.baseline = readOptional(node["theta_from"], "baseline");
    }
    if (node["source"]) {
      record.source = node["source"].as<std::string>();
    }
    if (node["lidar_rms"] && node["lidar_rms"].IsMap()) {
      record.lidar_rms_a = readOptional(node["lidar_rms"], "a");
      record.lidar_rms_b = readOptional(node["lidar_rms"], "b");
    }
    record.sphere_top_height = readOptional(node, "sphere_top_height");
    for (const auto& cloud : node["clouds"]) {
      record.clouds[cloud.first.as<std::string>()] = cloud.second.as<std::string>();
    }
    records.push_back(record);
  }
  return records;
}

void saveMeasurements(const std::string& directory, const std::vector<PoseRecord>& records) {
  YAML::Emitter out;
  out << YAML::BeginMap << YAML::Key << "poses" << YAML::Value << YAML::BeginSeq;
  for (const auto& record : records) {
    out << YAML::BeginMap;
    out << YAML::Key << "name" << YAML::Value << record.name;
    out << YAML::Key << "type" << YAML::Value << record.type;
    out << YAML::Key << "enable" << YAML::Value << record.enable;
    if (record.type == kSpherePose) {
      emitOptional(&out, "sphere_top_height", record.sphere_top_height);
    } else if (record.type != kGroundPose) {
      out << YAML::Key << "corner" << YAML::Value << record.corner;
      emitOptional(&out, "d_a", record.d_a);
      emitOptional(&out, "d_b", record.d_b);
      if (std::isfinite(record.front) || std::isfinite(record.rear)) {
        out << YAML::Key << "theta_from" << YAML::Value << YAML::Flow << YAML::BeginMap;
        emitOptional(&out, "front", record.front);
        emitOptional(&out, "rear", record.rear);
        emitOptional(&out, "baseline", record.baseline);
        out << YAML::EndMap;
      } else {
        emitOptional(&out, "theta_deg", record.theta_deg);
      }
      if (!record.source.empty()) {
        out << YAML::Key << "source" << YAML::Value << record.source;
      }
      if (std::isfinite(record.lidar_rms_a) || std::isfinite(record.lidar_rms_b)) {
        out << YAML::Key << "lidar_rms" << YAML::Value << YAML::Flow << YAML::BeginMap;
        emitOptional(&out, "a", record.lidar_rms_a);
        emitOptional(&out, "b", record.lidar_rms_b);
        out << YAML::EndMap;
      }
    }
    out << YAML::Key << "clouds" << YAML::Value << YAML::BeginMap;
    for (const auto& cloud : record.clouds) {
      out << YAML::Key << cloud.first << YAML::Value << cloud.second;
    }
    out << YAML::EndMap << YAML::EndMap;
  }
  out << YAML::EndSeq << YAML::EndMap;

  std::ofstream stream(directory + "/" + kMeasurementFile);
  stream << "# type: corner 为墙角位姿，sphere 为标定球位姿。enable: false 可排除某个位姿。\n"
            "# corner: d_a / d_b 为 base_link 原点到左墙 A / 右墙 B 的垂直距离 (m)；\n"
            "#   theta_deg 为 base_link x 轴与墙 A 的夹角，0 = 平行墙 A 朝向墙角，90 = 正对墙 A，\n"
            "#   也可以写 theta_from: {front, rear, baseline}。\n"
            "# sphere: sphere_top_height 为球顶离地高度 (m)。\n"
            "# ground: 地面位姿，只保存点云，不需要手工测量。\n"
         << out.c_str() << "\n";
  if (!stream) {
    throw std::runtime_error("cannot write " + directory + "/" + kMeasurementFile);
  }
}

PoseData toPoseData(const PoseRecord& record, const std::string& directory) {
  if (!std::isfinite(record.d_a) || !std::isfinite(record.d_b)) {
    throw std::runtime_error("pose " + record.name + " needs d_a and d_b");
  }
  PoseData pose;
  pose.name = record.name;
  pose.corner = record.corner;
  pose.d_a = record.d_a;
  pose.d_b = record.d_b;
  pose.theta = resolveTheta(record);
  pose.clouds = loadClouds(record, directory);
  return pose;
}

SpherePose toSpherePose(const PoseRecord& record, const std::string& directory) {
  if (!std::isfinite(record.sphere_top_height)) {
    throw std::runtime_error("pose " + record.name + " needs sphere_top_height");
  }
  SpherePose pose;
  pose.name = record.name;
  pose.top_height = record.sphere_top_height;
  pose.clouds = loadClouds(record, directory);
  return pose;
}

std::vector<PoseData> loadSession(const std::string& directory) {
  std::vector<PoseData> poses;
  for (const auto& record : loadMeasurements(directory)) {
    if (record.enable && record.type == kCornerPose) {
      poses.push_back(toPoseData(record, directory));
    }
  }
  if (poses.empty()) {
    throw std::runtime_error("no enabled corner poses in " + directory + "/" + kMeasurementFile);
  }
  return poses;
}

GroundPose toGroundPose(const PoseRecord& record, const std::string& directory) {
  if (record.clouds.empty()) {
    throw std::runtime_error("pose " + record.name + " has no clouds");
  }
  GroundPose pose;
  pose.name = record.name;
  pose.clouds = loadClouds(record, directory);
  return pose;
}

std::vector<SpherePose> loadSpherePoses(const std::string& directory) {
  std::vector<SpherePose> poses;
  for (const auto& record : loadMeasurements(directory)) {
    if (record.enable && record.type == kSpherePose) {
      poses.push_back(toSpherePose(record, directory));
    }
  }
  if (poses.empty()) {
    throw std::runtime_error("no enabled sphere poses in " + directory + "/" + kMeasurementFile);
  }
  return poses;
}

std::vector<GroundPose> loadGroundPoses(const std::string& directory) {
  std::vector<GroundPose> poses;
  for (const auto& record : loadMeasurements(directory)) {
    if (record.enable && record.type == kGroundPose) {
      poses.push_back(toGroundPose(record, directory));
    }
  }
  if (poses.empty()) {
    throw std::runtime_error("no enabled ground poses in " + directory + "/" + kMeasurementFile);
  }
  return poses;
}

}  // namespace cloud_calibration
