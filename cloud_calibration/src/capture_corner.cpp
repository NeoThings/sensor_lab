// Interactive capture: for every robot pose record both camera clouds and the manual measurements.
// Run with rosrun (not roslaunch), it reads measurements from the terminal.

#include <cmath>
#include <ctime>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/bind.hpp>
#include <boost/filesystem.hpp>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>

#include "cloud_calibration/config.h"
#include "cloud_calibration/corner_calibration.h"
#include "cloud_calibration/ground_calibration.h"
#include "cloud_calibration/height_calibration.h"
#include "cloud_calibration/session.h"

namespace cloud_calibration {
namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;

class CloudCollector {
 public:
  CloudCollector(ros::NodeHandle* node, const std::vector<CameraConfig>& cameras) {
    for (const auto& camera : cameras) {
      buffers_[camera.name];
      subscribers_.push_back(node->subscribe<sensor_msgs::PointCloud2>(
          camera.topic, 2, boost::bind(&CloudCollector::callback, this, _1, camera.name)));
    }
  }

  std::map<std::string, std::vector<sensor_msgs::PointCloud2ConstPtr>> collect(int count, double timeout) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& buffer : buffers_) {
        buffer.second.clear();
      }
      target_ = count;
    }
    const ros::WallTime deadline = ros::WallTime::now() + ros::WallDuration(timeout);
    while (ros::ok() && ros::WallTime::now() < deadline) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        bool full = true;
        for (const auto& buffer : buffers_) {
          full = full && static_cast<int>(buffer.second.size()) >= count;
        }
        if (full) {
          break;
        }
      }
      ros::WallDuration(0.05).sleep();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    target_ = 0;
    return buffers_;
  }

 private:
  void callback(const sensor_msgs::PointCloud2ConstPtr& message, const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& buffer = buffers_[name];
    if (static_cast<int>(buffer.size()) < target_) {
      buffer.push_back(message);
    }
  }

  std::mutex mutex_;
  int target_ = 0;
  std::map<std::string, std::vector<sensor_msgs::PointCloud2ConstPtr>> buffers_;
  std::vector<ros::Subscriber> subscribers_;
};

Cloud::Ptr mergeFrames(const std::vector<sensor_msgs::PointCloud2ConstPtr>& frames, const CaptureConfig& capture,
                       double voxel_leaf_size) {
  Cloud::Ptr merged(new Cloud);
  for (const auto& message : frames) {
    Cloud frame;
    pcl::fromROSMsg(*message, frame);
    for (const auto& point : frame.points) {
      const float range = point.getVector3fMap().norm();
      if (std::isfinite(range) && range >= capture.min_range && range <= capture.max_range) {
        merged->push_back(point);
      }
    }
  }
  if (voxel_leaf_size > 0.0 && !merged->empty()) {
    pcl::VoxelGrid<pcl::PointXYZ> voxel;
    const float leaf = static_cast<float>(voxel_leaf_size);
    voxel.setLeafSize(leaf, leaf, leaf);
    voxel.setInputCloud(merged);
    Cloud::Ptr filtered(new Cloud);
    voxel.filter(*filtered);
    merged = filtered;
  }
  merged->width = static_cast<uint32_t>(merged->size());
  merged->height = 1;
  merged->is_dense = true;
  return merged;
}

std::string readLine(const std::string& prompt) {
  std::cout << prompt << std::flush;
  std::string line;
  if (!std::getline(std::cin, line)) {
    return "q";
  }
  const size_t begin = line.find_first_not_of(" \t\r");
  const size_t end = line.find_last_not_of(" \t\r");
  return begin == std::string::npos ? "" : line.substr(begin, end - begin + 1);
}

std::vector<double> parseNumbers(std::string text, bool* ok) {
  for (char& c : text) {
    if (c == ',') {
      c = ' ';
    }
  }
  std::istringstream stream(text);
  std::vector<double> values;
  std::string token;
  *ok = true;
  while (stream >> token) {
    try {
      size_t used = 0;
      values.push_back(std::stod(token, &used));
      *ok = *ok && used == token.size();
    } catch (const std::exception&) {
      *ok = false;
    }
  }
  return values;
}

double askDistance(const std::string& prompt) {
  while (true) {
    const std::string text = readLine(prompt);
    if (text.empty()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    bool ok = false;
    const auto values = parseNumbers(text, &ok);
    if (ok && values.size() == 1) {
      return values[0];
    }
    std::cout << "  请输入一个数字\n";
  }
}

void askTheta(PoseRecord* record) {
  while (true) {
    const std::string text =
        readLine("  theta: 直接输入角度(度)，或输入 front rear baseline 三个数(米)，回车跳过: ");
    if (text.empty()) {
      return;
    }
    bool ok = false;
    const auto values = parseNumbers(text, &ok);
    if (ok && values.size() == 1) {
      record->theta_deg = values[0];
      return;
    }
    if (ok && values.size() == 3) {
      PoseRecord candidate = *record;
      candidate.front = values[0];
      candidate.rear = values[1];
      candidate.baseline = values[2];
      try {
        std::cout << "  theta = " << resolveTheta(candidate) * 180.0 / M_PI << " deg\n";
        *record = candidate;
        return;
      } catch (const std::exception& error) {
        std::cout << "  " << error.what() << "\n";
        continue;
      }
    }
    std::cout << "  需要 1 个或 3 个数\n";
  }
}

std::string defaultOutput() {
  const char* home = std::getenv("HOME");
  char stamp[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
  return std::string(home ? home : ".") + "/corner_calib/" + stamp;
}

std::string poseName(const std::string& prefix, int index) {
  char name[64];
  std::snprintf(name, sizeof(name), "%s_%02d", prefix.c_str(), index);
  return name;
}

void usage() {
  std::cout << "usage: capture_corner [--mode corner|sphere|ground] [--config corner_calibration.yaml]\n"
               "                      [--output capture_dir] [--extrinsics calibration_result.yaml]\n"
               "                      [--once [--corner name] [--d-a m] [--d-b m]\n"
               "                              [--theta deg | --theta-from front rear baseline] [--top-height m]]\n"
               "  --extrinsics is only used by the sphere check, default <capture_dir>/calibration_result.yaml\n"
               "  if it exists, otherwise the config initial values\n"
               "  --once captures a single pose without prompts, using the measurements given on the command line;\n"
               "  exit code 3 when no camera delivered points\n";
}

double parseNumber(const std::string& text, const std::string& option) {
  bool ok = false;
  const auto values = parseNumbers(text, &ok);
  if (!ok || values.size() != 1) {
    throw std::runtime_error(option + " needs a number, got '" + text + "'");
  }
  return values[0];
}

ExtrinsicMap checkExtrinsics(const CalibrationConfig& config, const std::string& directory, std::string path) {
  if (path.empty() && boost::filesystem::exists(directory + "/calibration_result.yaml")) {
    path = directory + "/calibration_result.yaml";
  }
  if (path.empty()) {
    std::cout << "检查使用配置中的外参初值\n";
    return initialExtrinsics(config);
  }
  std::cout << "检查使用外参 " << path << "\n";
  return loadExtrinsics(path);
}

double askTopHeight(double previous) {
  char hint[32] = "";
  if (std::isfinite(previous)) {
    std::snprintf(hint, sizeof(hint), " [%.4f]", previous);
  }
  while (true) {
    const std::string text = readLine(std::string("  球顶离地高度(m)") + hint + "，回车" +
                                      (std::isfinite(previous) ? "沿用" : "跳过") + ": ");
    if (text.empty()) {
      return previous;
    }
    bool ok = false;
    const auto values = parseNumbers(text, &ok);
    if (ok && values.size() == 1) {
      return values[0];
    }
    std::cout << "  请输入一个数字\n";
  }
}

int run(int argc, char** argv) {
  std::string config_path;
  std::string directory;
  std::string extrinsics_path;
  std::string mode = kCornerPose;
  bool once = false;
  PoseRecord preset;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if ((arg == "--config" || arg == "--output" || arg == "--extrinsics" || arg == "--mode") && i + 1 < argc) {
      std::string& target =
          arg == "--config" ? config_path : arg == "--output" ? directory : arg == "--mode" ? mode : extrinsics_path;
      target = argv[++i];
    } else if (arg == "--once") {
      once = true;
    } else if (arg == "--corner" && i + 1 < argc) {
      preset.corner = argv[++i];
    } else if ((arg == "--d-a" || arg == "--d-b" || arg == "--theta" || arg == "--top-height") && i + 1 < argc) {
      double& target = arg == "--d-a"     ? preset.d_a
                       : arg == "--d-b"   ? preset.d_b
                       : arg == "--theta" ? preset.theta_deg
                                          : preset.sphere_top_height;
      target = parseNumber(argv[++i], arg);
    } else if (arg == "--theta-from" && i + 3 < argc) {
      preset.front = parseNumber(argv[++i], arg);
      preset.rear = parseNumber(argv[++i], arg);
      preset.baseline = parseNumber(argv[++i], arg);
    } else {
      usage();
      return arg == "-h" || arg == "--help" ? 0 : 1;
    }
  }
  if (mode != kCornerPose && mode != kSpherePose && mode != kGroundPose) {
    usage();
    return 1;
  }
  const bool sphere_mode = mode == kSpherePose;
  const bool ground_mode = mode == kGroundPose;
  const CalibrationConfig config = loadConfig(config_path.empty() ? defaultConfigPath() : config_path);
  if (directory.empty()) {
    directory = defaultOutput();
  }
  boost::filesystem::create_directories(directory);
  std::vector<PoseRecord> records = loadMeasurements(directory);
  if (!records.empty()) {
    std::cout << "继续已有采集，已有 " << records.size() << " 个位姿\n";
  }
  const ExtrinsicMap extrinsics =
      (sphere_mode || ground_mode) ? checkExtrinsics(config, directory, extrinsics_path) : ExtrinsicMap();
  const double voxel_leaf_size = sphere_mode ? config.sphere.voxel_leaf_size : config.capture.voxel_leaf_size;
  const std::string prefix = ground_mode ? "ground" : sphere_mode ? "sphere" : "pose";
  double top_height = std::numeric_limits<double>::quiet_NaN();
  for (const auto& record : records) {
    if (record.type == kSpherePose && std::isfinite(record.sphere_top_height)) {
      top_height = record.sphere_top_height;
    }
  }

  ros::NodeHandle node;
  CloudCollector collector(&node, config.cameras);
  ros::AsyncSpinner spinner(2);
  spinner.start();
  std::cout << "采集目录: " << directory << "\n";
  for (const auto& camera : config.cameras) {
    std::cout << "  " << camera.name << " <- " << camera.topic << "\n";
  }

  std::string corner = "corner0";
  for (const auto& record : records) {
    if (record.type == kCornerPose) {
      corner = record.corner;
    }
  }
  if (!preset.corner.empty()) {
    corner = preset.corner;
  }
  const std::string prompt = sphere_mode ? "\n机器人正对标定球并静止后按回车采集，q 退出: "
                            : ground_mode ? "\n机器人停在能看到地面的位置并静止后按回车采集，q 退出: "
                                          : "\n机器人对准墙角并静止后按回车采集，q 退出: ";
  bool captured = false;
  while (ros::ok() && !(once && captured)) {
    if (!once && readLine(prompt) == "q") {
      break;
    }
    captured = true;
    const auto buffers = collector.collect(config.capture.frames, config.capture.timeout);

    int index = 0;
    auto taken = [&](int candidate) {
      const std::string name = poseName(prefix, candidate);
      for (const auto& record : records) {
        if (record.name == name) {
          return true;
        }
      }
      for (const auto& camera : config.cameras) {
        if (boost::filesystem::exists(directory + "/" + name + "_" + camera.name + ".pcd")) {
          return true;
        }
      }
      return false;
    };
    while (taken(index)) {
      ++index;
    }
    PoseRecord record;
    record.name = poseName(prefix, index);
    record.type = mode;

    PoseData pose;
    pose.name = record.name;
    for (const auto& camera : config.cameras) {
      const auto& frames = buffers.at(camera.name);
      if (frames.empty()) {
        std::cout << "  " << camera.name << ": 没有收到点云，检查 topic " << camera.topic << "\n";
        continue;
      }
      const std::string& frame_id = frames.front()->header.frame_id;
      if (!camera.frame.empty() && frame_id != camera.frame) {
        std::cout << "  注意 " << camera.name << " 点云 frame_id 为 " << frame_id << "，配置为 " << camera.frame
                  << "\n";
      }
      const Cloud::Ptr cloud = mergeFrames(frames, config.capture, voxel_leaf_size);
      if (cloud->empty()) {
        std::cout << "  " << camera.name << ": " << frames.size() << " 帧, 量程内没有点，不保存\n";
        continue;
      }
      const std::string file = record.name + "_" + camera.name + ".pcd";
      pcl::io::savePCDFileBinaryCompressed(directory + "/" + file, *cloud);
      const std::string ply = record.name + "_" + camera.name + ".ply";
      if (pcl::io::savePLYFileBinary(directory + "/" + ply, *cloud) < 0) {
        std::cout << "  " << camera.name << ": 无法写出 " << ply << "\n";
      }
      record.clouds[camera.name] = file;
      pose.clouds[camera.name] = cloud;
      std::cout << "  " << camera.name << ": " << frames.size() << " 帧, 降采样后 " << cloud->size()
                << " 点, 已保存 " << file << " 和 " << ply << "\n";
    }
    if (record.clouds.empty()) {
      if (once) {
        return 3;
      }
      continue;
    }

    if (ground_mode) {
      records.push_back(record);
      saveMeasurements(directory, records);
      std::cout << "  已保存 " << record.name << "\n";
      GroundPose ground;
      ground.name = record.name;
      ground.clouds = pose.clouds;
      std::cout << "  检查：\n";
      for (const auto& line : inspectGround(config, extrinsics, ground)) {
        std::cout << "    " << line << "\n";
      }
      continue;
    }

    if (sphere_mode) {
      top_height = once ? preset.sphere_top_height : askTopHeight(top_height);
      record.sphere_top_height = top_height;
      records.push_back(record);
      saveMeasurements(directory, records);
      std::cout << "  已保存 " << record.name << "，测量值可之后在 measurements.yaml 中修改\n";
      if (hasMeasurements(record)) {
        SpherePose sphere;
        sphere.name = record.name;
        sphere.top_height = record.sphere_top_height;
        sphere.clouds = pose.clouds;
        std::cout << "  检查：\n";
        for (const auto& line : inspectSphere(config, extrinsics, sphere)) {
          std::cout << "    " << line << "\n";
        }
      }
      continue;
    }

    if (once) {
      record.corner = corner;
      record.d_a = preset.d_a;
      record.d_b = preset.d_b;
      record.theta_deg = preset.theta_deg;
      record.front = preset.front;
      record.rear = preset.rear;
      record.baseline = preset.baseline;
    } else {
      const std::string corner_text = readLine("  墙角编号 [" + corner + "]: ");
      corner = corner_text.empty() ? corner : corner_text;
      record.corner = corner;
      record.d_a = askDistance("  d_a 到左墙 A 的垂直距离(m)，回车跳过: ");
      record.d_b = askDistance("  d_b 到右墙 B 的垂直距离(m)，回车跳过: ");
      askTheta(&record);
    }
    records.push_back(record);
    saveMeasurements(directory, records);
    std::cout << "  已保存 " << record.name << "，测量值可之后在 measurements.yaml 中修改\n";

    if (hasMeasurements(record)) {
      pose.corner = record.corner;
      pose.d_a = record.d_a;
      pose.d_b = record.d_b;
      pose.theta = resolveTheta(record);
      std::cout << "  检查（初值外参，第一轮门限）：\n";
      for (const auto& line : inspectPose(config, pose)) {
        std::cout << "  " << line << "\n";
      }
    }
  }
  spinner.stop();
  if (once) {
    return 0;
  }
  const char* tool = sphere_mode ? "calibrate_height " : ground_mode ? "calibrate_ground " : "calibrate_corner ";
  std::cout << "\n标定: rosrun cloud_calibration " << tool << directory << "\n";
  return 0;
}

}  // namespace
}  // namespace cloud_calibration

int main(int argc, char** argv) {
  ros::init(argc, argv, "corner_capture", ros::init_options::AnonymousName | ros::init_options::NoSigintHandler);
  try {
    return cloud_calibration::run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "capture failed: " << error.what() << "\n";
    return 1;
  }
}
