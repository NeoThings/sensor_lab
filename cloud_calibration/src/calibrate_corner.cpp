// Solve base_link -> camera extrinsics from a capture directory written by capture_corner.

#include <cstring>
#include <iostream>
#include <string>

#include "cloud_calibration/config.h"
#include "cloud_calibration/corner_calibration.h"
#include "cloud_calibration/session.h"

namespace {

void usage() {
  std::cout << "usage: calibrate_corner <session_dir> [--config corner_calibration.yaml] "
               "[--output result.yaml]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string session;
  std::string config_path;
  std::string output;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      usage();
      return 0;
    }
    if ((arg == "--config" || arg == "--output") && i + 1 < argc) {
      (arg == "--config" ? config_path : output) = argv[++i];
    } else if (session.empty() && arg.compare(0, 2, "--") != 0) {
      session = arg;
    } else {
      usage();
      return 1;
    }
  }
  if (session.empty()) {
    usage();
    return 1;
  }

  try {
    if (config_path.empty()) {
      config_path = cloud_calibration::defaultConfigPath();
    }
    const cloud_calibration::CalibrationConfig config = cloud_calibration::loadConfig(config_path);
    const auto poses = cloud_calibration::loadSession(session);
    std::cout << "loaded " << poses.size() << " poses from " << session << "\n";

    const auto report =
        cloud_calibration::calibrate(config, poses, [](const std::string& line) { std::cout << line << "\n"; });
    std::cout << cloud_calibration::formatReport(report);
    std::cout << "\n=== URDF ===\n" << cloud_calibration::urdfSnippet(report, config.base_frame);

    if (output.empty()) {
      output = session + "/calibration_result.yaml";
    }
    cloud_calibration::saveReport(output, report, config.base_frame);
    std::cout << "saved " << output << "\n";
  } catch (const std::exception& error) {
    std::cerr << "calibration failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
