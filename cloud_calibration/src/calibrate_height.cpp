// Solve camera z from the sphere poses of a capture directory. Rotation and x/y come from the
// calibrate_corner result.

#include <iostream>
#include <string>

#include <boost/filesystem.hpp>

#include "cloud_calibration/config.h"
#include "cloud_calibration/height_calibration.h"
#include "cloud_calibration/session.h"

namespace {

void usage() {
  std::cout << "usage: calibrate_height <session_dir> [--extrinsics calibration_result.yaml | --use-initial]\n"
               "                        [--config corner_calibration.yaml] [--output height_result.yaml]\n"
               "  --extrinsics defaults to <session_dir>/calibration_result.yaml\n"
               "  --use-initial takes rotation and x/y from the config initial values\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string session;
  std::string config_path;
  std::string extrinsics_path;
  std::string output;
  bool use_initial = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      usage();
      return 0;
    }
    if (arg == "--use-initial") {
      use_initial = true;
    } else if ((arg == "--config" || arg == "--output" || arg == "--extrinsics") && i + 1 < argc) {
      std::string& target = arg == "--config" ? config_path : arg == "--output" ? output : extrinsics_path;
      target = argv[++i];
    } else if (session.empty() && arg.compare(0, 2, "--") != 0) {
      session = arg;
    } else {
      usage();
      return 1;
    }
  }
  if (session.empty() || (use_initial && !extrinsics_path.empty())) {
    usage();
    return 1;
  }

  try {
    if (config_path.empty()) {
      config_path = cloud_calibration::defaultConfigPath();
    }
    const cloud_calibration::CalibrationConfig config = cloud_calibration::loadConfig(config_path);
    cloud_calibration::ExtrinsicMap extrinsics;
    if (use_initial) {
      extrinsics = cloud_calibration::initialExtrinsics(config);
      std::cout << "using rotation and x/y from the config initial values\n";
    } else {
      if (extrinsics_path.empty()) {
        extrinsics_path = session + "/calibration_result.yaml";
      }
      if (!boost::filesystem::exists(extrinsics_path)) {
        throw std::runtime_error(extrinsics_path + " not found; run calibrate_corner first, pass --extrinsics "
                                 "or --use-initial");
      }
      extrinsics = cloud_calibration::loadExtrinsics(extrinsics_path);
      std::cout << "using rotation and x/y from " << extrinsics_path << "\n";
    }

    const auto poses = cloud_calibration::loadSpherePoses(session);
    std::cout << "loaded " << poses.size() << " sphere poses from " << session << "\n";
    const auto report = cloud_calibration::calibrateHeight(
        config, extrinsics, poses, [](const std::string& line) { std::cout << line << "\n"; });
    std::cout << cloud_calibration::formatHeightReport(report);
    std::cout << "\n=== URDF ===\n" << cloud_calibration::heightUrdfSnippet(report, config.base_frame);

    if (output.empty()) {
      output = session + "/height_result.yaml";
    }
    cloud_calibration::saveHeightReport(output, report, config.base_frame);
    std::cout << "saved " << output << "\n";
  } catch (const std::exception& error) {
    std::cerr << "height calibration failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
