#include "cloud_calibration/corner_calibration.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <yaml-cpp/yaml.h>

#include <cloud_features/plane_extractor.h>

#include "cloud_calibration/corner_geometry.h"

namespace cloud_calibration {
namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;

const char* const kWallNames[] = {"A", "B"};

double deg2rad(double deg) { return deg * M_PI / 180.0; }
double rad2deg(double rad) { return rad * 180.0 / M_PI; }

std::string format(const char* fmt, ...) {
  char buffer[512];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return buffer;
}

struct WallFit {
  int wall = kWallA;
  std::vector<Eigen::Vector3d> points;
  cloud_features::Plane plane;
};

struct Observation {
  int pose = 0;
  int camera = 0;
  WallFit fit;
  double sigma = 1.0;
};

// Unknowns: per camera a rotation delta (angle-axis, base_link axes, R = exp(delta) * R0) and a
// translation delta; per pose (d_a, d_b, theta); per corner the angle phi between walls A and B.
struct Parameters {
  std::vector<std::array<double, 3>> rotation;
  std::vector<std::array<double, 3>> translation;
  std::vector<std::array<double, 3>> pose;
  std::vector<double> phi;
};

struct WallPointsResidual {
  WallPointsResidual(std::vector<Eigen::Vector3d> rotated_points, const Eigen::Vector3d& translation0,
                     int wall, double inv_sigma)
      : rotated_points(std::move(rotated_points)), translation0(translation0), wall(wall),
        inv_sigma(inv_sigma) {}

  template <typename T>
  bool operator()(const T* rotation, const T* translation, const T* pose, const T* phi,
                  T* residuals) const {
    T matrix[9];
    ceres::AngleAxisToRotationMatrix(rotation, ceres::ColumnMajorAdapter3x3(matrix));
    T cos_yaw, sin_yaw, tx, ty, nx, ny;
    baseInCorner(pose[0], pose[1], pose[2], phi[0], &cos_yaw, &sin_yaw, &tx, &ty);
    cornerNormal(phi[0], wall, &nx, &ny);
    const T ox = T(translation0.x()) + translation[0];
    const T oy = T(translation0.y()) + translation[1];
    for (size_t i = 0; i < rotated_points.size(); ++i) {
      const Eigen::Vector3d& q = rotated_points[i];
      const T bx = matrix[0] * q.x() + matrix[3] * q.y() + matrix[6] * q.z() + ox;
      const T by = matrix[1] * q.x() + matrix[4] * q.y() + matrix[7] * q.z() + oy;
      const T wx = cos_yaw * bx - sin_yaw * by + tx;
      const T wy = sin_yaw * bx + cos_yaw * by + ty;
      residuals[i] = (nx * wx + ny * wy) * T(inv_sigma);
    }
    return true;
  }

  std::vector<Eigen::Vector3d> rotated_points;
  Eigen::Vector3d translation0;
  int wall;
  double inv_sigma;
};

template <int N>
struct GaussianPrior {
  GaussianPrior(const std::array<double, N>& target, const std::array<double, N>& sigma)
      : target(target), sigma(sigma) {}

  template <typename T>
  bool operator()(const T* value, T* residuals) const {
    for (int i = 0; i < N; ++i) {
      residuals[i] = (value[i] - T(target[i])) / T(sigma[i]);
    }
    return true;
  }

  std::array<double, N> target;
  std::array<double, N> sigma;
};

double normalAngleDeg(const Eigen::Vector3d& fitted, const Eigen::Vector3d& expected) {
  Eigen::Vector3d normal = fitted.normalized();
  const Eigen::Vector3d axis = expected.normalized();
  if (normal.dot(axis) < 0.0) {
    normal = -normal;
  }
  return rad2deg(std::acos(std::max(-1.0, std::min(1.0, normal.dot(axis)))));
}

// fitPlaneNearNormal only returns false. Refit with a wide angle limit so the note can say
// whether the plane was missing or its normal was outside this iteration's limit.
std::string rejectedPlaneNote(const Cloud& candidates, const Eigen::Vector3d& predicted,
                              const cloud_features::ConstrainedPlaneOptions& options) {
  cloud_features::ConstrainedPlaneOptions loose = options;
  loose.max_normal_deviation_deg = 90.0;
  cloud_features::Plane plane;
  std::vector<int> inliers;
  if (!cloud_features::fitPlaneNearNormal(candidates, predicted.cast<float>(), loose, &plane, &inliers)) {
    return "no plane";
  }
  const double angle = normalAngleDeg(Eigen::Vector3d(plane.a, plane.b, plane.c), predicted);
  if (angle > options.max_normal_deviation_deg) {
    return format("normal %.2f deg > %.1f deg", angle, options.max_normal_deviation_deg);
  }
  return format("refit %zu points < %d", inliers.size(), options.min_inliers);
}

class CornerModel {
 public:
  CornerModel(const CalibrationConfig& config, const std::vector<PoseData>& poses)
      : config_(config), poses_(poses) {
    for (const auto& camera : config_.cameras) {
      rotation0_.push_back(rpyToMatrix(camera.initial_rpy));
      translation0_.push_back(camera.initial_xyz);
    }
    std::set<std::string> names;
    for (const auto& pose : poses_) {
      names.insert(pose.corner);
    }
    corners_.assign(names.begin(), names.end());
    for (const auto& pose : poses_) {
      pose_corner_.push_back(static_cast<int>(
          std::find(corners_.begin(), corners_.end(), pose.corner) - corners_.begin()));
    }
    params_.rotation.assign(config_.cameras.size(), {0.0, 0.0, 0.0});
    params_.translation.assign(config_.cameras.size(), {0.0, 0.0, 0.0});
    for (const auto& pose : poses_) {
      params_.pose.push_back({pose.d_a, pose.d_b, pose.theta});
    }
    params_.phi.assign(corners_.size(), deg2rad(config_.solver.corner_angle_prior_deg));
  }

  Eigen::Matrix3d cameraRotation(int camera) const {
    Eigen::Matrix3d delta;
    ceres::AngleAxisToRotationMatrix(params_.rotation[camera].data(),
                                     ceres::ColumnMajorAdapter3x3(delta.data()));
    return delta * rotation0_[camera];
  }

  Eigen::Vector3d cameraTranslation(int camera) const {
    const auto& delta = params_.translation[camera];
    return translation0_[camera] + Eigen::Vector3d(delta[0], delta[1], delta[2]);
  }

  double phi(int pose) const { return params_.phi[pose_corner_[pose]]; }

  void cameraInCorner(int pose, int camera, Eigen::Matrix3d* rotation, Eigen::Vector3d* translation) const {
    const auto& p = params_.pose[pose];
    double cos_yaw, sin_yaw, tx, ty;
    baseInCorner(p[0], p[1], p[2], phi(pose), &cos_yaw, &sin_yaw, &tx, &ty);
    Eigen::Matrix3d base;
    base << cos_yaw, -sin_yaw, 0.0, sin_yaw, cos_yaw, 0.0, 0.0, 0.0, 1.0;
    *rotation = base * cameraRotation(camera);
    *translation = base * cameraTranslation(camera) + Eigen::Vector3d(tx, ty, 0.0);
  }

  Eigen::Vector3d wallNormal(int pose, int wall) const {
    double nx, ny;
    cornerNormal(phi(pose), wall, &nx, &ny);
    return Eigen::Vector3d(nx, ny, 0.0);
  }

  std::vector<Observation> segment(double gate, double max_deviation_deg, std::mt19937* rng, const Logger& log,
                                  std::vector<std::string>* lines = nullptr) const {
    std::vector<Observation> observations;
    for (size_t pose = 0; pose < poses_.size(); ++pose) {
      for (size_t camera = 0; camera < config_.cameras.size(); ++camera) {
        const std::string& name = config_.cameras[camera].name;
        const auto found = poses_[pose].clouds.find(name);
        if (found == poses_[pose].clouds.end() || !found->second || found->second->empty()) {
          const std::string line = "  " + poses_[pose].name + " / " + name + ": no cloud";
          log(line);
          if (lines) {
            lines->push_back(poses_[pose].name + " / " + name + ": no cloud");
          }
          continue;
        }
        std::vector<std::string> notes;
        const std::vector<WallFit> fits =
            segmentCamera(*found->second, static_cast<int>(pose), static_cast<int>(camera), gate,
                          max_deviation_deg, rng, &notes);
        std::string line = "  " + poses_[pose].name + " / " + name + ": ";
        for (size_t i = 0; i < notes.size(); ++i) {
          line += (i ? "; " : "") + notes[i];
        }
        log(line);
        if (lines) {
          std::set<int> seen;
          for (const auto& fit : fits) {
            seen.insert(fit.wall);
          }
          for (size_t wall = 0; wall < notes.size() && wall < 2; ++wall) {
            if (seen.count(static_cast<int>(wall)) == 0) {
              lines->push_back(poses_[pose].name + " wall " + kWallNames[wall] + ": " +
                               notes[wall].substr(notes[wall].find(':') + 2));
            }
          }
        }
        for (const auto& fit : fits) {
          Observation observation;
          observation.pose = static_cast<int>(pose);
          observation.camera = static_cast<int>(camera);
          observation.fit = fit;
          const double count = static_cast<double>(fit.points.size());
          observation.sigma = config_.solver.point_sigma *
                              std::sqrt(std::max(1.0, count / config_.solver.effective_points_per_wall));
          observations.push_back(std::move(observation));
        }
      }
    }
    return observations;
  }

  // Returns the final summary; fills covariance blocks when requested.
  ceres::Solver::Summary solve(const std::vector<Observation>& observations, bool with_covariance,
                               std::vector<Eigen::Matrix3d>* rotation_covariance,
                               std::vector<Eigen::Matrix3d>* translation_covariance,
                               std::vector<double>* phi_variance) {
    const SolverConfig& solver = config_.solver;
    ceres::Problem problem;
    for (const auto& obs : observations) {
      std::vector<Eigen::Vector3d> rotated;
      rotated.reserve(obs.fit.points.size());
      for (const auto& point : obs.fit.points) {
        rotated.push_back(rotation0_[obs.camera] * point);
      }
      const int count = static_cast<int>(rotated.size());
      auto* cost = new ceres::AutoDiffCostFunction<WallPointsResidual, ceres::DYNAMIC, 3, 3, 3, 1>(
          new WallPointsResidual(std::move(rotated), translation0_[obs.camera], obs.fit.wall, 1.0 / obs.sigma),
          count);
      problem.AddResidualBlock(cost, nullptr, params_.rotation[obs.camera].data(),
                               params_.translation[obs.camera].data(), params_.pose[obs.pose].data(),
                               &params_.phi[pose_corner_[obs.pose]]);
    }

    const double rotation_sigma = deg2rad(solver.extrinsic_rot_sigma_deg);
    for (size_t camera = 0; camera < config_.cameras.size(); ++camera) {
      problem.AddResidualBlock(new ceres::AutoDiffCostFunction<GaussianPrior<3>, 3, 3>(new GaussianPrior<3>(
                                   {0.0, 0.0, 0.0}, {rotation_sigma, rotation_sigma, rotation_sigma})),
                               nullptr, params_.rotation[camera].data());
      const double xy = solver.extrinsic_xy_sigma;
      problem.AddResidualBlock(new ceres::AutoDiffCostFunction<GaussianPrior<3>, 3, 3>(
                                   new GaussianPrior<3>({0.0, 0.0, 0.0}, {xy, xy, xy})),
                               nullptr, params_.translation[camera].data());
      if (solver.fix_z) {
        // Vertical walls carry no information on z; keep it at the initial value.
        params_.translation[camera][2] = 0.0;
        problem.SetParameterization(params_.translation[camera].data(),
                                    new ceres::SubsetParameterization(3, {2}));
      }
    }
    const double theta_sigma = deg2rad(solver.theta_sigma_deg);
    for (size_t pose = 0; pose < poses_.size(); ++pose) {
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<GaussianPrior<3>, 3, 3>(new GaussianPrior<3>(
              {poses_[pose].d_a, poses_[pose].d_b, poses_[pose].theta},
              {solver.distance_sigma, solver.distance_sigma, theta_sigma})),
          nullptr, params_.pose[pose].data());
    }
    for (size_t corner = 0; corner < corners_.size(); ++corner) {
      if (!problem.HasParameterBlock(&params_.phi[corner])) {
        continue;
      }
      if (solver.fix_corner_angle) {
        // The room angle is known. A sheared depth cloud must not pull it away from the prior.
        problem.SetParameterBlockConstant(&params_.phi[corner]);
        continue;
      }
      problem.AddResidualBlock(new ceres::AutoDiffCostFunction<GaussianPrior<1>, 1, 1>(new GaussianPrior<1>(
                                   {deg2rad(solver.corner_angle_prior_deg)},
                                   {deg2rad(solver.corner_angle_sigma_deg)})),
                               nullptr, &params_.phi[corner]);
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.max_num_iterations = 100;
    options.num_threads = 4;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    if (with_covariance) {
      ceres::Covariance::Options covariance_options;
      covariance_options.algorithm_type = ceres::DENSE_SVD;
      covariance_options.null_space_rank = -1;
      ceres::Covariance covariance(covariance_options);
      std::vector<std::pair<const double*, const double*>> blocks;
      for (size_t camera = 0; camera < config_.cameras.size(); ++camera) {
        blocks.emplace_back(params_.rotation[camera].data(), params_.rotation[camera].data());
        blocks.emplace_back(params_.translation[camera].data(), params_.translation[camera].data());
      }
      if (!solver.fix_corner_angle) {
        for (auto& phi : params_.phi) {
          blocks.emplace_back(&phi, &phi);
        }
      }
      rotation_covariance->assign(config_.cameras.size(), Eigen::Matrix3d::Zero());
      translation_covariance->assign(config_.cameras.size(), Eigen::Matrix3d::Zero());
      phi_variance->assign(params_.phi.size(), 0.0);
      if (covariance.Compute(blocks, &problem)) {
        for (size_t camera = 0; camera < config_.cameras.size(); ++camera) {
          Eigen::Matrix<double, 3, 3, Eigen::RowMajor> block;
          covariance.GetCovarianceBlock(params_.rotation[camera].data(), params_.rotation[camera].data(),
                                        block.data());
          (*rotation_covariance)[camera] = block;
          covariance.GetCovarianceBlock(params_.translation[camera].data(),
                                        params_.translation[camera].data(), block.data());
          (*translation_covariance)[camera] = block;
        }
        if (!solver.fix_corner_angle) {
          for (size_t corner = 0; corner < params_.phi.size(); ++corner) {
            covariance.GetCovarianceBlock(&params_.phi[corner], &params_.phi[corner], &(*phi_variance)[corner]);
          }
        }
      }
    }
    return summary;
  }

  CalibrationReport report(const std::vector<Observation>& observations,
                           const std::vector<Eigen::Matrix3d>& rotation_covariance,
                           const std::vector<Eigen::Matrix3d>& translation_covariance,
                           const std::vector<double>& phi_variance, double gate,
                           const std::vector<std::string>& segment_lines) const {
    CalibrationReport report;
    for (size_t camera = 0; camera < config_.cameras.size(); ++camera) {
      const CameraConfig& config = config_.cameras[camera];
      CameraResult result;
      result.name = config.name;
      result.joint = config.joint;
      result.frame = config.frame;
      const Eigen::Matrix3d rotation = cameraRotation(static_cast<int>(camera));
      result.xyz = cameraTranslation(static_cast<int>(camera));
      result.rpy = matrixToRpy(rotation);
      result.delta_xyz = result.xyz - translation0_[camera];
      result.delta_rotation_deg = rad2deg(Eigen::AngleAxisd(rotation * rotation0_[camera].transpose()).angle());
      for (int axis = 0; axis < 3; ++axis) {
        result.rotation_std_deg[axis] = rad2deg(std::sqrt(std::max(0.0, rotation_covariance[camera](axis, axis))));
        result.translation_std[axis] = std::sqrt(std::max(0.0, translation_covariance[camera](axis, axis)));
      }
      result.z_fixed = config_.solver.fix_z;
      report.cameras.push_back(result);

      std::map<int, std::set<int>> walls_seen;
      for (const auto& obs : observations) {
        if (obs.camera == static_cast<int>(camera)) {
          walls_seen[obs.pose].insert(obs.fit.wall);
        }
      }
      if (walls_seen.empty()) {
        report.warnings.push_back(format("gate %.3f m: no wall observation", gate));
      } else if (std::none_of(walls_seen.begin(), walls_seen.end(),
                              [](const std::pair<const int, std::set<int>>& seen) { return seen.second.size() == 2; })) {
        std::string warning = format("gate %.3f m", gate);
        for (const auto& line : segment_lines) {
          warning += "; " + line;
        }
        report.warnings.push_back(warning);
      }
    }

    for (size_t corner = 0; corner < corners_.size(); ++corner) {
      report.corners.push_back({corners_[corner], rad2deg(params_.phi[corner]),
                                rad2deg(std::sqrt(std::max(0.0, phi_variance[corner])))});
    }
    for (size_t pose = 0; pose < poses_.size(); ++pose) {
      PoseResult result;
      result.name = poses_[pose].name;
      result.corner = poses_[pose].corner;
      result.d_a_measured = poses_[pose].d_a;
      result.d_b_measured = poses_[pose].d_b;
      result.theta_measured_deg = rad2deg(poses_[pose].theta);
      result.d_a = params_.pose[pose][0];
      result.d_b = params_.pose[pose][1];
      result.theta_deg = rad2deg(params_.pose[pose][2]);
      report.poses.push_back(result);
    }

    for (const auto& obs : observations) {
      Eigen::Matrix3d rotation_wc;
      Eigen::Vector3d translation_wc;
      cameraInCorner(obs.pose, obs.camera, &rotation_wc, &translation_wc);
      const Eigen::Vector3d model = wallNormal(obs.pose, obs.fit.wall);
      double squared = 0.0;
      Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
      for (const auto& point : obs.fit.points) {
        const Eigen::Vector3d world = rotation_wc * point + translation_wc;
        squared += std::pow(model.dot(world), 2);
        centroid += world;
      }
      centroid /= static_cast<double>(obs.fit.points.size());
      const Eigen::Vector3d fitted(obs.fit.plane.a, obs.fit.plane.b, obs.fit.plane.c);
      const Eigen::Vector3d fitted_world = rotation_wc * fitted;
      const Eigen::Vector3d fitted_base = cameraRotation(obs.camera) * fitted;
      ObservationResult result;
      result.pose = poses_[obs.pose].name;
      result.camera = config_.cameras[obs.camera].name;
      result.wall = kWallNames[obs.fit.wall];
      result.inliers = static_cast<int>(obs.fit.plane.inlier_count);
      result.fit_rms = obs.fit.plane.rms;
      result.residual_rms = std::sqrt(squared / static_cast<double>(obs.fit.points.size()));
      result.centroid_offset = model.dot(centroid);
      result.normal_error_deg = rad2deg(std::acos(std::min(1.0, std::fabs(fitted_world.dot(model)))));
      result.tilt_in_base_deg = rad2deg(std::asin(std::max(-1.0, std::min(1.0, fitted_base.z()))));
      report.observations.push_back(result);
    }
    return report;
  }

 private:
  std::vector<WallFit> segmentCamera(const Cloud& cloud, int pose, int camera, double gate,
                                     double max_deviation_deg, std::mt19937* rng,
                                     std::vector<std::string>* notes) const {
    const SegmentationConfig& seg = config_.segmentation;
    Eigen::Matrix3d rotation_wc;
    Eigen::Vector3d translation_wc;
    cameraInCorner(pose, camera, &rotation_wc, &translation_wc);
    const Eigen::Vector3d normals[2] = {wallNormal(pose, kWallA), wallNormal(pose, kWallB)};
    const Eigen::Vector3d predicted[2] = {rotation_wc.transpose() * normals[0],
                                          rotation_wc.transpose() * normals[1]};
    const double cos_incidence = std::cos(deg2rad(seg.max_incidence_deg));

    Cloud candidates[2];
    for (const auto& point : cloud.points) {
      const Eigen::Vector3d local = point.getVector3fMap().cast<double>();
      const double range = local.norm();
      if (!std::isfinite(range) || range < 1e-6) {
        continue;
      }
      const Eigen::Vector3d world = rotation_wc * local + translation_wc;
      if (world.z() < seg.height_min || world.z() > seg.height_max) {
        continue;
      }
      const double distance[2] = {normals[0].dot(world), normals[1].dot(world)};
      for (int wall = 0; wall < 2; ++wall) {
        const int other = 1 - wall;
        if (std::fabs(distance[wall]) < gate && distance[other] > seg.corner_margin &&
            std::fabs(distance[wall]) <= std::fabs(distance[other]) &&
            std::fabs(local.dot(predicted[wall])) / range >= cos_incidence) {
          candidates[wall].push_back(point);
        }
      }
    }

    cloud_features::ConstrainedPlaneOptions options;
    options.distance_threshold = seg.ransac_threshold;
    options.max_iterations = seg.ransac_iterations;
    options.max_normal_deviation_deg = max_deviation_deg;
    options.min_inliers = seg.min_points;

    std::vector<WallFit> fits;
    for (int wall = 0; wall < 2; ++wall) {
      const std::string name = kWallNames[wall];
      if (static_cast<int>(candidates[wall].size()) < seg.min_points) {
        notes->push_back(format("%s: %zu candidates", name.c_str(), candidates[wall].size()));
        continue;
      }
      WallFit fit;
      fit.wall = wall;
      std::vector<int> inliers;
      if (!cloud_features::fitPlaneNearNormal(candidates[wall], predicted[wall].cast<float>(), options,
                                              &fit.plane, &inliers)) {
        notes->push_back(name + ": " + rejectedPlaneNote(candidates[wall], predicted[wall], options));
        continue;
      }
      if (static_cast<int>(inliers.size()) > seg.max_points_per_wall) {
        std::shuffle(inliers.begin(), inliers.end(), *rng);
        inliers.resize(seg.max_points_per_wall);
      }
      for (int index : inliers) {
        fit.points.push_back(candidates[wall].points[index].getVector3fMap().cast<double>());
      }
      notes->push_back(format("%s: %u inliers, rms %.4f", name.c_str(), fit.plane.inlier_count, fit.plane.rms));
      fits.push_back(std::move(fit));
    }
    return fits;
  }

  const CalibrationConfig& config_;
  const std::vector<PoseData>& poses_;
  std::vector<Eigen::Matrix3d> rotation0_;
  std::vector<Eigen::Vector3d> translation0_;
  std::vector<std::string> corners_;
  std::vector<int> pose_corner_;
  Parameters params_;
};

double perIteration(const std::vector<double>& values, size_t iteration) {
  return values[std::min(iteration, values.size() - 1)];
}

void emitVector(YAML::Emitter* out, const char* key, const Eigen::Vector3d& value) {
  *out << YAML::Key << key << YAML::Value << YAML::Flow << YAML::BeginSeq << value.x() << value.y()
       << value.z() << YAML::EndSeq;
}

}  // namespace

Eigen::Matrix3d rpyToMatrix(const Eigen::Vector3d& rpy) {
  return (Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

Eigen::Vector3d matrixToRpy(const Eigen::Matrix3d& r) {
  const double pitch = std::asin(std::max(-1.0, std::min(1.0, -r(2, 0))));
  return Eigen::Vector3d(std::atan2(r(2, 1), r(2, 2)), pitch, std::atan2(r(1, 0), r(0, 0)));
}

CalibrationReport calibrate(const CalibrationConfig& config, const std::vector<PoseData>& poses,
                            const Logger& log) {
  if (poses.empty()) {
    throw std::runtime_error("no poses to calibrate");
  }
  CornerModel model(config, poses);
  std::mt19937 rng(config.segmentation.seed);
  const auto& gates = config.segmentation.gates;
  std::vector<Observation> observations;
  std::vector<Eigen::Matrix3d> rotation_covariance;
  std::vector<Eigen::Matrix3d> translation_covariance;
  std::vector<double> phi_variance;
  std::vector<std::string> segment_lines;
  double last_gate = 0.0;
  for (size_t iteration = 0; iteration < gates.size(); ++iteration) {
    const double deviation = perIteration(config.segmentation.max_normal_deviation_deg, iteration);
    log(format("iteration %zu: gate %.3f m, normal limit %.1f deg", iteration, gates[iteration], deviation));
    segment_lines.clear();
    observations = model.segment(gates[iteration], deviation, &rng, log, &segment_lines);
    last_gate = gates[iteration];
    if (observations.empty()) {
      throw std::runtime_error("no wall observations; check topics, measurements and initial extrinsics");
    }
    const bool last = iteration + 1 == gates.size();
    const ceres::Solver::Summary summary =
        model.solve(observations, last, &rotation_covariance, &translation_covariance, &phi_variance);
    log("  " + summary.BriefReport());
    if (!summary.IsSolutionUsable()) {
      throw std::runtime_error("ceres failed: " + summary.message);
    }
  }
  return model.report(observations, rotation_covariance, translation_covariance, phi_variance, last_gate,
                      segment_lines);
}

std::vector<std::string> inspectPose(const CalibrationConfig& config, const PoseData& pose) {
  const std::vector<PoseData> poses{pose};
  CornerModel model(config, poses);
  std::mt19937 rng(config.segmentation.seed);
  std::vector<std::string> lines;
  model.segment(config.segmentation.gates.front(), config.segmentation.max_normal_deviation_deg.front(), &rng,
                [&lines](const std::string& line) { lines.push_back(line); });
  return lines;
}

std::string formatReport(const CalibrationReport& report) {
  std::string text = "\n=== extrinsics (base_link -> camera) ===\n";
  for (const auto& camera : report.cameras) {
    text += camera.name + "\n";
    text += format("  xyz  %.4f %.4f %.4f%s\n", camera.xyz.x(), camera.xyz.y(), camera.xyz.z(),
                   camera.z_fixed ? " (z fixed)" : "");
    text += format("  rpy  %.5f %.5f %.5f rad  (%.3f %.3f %.3f deg)\n", camera.rpy.x(), camera.rpy.y(),
                   camera.rpy.z(), rad2deg(camera.rpy.x()), rad2deg(camera.rpy.y()), rad2deg(camera.rpy.z()));
    text += format("  change from initial: xyz %+.4f %+.4f %+.4f m, rotation %.3f deg\n", camera.delta_xyz.x(),
                   camera.delta_xyz.y(), camera.delta_xyz.z(), camera.delta_rotation_deg);
    text += format("  1-sigma: rotation about base x/y/z %.3f %.3f %.3f deg, xyz %.4f %.4f %.4f m\n",
                   camera.rotation_std_deg.x(), camera.rotation_std_deg.y(), camera.rotation_std_deg.z(),
                   camera.translation_std.x(), camera.translation_std.y(), camera.translation_std.z());
  }
  text += "\n=== corners ===\n";
  for (const auto& corner : report.corners) {
    text += format("  %s: angle %.3f +- %.3f deg\n", corner.name.c_str(), corner.angle_deg, corner.std_deg);
  }
  text += "\n=== poses: measured -> adjusted ===\n";
  for (const auto& pose : report.poses) {
    text += format("  %s (%s): d_a %.4f -> %.4f, d_b %.4f -> %.4f, theta %.3f -> %.3f deg\n", pose.name.c_str(),
                   pose.corner.c_str(), pose.d_a_measured, pose.d_a,
                   pose.d_b_measured, pose.d_b, pose.theta_measured_deg, pose.theta_deg);
  }
  text += "\n=== wall observations ===\n";
  text += "  pose / camera / wall: inliers, plane rms, residual rms, centroid offset, normal error, tilt in base\n";
  for (const auto& obs : report.observations) {
    text += format("  %s / %s / %s: %d, %.4f, %.4f, %+.4f m, %.3f deg, %+.3f deg\n", obs.pose.c_str(),
                   obs.camera.c_str(), obs.wall.c_str(), obs.inliers, obs.fit_rms, obs.residual_rms,
                   obs.centroid_offset, obs.normal_error_deg, obs.tilt_in_base_deg);
  }
  for (const auto& warning : report.warnings) {
    text += "WARNING: " + warning + "\n";
  }
  return text;
}

std::string urdfJoint(const std::string& joint, const std::string& frame, const std::string& base_frame,
                      const Eigen::Vector3d& xyz, const Eigen::Vector3d& rpy) {
  std::string text = "<joint name=\"" + joint + "\" type=\"fixed\">\n";
  text += format("    <origin xyz=\"%.4f %.4f %.4f\" rpy=\"%.5f %.5f %.5f\" />\n", xyz.x(), xyz.y(), xyz.z(),
                 rpy.x(), rpy.y(), rpy.z());
  text += "    <child link=\"" + frame + "\" />\n";
  text += "    <parent link=\"" + base_frame + "\"/>\n";
  text += "</joint>\n\n";
  return text;
}

std::string urdfSnippet(const CalibrationReport& report, const std::string& base_frame) {
  std::string text;
  for (const auto& camera : report.cameras) {
    text += urdfJoint(camera.joint, camera.frame, base_frame, camera.xyz, camera.rpy);
  }
  return text;
}

void saveReport(const std::string& path, const CalibrationReport& report, const std::string& base_frame) {
  YAML::Emitter out;
  out << YAML::BeginMap;
  out << YAML::Key << "cameras" << YAML::Value << YAML::BeginSeq;
  for (const auto& camera : report.cameras) {
    out << YAML::BeginMap;
    out << YAML::Key << "name" << YAML::Value << camera.name;
    out << YAML::Key << "joint" << YAML::Value << camera.joint;
    out << YAML::Key << "frame" << YAML::Value << camera.frame;
    emitVector(&out, "xyz", camera.xyz);
    emitVector(&out, "rpy", camera.rpy);
    emitVector(&out, "rpy_deg", camera.rpy * 180.0 / M_PI);
    emitVector(&out, "delta_xyz", camera.delta_xyz);
    out << YAML::Key << "delta_rotation_deg" << YAML::Value << camera.delta_rotation_deg;
    emitVector(&out, "rotation_std_deg_base_axes", camera.rotation_std_deg);
    emitVector(&out, "translation_std", camera.translation_std);
    out << YAML::Key << "z_fixed" << YAML::Value << camera.z_fixed;
    out << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "corners" << YAML::Value << YAML::BeginMap;
  for (const auto& corner : report.corners) {
    out << YAML::Key << corner.name << YAML::Value << YAML::Flow << YAML::BeginMap << YAML::Key << "angle_deg"
        << YAML::Value << corner.angle_deg << YAML::Key << "std_deg" << YAML::Value << corner.std_deg
        << YAML::EndMap;
  }
  out << YAML::EndMap;
  out << YAML::Key << "poses" << YAML::Value << YAML::BeginSeq;
  for (const auto& pose : report.poses) {
    out << YAML::Flow << YAML::BeginMap << YAML::Key << "name" << YAML::Value << pose.name << YAML::Key
        << "corner" << YAML::Value << pose.corner << YAML::Key << "d_a" << YAML::Value << YAML::Flow
        << YAML::BeginSeq << pose.d_a_measured << pose.d_a << YAML::EndSeq << YAML::Key << "d_b" << YAML::Value
        << YAML::Flow << YAML::BeginSeq << pose.d_b_measured << pose.d_b << YAML::EndSeq << YAML::Key
        << "theta_deg" << YAML::Value << YAML::Flow << YAML::BeginSeq << pose.theta_measured_deg
        << pose.theta_deg << YAML::EndSeq << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "observations" << YAML::Value << YAML::BeginSeq;
  for (const auto& obs : report.observations) {
    out << YAML::Flow << YAML::BeginMap << YAML::Key << "pose" << YAML::Value << obs.pose << YAML::Key
        << "camera" << YAML::Value << obs.camera << YAML::Key << "wall" << YAML::Value << obs.wall << YAML::Key
        << "inliers" << YAML::Value << obs.inliers << YAML::Key << "fit_rms" << YAML::Value << obs.fit_rms
        << YAML::Key << "residual_rms" << YAML::Value << obs.residual_rms << YAML::Key << "centroid_offset"
        << YAML::Value << obs.centroid_offset << YAML::Key << "normal_error_deg" << YAML::Value
        << obs.normal_error_deg << YAML::Key << "tilt_in_base_deg" << YAML::Value << obs.tilt_in_base_deg
        << YAML::EndMap;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "warnings" << YAML::Value << YAML::BeginSeq;
  for (const auto& warning : report.warnings) {
    out << warning;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "urdf" << YAML::Value << YAML::Literal << urdfSnippet(report, base_frame);
  out << YAML::EndMap;

  std::ofstream stream(path);
  stream << out.c_str() << "\n";
  if (!stream) {
    throw std::runtime_error("cannot write " + path);
  }
}

}  // namespace cloud_calibration
