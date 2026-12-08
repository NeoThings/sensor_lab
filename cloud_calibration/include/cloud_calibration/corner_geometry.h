#pragma once

#include <cmath>

// Corner frame W: origin on the corner line at base_link height, z up. Wall A (left when the robot
// faces the corner) is the plane y = 0, wall B is the vertical plane through the corner line at
// angle phi from +x. Inward normals point into the room. Both walls are vertical, so every point
// residual is independent of z.

namespace cloud_calibration {

enum Wall { kWallA = 0, kWallB = 1 };

template <typename T>
void cornerNormal(const T& phi, int wall, T* nx, T* ny) {
  using std::cos;
  using std::sin;
  if (wall == kWallA) {
    *nx = T(0.0);
    *ny = T(1.0);
  } else {
    *nx = sin(phi);
    *ny = -cos(phi);
  }
}

// Pose of base_link in W from the manual measurements: distances to walls A and B, and theta,
// the angle from "along wall A towards the corner" to base x (0 parallel to A, 90 deg facing A).
// The base yaw in W is pi + theta.
template <typename T>
void baseInCorner(const T& d_a, const T& d_b, const T& theta, const T& phi, T* cos_yaw, T* sin_yaw,
                  T* tx, T* ty) {
  using std::cos;
  using std::sin;
  *cos_yaw = -cos(theta);
  *sin_yaw = -sin(theta);
  *tx = (d_b + cos(phi) * d_a) / sin(phi);
  *ty = d_a;
}

}  // namespace cloud_calibration
