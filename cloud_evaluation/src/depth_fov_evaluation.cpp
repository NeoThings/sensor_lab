#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

#include <geometry_msgs/Point.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <std_msgs/ColorRGBA.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <cloud_evaluation/DepthFov.h>

namespace cloud_evaluation {
namespace {

constexpr double kDegreesPerRadian = 180.0 / 3.14159265358979323846;
constexpr double kMaxDrawRadians = 89.0 / kDegreesPerRadian;
constexpr char kMarkerNamespace[] = "depth_fov";

struct Bounds {
  double min_x = std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double min_z = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
  double max_z = -std::numeric_limits<double>::infinity();
  double h_min = std::numeric_limits<double>::infinity();
  double h_max = -std::numeric_limits<double>::infinity();
  double v_min = std::numeric_limits<double>::infinity();
  double v_max = -std::numeric_limits<double>::infinity();
  uint32_t point_count = 0;

  bool valid() const { return point_count > 0 && min_z > 0.0; }
};

struct AngleSpan {
  double min_rad = std::numeric_limits<double>::infinity();
  double max_rad = -std::numeric_limits<double>::infinity();
  uint32_t point_count = 0;

  void add(double angle) {
    min_rad = std::min(min_rad, angle);
    max_rad = std::max(max_rad, angle);
    ++point_count;
  }

  bool valid() const { return point_count > 0 && std::isfinite(min_rad) && std::isfinite(max_rad); }

  double span() const { return max_rad - min_rad; }
};

struct Pyramid {
  double h_min = 0.0;
  double h_max = 0.0;
  double v_min = 0.0;
  double v_max = 0.0;
  double label_h = 0.0;
  double label_v = 0.0;
  std::string text;
  float red = 1.f;
  float green = 1.f;
  float blue = 1.f;
  float alpha = 0.18f;
  bool valid = false;
};

double degrees(double radians) { return radians * kDegreesPerRadian; }

double radians(double angle_degrees) { return angle_degrees / kDegreesPerRadian; }

std::string formatHxV(double horizontal_deg, double vertical_deg) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(2) << horizontal_deg << "x" << vertical_deg;
  return text.str();
}

std::string formatSpan(const AngleSpan& span) {
  if (!span.valid()) {
    return "n/a";
  }
  std::ostringstream text;
  text << std::fixed << std::setprecision(2) << "[" << degrees(span.min_rad) << ", "
       << degrees(span.max_rad) << "] span " << degrees(span.span());
  return text.str();
}

geometry_msgs::Point makePoint(double x, double y, double z) {
  geometry_msgs::Point point;
  point.x = x;
  point.y = y;
  point.z = z;
  return point;
}

geometry_msgs::Point fovCorner(double horizontal, double vertical, double range) {
  return makePoint(range * std::tan(horizontal), range * std::tan(vertical), range);
}

std_msgs::ColorRGBA makeColor(float red, float green, float blue, float alpha) {
  std_msgs::ColorRGBA color;
  color.r = red;
  color.g = green;
  color.b = blue;
  color.a = alpha;
  return color;
}

bool drawable(const Pyramid& pyramid, double range) {
  auto in_range = [](double angle) { return std::isfinite(angle) && std::fabs(angle) < kMaxDrawRadians; };
  return pyramid.valid && range > 0.0 && in_range(pyramid.h_min) && in_range(pyramid.h_max) &&
         in_range(pyramid.v_min) && in_range(pyramid.v_max) && pyramid.h_max >= pyramid.h_min &&
         pyramid.v_max >= pyramid.v_min;
}

visualization_msgs::Marker baseMarker(const std_msgs::Header& header, int id, int type) {
  visualization_msgs::Marker marker;
  marker.header = header;
  marker.ns = kMarkerNamespace;
  marker.id = id;
  marker.type = type;
  marker.action = visualization_msgs::Marker::ADD;
  marker.pose.orientation.w = 1.0;
  return marker;
}

void addTriangle(visualization_msgs::Marker* marker, const geometry_msgs::Point& a,
                 const geometry_msgs::Point& b, const geometry_msgs::Point& c) {
  marker->points.push_back(a);
  marker->points.push_back(b);
  marker->points.push_back(c);
  marker->points.push_back(a);
  marker->points.push_back(c);
  marker->points.push_back(b);
}

void appendPyramid(const std_msgs::Header& header, int id, const Pyramid& pyramid, double range,
                   visualization_msgs::MarkerArray* array) {
  if (!drawable(pyramid, range)) {
    for (int slot = 0; slot < 3; ++slot) {
      visualization_msgs::Marker marker;
      marker.header = header;
      marker.ns = kMarkerNamespace;
      marker.id = id + slot;
      marker.action = visualization_msgs::Marker::DELETE;
      array->markers.push_back(marker);
    }
    return;
  }

  const geometry_msgs::Point origin = makePoint(0.0, 0.0, 0.0);
  const geometry_msgs::Point corners[4] = {
      fovCorner(pyramid.h_min, pyramid.v_min, range),
      fovCorner(pyramid.h_max, pyramid.v_min, range),
      fovCorner(pyramid.h_max, pyramid.v_max, range),
      fovCorner(pyramid.h_min, pyramid.v_max, range),
  };

  visualization_msgs::Marker faces = baseMarker(header, id, visualization_msgs::Marker::TRIANGLE_LIST);
  faces.scale.x = 1.0;
  faces.scale.y = 1.0;
  faces.scale.z = 1.0;
  faces.color = makeColor(pyramid.red, pyramid.green, pyramid.blue, pyramid.alpha);
  for (int i = 0; i < 4; ++i) {
    addTriangle(&faces, origin, corners[i], corners[(i + 1) % 4]);
  }
  addTriangle(&faces, corners[0], corners[1], corners[2]);
  addTriangle(&faces, corners[0], corners[2], corners[3]);

  visualization_msgs::Marker edges = baseMarker(header, id + 1, visualization_msgs::Marker::LINE_LIST);
  edges.scale.x = std::max(0.003, range * 0.004);
  edges.color = makeColor(pyramid.red, pyramid.green, pyramid.blue, 1.f);
  for (int i = 0; i < 4; ++i) {
    edges.points.push_back(origin);
    edges.points.push_back(corners[i]);
    edges.points.push_back(corners[i]);
    edges.points.push_back(corners[(i + 1) % 4]);
  }

  visualization_msgs::Marker text =
      baseMarker(header, id + 2, visualization_msgs::Marker::TEXT_VIEW_FACING);
  text.scale.z = std::max(0.04, range * 0.05);
  text.color = makeColor(pyramid.red, pyramid.green, pyramid.blue, 1.f);
  text.pose.position = fovCorner(pyramid.label_h, pyramid.label_v, range * 1.05);
  text.text = pyramid.text;

  array->markers.push_back(faces);
  array->markers.push_back(edges);
  array->markers.push_back(text);
}

double outerAngle(double min_rad, double max_rad) {
  return std::fabs(max_rad) >= std::fabs(min_rad) ? max_rad : min_rad;
}

Pyramid makeFovPyramid(double h_min, double h_max, double v_min, double v_max, const std::string& title,
                       const std::string& fov, float red, float green, float blue, float alpha,
                       bool label_at_h_max) {
  Pyramid pyramid;
  pyramid.h_min = h_min;
  pyramid.h_max = h_max;
  pyramid.v_min = v_min;
  pyramid.v_max = v_max;
  pyramid.label_h = label_at_h_max ? h_max : h_min;
  pyramid.label_v = outerAngle(v_min, v_max);
  pyramid.red = red;
  pyramid.green = green;
  pyramid.blue = blue;
  pyramid.alpha = alpha;
  pyramid.valid = true;
  std::ostringstream label;
  label << std::fixed << std::setprecision(2) << title << "\n"
        << "H [" << degrees(h_min) << ", " << degrees(h_max) << "] deg\n"
        << "V [" << degrees(v_min) << ", " << degrees(v_max) << "] deg\n"
        << fov;
  pyramid.text = label.str();
  return pyramid;
}

}  // namespace

class DepthFovNode {
 public:
  DepthFovNode(ros::NodeHandle node_handle, ros::NodeHandle private_handle) {
    private_handle.param<std::string>("pointcloud_topic", pointcloud_topic_,
                                      "/sunny_topic/tof_frame/pointcloud");
    private_handle.param("min_z", min_z_, 1e-3);
    private_handle.param("band_deg", band_deg_, 5.0);
    private_handle.param("marker_range", marker_range_, 1.0);
    if (band_deg_ <= 0.0) {
      ROS_WARN("band_deg must be positive, using 5 deg");
      band_deg_ = 5.0;
    }
    band_rad_ = radians(band_deg_);

    publisher_ = private_handle.advertise<DepthFov>("fov", 1, true);
    marker_publisher_ =
        private_handle.advertise<visualization_msgs::MarkerArray>("markers", 1, true);
    subscriber_ = node_handle.subscribe(pointcloud_topic_, 1, &DepthFovNode::cloudCallback, this);
    ROS_INFO(
        "depth FOV reads %s; narrow window is +/- %.2f deg\n"
        "  cyan marker: standard FOV\n"
        "  orange marker: FOV after narrowing H and V\n"
        "  MarkerArray: %s",
        pointcloud_topic_.c_str(), band_deg_, marker_publisher_.getTopic().c_str());
  }

 private:
  void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& message) {
    Bounds bounds;
    AngleSpan vertical_in_h_window;
    AngleSpan horizontal_in_v_window;
    sensor_msgs::PointCloud2ConstIterator<float> iter_x(*message, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iter_y(*message, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iter_z(*message, "z");
    for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
      const double x = *iter_x;
      const double y = *iter_y;
      const double z = *iter_z;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= min_z_) {
        continue;
      }
      bounds.min_x = std::min(bounds.min_x, x);
      bounds.min_y = std::min(bounds.min_y, y);
      bounds.min_z = std::min(bounds.min_z, z);
      bounds.max_x = std::max(bounds.max_x, x);
      bounds.max_y = std::max(bounds.max_y, y);
      bounds.max_z = std::max(bounds.max_z, z);
      const double horizontal = std::atan2(x, z);
      const double vertical = std::atan2(y, z);
      bounds.h_min = std::min(bounds.h_min, horizontal);
      bounds.h_max = std::max(bounds.h_max, horizontal);
      bounds.v_min = std::min(bounds.v_min, vertical);
      bounds.v_max = std::max(bounds.v_max, vertical);
      if (std::fabs(horizontal) <= band_rad_) {
        vertical_in_h_window.add(vertical);
      }
      if (std::fabs(vertical) <= band_rad_) {
        horizontal_in_v_window.add(horizontal);
      }
      ++bounds.point_count;
    }
    if (!bounds.valid()) {
      ROS_WARN_THROTTLE(2.0, "point cloud has no points in front of the camera");
      return;
    }

    const double horizontal_deg = degrees(bounds.h_max - bounds.h_min);
    const double vertical_deg = degrees(bounds.v_max - bounds.v_min);
    const std::string fov_hxv = formatHxV(horizontal_deg, vertical_deg);
    const double window_width_deg = 2.0 * band_deg_;
    const bool h_window_valid = vertical_in_h_window.valid();
    const bool v_window_valid = horizontal_in_v_window.valid();
    const double h_window_vertical_deg =
        h_window_valid ? degrees(vertical_in_h_window.span()) : std::numeric_limits<double>::quiet_NaN();
    const double v_window_horizontal_deg = v_window_valid
                                               ? degrees(horizontal_in_v_window.span())
                                               : std::numeric_limits<double>::quiet_NaN();
    const std::string h_window_fov =
        h_window_valid ? formatHxV(window_width_deg, h_window_vertical_deg) : std::string();
    const std::string v_window_fov =
        v_window_valid ? formatHxV(v_window_horizontal_deg, window_width_deg) : std::string();
    const bool narrow_valid = h_window_valid && v_window_valid;
    const double narrow_horizontal_deg =
        narrow_valid ? v_window_horizontal_deg : std::numeric_limits<double>::quiet_NaN();
    const double narrow_vertical_deg =
        narrow_valid ? h_window_vertical_deg : std::numeric_limits<double>::quiet_NaN();
    const std::string narrow_fov =
        narrow_valid ? formatHxV(narrow_horizontal_deg, narrow_vertical_deg) : std::string();

    DepthFov result;
    result.header = message->header;
    result.point_count = bounds.point_count;
    result.min_x = bounds.min_x;
    result.min_y = bounds.min_y;
    result.min_z = bounds.min_z;
    result.max_x = bounds.max_x;
    result.max_y = bounds.max_y;
    result.max_z = bounds.max_z;
    result.horizontal_deg = horizontal_deg;
    result.vertical_deg = vertical_deg;
    result.fov_hxv = fov_hxv;
    result.band_deg = band_deg_;
    result.h_window_v_min_deg =
        h_window_valid ? degrees(vertical_in_h_window.min_rad) : std::numeric_limits<double>::quiet_NaN();
    result.h_window_v_max_deg =
        h_window_valid ? degrees(vertical_in_h_window.max_rad) : std::numeric_limits<double>::quiet_NaN();
    result.h_window_vertical_deg = h_window_vertical_deg;
    result.h_window_point_count = vertical_in_h_window.point_count;
    result.h_window_fov_hxv = h_window_fov;
    result.v_window_h_min_deg = v_window_valid ? degrees(horizontal_in_v_window.min_rad)
                                               : std::numeric_limits<double>::quiet_NaN();
    result.v_window_h_max_deg = v_window_valid ? degrees(horizontal_in_v_window.max_rad)
                                               : std::numeric_limits<double>::quiet_NaN();
    result.v_window_horizontal_deg = v_window_horizontal_deg;
    result.v_window_point_count = horizontal_in_v_window.point_count;
    result.v_window_fov_hxv = v_window_fov;
    result.narrow_horizontal_deg = narrow_horizontal_deg;
    result.narrow_vertical_deg = narrow_vertical_deg;
    result.narrow_fov_hxv = narrow_fov;
    publisher_.publish(result);

    const double range = marker_range_ > 0.0 ? marker_range_ : bounds.max_z;
    publishMarkers(message->header, range, bounds, vertical_in_h_window, horizontal_in_v_window, fov_hxv,
                   narrow_fov);

    const std::string report = fov_hxv + "|" + formatSpan(vertical_in_h_window) + "|" +
                               formatSpan(horizontal_in_v_window);
    if (report == last_report_) {
      return;
    }
    last_report_ = report;
    ROS_INFO(
        "depth FOV: %s deg\n"
        "  points: %u\n"
        "  H: [%.2f, %.2f] deg\n"
        "  V: [%.2f, %.2f] deg\n"
        "  bbox_x: [%.3f, %.3f]\n"
        "  bbox_y: [%.3f, %.3f]\n"
        "  bbox_z: [%.3f, %.3f]\n"
        "  |H|<=%.2f deg -> V %s deg (%s, %u points)\n"
        "  |V|<=%.2f deg -> H %s deg (%s, %u points)\n"
        "  narrow FOV: %s deg",
        fov_hxv.c_str(), bounds.point_count, degrees(bounds.h_min), degrees(bounds.h_max),
        degrees(bounds.v_min), degrees(bounds.v_max), bounds.min_x, bounds.max_x, bounds.min_y,
        bounds.max_y, bounds.min_z, bounds.max_z, band_deg_, formatSpan(vertical_in_h_window).c_str(),
        h_window_fov.empty() ? "n/a" : h_window_fov.c_str(), vertical_in_h_window.point_count, band_deg_,
        formatSpan(horizontal_in_v_window).c_str(), v_window_fov.empty() ? "n/a" : v_window_fov.c_str(),
        horizontal_in_v_window.point_count, narrow_fov.empty() ? "n/a" : narrow_fov.c_str());
  }

  void publishMarkers(const std_msgs::Header& header, double range, const Bounds& bounds,
                      const AngleSpan& vertical_in_h_window, const AngleSpan& horizontal_in_v_window,
                      const std::string& standard_fov, const std::string& narrow_fov) const {
    visualization_msgs::MarkerArray array;
    const Pyramid standard =
        makeFovPyramid(bounds.h_min, bounds.h_max, bounds.v_min, bounds.v_max, "standard", standard_fov,
                       0.2f, 0.75f, 1.f, 0.12f, true);
    if (!drawable(standard, range)) {
      ROS_WARN_THROTTLE(2.0, "standard FOV is too wide to draw");
    }
    appendPyramid(header, 0, standard, range, &array);

    Pyramid narrow;
    narrow.red = 1.f;
    narrow.green = 0.55f;
    narrow.blue = 0.1f;
    if (vertical_in_h_window.valid() && horizontal_in_v_window.valid()) {
      std::ostringstream title;
      title << std::fixed << std::setprecision(2) << "narrow +/-" << band_deg_;
      narrow = makeFovPyramid(horizontal_in_v_window.min_rad, horizontal_in_v_window.max_rad,
                              vertical_in_h_window.min_rad, vertical_in_h_window.max_rad, title.str(),
                              narrow_fov, 1.f, 0.55f, 0.1f, 0.28f, false);
    }
    if (narrow.valid && !drawable(narrow, range)) {
      ROS_WARN_THROTTLE(2.0, "narrow FOV is too wide to draw");
    }
    appendPyramid(header, 3, narrow, range, &array);
    marker_publisher_.publish(array);
  }

  ros::Subscriber subscriber_;
  ros::Publisher publisher_;
  ros::Publisher marker_publisher_;
  std::string pointcloud_topic_;
  double min_z_ = 1e-3;
  double band_deg_ = 5.0;
  double band_rad_ = radians(5.0);
  double marker_range_ = 1.0;
  std::string last_report_;
};

}  // namespace cloud_evaluation

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  setvbuf(stderr, nullptr, _IOLBF, 0);
  ros::init(argc, argv, "depth_fov");
  ros::NodeHandle node_handle;
  ros::NodeHandle private_handle("~");
  cloud_evaluation::DepthFovNode node(node_handle, private_handle);
  ros::spin();
  return 0;
}
