#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include <pcl_conversions/pcl_conversions.h>

#include <geometry_msgs/Point.h>
#include <geometry_msgs/Vector3.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/ColorRGBA.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>
#include <xmlrpcpp/XmlRpcValue.h>

#include <cloud_features/PlaneFeature.h>
#include <cloud_features/PlaneFeatureArray.h>
#include <cloud_features/plane_extractor.h>

namespace cloud_evaluation {
namespace {

geometry_msgs::Point makePoint(float x, float y, float z) {
  geometry_msgs::Point point;
  point.x = x;
  point.y = y;
  point.z = z;
  return point;
}

geometry_msgs::Vector3 makeVector(float x, float y, float z) {
  geometry_msgs::Vector3 vector;
  vector.x = x;
  vector.y = y;
  vector.z = z;
  return vector;
}

void setColor(std_msgs::ColorRGBA* color, int index, float alpha) {
  static const float kPalette[][3] = {
      {0.13f, 0.75f, 0.32f}, {0.95f, 0.45f, 0.15f}, {0.20f, 0.50f, 0.95f},
      {0.80f, 0.25f, 0.75f}, {0.95f, 0.80f, 0.15f},
  };
  const float* rgb = kPalette[index % 5];
  color->r = rgb[0];
  color->g = rgb[1];
  color->b = rgb[2];
  color->a = alpha;
}

double readNumber(XmlRpc::XmlRpcValue& node, const char* key, double fallback) {
  if (!node.hasMember(key)) {
    return fallback;
  }
  XmlRpc::XmlRpcValue& value = node[key];
  if (value.getType() == XmlRpc::XmlRpcValue::TypeInt) {
    return static_cast<int>(value);
  }
  if (value.getType() == XmlRpc::XmlRpcValue::TypeDouble) {
    return static_cast<double>(value);
  }
  return fallback;
}

std::string readString(XmlRpc::XmlRpcValue& node, const char* key) {
  if (!node.hasMember(key) || node[key].getType() != XmlRpc::XmlRpcValue::TypeString) {
    return {};
  }
  return static_cast<std::string>(node[key]);
}

bool readBool(XmlRpc::XmlRpcValue& node, const char* key, bool fallback) {
  if (!node.hasMember(key) || node[key].getType() != XmlRpc::XmlRpcValue::TypeBoolean) {
    return fallback;
  }
  return static_cast<bool>(node[key]);
}

void buildBasis(const Eigen::Vector3f& normal, Eigen::Vector3f* axis_u, Eigen::Vector3f* axis_v) {
  const Eigen::Vector3f helper =
      std::fabs(normal.z()) < 0.9f ? Eigen::Vector3f::UnitZ() : Eigen::Vector3f::UnitX();
  *axis_u = normal.cross(helper).normalized();
  *axis_v = normal.cross(*axis_u).normalized();
}

std::vector<geometry_msgs::Point> markerPolygon(const cloud_features::Plane& plane) {
  auto extentCorner = [&plane](float u, float v) {
    return makePoint(plane.cx + u * plane.ux + v * plane.vx, plane.cy + u * plane.uy + v * plane.vy,
                     plane.cz + u * plane.uz + v * plane.vz);
  };
  const std::vector<geometry_msgs::Point> extent = {
      extentCorner(plane.min_u, plane.min_v),
      extentCorner(plane.max_u, plane.min_v),
      extentCorner(plane.max_u, plane.max_v),
      extentCorner(plane.min_u, plane.max_v),
  };
  if (!plane.roi_bounded) {
    return extent;
  }

  const float xs[2] = {plane.roi_min_x, plane.roi_max_x};
  const float ys[2] = {plane.roi_min_y, plane.roi_max_y};
  const float zs[2] = {plane.roi_min_z, plane.roi_max_z};
  std::vector<Eigen::Vector3f> hits;
  auto addEdge = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b) {
    const float da = plane.a * a.x() + plane.b * a.y() + plane.c * a.z() + plane.d;
    const float db = plane.a * b.x() + plane.b * b.y() + plane.c * b.z() + plane.d;
    const float eps = 1e-5f;
    if (std::fabs(da) <= eps && std::fabs(db) <= eps) {
      hits.push_back(a);
      hits.push_back(b);
      return;
    }
    if (da * db > 0.f || std::fabs(da - db) < 1e-8f) {
      return;
    }
    const float t = std::max(0.f, std::min(1.f, da / (da - db)));
    hits.push_back(a + t * (b - a));
  };
  for (int ix = 0; ix < 2; ++ix) {
    for (int iy = 0; iy < 2; ++iy) {
      addEdge(Eigen::Vector3f(xs[ix], ys[iy], zs[0]), Eigen::Vector3f(xs[ix], ys[iy], zs[1]));
    }
  }
  for (int ix = 0; ix < 2; ++ix) {
    for (int iz = 0; iz < 2; ++iz) {
      addEdge(Eigen::Vector3f(xs[ix], ys[0], zs[iz]), Eigen::Vector3f(xs[ix], ys[1], zs[iz]));
    }
  }
  for (int iy = 0; iy < 2; ++iy) {
    for (int iz = 0; iz < 2; ++iz) {
      addEdge(Eigen::Vector3f(xs[0], ys[iy], zs[iz]), Eigen::Vector3f(xs[1], ys[iy], zs[iz]));
    }
  }

  std::vector<Eigen::Vector3f> unique;
  for (const auto& hit : hits) {
    bool duplicate = false;
    for (const auto& kept : unique) {
      if ((hit - kept).squaredNorm() < 1e-8f) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      unique.push_back(hit);
    }
  }
  if (unique.size() < 3) {
    return extent;
  }

  Eigen::Vector3f center = Eigen::Vector3f::Zero();
  for (const auto& point : unique) {
    center += point;
  }
  center /= static_cast<float>(unique.size());
  Eigen::Vector3f axis_u;
  Eigen::Vector3f axis_v;
  buildBasis(Eigen::Vector3f(plane.a, plane.b, plane.c), &axis_u, &axis_v);
  std::sort(unique.begin(), unique.end(), [&](const Eigen::Vector3f& lhs, const Eigen::Vector3f& rhs) {
    const Eigen::Vector3f left = lhs - center;
    const Eigen::Vector3f right = rhs - center;
    return std::atan2(left.dot(axis_v), left.dot(axis_u)) <
           std::atan2(right.dot(axis_v), right.dot(axis_u));
  });

  std::vector<geometry_msgs::Point> polygon;
  polygon.reserve(unique.size());
  for (const auto& point : unique) {
    polygon.push_back(makePoint(point.x(), point.y(), point.z()));
  }
  return polygon;
}

cloud_features::PlaneFeature toMessage(const std_msgs::Header& header, int id,
                                       const cloud_features::Plane& plane) {
  cloud_features::PlaneFeature message;
  message.header = header;
  message.id = id;
  message.equation = plane.equation;
  message.a = plane.a;
  message.b = plane.b;
  message.c = plane.c;
  message.d = plane.d;
  message.centroid = makePoint(plane.cx, plane.cy, plane.cz);
  message.normal = makeVector(plane.a, plane.b, plane.c);
  message.reference_axis = plane.reference_axis;
  message.rot_axis = makeVector(plane.rax, plane.ray, plane.raz);
  message.rot_angle = plane.rot_angle;
  message.rot_angle_deg = plane.rot_angle * 180.0 / std::acos(-1.0);
  message.rotvec = makeVector(plane.rax * plane.rot_angle, plane.ray * plane.rot_angle,
                              plane.raz * plane.rot_angle);
  message.axis_angle = plane.axis_angle;
  message.axis_u = makeVector(plane.ux, plane.uy, plane.uz);
  message.axis_v = makeVector(plane.vx, plane.vy, plane.vz);
  message.min_u = plane.min_u;
  message.max_u = plane.max_u;
  message.min_v = plane.min_v;
  message.max_v = plane.max_v;
  message.inlier_count = plane.inlier_count;
  message.rms = plane.rms;
  message.roi_index = plane.roi_index;
  message.roi_name = plane.roi_name;
  message.fit_method = plane.fit_method;
  return message;
}

}  // namespace

class PlaneEvaluationNode {
 public:
  PlaneEvaluationNode(ros::NodeHandle node_handle, ros::NodeHandle private_handle)
      : private_handle_(private_handle) {
    loadParams();
    extractor_.configure(filter_, rois_, fit_options_);
    marker_publisher_ = private_handle_.advertise<visualization_msgs::MarkerArray>("markers", 1);
    plane_publisher_ = private_handle_.advertise<cloud_features::PlaneFeatureArray>("planes", 5);
    if (publish_roi_cloud_) {
      roi_publisher_ = private_handle_.advertise<sensor_msgs::PointCloud2>("roi_cloud", 1);
    }
    subscriber_ =
        node_handle.subscribe(input_topic_, 1, &PlaneEvaluationNode::callback, this);
    logConfig();
  }

 private:
  void loadParams() {
    private_handle_.param<std::string>("input_topic", input_topic_, "/points2");
    private_handle_.param("voxel_leaf_size", filter_.voxel_leaf_size, 0.02);
    private_handle_.param("remove_zero_points", filter_.remove_zero_points, true);
    private_handle_.param("process_period", process_period_, 0.2);
    private_handle_.param<std::string>("fit_method", fit_options_.fit_method, "ransac");
    if (fit_options_.fit_method != "ransac" && fit_options_.fit_method != "direct") {
      ROS_WARN("unknown fit_method '%s', using ransac", fit_options_.fit_method.c_str());
      fit_options_.fit_method = "ransac";
    }
    private_handle_.param("distance_threshold", fit_options_.distance_threshold, 0.02);
    private_handle_.param("max_iterations", fit_options_.max_iterations, 1000);
    private_handle_.param("min_inliers", fit_options_.min_inliers, 100);
    private_handle_.param("max_planes", fit_options_.max_planes, 3);
    private_handle_.param("merge_angle_deg", fit_options_.merge_angle_deg, 10.0);
    private_handle_.param("merge_offset", fit_options_.merge_offset, 0.05);
    private_handle_.param<std::string>("normal_direction", fit_options_.normal_direction, "camera");
    private_handle_.param<std::string>("normal_reference_axis", fit_options_.normal_reference_axis, "z");
    if (fit_options_.normal_reference_axis != "x" && fit_options_.normal_reference_axis != "y" &&
        fit_options_.normal_reference_axis != "z") {
      ROS_WARN("unknown normal_reference_axis '%s', using z", fit_options_.normal_reference_axis.c_str());
      fit_options_.normal_reference_axis = "z";
    }
    private_handle_.param("marker/alpha", marker_alpha_, 0.45);
    private_handle_.param("marker/line_width", line_width_, 0.01);
    private_handle_.param("marker/normal_length", normal_length_, 0.3);
    private_handle_.param("marker/text_height", text_height_, 0.06);
    private_handle_.param("marker/lifetime", marker_lifetime_, 0.0);
    private_handle_.param("publish_roi_cloud", publish_roi_cloud_, true);

    if (fit_options_.distance_threshold <= 0.0) {
      ROS_WARN("distance_threshold <= 0, using 0.02");
      fit_options_.distance_threshold = 0.02;
    }
    if (fit_options_.max_planes < 1) {
      fit_options_.max_planes = 1;
    }
    if (fit_options_.min_inliers < 3) {
      fit_options_.min_inliers = 3;
    }
    if (fit_options_.max_iterations < 1) {
      fit_options_.max_iterations = 1;
    }
    loadRois();
  }

  void loadRois() {
    if (private_handle_.hasParam("rois")) {
      XmlRpc::XmlRpcValue rois;
      private_handle_.getParam("rois", rois);
      if (rois.getType() != XmlRpc::XmlRpcValue::TypeArray) {
        ROS_WARN("rois must be a list, fitting the whole cloud");
        rois_.push_back(wholeCloudRoi());
        return;
      }
      for (int i = 0; i < rois.size(); ++i) {
        if (rois[i].getType() != XmlRpc::XmlRpcValue::TypeStruct) {
          ROS_WARN("rois[%d] is not a map, skipping", i);
          continue;
        }
        cloud_features::Roi roi;
        roi.name = readString(rois[i], "name");
        if (roi.name.empty()) {
          roi.name = "roi" + std::to_string(i);
        }
        roi.enable = readBool(rois[i], "enable", true);
        roi.bounded = readBool(rois[i], "bounded", true);
        roi.min_x = readNumber(rois[i], "x_min", -2.0);
        roi.max_x = readNumber(rois[i], "x_max", 2.0);
        roi.min_y = readNumber(rois[i], "y_min", -2.0);
        roi.max_y = readNumber(rois[i], "y_max", 2.0);
        roi.min_z = readNumber(rois[i], "z_min", -2.0);
        roi.max_z = readNumber(rois[i], "z_max", 2.0);
        roi.fit_method = readString(rois[i], "fit_method");
        if (!roi.fit_method.empty() && roi.fit_method != "direct" && roi.fit_method != "ransac") {
          ROS_WARN("roi '%s' has unknown fit_method '%s', using %s", roi.name.c_str(),
                   roi.fit_method.c_str(), fit_options_.fit_method.c_str());
          roi.fit_method.clear();
        }
        const double max_planes = readNumber(rois[i], "max_planes", -1.0);
        roi.max_planes = max_planes > 0.0 ? static_cast<int>(max_planes) : -1;
        warnIfSwapped(roi.name, &roi.min_x, &roi.max_x);
        warnIfSwapped(roi.name, &roi.min_y, &roi.max_y);
        warnIfSwapped(roi.name, &roi.min_z, &roi.max_z);
        rois_.push_back(roi);
      }
      if (rois_.empty()) {
        rois_.push_back(wholeCloudRoi());
      }
      return;
    }

    cloud_features::Roi roi;
    private_handle_.param<std::string>("roi/name", roi.name, "roi");
    private_handle_.param("roi/enable", roi.enable, true);
    if (!roi.enable) {
      rois_.push_back(wholeCloudRoi());
      return;
    }
    roi.bounded = true;
    private_handle_.param("roi/x_min", roi.min_x, -2.0);
    private_handle_.param("roi/x_max", roi.max_x, 2.0);
    private_handle_.param("roi/y_min", roi.min_y, -2.0);
    private_handle_.param("roi/y_max", roi.max_y, 2.0);
    private_handle_.param("roi/z_min", roi.min_z, -2.0);
    private_handle_.param("roi/z_max", roi.max_z, 2.0);
    warnIfSwapped(roi.name, &roi.min_x, &roi.max_x);
    warnIfSwapped(roi.name, &roi.min_y, &roi.max_y);
    warnIfSwapped(roi.name, &roi.min_z, &roi.max_z);
    rois_.push_back(roi);
  }

  static cloud_features::Roi wholeCloudRoi() {
    cloud_features::Roi roi;
    roi.name = "cloud";
    roi.bounded = false;
    return roi;
  }

  static void warnIfSwapped(const std::string& name, double* min_value, double* max_value) {
    if (*min_value > *max_value) {
      ROS_WARN("roi '%s' bound min > max, swapping", name.c_str());
      std::swap(*min_value, *max_value);
    }
  }

  void logConfig() const {
    std::ostringstream text;
    text.setf(std::ios::fixed);
    text.precision(3);
    text << "plane evaluation reads " << input_topic_ << "\n  default fit_method="
         << fit_options_.fit_method;
    for (const auto& roi : rois_) {
      text << "\n  roi " << roi.name << (roi.enable ? "" : " disabled");
      if (!roi.bounded) {
        text << " whole cloud";
      } else {
        text << " x[" << roi.min_x << ", " << roi.max_x << "] y[" << roi.min_y << ", " << roi.max_y
             << "] z[" << roi.min_z << ", " << roi.max_z << "]";
      }
      text << " method=" << (roi.fit_method.empty() ? fit_options_.fit_method : roi.fit_method);
      if (roi.max_planes > 0) {
        text << " max_planes=" << roi.max_planes;
      }
    }
    text << "\n  publishing ~/planes and ~/markers";
    ROS_INFO("%s", text.str().c_str());
  }

  void callback(const sensor_msgs::PointCloud2ConstPtr& message) {
    const ros::Time now = ros::Time::now();
    if (process_period_ > 0.0 && last_process_.isValid() &&
        (now - last_process_).toSec() < process_period_) {
      return;
    }
    last_process_ = now;
    try {
      process(message);
    } catch (const std::exception& exception) {
      ROS_ERROR("plane extraction failed: %s", exception.what());
    }
  }

  void process(const sensor_msgs::PointCloud2ConstPtr& message) {
    pcl::PointCloud<pcl::PointXYZ> raw;
    pcl::fromROSMsg(*message, raw);
    const cloud_features::PlaneExtractionResult result = extractor_.extract(raw);

    std_msgs::Header header = message->header;
    if (header.frame_id.empty()) {
      ROS_WARN_THROTTLE(2.0, "PointCloud2 frame_id is empty; markers use an empty frame");
    }
    if (publish_roi_cloud_ && roi_publisher_ && result.roi_cloud) {
      sensor_msgs::PointCloud2 roi_message;
      pcl::toROSMsg(*result.roi_cloud, roi_message);
      roi_message.header = header;
      roi_publisher_.publish(roi_message);
    }

    cloud_features::PlaneFeatureArray array;
    array.header = header;
    array.planes.reserve(result.planes.size());
    std::ostringstream report;
    report << std::fixed << std::setprecision(3);
    report << "frame=" << header.frame_id << "\nplanes=" << result.planes.size();
    for (const auto& roi : result.rois) {
      report << "\nroi " << roi.name << " " << roi.fit_method << " points=" << roi.point_count
             << " planes=" << roi.plane_count;
    }
    for (size_t i = 0; i < result.planes.size(); ++i) {
      const cloud_features::Plane& plane = result.planes[i];
      array.planes.push_back(toMessage(header, static_cast<int>(i), plane));
      report << "\n[" << i << "] " << plane.roi_name << " " << plane.fit_method
             << "\n  equation: " << plane.equation << "\n  centroid: (" << plane.cx << ", " << plane.cy
             << ", " << plane.cz << ")"
             << "\n  normal: (" << plane.a << ", " << plane.b << ", " << plane.c << ")"
             << "\n  axis_angle: " << plane.axis_angle << "\n  size: " << (plane.max_u - plane.min_u)
             << " x " << (plane.max_v - plane.min_v) << " m"
             << "\n  inliers: " << plane.inlier_count << "\n  rms: " << std::setprecision(4) << plane.rms;
      report << std::setprecision(3);
    }
    if (result.planes.empty()) {
      ROS_INFO_THROTTLE(2.0, "%s", report.str().c_str());
    } else {
      ROS_INFO_THROTTLE(1.0, "%s", report.str().c_str());
    }
    plane_publisher_.publish(array);
    publishMarkers(header, result.planes);
  }

  void publishMarkers(const std_msgs::Header& header, const std::vector<cloud_features::Plane>& planes) {
    visualization_msgs::MarkerArray array;
    const int kSlots = 4;
    for (size_t i = 0; i < planes.size(); ++i) {
      appendPlaneMarkers(header, static_cast<int>(i), planes[i], &array);
    }
    const int used = static_cast<int>(planes.size()) * kSlots;
    for (int id = used; id < last_marker_count_; ++id) {
      visualization_msgs::Marker marker;
      marker.header = header;
      marker.ns = "plane_feature";
      marker.id = id;
      marker.action = visualization_msgs::Marker::DELETE;
      array.markers.push_back(marker);
    }
    last_marker_count_ = used;
    marker_publisher_.publish(array);
  }

  void appendPlaneMarkers(const std_msgs::Header& header, int index, const cloud_features::Plane& plane,
                          visualization_msgs::MarkerArray* array) const {
    const std::vector<geometry_msgs::Point> corners = markerPolygon(plane);
    visualization_msgs::Marker patch =
        baseMarker(header, index * 4 + 0, visualization_msgs::Marker::TRIANGLE_LIST);
    patch.scale.x = 1.0;
    patch.scale.y = 1.0;
    patch.scale.z = 1.0;
    setColor(&patch.color, index, static_cast<float>(marker_alpha_));
    for (size_t i = 1; i + 1 < corners.size(); ++i) {
      patch.points.push_back(corners[0]);
      patch.points.push_back(corners[i]);
      patch.points.push_back(corners[i + 1]);
    }

    visualization_msgs::Marker border =
        baseMarker(header, index * 4 + 1, visualization_msgs::Marker::LINE_STRIP);
    border.scale.x = line_width_;
    setColor(&border.color, index, 1.f);
    for (const auto& corner : corners) {
      border.points.push_back(corner);
    }
    if (!corners.empty()) {
      border.points.push_back(corners.front());
    }

    visualization_msgs::Marker arrow =
        baseMarker(header, index * 4 + 2, visualization_msgs::Marker::ARROW);
    arrow.scale.x = std::max(0.5 * line_width_, 0.008);
    arrow.scale.y = arrow.scale.x * 2.0;
    arrow.scale.z = arrow.scale.x * 3.0;
    setColor(&arrow.color, index, 1.f);
    arrow.points.push_back(makePoint(plane.cx, plane.cy, plane.cz));
    arrow.points.push_back(makePoint(plane.cx + plane.a * static_cast<float>(normal_length_),
                                     plane.cy + plane.b * static_cast<float>(normal_length_),
                                     plane.cz + plane.c * static_cast<float>(normal_length_)));

    visualization_msgs::Marker text =
        baseMarker(header, index * 4 + 3, visualization_msgs::Marker::TEXT_VIEW_FACING);
    text.scale.z = text_height_;
    setColor(&text.color, index, 1.f);
    const float lift = static_cast<float>(std::max(normal_length_ * 0.15, 0.05));
    text.pose.position =
        makePoint(plane.cx + plane.a * lift, plane.cy + plane.b * lift, plane.cz + plane.c * lift);
    std::ostringstream label;
    label << std::fixed << std::setprecision(3) << plane.roi_name << " " << plane.fit_method << " #"
          << index << "\n"
          << plane.equation << "\n"
          << plane.axis_angle << "\n"
          << "inliers=" << plane.inlier_count << " rms=" << std::setprecision(4) << plane.rms;
    text.text = label.str();

    array->markers.push_back(patch);
    array->markers.push_back(border);
    array->markers.push_back(arrow);
    array->markers.push_back(text);
  }

  visualization_msgs::Marker baseMarker(const std_msgs::Header& header, int id, int type) const {
    visualization_msgs::Marker marker;
    marker.header = header;
    marker.ns = "plane_feature";
    marker.id = id;
    marker.type = type;
    marker.action = visualization_msgs::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.lifetime = ros::Duration(marker_lifetime_);
    return marker;
  }

  ros::NodeHandle private_handle_;
  ros::Subscriber subscriber_;
  ros::Publisher marker_publisher_;
  ros::Publisher plane_publisher_;
  ros::Publisher roi_publisher_;
  cloud_features::PlaneExtractor extractor_;
  cloud_features::CloudFilterOptions filter_;
  cloud_features::PlaneFitOptions fit_options_;
  std::vector<cloud_features::Roi> rois_;

  std::string input_topic_;
  double process_period_ = 0.2;
  double marker_alpha_ = 0.45;
  double line_width_ = 0.01;
  double normal_length_ = 0.3;
  double text_height_ = 0.06;
  double marker_lifetime_ = 0.0;
  bool publish_roi_cloud_ = true;
  ros::Time last_process_;
  int last_marker_count_ = 0;
};

}  // namespace cloud_evaluation

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  setvbuf(stderr, nullptr, _IOLBF, 0);
  ros::init(argc, argv, "plane_extractor");
  ros::NodeHandle node_handle;
  ros::NodeHandle private_handle("~");
  cloud_evaluation::PlaneEvaluationNode node(node_handle, private_handle);
  ros::spin();
  return 0;
}
