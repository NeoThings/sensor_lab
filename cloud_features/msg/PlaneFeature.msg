# One fitted plane, expressed in the input PointCloud2 frame (header.frame_id).
# Model: a*x + b*y + c*z + d = 0, with (a, b, c) a unit normal.
std_msgs/Header header
int32 id
string equation
float64 a
float64 b
float64 c
float64 d
geometry_msgs/Point centroid
geometry_msgs/Vector3 normal
# Axis-angle of the rotation that maps +reference_axis onto the unit normal,
# written in the cloud frame. rot_angle is the angle between the normal and that
# camera axis, in radians. rotvec = rot_axis * rot_angle.
string reference_axis
geometry_msgs/Vector3 rot_axis
float64 rot_angle
float64 rot_angle_deg
geometry_msgs/Vector3 rotvec
string axis_angle
# In-plane axes of the marker rectangle. A corner is
# centroid + s * axis_u + t * axis_v, with s in [min_u, max_u], t in [min_v, max_v].
geometry_msgs/Vector3 axis_u
geometry_msgs/Vector3 axis_v
float64 min_u
float64 max_u
float64 min_v
float64 max_v
uint32 inlier_count
float64 rms
# ROI that produced this plane. fit_method is "direct" or "ransac".
int32 roi_index
string roi_name
string fit_method
