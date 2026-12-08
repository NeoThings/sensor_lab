std_msgs/Header header
uint32 point_count
float64 min_x
float64 min_y
float64 min_z
float64 max_x
float64 max_y
float64 max_z
float64 horizontal_deg
float64 vertical_deg
string fov_hxv

# |H| <= band_deg 的点统计出的垂直视场。h_window_fov_hxv 的 H 是窗口宽度 2*band_deg。
float64 band_deg
float64 h_window_v_min_deg
float64 h_window_v_max_deg
float64 h_window_vertical_deg
uint32 h_window_point_count
string h_window_fov_hxv

# |V| <= band_deg 的点统计出的水平视场。v_window_fov_hxv 的 V 是窗口宽度 2*band_deg。
float64 v_window_h_min_deg
float64 v_window_h_max_deg
float64 v_window_horizontal_deg
uint32 v_window_point_count
string v_window_fov_hxv

# 收窄后的视场：H 取 |V|<=band_deg 的范围，V 取 |H|<=band_deg 的范围。
float64 narrow_horizontal_deg
float64 narrow_vertical_deg
string narrow_fov_hxv
