### Mount

安装位姿在 `config/mounts.yaml`，按外形分成 `box` 和 `cylinder`。采集方式在 `config/calibration_gui.yaml` 的 `capture`，用安装位的 `name` 对应。相机品牌和视场在 `cloud_common/config/cameras.yaml`。

| 字段                                           | 作用                                                         |
| :--------------------------------------------- | :----------------------------------------------------------- |
| `name`                                         | 安装位置的程序名，如 `bottom_front`。写入标定配置时，这台相机就叫这个名字 |
| `label`                                        | 界面上的中文名，如“底部前视”                                 |
| `xyz`、`rpy`                                   | 相对 `base_link` 的初值，单位是米和弧度。标定前的外参从这里来 |
| `camera_topic`、`camera_joint`、`camera_frame` | ROS 的点云话题、关节名、坐标系名                             |
| `camera`                                       | 品牌名，对应 `cloud_common` 里的 `Camera.name`，用来取视场角。它不是这台相机的实例名 |
| `description`                                  | 安装方式的说明                                               |
| `modes`                                        | 这个位置要做哪些采集。缺省是 `["corner", "sphere"]`。`top_downward`、`left_downward`、`right_downward` 用 `["corner", "ground"]`：墙角给 x y yaw，地面给 roll pitch z |
| `corner_guidance`、`sphere_guidance`、`ground_guidance` | 各采集页的摆放说明                                    |
| `recommended_corner_poses`                     | 推荐墙角位姿，每项是 `(d_a, d_b, theta_deg)`                 |
| 推荐球心                                       | 界面按当前视场和安装姿态计算，不写在配置里                   |

注意事项

- d_a/d_b用于估计两面墙的实际夹角需要测量base_link到两面墙的实际距离,测量时将激光测距仪靠在墙面朝机器人的圆形机身弧面上打,取最近的值加上机身半径作为d
- 通过测距计算theta只需要保证前后测量起点的连线和base_link的x轴平行即可