cmake_minimum_required(VERSION 3.0.2)
project(cloud_evaluation)

add_compile_options(-std=c++14 -Wall -Wextra)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  geometry_msgs
  visualization_msgs
  std_msgs
  pcl_ros
  pcl_conversions
  cloud_features
  message_generation
)

find_package(PCL REQUIRED)

add_message_files(
  FILES
  DepthFov.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS
    roscpp
    sensor_msgs
    geometry_msgs
    visualization_msgs
    std_msgs
    pcl_ros
    pcl_conversions
    cloud_features
    message_runtime
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_definitions(${PCL_DEFINITIONS})

add_executable(depth_fov_evaluation src/depth_fov_evaluation.cpp)
add_dependencies(depth_fov_evaluation ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(depth_fov_evaluation ${catkin_LIBRARIES})

add_executable(plane_evaluation src/plane_evaluation.cpp)
add_dependencies(plane_evaluation ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(plane_evaluation ${catkin_LIBRARIES} ${PCL_LIBRARIES})

install(TARGETS depth_fov_evaluation plane_evaluation
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
