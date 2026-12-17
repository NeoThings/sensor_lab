cmake_minimum_required(VERSION 3.0.2)
project(cloud_calibration)

add_compile_options(-std=c++14 -Wall -Wextra)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  roslib
  sensor_msgs
  pcl_conversions
  cloud_features
)

find_package(PCL REQUIRED)
find_package(Ceres REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(PkgConfig REQUIRED)
pkg_check_modules(YAML_CPP REQUIRED yaml-cpp)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES corner_calibration
  CATKIN_DEPENDS roscpp roslib sensor_msgs pcl_conversions cloud_features
  DEPENDS PCL
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
  ${YAML_CPP_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
)

add_definitions(${PCL_DEFINITIONS})

add_library(corner_calibration
  src/config.cpp
  src/session.cpp
  src/corner_calibration.cpp
  src/height_calibration.cpp
  src/ground_calibration.cpp
)
add_dependencies(corner_calibration ${catkin_EXPORTED_TARGETS})
target_link_libraries(corner_calibration
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${CERES_LIBRARIES}
  ${YAML_CPP_LIBRARIES}
  ${Boost_LIBRARIES}
)

add_executable(capture_corner src/capture_corner.cpp)
target_link_libraries(capture_corner corner_calibration ${catkin_LIBRARIES} ${PCL_LIBRARIES})

add_executable(calibrate_corner src/calibrate_corner.cpp)
target_link_libraries(calibrate_corner corner_calibration)

add_executable(calibrate_height src/calibrate_height.cpp)
target_link_libraries(calibrate_height corner_calibration)

add_executable(calibrate_ground src/calibrate_ground.cpp)
target_link_libraries(calibrate_ground corner_calibration)

install(TARGETS corner_calibration capture_corner calibrate_corner calibrate_height calibrate_ground
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)

install(DIRECTORY config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test/test_corner_calibration.py)
  catkin_add_nosetests(test/test_height_calibration.py)
endif()
