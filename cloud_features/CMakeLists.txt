cmake_minimum_required(VERSION 3.0.2)
project(cloud_features)

add_compile_options(-std=c++14 -Wall -Wextra)

find_package(catkin REQUIRED COMPONENTS
  std_msgs
  geometry_msgs
  message_generation
)

find_package(PCL REQUIRED)

add_message_files(
  FILES
  PlaneFeature.msg
  PlaneFeatureArray.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES cloud_features
  CATKIN_DEPENDS std_msgs geometry_msgs message_runtime
  DEPENDS PCL
)

include_directories(
  include
  ${PCL_INCLUDE_DIRS}
)

add_definitions(${PCL_DEFINITIONS})

add_library(cloud_features src/plane_extractor.cpp src/sphere_fitter.cpp src/ground_plane.cpp)
target_include_directories(cloud_features PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(cloud_features PRIVATE ${PCL_LIBRARIES})

install(TARGETS cloud_features
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)
