cmake_minimum_required(VERSION 3.0.2)
project(sensor_lab_gui)

find_package(catkin REQUIRED)

catkin_python_setup()

catkin_package()

catkin_install_python(PROGRAMS scripts/calibration_gui scripts/coverage_gui
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(PROGRAMS scripts/calibration_gui_launch scripts/coverage_gui_launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/scripts
)

install(FILES calibration_gui.desktop coverage_gui.desktop
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(DIRECTORY config icons
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test/test_calibration_model.py)
  catkin_add_nosetests(test/test_lidar_measure.py)
endif()
