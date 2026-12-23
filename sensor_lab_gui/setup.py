from distutils.core import setup

from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(
    packages=["sensor_lab_gui", "sensor_lab_gui.mounts", "sensor_lab_gui.scene",
              "sensor_lab_gui.calibration_gui", "sensor_lab_gui.coverage_gui"],
    package_dir={"": "src"}))
