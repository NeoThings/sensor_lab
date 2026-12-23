"""Window that draws every mounted camera and its field of view on the robot."""

import os
from typing import Dict

from PyQt5 import QtCore, QtGui, QtWidgets

from cloud_common.camera import find_camera, load_cameras
from sensor_lab_gui.mounts.model import load_mounts, robot_spec
from sensor_lab_gui.scene.view import DEFAULT_FRUSTUM_LENGTH, SetupView


class CoverageWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("传感器覆盖")
        self.resize(1100, 760)
        self.library = load_cameras()
        self.spec = robot_spec()
        self.view = SetupView()
        self.view.on_select = self.toggle_mount
        self._checks: Dict[str, QtWidgets.QCheckBox] = {}
        self._loading = False
        self._plane_updating = False
        self._plane_dirty = False

        self.shape_combo = QtWidgets.QComboBox()
        self.shape_combo.addItem("长方体", "box")
        self.shape_combo.addItem("圆柱体", "cylinder")
        index = self.shape_combo.findData(self.spec["shape"])
        if index >= 0:
            self.shape_combo.setCurrentIndex(index)
        self.shape_combo.currentIndexChanged.connect(self.reload)

        self.mount_box = QtWidgets.QGroupBox("视场")
        self.mount_layout = QtWidgets.QVBoxLayout(self.mount_box)
        hint = QtWidgets.QLabel(
            "视场沿光轴 %.1f m。勾选决定哪台相机参与。" % DEFAULT_FRUSTUM_LENGTH)
        hint.setWordWrap(True)
        self.mount_layout.addWidget(hint)
        self.wire_check = QtWidgets.QCheckBox("线框")
        self.fill_check = QtWidgets.QCheckBox("填充")
        self.wire_check.setChecked(True)
        self.fill_check.setChecked(True)
        self.wire_check.stateChanged.connect(self.redraw)
        self.fill_check.stateChanged.connect(self.redraw)
        style_row = QtWidgets.QHBoxLayout()
        style_row.addWidget(self.wire_check)
        style_row.addWidget(self.fill_check)
        style_row.addStretch(1)
        self.mount_layout.addLayout(style_row)

        self.plane_box = QtWidgets.QGroupBox("截面")
        self.plane_check = QtWidgets.QCheckBox("显示")
        self.plane_check.setChecked(True)
        self.plane_check.stateChanged.connect(self.plane_toggled)
        self.plane_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.plane_slider.setRange(0, 200)
        self.plane_slider.setValue(0)
        self.plane_label = QtWidgets.QLabel("0.00 m")
        self.plane_slider.valueChanged.connect(self.plane_moved)
        plane_row = QtWidgets.QHBoxLayout()
        plane_row.addWidget(self.plane_slider, 1)
        plane_row.addWidget(self.plane_label)
        plane_hint = QtWidgets.QLabel("色块是该高度上被看到的区域，浅灰是盲区。")
        plane_hint.setWordWrap(True)
        plane_form = QtWidgets.QFormLayout()
        plane_form.addRow("高度", plane_row)
        plane_layout = QtWidgets.QVBoxLayout(self.plane_box)
        plane_layout.addWidget(self.plane_check)
        plane_layout.addLayout(plane_form)
        plane_layout.addWidget(plane_hint)

        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        form = QtWidgets.QFormLayout()
        form.addRow("外形", self.shape_combo)
        side_layout.addLayout(form)
        side_layout.addWidget(self.plane_box)
        side_layout.addWidget(self.mount_box, 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(280)
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.view)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.reload()

    def reload(self):
        self._loading = True
        shape = self.shape_combo.currentData()
        self.mounts = load_mounts(shape=shape)
        while self.mount_layout.count() > 2:
            item = self.mount_layout.takeAt(2)
            if item.widget():
                item.widget().deleteLater()
        self._checks = {}
        for mount in self.mounts:
            box = QtWidgets.QCheckBox("%s  %s" % (mount.label, mount.name))
            box.setChecked(True)
            box.stateChanged.connect(self.redraw)
            self._checks[mount.name] = box
            self.mount_layout.addWidget(box)
        self.mount_layout.addStretch(1)
        self._loading = False
        self.redraw()

    def plane_height(self) -> float:
        return self.plane_slider.value() / 100.0

    def plane_z(self):
        return self.plane_height() if self.plane_check.isChecked() else None

    def plane_toggled(self):
        self.plane_slider.setEnabled(self.plane_check.isChecked())
        self.redraw()

    def plane_moved(self, value):
        self.plane_label.setText("%.2f m" % (value / 100.0))
        if self._loading or not self.plane_check.isChecked():
            return
        # A drag emits many values. Finish the current frame, then draw the latest height once,
        # so the slider cannot queue a redraw per millimetre.
        if self._plane_updating:
            self._plane_dirty = True
            return
        self._apply_plane()

    def _apply_plane(self):
        self._plane_updating = True
        self._plane_dirty = False
        self.view.update_coverage_plane(self.plane_height())
        self._plane_updating = False
        if self._plane_dirty:
            QtCore.QTimer.singleShot(0, self._apply_plane)

    def toggle_mount(self, name):
        box = self._checks.get(name)
        if box is not None:
            box.setChecked(not box.isChecked())

    def fov_by_name(self):
        found = {}
        for mount in self.mounts:
            camera = find_camera(self.library, mount.camera)
            if camera:
                found[mount.name] = camera.fov_deg
        return found

    def redraw(self):
        if self._loading:
            return
        shape = self.shape_combo.currentData()
        size = self.spec["box"] if shape == "box" else self.spec["cylinder"]
        enabled = {name for name, box in self._checks.items() if box.isChecked()}
        self.view.draw_scene(self.mounts, None, self.fov_by_name(), shape, size, enabled,
                             DEFAULT_FRUSTUM_LENGTH, self.plane_z(),
                             self.wire_check.isChecked(), self.fill_check.isChecked())


def application_icon_path() -> str:
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("sensor_lab_gui"), "icons", "coverage_gui.png")


def package_file(*parts) -> str:
    """A file shipped with the package: the source tree while developing, else the share install."""
    source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", *parts))
    if os.path.isfile(source):
        return source
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("sensor_lab_gui"), *parts)


def install_launcher(icon_path: str):
    """Copy the desktop template into the user applications directory.

    Only the launcher and icon paths are filled in. ROS network settings stay in ~/.bashrc
    and are read by scripts/coverage_gui_launch.
    """
    desktop_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "applications")
    desktop_path = os.path.join(desktop_dir, "coverage_gui.desktop")
    try:
        with open(package_file("coverage_gui.desktop")) as stream:
            contents = stream.read()
        contents = contents.replace("@LAUNCHER@", package_file("scripts", "coverage_gui_launch"))
        contents = contents.replace("@ICON@", icon_path)
        os.makedirs(desktop_dir, exist_ok=True)
        previous = ""
        if os.path.isfile(desktop_path):
            with open(desktop_path) as stream:
                previous = stream.read()
        if previous != contents:
            with open(desktop_path, "w") as stream:
                stream.write(contents)
    except OSError:
        pass


def main(argv=None):
    import sys
    app = QtWidgets.QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("coverage_gui")
    app.setDesktopFileName("coverage_gui")
    icon_path = application_icon_path()
    if not os.path.isfile(icon_path):
        icon_path = package_file("icons", "coverage_gui.png")
    if os.path.isfile(icon_path):
        app.setWindowIcon(QtGui.QIcon(icon_path))
        install_launcher(icon_path)
    window = CoverageWindow()
    window.show()
    return app.exec_()
