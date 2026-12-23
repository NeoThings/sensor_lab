"""Step-by-step wizard for the depth camera extrinsic calibration of cloud_calibration."""

import datetime
import math
import os
import re
import shlex
import shutil
import time
from typing import Dict, List, Optional

import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets

from sensor_lab_gui.scene.view import SetupView

from .clouds import LiveClouds
from .lidar_measure import (default_lidar_path, laser_to_base, lidar_params_from_config, load_lidar,
                            measure_corner, save_lidar_params)
from .model import (CALIBRATION_METHODS, CORNER, CORNER_RESULT_FILE, ERROR, GROUND, GROUND_RESULT_FILE,
                    HEIGHT_RESULT_FILE, OK, SPHERE, WARN, CalibrationConfig, CameraInfo, Check, Extrinsic,
                    PoseRecord, Session, calibrated_extrinsics, calibration_params_equal,
                    camera_calibrated_extrinsics, camera_method_labels, capture_command, corner_angles,
                    corner_pose_checks, corner_progress, corner_result_changes, find_camera, find_mount,
                    height_result_changes, load_calibration_params, load_camera_library,
                    load_camera_session_config, load_mounts, matched_recommendations, recommended_sphere_plan,
                    recommended_sphere_positions, save_calibration_params, sphere_hint, write_camera_config,
                    write_robot_result)
from .views import CornerView, SphereView

LEVEL_STYLE = {OK: ("✔", "#1e8449"), WARN: ("⚠", "#b9770e"), ERROR: ("✘", "#c0392b")}
MODE_TITLES = {CORNER: "墙角", SPHERE: "标定球", GROUND: "地面"}


def mode_title(mode: str) -> str:
    return MODE_TITLES.get(mode, mode)


def capture_phrase(mode: str, modes: List[str]) -> str:
    if mode == CORNER and GROUND in modes:
        return "墙角（x y yaw）"
    if mode == CORNER:
        return "墙角（5 自由度）"
    if mode == SPHERE:
        return "标定球（z）"
    if mode == GROUND:
        return "地面（roll pitch z）"
    return mode_title(mode)
INSPECT_LINE = re.compile(r"^\s*(\S+) / (\S+): (.*)$")


def checks_html(checks: List[Check]) -> str:
    rows = []
    for check in checks:
        mark, color = LEVEL_STYLE[check.level]
        rows.append('<div style="color:%s">%s %s</div>' % (color, mark, check.text))
    return "".join(rows)


def format_value(value: float, digits=3) -> str:
    return "" if value is None or not math.isfinite(value) else "%.*f" % (digits, value)


def parse_float(text: str) -> float:
    try:
        return float(text.strip())
    except ValueError:
        return float("nan")

# 箭头标注的是函数的返回值类型
# 冒号标注的是参数类型
# Python运行时不检查类型，只在运行时检查类型错误
def number_edit(placeholder: str) -> QtWidgets.QLineEdit:
    edit = QtWidgets.QLineEdit()
    edit.setPlaceholderText(placeholder)
    validator = QtGui.QDoubleValidator()
    validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
    edit.setValidator(validator)
    return edit


def double_spin(minimum: float, maximum: float, decimals: int, step: float, suffix: str = "") -> QtWidgets.QDoubleSpinBox:
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


def int_spin(minimum: int, maximum: int, step: int = 1) -> QtWidgets.QSpinBox:
    box = QtWidgets.QSpinBox()
    box.setRange(minimum, maximum)
    box.setSingleStep(step)
    box.setKeyboardTracking(False)
    return box


def spin_row(*widgets) -> QtWidgets.QWidget:
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        if isinstance(widget, str):
            layout.addWidget(QtWidgets.QLabel(widget))
        else:
            layout.addWidget(widget, 1)
    return row


def readonly_item(text: str) -> QtWidgets.QTableWidgetItem:
    item = QtWidgets.QTableWidgetItem(text)
    item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
    return item


def fill_table(table: QtWidgets.QTableWidget, headers: List[str], rows: List[List[str]]):
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            table.setItem(r, c, readonly_item(text))
    table.resizeColumnsToContents()


def parse_inspection(output: str) -> Dict[str, Dict[str, str]]:
    """capture_corner check lines, pose -> camera -> note."""
    notes: Dict[str, Dict[str, str]] = {}
    for line in output.splitlines():
        match = INSPECT_LINE.match(line)
        if match:
            notes.setdefault(match.group(1), {})[match.group(2)] = match.group(3)
    return notes


def inspection_ok(record: PoseRecord, note: str) -> bool:
    if record.type == SPHERE:
        return "inliers" in note
    return bool(re.search(r"A: \d+ inliers", note)) and bool(re.search(r"B: \d+ inliers", note))


class ToolRunner(QtCore.QObject):
    """Runs one cloud_calibration tool at a time and streams its output to the log."""
    
    # 自定义信号，用于在工具运行完成后，通知主窗口更新状态
    finished = QtCore.pyqtSignal(int, str)
    busy_changed = QtCore.pyqtSignal(bool)

    def __init__(self, log: QtWidgets.QPlainTextEdit):
        super().__init__()
        self.log = log
        self.process: Optional[QtCore.QProcess] = None
        self.output = ""

    def busy(self) -> bool:
        return self.process is not None

    def run(self, args: List[str], title: str):
        if self.process is not None:
            return
        self.output = ""
        self.log.appendPlainText("\n[%s] %s\n$ %s" % (datetime.datetime.now().strftime("%H:%M:%S"), title,
                                                    " ".join(shlex.quote(a) for a in args)))
        self.process = QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.busy_changed.emit(True)
        self.process.start(args[0], args[1:])

    def _read(self):
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        text = "\n".join(line for line in text.splitlines() if not line.startswith("[pcl::"))
        if text:
            self.output += text + "\n"
            self.log.appendPlainText(text)

    def _error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.log.appendPlainText("无法启动进程，检查是否已 source devel/setup.bash")
            self._finished(-1, QtCore.QProcess.CrashExit)

    # 把 Qt 的“进程结束了”收成工具自己的信号
    # 把剩余的输出读完、打上退出码、销毁 QProcess 对象、通知主窗口、发信号
    def _finished(self, code, _status):
        if self.process is None:
            return
        self._read()
        self.log.appendPlainText("[退出码 %d]" % code)
        self.process.deleteLater()
        self.process = None
        self.busy_changed.emit(False)
        self.finished.emit(code, self.output)


class Page(QtWidgets.QWidget):
    title = ""

    def __init__(self, window: "MainWindow"):
        super().__init__()
        self.window = window

    def refresh(self):
        """Session, records or results changed."""

    def update_live(self, streams):
        """Periodic update while the page is visible."""

    def status(self) -> str:
        """OK when the step is done, WARN when started, '' otherwise."""
        return ""


# ---------------------------------------------------------------- step 1


class PreparePage(Page):
    title = "1 准备"

    def __init__(self, window):
        super().__init__(window)
        self.bound_directory = None
        self.bound_camera = None
        self._loading = False
        self.view = SetupView()
        self.view.on_select = self.select_mount

        self.session_label = QtWidgets.QLabel("未选择")
        # 按控件大小自动换行
        self.session_label.setWordWrap(True)
        # 鼠标可选择文本
        self.session_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

        new_button = QtWidgets.QPushButton("新建")
        open_button = QtWidgets.QPushButton("打开已有")
        manage_button = QtWidgets.QPushButton("管理")

        new_button.clicked.connect(window.new_session)
        open_button.clicked.connect(window.open_session)
        manage_button.clicked.connect(window.manage_sessions)

        session_box = QtWidgets.QGroupBox("工程目录")
        session_row = QtWidgets.QHBoxLayout(session_box)
        session_row.addWidget(self.session_label, 1)
        session_row.addWidget(new_button)
        session_row.addWidget(open_button)
        session_row.addWidget(manage_button)

        self.brand_combo = QtWidgets.QComboBox()
        for camera in window.library:
            label = camera.name if not camera.description else "%s(%s)" % (camera.name, camera.description)
            self.brand_combo.addItem(label, camera.name)
        self.brand_combo.currentIndexChanged.connect(self.brand_changed)
        brand_box = QtWidgets.QGroupBox("传感器型号") # 不同安装位置的相同传感器共用FOV等属性
        brand_layout = QtWidgets.QVBoxLayout(brand_box)
        brand_layout.addWidget(self.brand_combo)

        self.mount_list = QtWidgets.QListWidget()
        self.mount_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.mount_list.currentRowChanged.connect(self.mount_list_changed)
        mount_box = QtWidgets.QGroupBox("安装位置") # name / frame / initial transform(xyz/rpy)
        QtWidgets.QVBoxLayout(mount_box).addWidget(self.mount_list)

        self.shape_combo = QtWidgets.QComboBox()
        self.shape_combo.addItem("长方体", "box")
        self.shape_combo.addItem("圆柱体", "cylinder")

        self.size_label = QtWidgets.QLabel()
        self.size_label.setStyleSheet("color:#555")
        self.size_label.setWordWrap(True)

        # 两列：左边文字，右边输入
        robot_form = QtWidgets.QFormLayout()
        robot_form.addRow("外形", self.shape_combo)
        robot_form.addRow("尺寸", self.size_label)
        robot_box = QtWidgets.QGroupBox("机器人")  # 尺寸取自 mounts.yaml
        robot_box.setLayout(robot_form)

        self.base_height_spin = double_spin(0.0, 2.0, 3, 0.01, " m")
        self.frames_spin = int_spin(1, 200)
        self.min_range_spin = double_spin(0.05, 8.0, 2, 0.05, " m")
        self.max_range_spin = double_spin(0.2, 10.0, 2, 0.1, " m")
        self.corner_margin_spin = double_spin(0.0, 0.5, 3, 0.01, " m")
        self.corner_margin_spin.setToolTip("沿墙离墙角近于该值的点丢掉")
        self.min_points_spin = int_spin(10, 5000, 10)
        self.min_points_spin.setToolTip("一面墙最少点数")
        self.height_min_spin = double_spin(-1.0, 2.0, 2, 0.05, " m")
        self.height_max_spin = double_spin(0.0, 5.0, 2, 0.05, " m")
        self.fix_corner_check = QtWidgets.QCheckBox("固定该夹角，不参与优化")
        self.corner_angle_spin = double_spin(60.0, 130.0, 1, 0.5, " °")
        self.sphere_radius_spin = double_spin(0.02, 0.5, 3, 0.005, " m")
        self.edit_params_button = QtWidgets.QPushButton("修改参数")
        self.edit_params_button.setCheckable(True)
        self.edit_params_button.setToolTip("默认锁定。点此后可改，已加入工程的相机改完立即写入配置。")
        self.edit_params_button.toggled.connect(self.edit_params_toggled)
        self.reset_params_button = QtWidgets.QPushButton("恢复默认")
        self.reset_params_button.clicked.connect(self.reset_calibration_params)
        param_form = QtWidgets.QFormLayout()
        param_form.addRow(self.edit_params_button)
        param_form.addRow("base_link 离地", self.base_height_spin)
        param_form.addRow("采集帧数", self.frames_spin)
        param_form.addRow("距离范围", spin_row(self.min_range_spin, "–", self.max_range_spin))
        param_form.addRow("高度范围", spin_row(self.height_min_spin, "–", self.height_max_spin))
        param_form.addRow("近端剔除", self.corner_margin_spin)
        param_form.addRow("最少点数", self.min_points_spin)
        param_form.addRow("墙角夹角", self.corner_angle_spin)
        param_form.addRow("", self.fix_corner_check)
        param_form.addRow("标定球半径", self.sphere_radius_spin)
        param_form.addRow(self.reset_params_button)
        param_box = QtWidgets.QGroupBox("标定参数")
        param_box.setLayout(param_form)
        self.param_controls = (
            self.base_height_spin, self.frames_spin, self.min_range_spin, self.max_range_spin,
            self.height_min_spin, self.height_max_spin, self.corner_margin_spin, self.min_points_spin,
            self.corner_angle_spin, self.fix_corner_check, self.sphere_radius_spin, self.reset_params_button)
        for widget in (self.base_height_spin, self.frames_spin, self.min_range_spin, self.max_range_spin,
                       self.height_min_spin, self.height_max_spin, self.corner_margin_spin,
                       self.min_points_spin, self.corner_angle_spin, self.sphere_radius_spin):
            widget.valueChanged.connect(self.param_changed)
        self.fix_corner_check.stateChanged.connect(self.param_changed)
        self.set_calibration_params(load_calibration_params(window.template_path))
        self.set_params_enabled(False)

        self.summary_hint = QtWidgets.QLabel("选择相机品牌与安装位置，或在三维模型上单击编号改位置。")
        self.summary_hint.setWordWrap(True)
        self.detail_values = {}
        detail_form = QtWidgets.QFormLayout()
        detail_form.setContentsMargins(0, 0, 0, 0)
        detail_form.setHorizontalSpacing(16)
        detail_form.setVerticalSpacing(0)
        detail_form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        for key in ("位置", "品牌", "视场", "话题", "坐标系", "关节", "初值 xyz", "初值 rpy", "采集"):
            value = QtWidgets.QLabel()
            value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            value.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            value.setStyleSheet("margin:0; padding:0")
            detail_form.addRow(key, value)
            name = detail_form.labelForField(value)
            name.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            name.setStyleSheet("color:#666; margin:0; padding:0")
            self.detail_values[key] = value
        self.detail_widget = QtWidgets.QWidget()
        self.detail_widget.setLayout(detail_form)
        summary_box = QtWidgets.QGroupBox("详情")
        summary_layout = QtWidgets.QVBoxLayout(summary_box)
        summary_layout.addWidget(self.summary_hint)
        summary_layout.addWidget(self.detail_widget)

        self.confirm_button = QtWidgets.QPushButton("确认此传感器和安装位置")
        self.confirm_button.setMinimumHeight(36)
        self.confirm_button.clicked.connect(self.confirm)

        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.addWidget(session_box)
        side_layout.addWidget(robot_box)
        side_layout.addWidget(brand_box)
        side_layout.addWidget(mount_box, 1)
        side_layout.addWidget(param_box)
        side_layout.addWidget(summary_box)
        side_layout.addWidget(self.confirm_button)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.view)
        splitter.addWidget(scroll)
        # 变宽时: 左边占3份，右边占2份
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        QtWidgets.QHBoxLayout(self).addWidget(splitter)

        self.shape_combo.currentIndexChanged.connect(self.shape_changed)
        self.shape_changed()

    def shape_changed(self):
        self.update_size_label()
        self.refresh_mounts_for_shape()
        self.form_changed()

    def update_size_label(self):
        shape = self.shape_combo.currentData()
        size = self.robot_size()
        if shape == "box":
            self.size_label.setText("[%.3f, %.3f, %.3f] m (长×宽×高)" % tuple(size))
        else:
            self.size_label.setText("[%.3f, %.3f] m (半径×高)" % tuple(size))

    def refresh_mounts_for_shape(self):
        """Reload mounts.yaml for the selected robot shape; keep the same mount name when possible."""
        shape = self.shape_combo.currentData()
        previous = getattr(self, "mount_name", None)
        self.window.mounts = load_mounts(self.window.config.gui, shape)
        if find_mount(self.window.mounts, previous):
            self.mount_name = previous
        elif self.window.mounts:
            self.mount_name = self.window.mounts[0].name
        else:
            self.mount_name = None
        self.rebuild_mount_list()

    def rebuild_mount_list(self):
        was_loading = self._loading
        self._loading = True
        self.mount_list.clear()
        selected_row = 0
        for index, mount in enumerate(self.window.mounts):
            joined = self.window.session.camera_names() if self.window.session else []
            mark = "（已加入）" if mount.camera_name in joined else ""
            item = QtWidgets.QListWidgetItem(
                "%s%s\n%s\n初值 xyz [%s]  rpy [%s]" % (
                    mount.name, mark, mount.camera_frame,
                    " ".join("%.3f" % value for value in mount.xyz),
                    " ".join("%.3f" % value for value in mount.rpy)))
            item.setData(QtCore.Qt.UserRole, mount.name)
            item.setSizeHint(QtCore.QSize(0, 64))
            self.mount_list.addItem(item)
            if mount.name == getattr(self, "mount_name", None):
                selected_row = index
        if self.mount_list.count():
            self.mount_list.setCurrentRow(selected_row)
        self._loading = was_loading

    def selected_camera(self):
        name = self.brand_combo.currentData()
        return find_camera(self.window.library, name) if name else None

    def selected_mount(self):
        name = getattr(self, "mount_name", None)
        return find_mount(self.window.mounts, name) if name else None

    def select_mount(self, name):
        self.mount_name = name
        for row in range(self.mount_list.count()):
            if self.mount_list.item(row).data(QtCore.Qt.UserRole) == name:
                self.mount_list.setCurrentRow(row)
                break
        mount = self.selected_mount()
        if mount and mount.camera:
            index = self.brand_combo.findData(mount.camera)
            if index >= 0:
                self.brand_combo.setCurrentIndex(index)
        self.form_changed()

    def mount_list_changed(self):
        if self._loading:
            return
        item = self.mount_list.currentItem()
        if item is None:
            return
        self.select_mount(item.data(QtCore.Qt.UserRole))

    def brand_changed(self):
        if self._loading:
            return
        self.form_changed()

    def robot_size(self):
        return self.window.config.size_for_shape(self.shape_combo.currentData())

    def form_changed(self):
        if self._loading:
            return
        camera = self.selected_camera()
        mount = self.selected_mount()
        if camera is None or mount is None:
            self.summary_hint.setVisible(True)
            self.detail_widget.setVisible(False)
        else:
            self.summary_hint.setVisible(False)
            self.detail_widget.setVisible(True)
            modes = "、".join(mode_title(mode) for mode in mount.modes)
            values = {
                "位置": mount.label,
                "品牌": camera.name,
                "视场": "%.0f° × %.0f°" % (camera.fov_deg[0], camera.fov_deg[1]),
                "话题": mount.camera_topic,
                "坐标系": mount.camera_frame,
                "关节": mount.camera_joint,
                "初值 xyz": "%s m" % "  ".join("%.4f" % value for value in mount.xyz),
                "初值 rpy": "%s rad" % "  ".join("%.4f" % value for value in mount.rpy),
                "采集": modes,
            }
            for key, text in values.items():
                self.detail_values[key].setText(text)
        self.redraw()
        self.update_confirm_button()

    def edit_params_toggled(self, editing):
        self.edit_params_button.setText("锁定参数" if editing else "修改参数")
        self.set_params_enabled(editing)

    def set_params_enabled(self, enabled):
        for widget in self.param_controls:
            widget.setEnabled(enabled)

    def param_changed(self):
        if self._loading:
            return
        if self.edit_params_button.isChecked():
            self.apply_params_now()
        self.update_confirm_button()

    def apply_params_now(self):
        params = self.calibration_params()
        if params["min_range"] >= params["max_range"] or params["height_min"] >= params["height_max"]:
            return
        session = self.window.session
        path = session.camera_config_path() if session else ""
        if not (path and os.path.isfile(path)) or self.window.runner.busy():
            return
        save_calibration_params(path, params)
        self.window.activate_session_camera()
        self.window.refresh_pages()

    def calibration_params(self) -> dict:
        return {
            "base_link_height": self.base_height_spin.value(),
            "frames": self.frames_spin.value(),
            "min_range": self.min_range_spin.value(),
            "max_range": self.max_range_spin.value(),
            "corner_margin": self.corner_margin_spin.value(),
            "min_points": self.min_points_spin.value(),
            "height_min": self.height_min_spin.value(),
            "height_max": self.height_max_spin.value(),
            "fix_corner_angle": self.fix_corner_check.isChecked(),
            "corner_angle_prior_deg": self.corner_angle_spin.value(),
            "sphere_radius": self.sphere_radius_spin.value(),
        }

    def set_calibration_params(self, params: dict):
        was_loading = self._loading
        self._loading = True
        self.base_height_spin.setValue(params["base_link_height"])
        self.frames_spin.setValue(params["frames"])
        self.min_range_spin.setValue(params["min_range"])
        self.max_range_spin.setValue(params["max_range"])
        self.corner_margin_spin.setValue(params["corner_margin"])
        self.min_points_spin.setValue(params["min_points"])
        self.height_min_spin.setValue(params["height_min"])
        self.height_max_spin.setValue(params["height_max"])
        self.fix_corner_check.setChecked(bool(params["fix_corner_angle"]))
        self.corner_angle_spin.setValue(params["corner_angle_prior_deg"])
        self.sphere_radius_spin.setValue(params["sphere_radius"])
        self._loading = was_loading

    def reset_calibration_params(self):
        self.set_calibration_params(load_calibration_params(self.window.template_path))
        self.apply_params_now()
        self.update_confirm_button()

    def written_calibration_params(self) -> Optional[dict]:
        session = self.window.session
        path = session.camera_config_path() if session else ""
        if path and os.path.isfile(path):
            return load_calibration_params(path)
        return None

    def fov_by_name(self):
        """Each mount uses its own brand. The brand combo overrides the selected mount."""
        found = {}
        selected = self.selected_camera()
        selected_name = getattr(self, "mount_name", None)
        for mount in self.window.mounts:
            if mount.name == selected_name and selected is not None:
                found[mount.name] = selected.fov_deg
                continue
            brand = find_camera(self.window.library, mount.camera)
            if brand:
                found[mount.name] = brand.fov_deg
        return found

    def redraw(self):
        selected = getattr(self, "mount_name", None)
        enabled = {selected} if selected else set()
        self.view.draw_scene(self.window.mounts, selected, self.fov_by_name(),
                             self.shape_combo.currentData(), self.robot_size(), enabled)

    def update_confirm_button(self):
        camera = self.selected_camera()
        mount = self.selected_mount()
        size = self.robot_size()
        ready = self.window.session is not None and camera is not None and mount is not None and all(
            math.isfinite(value) and value > 0 for value in size)
        self.confirm_button.setEnabled(ready)
        names = self.window.session.camera_names() if self.window.session else []
        written = self.written_calibration_params()
        changed = written is not None and not calibration_params_equal(self.calibration_params(), written)
        if self.window.session is None:
            self.confirm_button.setText("先新建或打开采集目录")
        elif mount and mount.camera_name == (self.window.session.current or "") and mount.camera_name in names:
            if changed:
                self.confirm_button.setText("更新参数：%s / %s" % (mount.camera_name, mount.label))
            else:
                self.confirm_button.setText("已确认：%s / %s" % (mount.camera_name, mount.label))
        elif mount and mount.camera_name in names:
            self.confirm_button.setText("切换到：%s / %s" % (mount.camera_name, mount.label))
        elif mount:
            self.confirm_button.setText("加入工程：%s / %s" % (mount.camera_name, mount.label))
        else:
            self.confirm_button.setText("确认此相机和安装位置")

    def confirm(self):
        camera, mount, size = self.selected_camera(), self.selected_mount(), self.robot_size()
        params = self.calibration_params()
        if params["min_range"] >= params["max_range"]:
            QtWidgets.QMessageBox.warning(self, "标定参数", "距离范围下限必须小于上限。")
            return
        if params["height_min"] >= params["height_max"]:
            QtWidgets.QMessageBox.warning(self, "标定参数", "高度范围下限必须小于上限。")
            return
        self.window.confirm_camera(camera, mount, self.shape_combo.currentData(), size, params)
        self.update_confirm_button()

    def load_form(self):
        self._loading = True
        setup = self.window.session.load_setup() if self.window.session else None
        robot = (setup or {}).get("robot") or {}
        shape = robot.get("shape", self.window.config.robot_shape)
        self.shape_combo.setCurrentIndex(1 if shape == "cylinder" else 0)
        self.mount_name = (setup or {}).get("mount") or (self.window.mounts[0].name if self.window.mounts else None)
        brand = ((setup or {}).get("camera_model")
                 or (find_mount(self.window.mounts, self.mount_name).camera
                     if find_mount(self.window.mounts, self.mount_name) else "")
                 or (self.window.library[0].name if self.window.library else ""))
        index = self.brand_combo.findData(brand)
        if index >= 0:
            self.brand_combo.setCurrentIndex(index)
        path = self.window.session.camera_config_path() if self.window.session else ""
        if path and os.path.isfile(path):
            self.set_calibration_params(load_calibration_params(path))
        else:
            self.set_calibration_params(load_calibration_params(self.window.template_path))
        self.edit_params_button.blockSignals(True)
        self.edit_params_button.setChecked(False)
        self.edit_params_button.blockSignals(False)
        self.edit_params_button.setText("修改参数")
        self.set_params_enabled(False)
        self._loading = False
        self.shape_changed()

    def refresh(self):
        session = self.window.session
        directory = session.root if session else None
        current = session.current if session else None
        self.session_label.setText(directory or "未选择")
        if directory != self.bound_directory or current != self.bound_camera:
            self.bound_directory = directory
            self.bound_camera = current
            self.load_form()
        else:
            self.rebuild_mount_list()
            self.update_confirm_button()
            self.redraw()

    def status(self):
        if self.window.session is None:
            return ""
        return OK if self.window.config.cameras else WARN


# ---------------------------------------------------------------- step 2


class CornerCapturePage(Page):
    title = "墙角"

    def __init__(self, window):
        super().__init__(window)
        self.inspection: Dict[str, Dict[str, str]] = {}
        self._loading = False
        self._lidar_pending = None
        self._lidar_view = None
        self._lidar_started = 0.0
        self._lidar_config = None
        self._lidar_bound = None
        self.view = CornerView()

        form_box = QtWidgets.QGroupBox()
        form_box.setStyleSheet("QGroupBox { margin-top: 0px; }")
        box_layout = QtWidgets.QVBoxLayout(form_box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.setSpacing(4)
        title = QtWidgets.QLabel("测量")
        title.setStyleSheet("font-weight: bold")
        box_layout.addWidget(title)
        form = QtWidgets.QFormLayout()
        box_layout.addLayout(form)
        self.corner_edit = QtWidgets.QComboBox()
        self.corner_edit.setEditable(True)
        self.corner_edit.setToolTip("同一个物理墙角用同一个编号, 换墙角时输入新编号 (如:corner1)")
        self.d_a_edit = number_edit("base_link原点到左墙A的垂直距离, 单位:米")
        self.d_b_edit = number_edit("base_link原点到右墙B的垂直距离, 单位:米")
        self.theta_mode = QtWidgets.QComboBox()
        self.theta_mode.addItems(["直接测量theta(°)", "通过前后两点到墙A的距离换算"])
        self.theta_edit = number_edit("0 = 平行墙A, 90 = 正对墙A, 单位:角度")
        self.front_edit = number_edit("前点到墙A, 单位:米")
        self.rear_edit = number_edit("后点到墙A, 单位:米")
        self.baseline_edit = number_edit("两点间距, 单位:米 (沿 base_link x 方向)")
        self.theta_result = QtWidgets.QLabel()
        self.lidar_button = QtWidgets.QPushButton("使用单线激光雷达测量")
        self.lidar_button.setToolTip("读取当前扫描，拟合两面墙，填入 d_a、d_b 和 theta")
        self.lidar_button.clicked.connect(self.measure_lidar)
        self.lidar_label = QtWidgets.QLabel()
        self.lidar_label.setWordWrap(True)
        self.lidar_label.setStyleSheet("color:#555")
        form.addRow("墙角编号", self.corner_edit)
        form.addRow("d_a", self.d_a_edit)
        form.addRow("d_b", self.d_b_edit)
        form.addRow("theta 测量方式", self.theta_mode)
        form.addRow("theta", self.theta_edit)
        form.addRow("front", self.front_edit)
        form.addRow("rear", self.rear_edit)
        form.addRow("baseline", self.baseline_edit)
        form.addRow("", self.theta_result)
        form.addRow(self.lidar_button)
        form.addRow(self.lidar_label)
        self.form = form
        help_label = QtWidgets.QLabel(
            "1. 机器人面对墙角, 左边墙为A, 右边墙为B<br>"
            "2. d_a和d_b是base_link原点到墙A和墙B的垂直距离<br>"
            "3. theta为base_link的x轴与墙A的夹角, 推荐用前后距离换算<br>"
            "4. 在底盘上取一条平行于base_link的x轴, 长度为baseline的直线<br>"
            "5. 垂直于该直线测量前后两点到墙A的距离front和rear<br>"
            "6. theta = atan((rear - front) / baseline)")
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color:#555")
        form.addRow(help_label)

        self.lidar_frames_spin = int_spin(1, 50)
        self.lidar_timeout_spin = double_spin(0.5, 30.0, 1, 0.5, " s")
        self.lidar_range_min_spin = double_spin(0.05, 20.0, 2, 0.05, " m")
        self.lidar_range_max_spin = double_spin(0.2, 20.0, 2, 0.1, " m")
        self.lidar_angle_min_spin = double_spin(-180.0, 180.0, 1, 1.0, " °")
        self.lidar_angle_max_spin = double_spin(-180.0, 180.0, 1, 1.0, " °")
        self.lidar_line_spin = double_spin(0.001, 0.1, 3, 0.001, " m")
        self.lidar_line_spin.setToolTip("点到拟合直线的内点距离")
        self.lidar_inliers_spin = int_spin(3, 500)
        self.lidar_inliers_spin.setToolTip("一面墙最少内点数")
        self.lidar_rms_spin = double_spin(0.001, 0.2, 3, 0.001, " m")
        self.lidar_corner_spin = double_spin(1.0, 45.0, 1, 1.0, " °")
        self.lidar_corner_spin.setToolTip("两面墙夹角相对 90° 的允许偏差")
        self.lidar_body_spin = double_spin(0.0, 0.5, 3, 0.01, " m")
        self.lidar_body_spin.setToolTip("机身轮廓再向外扩这么多，落在里面的点丢掉")
        self.edit_lidar_button = QtWidgets.QPushButton("修改参数")
        self.edit_lidar_button.setCheckable(True)
        self.edit_lidar_button.setToolTip("默认锁定。点此后可改，已打开工程时改完立即写入工程目录的 lidar.yaml。")
        self.edit_lidar_button.toggled.connect(self.edit_lidar_toggled)
        self.reset_lidar_button = QtWidgets.QPushButton("恢复默认")
        self.reset_lidar_button.clicked.connect(self.reset_lidar_params)
        lidar_form = QtWidgets.QFormLayout()
        lidar_form.addRow(self.edit_lidar_button)
        lidar_form.addRow("采集帧数", self.lidar_frames_spin)
        lidar_form.addRow("超时", self.lidar_timeout_spin)
        lidar_form.addRow("距离范围", spin_row(self.lidar_range_min_spin, "–", self.lidar_range_max_spin))
        lidar_form.addRow("方位角", spin_row(self.lidar_angle_min_spin, "–", self.lidar_angle_max_spin))
        lidar_form.addRow("内点距离", self.lidar_line_spin)
        lidar_form.addRow("最少点数", self.lidar_inliers_spin)
        lidar_form.addRow("残差上限", self.lidar_rms_spin)
        lidar_form.addRow("夹角偏差", self.lidar_corner_spin)
        lidar_form.addRow("机身余量", self.lidar_body_spin)
        lidar_form.addRow(self.reset_lidar_button)
        lidar_box = QtWidgets.QGroupBox("雷达参数")
        lidar_box.setLayout(lidar_form)
        self.lidar_controls = (
            self.lidar_frames_spin, self.lidar_timeout_spin, self.lidar_range_min_spin, self.lidar_range_max_spin,
            self.lidar_angle_min_spin, self.lidar_angle_max_spin, self.lidar_line_spin, self.lidar_inliers_spin,
            self.lidar_rms_spin, self.lidar_corner_spin, self.lidar_body_spin, self.reset_lidar_button)
        for widget in self.lidar_controls:
            if widget is not self.reset_lidar_button:
                widget.valueChanged.connect(self.lidar_param_changed)
        self.set_lidar_params(lidar_params_from_config(load_lidar()))
        self.set_lidar_enabled(False)

        self.check_label = QtWidgets.QLabel()
        self.check_label.setWordWrap(True)
        check_box = QtWidgets.QGroupBox("位姿检查") # 按测量值和当前外参预测
        QtWidgets.QVBoxLayout(check_box).addWidget(self.check_label)

        self.recommend_list = QtWidgets.QListWidget()
        self.recommend_list.setMaximumHeight(110)
        self.recommend_list.itemDoubleClicked.connect(self.use_recommendation)
        recommend_box = QtWidgets.QGroupBox("推荐位姿(双击填入作为base_link的参考位姿, 实际值仍需手动测量)")
        QtWidgets.QVBoxLayout(recommend_box).addWidget(self.recommend_list)

        self.capture_button = QtWidgets.QPushButton("采集此位姿")
        self.capture_button.setMinimumHeight(36)
        self.capture_button.clicked.connect(self.capture)

        self.progress_label = QtWidgets.QLabel()
        self.progress_label.setWordWrap(True)

        self.table = QtWidgets.QTableWidget()
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.itemChanged.connect(self.table_edited)
        self.table.itemSelectionChanged.connect(self.redraw)
        delete_button = QtWidgets.QPushButton("删除所选位姿")
        delete_button.clicked.connect(self.delete_selected)

        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.addWidget(form_box)
        side_layout.addWidget(lidar_box)
        side_layout.addWidget(check_box)
        side_layout.addWidget(recommend_box)
        side_layout.addWidget(self.capture_button)
        side_layout.addStretch(1)
        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidget(side)
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(400)

        bottom = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(QtWidgets.QLabel("已采集的墙角位姿(测量值可直接编辑，修改后自动保存)"))
        header.addStretch(1)
        header.addWidget(delete_button)
        bottom_layout.addLayout(header)
        bottom_layout.addWidget(self.table)
        bottom_layout.addWidget(self.progress_label)

        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(self.view)
        left.addWidget(bottom)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 2)
        left.setSizes([560, 340])
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        QtWidgets.QHBoxLayout(self).addWidget(splitter)

        for edit in (self.d_a_edit, self.d_b_edit, self.theta_edit, self.front_edit, self.rear_edit,
                     self.baseline_edit):
            edit.textChanged.connect(self.form_changed)
        self.corner_edit.currentTextChanged.connect(self.form_changed)
        self.theta_mode.currentIndexChanged.connect(self.theta_mode_changed)
        self.theta_mode.setCurrentIndex(1)
        self.theta_mode_changed()

    # -- form

    def theta_mode_changed(self):
        direct = self.theta_mode.currentIndex() == 0
        for edit, visible in ((self.theta_edit, direct), (self.front_edit, not direct), (self.rear_edit, not direct),
                              (self.baseline_edit, not direct)):
            edit.setVisible(visible)
            self.form.labelForField(edit).setVisible(visible)
        self.form_changed()

    def current_record(self) -> PoseRecord:
        record = PoseRecord(name="(当前)", type=CORNER, corner=self.corner_edit.currentText().strip() or "corner0",
                            d_a=parse_float(self.d_a_edit.text()), d_b=parse_float(self.d_b_edit.text()))
        if self.theta_mode.currentIndex() == 0:
            record.theta_deg = parse_float(self.theta_edit.text())
        else:
            record.front = parse_float(self.front_edit.text())
            record.rear = parse_float(self.rear_edit.text())
            record.baseline = parse_float(self.baseline_edit.text())
        return record

    def lidar_yaml_path(self) -> str:
        session = self.window.session
        if session:
            path = session.root_path("lidar.yaml")
            if os.path.isfile(path):
                return path
        return default_lidar_path()

    def lidar_save_path(self) -> str:
        session = self.window.session
        return session.root_path("lidar.yaml") if session else ""

    def lidar_params(self) -> dict:
        return {
            "frames": self.lidar_frames_spin.value(),
            "timeout": self.lidar_timeout_spin.value(),
            "range_min": self.lidar_range_min_spin.value(),
            "range_max": self.lidar_range_max_spin.value(),
            "angle_min_deg": self.lidar_angle_min_spin.value(),
            "angle_max_deg": self.lidar_angle_max_spin.value(),
            "line_distance": self.lidar_line_spin.value(),
            "min_inliers": self.lidar_inliers_spin.value(),
            "max_rms": self.lidar_rms_spin.value(),
            "max_corner_error_deg": self.lidar_corner_spin.value(),
            "body_margin": self.lidar_body_spin.value(),
        }

    def set_lidar_params(self, params: dict):
        was_loading = self._loading
        self._loading = True
        self.lidar_frames_spin.setValue(params["frames"])
        self.lidar_timeout_spin.setValue(params["timeout"])
        self.lidar_range_min_spin.setValue(params["range_min"])
        self.lidar_range_max_spin.setValue(params["range_max"])
        self.lidar_angle_min_spin.setValue(params["angle_min_deg"])
        self.lidar_angle_max_spin.setValue(params["angle_max_deg"])
        self.lidar_line_spin.setValue(params["line_distance"])
        self.lidar_inliers_spin.setValue(params["min_inliers"])
        self.lidar_rms_spin.setValue(params["max_rms"])
        self.lidar_corner_spin.setValue(params["max_corner_error_deg"])
        self.lidar_body_spin.setValue(params["body_margin"])
        self._loading = was_loading

    def edit_lidar_toggled(self, editing):
        self.edit_lidar_button.setText("锁定参数" if editing else "修改参数")
        self.set_lidar_enabled(editing)

    def set_lidar_enabled(self, enabled):
        for widget in self.lidar_controls:
            widget.setEnabled(enabled)

    def lidar_param_changed(self):
        if self._loading:
            return
        if self.edit_lidar_button.isChecked():
            self.apply_lidar_now()

    def apply_lidar_now(self):
        params = self.lidar_params()
        if (params["range_min"] >= params["range_max"] or params["angle_min_deg"] >= params["angle_max_deg"]
                or params["timeout"] <= 0):
            return
        path = self.lidar_save_path()
        if not path:
            return
        save_lidar_params(path, params, default_lidar_path())

    def reset_lidar_params(self):
        self.set_lidar_params(lidar_params_from_config(load_lidar(default_lidar_path())))
        self.apply_lidar_now()

    def load_lidar_form(self):
        try:
            params = lidar_params_from_config(load_lidar(self.lidar_yaml_path()))
        except OSError:
            params = lidar_params_from_config(load_lidar(default_lidar_path()))
        self.set_lidar_params(params)

    def measure_lidar(self):
        if not self.window.live.ensure_connected():
            QtWidgets.QMessageBox.warning(self, "ROS 未连接", "没有连接到 ROS master，无法读取雷达。")
            return
        try:
            config = load_lidar(self.lidar_yaml_path())
        except OSError as error:
            QtWidgets.QMessageBox.warning(self, "雷达配置", "无法读取 lidar.yaml：%s" % error)
            return
        if not config.topic:
            QtWidgets.QMessageBox.warning(self, "雷达配置", "lidar.yaml 里没有 topic。")
            return
        self._lidar_config = config
        self._lidar_started = time.time()
        self.window.live.set_lidar_topic(config.topic)
        self.lidar_button.setEnabled(False)
        self.lidar_label.setText("正在读取 %s …" % config.topic)
        QtCore.QTimer.singleShot(100, self._finish_lidar)

    def _finish_lidar(self):
        config = self._lidar_config
        scans = self.window.live.lidar_scans_since(self._lidar_started)
        waited = time.time() - self._lidar_started
        if len(scans) < config.frames and waited < config.timeout:
            QtCore.QTimer.singleShot(100, self._finish_lidar)
            return
        self.lidar_button.setEnabled(True)
        if not scans:
            self.lidar_label.setText("没有收到 %s。检查话题和雷达。" % config.topic)
            return
        laser = np.vstack(scans)
        dist = np.hypot(laser[:, 0], laser[:, 1])
        laser = laser[(dist >= config.range_min) & (dist <= config.range_max)]
        if not len(laser):
            self.lidar_label.setText("量程 %.2f–%.2f m 内没有雷达点" % (config.range_min, config.range_max))
            return
        base = laser_to_base(laser, config.xyz, config.rpy)
        distance_range = tuple(self.window.config.gui.get("corner_check", {}).get("distance_range", [0.6, 2.0]))
        result = measure_corner(base, config, self.window.config.robot_shape, self.window.config.robot_size,
                                distance_range)
        self.lidar_label.setText(result.reason)
        self._lidar_view = result
        if not result.ok:
            self._lidar_pending = None
            self.redraw()
            return
        self._filling_lidar = True
        self.d_a_edit.setText("%.4f" % result.d_a)
        self.d_b_edit.setText("%.4f" % result.d_b)
        self.theta_mode.setCurrentIndex(0)
        self.theta_edit.setText("%.2f" % result.theta_deg)
        self._filling_lidar = False
        self._lidar_pending = result
        self._lidar_view = result
        self.redraw()

    def form_changed(self):
        record = self.current_record()
        pending = self._lidar_pending or (self._lidar_view if self._lidar_view is not None and self._lidar_view.ok
                                          else None)
        if pending is not None and not getattr(self, "_filling_lidar", False):
            theta = record.theta()
            same = (abs(record.d_a - pending.d_a) < 5e-4 and abs(record.d_b - pending.d_b) < 5e-4
                    and theta is not None and abs(math.degrees(theta) - pending.theta_deg) < 0.02)
            if not same:
                self._lidar_pending = None
                self._lidar_view = None
        theta = record.theta()
        if self.theta_mode.currentIndex() == 1:
            self.theta_result.setText("theta = %.2f°" % math.degrees(theta) if theta is not None else
                                      "theta = ?（需要 front、rear 和 baseline）")
        else:
            self.theta_result.setText("")
        checks, self.views = corner_pose_checks(self.window.config, self.window.extrinsics(), record.d_a,
                                                record.d_b, theta, self.window.corner_phi(record.corner))
        self.checks = checks
        self.check_label.setText(checks_html(checks))
        self.update_capture_button()
        self.redraw()

    def use_recommendation(self, item):
        if not (item.flags() & QtCore.Qt.ItemIsEnabled):
            return
        recommended = self.window.recommended_corner_poses()
        # Skip the leading guidance row when present.
        index = self.recommend_list.row(item)
        if self.recommend_list.count() and not (self.recommend_list.item(0).flags() & QtCore.Qt.ItemIsEnabled):
            index -= 1
        if index < 0 or index >= len(recommended):
            return
        d_a, d_b, theta_deg = recommended[index]
        self.d_a_edit.setText("%.2f" % d_a)
        self.d_b_edit.setText("%.2f" % d_b)
        self.theta_mode.setCurrentIndex(0)
        self.theta_edit.setText("%.1f" % theta_deg)

    def update_capture_button(self):
        ready = (self.window.config.cameras and self.window.session is not None
                 and self.current_record().has_measurements() and not self.window.runner.busy())
        self.capture_button.setEnabled(bool(ready))
        if self.window.session is None:
            self.capture_button.setText("先在“1 准备”中选择采集目录")
        elif not self.window.config.cameras:
            self.capture_button.setText("先在“1 准备”中确认要标定的相机")
        elif self.window.runner.busy():
            self.capture_button.setText("正在运行…")
        else:
            self.capture_button.setText("在当前位姿采集%s数据, 采集过程中请保持机器人静止" % self.window.config.cameras[0].name)

    # -- capture

    def capture(self):
        record = self.current_record()
        if any(c.level == ERROR for c in self.checks):
            answer = QtWidgets.QMessageBox.question(
                self, "测量值可疑", "位姿检查有错误：\n%s\n\n仍然采集？" % "\n".join(
                    c.text for c in self.checks if c.level == ERROR))
            if answer != QtWidgets.QMessageBox.Yes:
                return
        if not self.window.live.online():
            QtWidgets.QMessageBox.warning(self, "ROS 未连接", "没有连接到 ROS master，无法采集。")
            return
        self.before = {r.name for r in self.window.records}
        self.window.run_tool(capture_command(self.window.config.path, self.window.session, CORNER, record),
                             "墙角采集", self.capture_finished)

    def capture_finished(self, code, output):
        self.window.reload_records()
        if code == 3:
            QtWidgets.QMessageBox.warning(self, "没有点云", "所有相机都没有收到量程内的点云，检查 topic 和相机。")
            return
        if code != 0:
            QtWidgets.QMessageBox.warning(self, "采集失败", "capture_corner 退出码 %d，详见日志。" % code)
            return
        self.inspection.update(parse_inspection(output))
        new = [r.name for r in self.window.records if r.name not in self.before]
        if new and self._lidar_pending is not None:
            self._store_lidar(new[-1], self._lidar_pending)
            self._lidar_pending = None
        self.refresh()
        if new:
            self.select(new[-1])
            failed = [camera for camera, note in self.inspection.get(new[-1], {}).items()
                      if not inspection_ok(self.window.record(new[-1]), note)]
            if failed:
                QtWidgets.QMessageBox.information(
                    self, "检查", "%s 已保存，但 %s 没有同时分出墙 A 和墙 B，见表格“检查”列。\n"
                    "可调整位姿后重采，或删除该位姿。" % (new[-1], "、".join(failed)))

    # -- table

    def refresh(self):
        self._loading = True
        directory = self.window.session.root if self.window.session else None
        if directory != self._lidar_bound:
            self._lidar_bound = directory
            self.load_lidar_form()
            self.edit_lidar_button.blockSignals(True)
            self.edit_lidar_button.setChecked(False)
            self.edit_lidar_button.blockSignals(False)
            self.edit_lidar_button.setText("修改参数")
            self.set_lidar_enabled(False)
        records = [r for r in self.window.records if r.type == CORNER]
        corners = sorted({r.corner for r in records}) or ["corner0"]
        current = self.corner_edit.currentText()
        self.corner_edit.blockSignals(True)
        self.corner_edit.clear()
        self.corner_edit.addItems(corners)
        self.corner_edit.setCurrentText(current or (records[-1].corner if records else "corner0"))
        self.corner_edit.blockSignals(False)
        headers = ["名称", "墙角", "d_a (m)", "d_b (m)", "theta (°)", "启用", "点云", "检查"]
        self.table.clear()
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            theta = record.theta()
            values = [record.name, record.corner, format_value(record.d_a, 4), format_value(record.d_b, 4),
                      format_value(math.degrees(theta), 2) if theta is not None else ""]
            for column, text in enumerate(values):
                item = QtWidgets.QTableWidgetItem(text) if column else readonly_item(text)
                if column == 4 and math.isfinite(record.front):
                    item.setToolTip("由 front %.4f / rear %.4f / baseline %.4f 换算；直接编辑会改为 theta_deg"
                                    % (record.front, record.rear, record.baseline))
                self.table.setItem(row, column, item)
            enable = QtWidgets.QTableWidgetItem()
            enable.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            enable.setCheckState(QtCore.Qt.Checked if record.enable else QtCore.Qt.Unchecked)
            self.table.setItem(row, 5, enable)
            self.table.setItem(row, 6, readonly_item(", ".join(sorted(record.clouds))))
            notes = self.inspection.get(record.name, {})
            if notes:
                ok = all(inspection_ok(record, n) for n in notes.values())
                item = readonly_item("✔" if ok else "⚠")
                item.setForeground(QtGui.QColor("#1e8449" if ok else "#b9770e"))
                item.setToolTip("\n".join("%s: %s" % kv for kv in sorted(notes.items())))
            else:
                item = readonly_item("")
            self.table.setItem(row, 7, item)
        self.table.resizeColumnsToContents()
        self._loading = False

        mount = self.window.current_mount()
        if mount and mount.corner_guidance:
            self.recommend_list.setToolTip(mount.corner_guidance)
        recommended = self.window.recommended_corner_poses()
        matches = matched_recommendations(recommended, self.window.records,
                                          self.window.config.gui.get("recommended_tolerance"))
        self.recommend_list.clear()
        if mount and mount.corner_guidance:
            self.recommend_list.addItem("【%s】%s" % (mount.label, mount.corner_guidance))
            self.recommend_list.item(0).setFlags(QtCore.Qt.NoItemFlags)
        for index, ((d_a, d_b, theta_deg), match) in enumerate(zip(recommended, matches)):
            self.recommend_list.addItem("推荐%d: d_a %.2f, d_b %.2f, theta %.0f°  %s" % (
                index + 1, d_a, d_b, theta_deg, "✔ " + match if match else ""))
        self.progress_label.setText(checks_html(corner_progress(self.window.config, self.window.records)))
        self.form_changed()

    def select(self, name):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).text() == name:
                self.table.selectRow(row)

    def selected_name(self) -> Optional[str]:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return self.table.item(rows[0].row(), 0).text() if rows else None

    def _store_lidar(self, name, result):
        record = self.window.record(name)
        record.source = "lidar"
        record.lidar_rms_a = result.rms_a
        record.lidar_rms_b = result.rms_b
        if result.points is not None and len(result.points):
            np.savetxt(self.window.session.path(name + "_lidar.csv"), result.points, fmt="%.4f",
                       delimiter=",", header="x,y", comments="")
        self.window.session.save_records(self.window.records)

    def table_edited(self, item):
        if self._loading:
            return
        record = self.window.record(self.table.item(item.row(), 0).text())
        column = item.column()
        text = item.text().strip()
        if column == 1:
            record.corner = text or "corner0"
        elif column in (2, 3):
            setattr(record, "d_a" if column == 2 else "d_b", parse_float(text))
            record.source = ""
        elif column == 4:
            record.theta_deg = parse_float(text)
            record.front = record.rear = record.baseline = float("nan")
            record.source = ""
        elif column == 5:
            record.enable = item.checkState() == QtCore.Qt.Checked
        self.window.save_records()

    def delete_selected(self):
        name = self.selected_name()
        if not name:
            return
        if QtWidgets.QMessageBox.question(self, "删除位姿", "删除 %s 及其点云文件？" % name) == \
                QtWidgets.QMessageBox.Yes:
            self.window.delete_pose(name)

    # -- drawing

    def redraw(self):
        if not self.isVisible():
            return
        streams = self.window.live.snapshot()
        live = {name: s.points for name, s in streams.items() if s.points is not None and s.rate() > 0}
        record = self.current_record()
        recommended = self.window.recommended_corner_poses()
        matches = matched_recommendations(recommended, self.window.records,
                                          self.window.config.gui.get("recommended_tolerance"))
        lidar = self._lidar_view
        self.view.draw_scene(self.window.config, self.window.corner_phi(record.corner), record, self.views,
                             [r for r in self.window.records if r.type == CORNER], self.selected_name(),
                             recommended, matches, live, self.window.extrinsics(), lidar)

    def update_live(self, streams):
        self.redraw()

    def status(self):
        records = [r for r in self.window.records if r.type == CORNER and r.enable and r.has_measurements()]
        progress = corner_progress(self.window.config, self.window.records)
        if not records:
            return ""
        return OK if all(c.level == OK for c in progress) else WARN


# ---------------------------------------------------------------- steps 3 and 5


class CalibrationPage(Page):
    """Runs a calibration tool and shows its result file."""

    tool = ""
    result_file = ""
    run_label = ""

    def __init__(self, window):
        super().__init__(window)
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton(self.run_label)
        self.run_button.setMinimumHeight(36)
        self.run_button.clicked.connect(self.run)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        header.addWidget(self.run_button)
        header.addWidget(self.info, 1)
        layout.addLayout(header)
        self.warnings = QtWidgets.QLabel()
        self.warnings.setWordWrap(True)
        layout.addWidget(self.warnings)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.tables: Dict[str, QtWidgets.QTableWidget] = {}

    def table(self, name) -> QtWidgets.QTableWidget:
        if name not in self.tables:
            table = QtWidgets.QTableWidget()
            table.verticalHeader().hide()
            self.tables[name] = table
            self.tabs.addTab(table, name)
        return self.tables[name]

    def arguments(self) -> List[str]:
        return []

    def run(self):
        if self.window.session is None:
            return
        self.window.run_tool(["rosrun", "cloud_calibration", self.tool, self.window.session.directory, "--config",
                              self.window.config.path] + self.arguments(), self.run_label, self.finished)

    def finished(self, code, _output):
        if code != 0:
            QtWidgets.QMessageBox.warning(self, "标定失败", "%s 退出码 %d，详见日志。" % (self.tool, code))
        self.window.results_changed()

    def result(self) -> Optional[dict]:
        return self.window.session.load_result(self.result_file) if self.window.session else None

    def clear_display(self):
        """Drop tables left by a previous session when this one has no result yet."""
        self.warnings.setText("")
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        self.tables.clear()

    def show_warnings(self, warnings):
        if warnings:
            self.warnings.setText(checks_html([Check(WARN, w) for w in warnings]))
        else:
            self.warnings.setText(checks_html([Check(OK, "没有警告")]))

    def changes(self) -> List[str]:
        """Why the result no longer matches the current inputs; empty when it is up to date."""
        return []

    def stale_html(self) -> str:
        changes = self.changes()
        if not changes:
            return ""
        return "<br><b style='color:#b9770e'>结果已过期，建议重新运行：%s</b>" % "；".join(changes)


class CornerCalibrationPage(CalibrationPage):
    title = "墙角标定"
    tool = "calibrate_corner"
    result_file = CORNER_RESULT_FILE
    run_label = "运行墙角标定"

    def refresh(self):
        session = self.window.session
        records = [r for r in self.window.records if r.type == CORNER and r.enable and r.has_measurements()]
        camera = self.window.config.cameras[0].name if self.window.config.cameras else ""
        self.run_button.setEnabled(session is not None and bool(records) and bool(camera)
                                   and not self.window.runner.busy())
        result = self.result()
        if session is None:
            self.clear_display()
            self.info.setText("先选择采集目录")
            return
        if not camera:
            self.clear_display()
            self.info.setText("先在“1 准备”中确认要标定的相机。每次只标定一台。")
            return
        if result is None:
            self.clear_display()
            self.info.setText("%d 个有效墙角位姿。标定 %s 的 x、y、roll、pitch、yaw，z 用初值。" % (len(records), camera))
            return
        self.info.setText("结果: %s%s" % (session.path(self.result_file), self.stale_html()))
        self.show_warnings(result.get("warnings") or [])
        rows = []
        for camera in result["cameras"]:
            rows.append([camera["name"], " ".join("%.4f" % v for v in camera["xyz"]),
                         " ".join("%.3f" % v for v in camera["rpy_deg"]),
                         " ".join("%+.4f" % v for v in camera["delta_xyz"]), "%.3f" % camera["delta_rotation_deg"],
                         " ".join("%.3f" % v for v in camera["rotation_std_deg_base_axes"]),
                         " ".join("%.4f" % v for v in camera["translation_std"])])
        fill_table(self.table("外参"), ["相机", "xyz (m)", "rpy (°)", "相对初值 xyz", "相对初值旋转 (°)",
                                       "1σ 旋转 (°)", "1σ xyz (m)"], rows)
        fill_table(self.table("墙角"), ["墙角", "夹角 (°)", "1σ (°)"],
                   [[name, "%.3f" % c["angle_deg"], "%.3f" % c["std_deg"]]
                    for name, c in (result.get("corners") or {}).items()])
        rows = []
        for pose in result.get("poses") or []:
            rows.append([pose["name"], pose["corner"]] + ["%.4f → %.4f (%+.1f mm)" % (m, a, (a - m) * 1000)
                                                          for m, a in (pose["d_a"], pose["d_b"])]
                        + ["%.2f → %.2f (%+.2f°)" % (pose["theta_deg"][0], pose["theta_deg"][1],
                                                    pose["theta_deg"][1] - pose["theta_deg"][0])])
        fill_table(self.table("位姿调整"), ["位姿", "墙角", "d_a 测量 → 调整", "d_b 测量 → 调整", "theta 测量 → 调整"],
                   rows)
        rows = [[o["pose"], o["camera"], o["wall"], str(o["inliers"]), "%.4f" % o["fit_rms"],
                 "%.4f" % o["residual_rms"], "%+.4f" % o["centroid_offset"], "%.3f" % o["normal_error_deg"],
                 "%+.3f" % o["tilt_in_base_deg"]] for o in result.get("observations") or []]
        fill_table(self.table("墙面观测"), ["位姿", "相机", "墙", "点数", "平面 rms", "残差 rms", "质心偏移 (m)",
                                         "法向误差 (°)", "竖直倾角 (°)"], rows)
        self.tabs.setTabToolTip(2, "调整量明显大于测量精度（几毫米 / 零点几度）的位姿，测量值可能有误")

    def changes(self):
        return corner_result_changes(self.result(), self.window.records)

    def status(self):
        if self.window.session is None or self.result() is None:
            return ""
        return WARN if self.changes() or self.result().get("warnings") else OK


class HeightCalibrationPage(CalibrationPage):
    title = "z 标定"
    tool = "calibrate_height"
    result_file = HEIGHT_RESULT_FILE
    run_label = "运行 z 标定"

    def arguments(self):
        if self.window.session.load_result(CORNER_RESULT_FILE) is None:
            return ["--use-initial"]
        return []

    def refresh(self):
        session = self.window.session
        records = [r for r in self.window.records if r.type == SPHERE and r.enable and r.has_measurements()]
        camera = self.window.config.cameras[0].name if self.window.config.cameras else ""
        self.run_button.setEnabled(session is not None and bool(records) and bool(camera)
                                   and not self.window.runner.busy())
        if session is None:
            self.clear_display()
            self.info.setText("先选择采集目录")
            return
        if not camera:
            self.clear_display()
            self.info.setText("先在“1 准备”中确认要标定的相机。每次只标定一台。")
            return
        source = ("墙角标定结果 " + CORNER_RESULT_FILE) if session.load_result(CORNER_RESULT_FILE) else \
            "配置初值（还没有墙角标定结果）"
        result = self.result()
        if result is None:
            self.clear_display()
            self.info.setText("%d 个有效标定球位姿。标定 %s 的 z，旋转和 x/y 取自%s。" % (len(records), camera, source))
            return
        self.info.setText("旋转和 x/y 取自%s<br>结果: %s%s" % (source, session.path(self.result_file),
                                                          self.stale_html()))
        self.show_warnings(result.get("warnings") or [])
        fill_table(self.table("z"), ["相机", "z (m)", "输入 z (m)", "变化 (mm)", "观测数", "标准差 (mm)", "极差 (mm)"],
                   [[c["name"], "%.4f" % c["xyz"][2], "%.4f" % c["z_input"],
                     "%+.1f" % ((c["xyz"][2] - c["z_input"]) * 1000), str(c["observations"]),
                     "%.2f" % (c["z_std"] * 1000), "%.2f" % ((c["z_range"][1] - c["z_range"][0]) * 1000)]
                    for c in result["cameras"]])
        fill_table(self.table("球观测"), ["位姿", "相机", "点数", "剔除", "rms", "拟合半径", "球心在相机前方 (m)",
                                       "球心在相机左侧 (m)", "仰角 (°)", "z (m)"],
                   [[o["pose"], o["camera"], str(o["inliers"]), str(o["rejected"]), "%.4f" % o["rms"],
                     "%.4f" % o["free_radius"], "%.3f" % o["forward"], "%+.3f" % o["lateral"],
                     "%.1f" % o["elevation_deg"], "%.4f" % o["z"]] for o in result.get("observations") or []])

    def changes(self):
        changes = height_result_changes(self.result(), self.window.records)
        session = self.window.session
        if session.result_time(CORNER_RESULT_FILE) > session.result_time(HEIGHT_RESULT_FILE):
            changes.append("墙角标定结果更新了")
        return changes

    def status(self):
        if self.window.session is None or self.result() is None:
            return ""
        return WARN if self.changes() or self.result().get("warnings") else OK


# ---------------------------------------------------------------- step 4


class SphereCapturePage(Page):
    title = "标定球"

    def __init__(self, window):
        super().__init__(window)
        self.inspection: Dict[str, Dict[str, str]] = {}
        self._loading = False
        self.recommended_positions: List[tuple] = []
        self.view = SphereView()

        form_box = QtWidgets.QGroupBox("手动测量")
        form = QtWidgets.QFormLayout(form_box)
        self.diameter_edit = number_edit("球的直径, 单位: 米")
        self.diameter_edit.setText("%.3f" % (2.0 * window.config.sphere_radius))
        self.diameter_edit.textChanged.connect(self.form_changed)
        self.height_combo = QtWidgets.QComboBox()
        self.height_combo.addItem("球顶离地高度", "top")
        self.height_combo.addItem("球心离地高度", "center")
        self.height_combo.addItem("球底离地高度", "bottom")
        self.height_combo.currentIndexChanged.connect(self.form_changed)
        self.height_edit = number_edit("离地高度, 单位: 米")
        self.height_edit.textChanged.connect(self.form_changed)
        height_row = QtWidgets.QWidget()
        height_layout = QtWidgets.QHBoxLayout(height_row)
        height_layout.setContentsMargins(0, 0, 0, 0)
        height_layout.addWidget(self.height_combo)
        height_layout.addWidget(self.height_edit, 1)
        self.base_height_label = QtWidgets.QLabel("%.3f m" % window.config.base_link_height)
        form.addRow("球的直径", self.diameter_edit)
        form.addRow("高度", height_row)
        form.addRow("base_link 离地", self.base_height_label)
        self.mount_guidance = QtWidgets.QLabel()
        self.mount_guidance.setWordWrap(True)
        self.mount_guidance.setStyleSheet("color:#555")
        form.addRow(self.mount_guidance)
        self.hint_label = QtWidgets.QLabel()
        self.hint_label.setWordWrap(True)
        hint_box = QtWidgets.QGroupBox("摆放区域")
        QtWidgets.QVBoxLayout(hint_box).addWidget(self.hint_label)
        self.capture_button = QtWidgets.QPushButton()
        self.capture_button.setMinimumHeight(36)
        self.capture_button.clicked.connect(self.capture)
        self.progress_label = QtWidgets.QLabel()
        self.progress_label.setWordWrap(True)

        self.table = QtWidgets.QTableWidget()
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.itemChanged.connect(self.table_edited)
        delete_button = QtWidgets.QPushButton("删除所选位姿")
        delete_button.clicked.connect(self.delete_selected)

        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.addWidget(form_box)
        side_layout.addWidget(hint_box)
        side_layout.addWidget(self.capture_button)
        side_layout.addWidget(self.progress_label)
        side_layout.addStretch(1)
        side_scroll = QtWidgets.QScrollArea()
        side_scroll.setWidget(side)
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(380)

        bottom = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(QtWidgets.QLabel("已采集的标定球位姿（球顶高度可直接编辑）"))
        header.addStretch(1)
        header.addWidget(delete_button)
        bottom_layout.addLayout(header)
        bottom_layout.addWidget(self.table)

        zone_note = QtWidgets.QLabel("俯视图和侧视图中蓝色区域为球心的可放区域")
        zone_note.setWordWrap(True)
        view_box = QtWidgets.QWidget()
        view_layout = QtWidgets.QVBoxLayout(view_box)
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.addWidget(zone_note)
        view_layout.addWidget(self.view, 1)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(view_box)
        left.addWidget(bottom)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 2)
        left.setSizes([560, 340])
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        QtWidgets.QHBoxLayout(self).addWidget(splitter)

    def diameter(self) -> float:
        return parse_float(self.diameter_edit.text())

    def radius(self) -> float:
        diameter = self.diameter()
        return diameter / 2.0 if math.isfinite(diameter) and diameter > 0.0 else float("nan")

    def top_height(self) -> float:
        """Sphere top above the floor, converted from the selected height."""
        height = parse_float(self.height_edit.text())
        radius = self.radius()
        if not (math.isfinite(height) and math.isfinite(radius)):
            return float("nan")
        kind = self.height_combo.currentData()
        if kind == "center":
            return height + radius
        if kind == "bottom":
            return height + 2.0 * radius
        return height

    def center_height(self) -> Optional[float]:
        top = self.top_height()
        radius = self.radius()
        if not (math.isfinite(top) and math.isfinite(radius)):
            return None
        return top - radius - self.window.config.base_link_height

    def placement_camera(self, mount):
        """FOV and pose used to recommend a sphere: the confirmed camera, or this mount's initial pose."""
        cameras = self.window.config.cameras
        if cameras:
            camera = cameras[0]
            return camera, self.window.extrinsics().get(camera.name, camera.initial)
        brand = find_camera(self.window.library, mount.camera)
        fov = brand.fov_deg if brand else (100.0, 50.0)
        extrinsic = Extrinsic(mount.xyz, mount.rpy)
        return CameraInfo(mount.name, mount.camera_topic, mount.camera_joint, mount.camera_frame, extrinsic, fov), extrinsic

    def sphere_plan(self, mount, diameter: float):
        if mount is None:
            return None
        camera, extrinsic = self.placement_camera(mount)
        return recommended_sphere_plan(self.window.config, camera, extrinsic, self.window.config.base_link_height, diameter)

    def sphere_mount_text(self, mount, plan) -> str:
        if mount is None:
            return "先在“1 准备”中确认安装位置。"
        if plan is None:
            return "<b>%s</b><br>按当前视场和安装位置，直径 0.2 m 的球没有完整可见的位置。" % mount.label
        return "<b>%s</b><br>推荐球心离地高度 %.2f m（按标定球直径 0.2 m 推荐）" % (mount.label, plan[0])

    def placement_range(self, center, radius, extrinsics):
        limits = []
        for camera in self.window.config.cameras:
            hint = sphere_hint(self.window.config, camera, extrinsics.get(camera.name, camera.initial), center, radius)
            if hint:
                limits.append(hint)
        if not limits:
            return None
        near = max(item[0] for item in limits)
        far = min(item[1] for item in limits)
        if near <= far:
            return near, far
        return limits[0]

    def form_changed(self):
        config = self.window.config
        mount = self.window.current_mount()
        plan = self.sphere_plan(mount, 0.2)
        self.mount_guidance.setText(self.sphere_mount_text(mount, plan))
        center = self.center_height()
        radius = self.radius()
        self.recommended_positions = []
        if center is None:
            self.recommended_positions = list(plan[1]) if plan else []
            self.hint_label.setText(self.placement_hint(self.recommended_positions) or "填写直径和高度后显示")
        else:
            lines = []
            extrinsics = self.window.extrinsics()
            for camera in config.cameras:
                hint = sphere_hint(config, camera, extrinsics.get(camera.name, camera.initial), center, radius)
                if hint:
                    lines.append(Check(OK, "%s: 球心在 base_link 前方 %.2f ~ %.2f m" % (camera.name, *hint)))
                else:
                    lines.append(Check(WARN, "%s: 这个高度下正前方看不到完整的球，调整球的高度" % camera.name))
            distance = self.placement_range(center, radius, extrinsics)
            if distance:
                self.recommended_positions = recommended_sphere_positions(
                    config, config.cameras, extrinsics, center, radius, *distance)
                lines.extend(self.placement_checks(self.recommended_positions))
            self.hint_label.setText(checks_html(lines))
        self.update_capture_button()
        self.redraw()

    def placement_checks(self, positions) -> List[Check]:
        checks = []
        for index, (forward, lateral) in enumerate(positions, 1):
            if abs(lateral) < 0.005:
                side = "左右居中"
            elif lateral > 0:
                side = "向左 %.2f m" % lateral
            else:
                side = "向右 %.2f m" % abs(lateral)
            checks.append(Check(OK, "推荐 %d：前方 %.2f m，%s" % (index, forward, side)))
        return checks

    def placement_hint(self, positions) -> str:
        return checks_html(self.placement_checks(positions))

    def update_capture_button(self):
        ready = (self.window.config.cameras and self.window.session is not None and math.isfinite(self.top_height())
                 and not self.window.runner.busy())
        self.capture_button.setEnabled(bool(ready))
        if self.window.session is None:
            self.capture_button.setText("先在“1 准备”中选择采集目录")
        elif not self.window.config.cameras:
            self.capture_button.setText("先在“1 准备”中确认要标定的相机")
        elif self.window.runner.busy():
            self.capture_button.setText("正在运行…")
        else:
            self.capture_button.setText("采集此位姿（%s，机器人与球静止）" % self.window.config.cameras[0].name)

    def extrinsics_path(self) -> Optional[str]:
        if self.window.extrinsics_source() == "initial":
            return None
        return self.window.calibrated_result_path()

    def capture(self):
        if not self.window.live.online():
            QtWidgets.QMessageBox.warning(self, "ROS 未连接", "没有连接到 ROS master，无法采集。")
            return
        record = PoseRecord(name="", type=SPHERE, sphere_top_height=self.top_height())
        self.before = {r.name for r in self.window.records}
        args = capture_command(self.window.config.path, self.window.session, SPHERE, record, self.extrinsics_path())
        self.window.run_tool(args, "标定球采集", self.capture_finished)

    def capture_finished(self, code, output):
        self.window.reload_records()
        if code == 3:
            QtWidgets.QMessageBox.warning(self, "没有点云", "所有相机都没有收到量程内的点云，检查 topic 和相机。")
            return
        if code != 0:
            QtWidgets.QMessageBox.warning(self, "采集失败", "capture_corner 退出码 %d，详见日志。" % code)
            return
        self.inspection.update(parse_inspection(output))
        self.refresh()

    def result_observations(self) -> Dict[tuple, dict]:
        """Sphere fits of height_result.yaml for poses whose top height has not changed since."""
        session = self.window.session
        result = session.load_result(HEIGHT_RESULT_FILE) if session else None
        if not result:
            return {}
        used = {p["name"]: p["sphere_top_height"] for p in result.get("poses") or []}
        heights = {r.name: r.sphere_top_height for r in self.window.records if r.type == SPHERE}
        return {(o["pose"], o["camera"]): o for o in result.get("observations") or []
                if o["pose"] in heights and ("poses" not in result or
                                             abs(used.get(o["pose"], math.nan) - heights[o["pose"]]) < 1e-5)}

    def observation_counts(self) -> Dict[str, int]:
        counts = {camera.name: 0 for camera in self.window.config.cameras}
        fitted = self.result_observations()
        for record in self.window.records:
            if record.type != SPHERE or not record.enable:
                continue
            notes = self.inspection.get(record.name, {})
            for camera in counts:
                if (camera in notes and inspection_ok(record, notes[camera])) or (record.name, camera) in fitted:
                    counts[camera] += 1
        return counts

    def refresh(self):
        self._loading = True
        self.base_height_label.setText("%.3f m" % self.window.config.base_link_height)
        records = [r for r in self.window.records if r.type == SPHERE]
        if records and not self.height_edit.text():
            self.height_combo.setCurrentIndex(0)
            self.height_edit.setText(format_value(records[-1].sphere_top_height, 4))
        cameras = [c.name for c in self.window.config.cameras]
        headers = ["名称", "球顶高度 (m)", "启用"] + ["%s 检查" % name for name in cameras]
        self.table.clear()
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(records))
        fitted = self.result_observations()
        for row, record in enumerate(records):
            self.table.setItem(row, 0, readonly_item(record.name))
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(format_value(record.sphere_top_height, 4)))
            enable = QtWidgets.QTableWidgetItem()
            enable.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            enable.setCheckState(QtCore.Qt.Checked if record.enable else QtCore.Qt.Unchecked)
            self.table.setItem(row, 2, enable)
            notes = self.inspection.get(record.name, {})
            for column, camera in enumerate(cameras):
                note = notes.get(camera)
                if camera not in record.clouds:
                    item = readonly_item("无点云")
                elif note is None and (record.name, camera) in fitted:
                    item = readonly_item("✔ z %.4f（z 标定）" % fitted[(record.name, camera)]["z"])
                    item.setForeground(QtGui.QColor("#1e8449"))
                elif note is None:
                    item = readonly_item("已保存，运行 z 标定后显示")
                else:
                    ok = inspection_ok(record, note)
                    match = re.search(r"z (-?\d+\.\d+)", note)
                    item = readonly_item(("✔ z %s" % match.group(1)) if ok and match else ("✔" if ok else "✘ 未找到球"))
                    item.setForeground(QtGui.QColor("#1e8449" if ok else "#c0392b"))
                    item.setToolTip(note)
                self.table.setItem(row, 3 + column, item)
        self.table.resizeColumnsToContents()
        self._loading = False
        minimum = self.window.config.gui.get("sphere_check", {}).get("min_observations", 3)
        counts = self.observation_counts()
        checks = [Check(OK if count >= minimum else WARN, "%s: %d 次看到球 / 需要 %d" % (name, count, minimum))
                  for name, count in counts.items()]
        self.progress_label.setText(checks_html(checks))
        self.form_changed()

    def table_edited(self, item):
        if self._loading:
            return
        record = self.window.record(self.table.item(item.row(), 0).text())
        if item.column() == 1:
            record.sphere_top_height = parse_float(item.text())
        elif item.column() == 2:
            record.enable = item.checkState() == QtCore.Qt.Checked
        self.window.save_records()

    def delete_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        name = self.table.item(rows[0].row(), 0).text()
        if QtWidgets.QMessageBox.question(self, "删除位姿", "删除 %s 及其点云文件？" % name) == \
                QtWidgets.QMessageBox.Yes:
            self.window.delete_pose(name)

    def redraw(self):
        if not self.isVisible():
            return
        streams = self.window.live.snapshot()
        live = {name: s.points for name, s in streams.items() if s.points is not None and s.rate() > 0}
        extrinsics = self.window.extrinsics()
        centers = []
        for (_pose, camera), observation in self.result_observations().items():
            if camera in extrinsics:
                centers.append(extrinsics[camera].xyz[:2] + [observation["forward"], observation["lateral"]])
        self.view.draw_scene(self.window.config, extrinsics, self.center_height(), live, centers,
                             None if not math.isfinite(self.radius()) else self.radius(),
                             self.recommended_positions)

    def update_live(self, streams):
        self.redraw()

    def status(self):
        records = [r for r in self.window.records if r.type == SPHERE and r.enable and r.has_measurements()]
        if not records:
            return ""
        minimum = self.window.config.gui.get("sphere_check", {}).get("min_observations", 3)
        return OK if all(c >= minimum for c in self.observation_counts().values()) else WARN


# ---------------------------------------------------------------- ground capture


class GroundCapturePage(Page):
    """Floor clouds. No manual measurement: the floor itself is the constraint."""

    title = "地面"

    def __init__(self, window):
        super().__init__(window)
        self._loading = False
        layout = QtWidgets.QVBoxLayout(self)
        self.guidance = QtWidgets.QLabel()
        self.guidance.setWordWrap(True)
        self.guidance.setStyleSheet("color:#555")
        layout.addWidget(self.guidance)
        header = QtWidgets.QHBoxLayout()
        self.capture_button = QtWidgets.QPushButton("采集地面")
        self.capture_button.setMinimumHeight(36)
        self.capture_button.clicked.connect(self.capture)
        header.addWidget(self.capture_button)
        header.addWidget(QtWidgets.QLabel("已采集的地面（勾选启用，参与标定）"))
        header.addStretch(1)
        delete_button = QtWidgets.QPushButton("删除选中")
        delete_button.clicked.connect(self.delete_selected)
        header.addWidget(delete_button)
        layout.addLayout(header)
        self.table = QtWidgets.QTableWidget()
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.itemChanged.connect(self.table_edited)
        layout.addWidget(self.table, 1)
        self.progress_label = QtWidgets.QLabel()
        self.progress_label.setWordWrap(True)
        layout.addWidget(self.progress_label)

    def refresh(self):
        mount = self.window.current_mount()
        self.guidance.setText(mount.ground_guidance if mount and mount.ground_guidance else
                              "画面里要有大片地面。机器人静止，换几个位置采集，至少 3 次。")
        self.capture_button.setEnabled(self.window.session is not None and bool(self.window.config.cameras)
                                       and not self.window.runner.busy())
        records = [r for r in self.window.records if r.type == GROUND]
        self._loading = True
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["名称", "启用", "点云"])
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            self.table.setItem(row, 0, readonly_item(record.name))
            enabled = QtWidgets.QTableWidgetItem()
            enabled.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            enabled.setCheckState(QtCore.Qt.Checked if record.enable else QtCore.Qt.Unchecked)
            self.table.setItem(row, 1, enabled)
            clouds = "、".join(sorted(record.clouds)) if record.clouds else "无点云"
            self.table.setItem(row, 2, readonly_item(clouds))
        self.table.resizeColumnsToContents()
        self._loading = False
        minimum = self.window.config.gui.get("ground_check", {}).get("min_observations", 3)
        count = sum(1 for record in records if record.enable and record.has_measurements())
        level = OK if count >= minimum else WARN
        self.progress_label.setText(checks_html([Check(level, "地面采集 %d 次 / 需要 %d" % (count, minimum))]))

    def table_edited(self, item):
        if self._loading or item.column() != 1:
            return
        record = self.window.record(self.table.item(item.row(), 0).text())
        record.enable = item.checkState() == QtCore.Qt.Checked
        self.window.save_records()
        self.refresh()

    def delete_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        name = self.table.item(rows[0].row(), 0).text()
        if QtWidgets.QMessageBox.question(self, "删除位姿", "删除 %s 及其点云文件？" % name) != \
                QtWidgets.QMessageBox.Yes:
            return
        self.window.delete_pose(name)

    def capture(self):
        if not self.window.live.online():
            QtWidgets.QMessageBox.warning(self, "ROS 未连接", "没有连接到 ROS master，无法采集。")
            return
        record = PoseRecord(name="", type=GROUND)
        args = capture_command(self.window.config.path, self.window.session, GROUND, record)
        self.window.run_tool(args, "地面采集", self.capture_finished)

    def capture_finished(self, code, _output):
        self.window.reload_records()
        if code == 3:
            QtWidgets.QMessageBox.warning(self, "没有点云", "所有相机都没有收到量程内的点云，检查 topic 和相机。")
            return
        if code != 0:
            QtWidgets.QMessageBox.warning(self, "采集失败", "capture_corner 退出码 %d，详见日志。" % code)
            return
        self.refresh()

    def update_live(self, streams):
        pass

    def status(self):
        records = [r for r in self.window.records if r.type == GROUND and r.enable and r.has_measurements()]
        if not records:
            return ""
        minimum = self.window.config.gui.get("ground_check", {}).get("min_observations", 3)
        return OK if len(records) >= minimum else WARN


# ---------------------------------------------------------------- step 6


class CapturePage(Page):
    """Step 2: mount-specific data collection (corner and/or sphere)."""

    title = "2 数据采集"

    def __init__(self, window):
        super().__init__(window)
        layout = QtWidgets.QVBoxLayout(self)
        self.banner = QtWidgets.QLabel()
        self.banner.setWordWrap(True)
        layout.addWidget(self.banner)
        self.tabs = QtWidgets.QTabWidget()
        self.corner = CornerCapturePage(window)
        self.sphere = SphereCapturePage(window)
        self.ground = GroundCapturePage(window)
        self.tabs.addTab(self.corner, "墙角")
        self.tabs.addTab(self.sphere, "标定球")
        self.tabs.addTab(self.ground, "地面")
        layout.addWidget(self.tabs, 1)

    def refresh(self):
        mount = self.window.current_mount()
        if mount is None:
            self.banner.setText("先在“1 准备”中确认相机和安装位置。采集方式由 mount 决定。")
            modes = [CORNER, SPHERE]
        else:
            modes = mount.modes or [CORNER, SPHERE] # default to corner and sphere
            self.banner.setText("<b>%s</b>：本 mount 采集 %s。" % (
                mount.label, " + ".join(capture_phrase(mode, modes) for mode in modes)))
        for index, mode in enumerate((CORNER, SPHERE, GROUND)):
            self.tabs.setTabEnabled(index, mode in modes)
        if not self.tabs.isTabEnabled(self.tabs.currentIndex()):
            for index, mode in enumerate((CORNER, SPHERE, GROUND)):
                if mode in modes:
                    self.tabs.setCurrentIndex(index)
                    break
        self.corner.refresh()
        self.sphere.refresh()
        self.ground.refresh()

    def update_live(self, streams):
        page = self.tabs.currentWidget()
        if page is not None:
            page.update_live(streams)

    def status(self):
        mount = self.window.current_mount()
        modes = mount.modes if mount else [CORNER, SPHERE]
        statuses = []
        if CORNER in modes:
            statuses.append(self.corner.status())
        if SPHERE in modes:
            statuses.append(self.sphere.status())
        if GROUND in modes:
            statuses.append(self.ground.status())
        if not statuses or any(status == "" for status in statuses):
            return "" if not any(statuses) else WARN
        return OK if all(status == OK for status in statuses) else WARN


class GroundCalibrationPage(CalibrationPage):
    title = "地面标定"
    tool = "calibrate_ground"
    result_file = GROUND_RESULT_FILE
    run_label = "运行地面标定"

    def arguments(self):
        if self.window.session.load_result(CORNER_RESULT_FILE) is None:
            return ["--use-initial"]
        return []

    def refresh(self):
        session = self.window.session
        records = [r for r in self.window.records if r.type == GROUND and r.enable and r.has_measurements()]
        camera = self.window.config.cameras[0].name if self.window.config.cameras else ""
        self.run_button.setEnabled(session is not None and bool(records) and bool(camera)
                                   and not self.window.runner.busy())
        if session is None:
            self.clear_display()
            self.info.setText("先选择采集目录")
            return
        if not camera:
            self.clear_display()
            self.info.setText("先在“1 准备”中确认要标定的相机。每次只标定一台。")
            return
        source = ("墙角标定结果 " + CORNER_RESULT_FILE) if session.load_result(CORNER_RESULT_FILE) else \
            "配置初值（还没有墙角标定结果）"
        result = self.result()
        if result is None:
            self.clear_display()
            self.info.setText("%d 个地面位姿。用地面标定 %s 的 roll、pitch 和 z，x、y、yaw 取自%s。"
                              % (len(records), camera, source))
            return
        self.info.setText("结果: %s%s" % (session.path(self.result_file), self.stale_html()))
        self.show_warnings(result.get("warnings") or [])
        rows = []
        for item in result.get("cameras") or []:
            rows.append([item["name"], "%.4f" % item["rpy"][0], "%.4f" % item["rpy"][1], "%.4f" % item["xyz"][2],
                         "%d" % item.get("observations", 0), "%.4f" % item.get("distance_std", 0.0)])
        fill_table(self.table("外参"), ["相机", "roll (rad)", "pitch (rad)", "z (m)", "观测数", "距离标准差 (m)"], rows)
        rows = []
        for obs in result.get("observations") or []:
            rows.append([obs["pose"], obs["camera"], "%d" % obs["inliers"], "%.4f" % obs["rms"],
                         "%.4f" % obs["distance"], "%.4f" % obs["z"], "%.2f" % obs["normal_error_deg"]])
        fill_table(self.table("地面观测"), ["位姿", "相机", "内点", "rms (m)", "距离 (m)", "z (m)", "法向差 (°)"], rows)

    def changes(self):
        result = self.result()
        if not result:
            return []
        used = {pose["name"] for pose in result.get("poses") or []}
        current = {r.name for r in self.window.records if r.type == GROUND and r.enable and r.has_measurements()}
        changes = ["新增 " + name for name in sorted(current - used)]
        changes += ["移除或停用 " + name for name in sorted(used - current)]
        if self.window.session and self.window.session.result_time(CORNER_RESULT_FILE) > \
                self.window.session.result_time(GROUND_RESULT_FILE):
            changes.append("墙角标定结果更新了")
        return changes

    def status(self):
        if self.window.session is None or self.result() is None:
            return ""
        return WARN if self.changes() or self.result().get("warnings") else OK


class CalibratePage(Page):
    """Step 3: corner, then sphere z or the floor, according to the mount."""

    title = "3 外参标定"

    def __init__(self, window):
        super().__init__(window)
        layout = QtWidgets.QVBoxLayout(self)
        self.banner = QtWidgets.QLabel()
        self.banner.setWordWrap(True)
        layout.addWidget(self.banner)
        self.tabs = QtWidgets.QTabWidget()
        self.corner = CornerCalibrationPage(window)
        self.height = HeightCalibrationPage(window)
        self.ground = GroundCalibrationPage(window)
        self.tabs.addTab(self.corner, "墙角 → x y roll pitch yaw")
        self.tabs.addTab(self.height, "标定球 → z")
        self.tabs.addTab(self.ground, "地面 → roll pitch z")
        layout.addWidget(self.tabs, 1)

    def refresh(self):
        mount = self.window.current_mount()
        modes = mount.modes if mount else [CORNER, SPHERE]
        if CORNER in modes and GROUND in modes:
            banner = "先跑墙角标定，再跑地面标定。地面更新 roll、pitch 和 z，墙角的 x、y、yaw 保留。"
        elif CORNER in modes and SPHERE in modes:
            banner = "先跑墙角标定，再跑 z 标定。"
        elif CORNER in modes:
            banner = "只跑墙角标定。"
        elif SPHERE in modes:
            banner = "只跑 z 标定。"
        else:
            banner = "只跑地面标定。"
        self.banner.setText(banner)
        self.tabs.setTabText(0, "墙角 → x y yaw" if GROUND in modes else "墙角 → x y roll pitch yaw")
        for index, mode in enumerate((CORNER, SPHERE, GROUND)):
            self.tabs.setTabEnabled(index, mode in modes)
        if not self.tabs.isTabEnabled(self.tabs.currentIndex()):
            for index, mode in enumerate((CORNER, SPHERE, GROUND)):
                if mode in modes:
                    self.tabs.setCurrentIndex(index)
                    break
        self.corner.refresh()
        self.height.refresh()
        self.ground.refresh()

    def update_live(self, streams):
        pass

    def status(self):
        mount = self.window.current_mount()
        modes = mount.modes if mount else [CORNER, SPHERE]
        statuses = []
        if CORNER in modes:
            statuses.append(self.corner.status())
        if SPHERE in modes:
            statuses.append(self.height.status())
        if GROUND in modes:
            statuses.append(self.ground.status())
        if not statuses or any(status == "" for status in statuses):
            return "" if not any(statuses) else WARN
        return OK if all(status == OK for status in statuses) else WARN


class ResultPage(Page):
    title = "4 结果"

    def __init__(self, window):
        super().__init__(window)
        layout = QtWidgets.QVBoxLayout(self)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.table = QtWidgets.QTableWidget()
        self.table.verticalHeader().hide()
        self.table.setMaximumHeight(220)
        layout.addWidget(self.table)
        layout.addWidget(QtWidgets.QLabel("URDF"))
        self.urdf = QtWidgets.QPlainTextEdit()
        self.urdf.setReadOnly(True)
        self.urdf.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        layout.addWidget(self.urdf, 1)
        buttons = QtWidgets.QHBoxLayout()
        copy_button = QtWidgets.QPushButton("复制 URDF")
        copy_button.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.urdf.toPlainText()))
        save_button = QtWidgets.QPushButton("另存为…")
        save_button.clicked.connect(self.save)
        buttons.addStretch(1)
        buttons.addWidget(copy_button)
        buttons.addWidget(save_button)
        layout.addLayout(buttons)

    def refresh(self):
        session = self.window.session
        self.urdf.setPlainText("")
        self.table.setRowCount(0)
        if session is None:
            self.info.setText("先选择采集目录")
            return
        entries = session.camera_entries()
        if not entries:
            self.info.setText("还没有加入相机")
            return
        present, absent = self.window.calibration_coverage()
        rows = []
        calibrated, pending = [], []
        for entry in entries:
            name = str(entry["camera"])
            labels = camera_method_labels(session, name)
            pose = camera_calibrated_extrinsics(session, self.window.gui_path, name).get(name)
            config = load_camera_session_config(session, self.window.gui_path, name)
            info = next((item for item in config.cameras if item.name == name), None) if config else None
            if pose is None or info is None:
                pending.append(name)
                rows.append([name, "—", "—", "—", "—", "未配置"])
                continue
            initial = info.initial
            if labels:
                calibrated.append(name)
                status = "、".join(labels)
            else:
                pending.append(name)
                status = "初值"
            rows.append([name, " ".join("%.4f" % value for value in pose.xyz),
                         " ".join("%.5f" % value for value in pose.rpy),
                         " ".join("%+.1f" % ((a - b) * 1000) for a, b in zip(pose.xyz, initial.xyz)),
                         " ".join("%+.2f" % math.degrees(a - b) for a, b in zip(pose.rpy, initial.rpy)),
                         status])
        fill_table(self.table, ["相机", "xyz (m)", "rpy (rad)", "相对初值 xyz (mm)", "相对初值 rpy (°)", "来源"],
                   rows)
        document = write_robot_result(session, self.window.gui_path, self.window.config.base_frame)
        urdf = document.get("urdf") or ""
        if not urdf:
            for _mode, filename, _label in reversed(CALIBRATION_METHODS):
                loaded = session.load_result(filename) or {}
                if loaded.get("urdf"):
                    urdf = loaded["urdf"]
                    break
        self.urdf.setPlainText(urdf)
        notes = []
        if len(entries) > 1:
            notes.append("工程内 %d 台相机，当前 %s。" % (len(entries), session.current or "—"))
        if not calibrated:
            notes.append("还没有标定结果")
        elif absent and present:
            notes.append("当前相机已有%s，还缺%s。未做的部分仍用配置初值。" % ("、".join(present), "、".join(absent)))
        elif present == ["墙角", "z"]:
            notes.append("当前相机：x、y、roll、pitch、yaw 来自墙角标定，z 来自标定球。")
        elif present == ["墙角", "地面"]:
            notes.append("当前相机：x、y、yaw 来自墙角标定，roll、pitch、z 来自地面。")
        elif present:
            notes.append("当前相机标定结果来自%s。" % "、".join(present))
        if pending and calibrated:
            notes.append("未标定：%s。" % "、".join(pending))
        self.info.setText(" ".join(notes))

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存 URDF 片段", "", "XML (*.xml *.urdf *.xacro);;所有文件 (*)")
        if path:
            with open(path, "w") as stream:
                stream.write(self.urdf.toPlainText())

    def status(self):
        if self.window.session is None:
            return ""
        present, absent = self.window.calibration_coverage()
        if not present:
            return ""
        return WARN if absent else OK


# ---------------------------------------------------------------- main window


class MainWindow(QtWidgets.QMainWindow):
    SOURCES = [("auto", "自动"), ("initial", "配置初值"), ("calibrated", "标定结果")]

    def __init__(self, config: CalibrationConfig, directory: Optional[str]):
        super().__init__()
        # 配置文件路径
        self.template_path = config.path
        self.gui_path = config.gui_path

        # 相机库，用于加载相机参数
        self.library = load_camera_library(config.gui)
        self.mounts = load_mounts(config.gui, config.robot_shape)
        self.config = config
        self.config.cameras = []

        # 会话对象，用于管理采集和标定结果
        self.session: Optional[Session] = None
        self.records: List[PoseRecord] = []

        # 窗口标题，大小
        self.setWindowTitle("深度相机外参标定")
        self.resize(1500, 950)
        # 去掉 GroupBox 标题下的边框，标题留在内容上方
        self.setStyleSheet(
            "QGroupBox { border: none; margin-top: 1.1em; padding: 0px; font-weight: bold; }"
            "QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0px; }"
            "QGroupBox * { font-weight: normal; }")

        # 日志框
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.log.setMaximumBlockCount(5000)

        # 工具运行器，用于运行标定和采集工具
        self.runner = ToolRunner(self.log)
        # 工具运行器的状态改变时，刷新页面
        self.runner.busy_changed.connect(lambda _busy: self.refresh_pages())
        self.callback = None
        # 把“工具进程结束”接到主窗口的处理函数上; 标定或者采集进程结束后进入_tool_finished函数
        # 进入_tool_finished函数的方法：finished是自定义信号, emit 这个信号，就调用括号里的函数
        # 连接只建一次，一直留到窗口关掉。每次采集换的是 self.callback 里的函数
        # QProcess 也有一个名叫 finished 的信号，接的是 ToolRunner._finished，和这一句不是同一个
        self.runner.finished.connect(self._tool_finished)

        live_config = config.gui.get("live_view", {})
        # 实时点云
        self.live = LiveClouds({}, int(live_config.get("max_points", 4000)))
        
        # 顶部工具栏，"main"是工具栏的名称，右键工具栏可以看到这个名称
        toolbar = self.addToolBar("main")
        toolbar.setMovable(False)

        # 外参来源相关控件
        toolbar.addWidget(QtWidgets.QLabel(" 实时点云 / 预测使用的外参: "))
        # 外参来源选择下拉框
        self.source_combo = QtWidgets.QComboBox()
        for key, label in self.SOURCES:
            self.source_combo.addItem(label, key)
        self.source_combo.currentIndexChanged.connect(lambda _i: self.refresh_pages())
        toolbar.addWidget(self.source_combo)
        self.source_label = QtWidgets.QLabel()
        toolbar.addWidget(self.source_label)

        toolbar.addWidget(QtWidgets.QLabel(" 当前相机: "))
        self.camera_combo = QtWidgets.QComboBox()
        self.camera_combo.setMinimumWidth(140)
        self.camera_combo.currentIndexChanged.connect(self._camera_combo_changed)
        toolbar.addWidget(self.camera_combo)
        self._filling_camera_combo = False

        # 添加一个spacer，用于将工具栏的按钮和ROS标签分开
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        toolbar.addWidget(spacer)

        self.ros_label = QtWidgets.QLabel()
        toolbar.addWidget(self.ros_label)

        self.steps = QtWidgets.QListWidget()
        self.steps.setMaximumWidth(170)
        self.steps.setFont(QtGui.QFont(self.font().family(), 11))

        # 一叠页面，同一时刻只显示一张。和左侧QListWidget配合，步骤点到第几行，这里就翻到第几页
        self.stack = QtWidgets.QStackedWidget()
        self.pages: List[Page] = [PreparePage(self), CapturePage(self), CalibratePage(self), ResultPage(self)]
        for page in self.pages:
            self.steps.addItem(page.title)
            self.stack.addWidget(page)
        self.steps.currentRowChanged.connect(self.show_page)
        
        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        # 左侧步骤，右侧页面(左右关系由加入顺序决定)
        layout.addWidget(self.steps)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        dock = QtWidgets.QDockWidget("日志", self)
        dock.setWidget(self.log)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [160], QtCore.Qt.Vertical)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 * float(live_config.get("refresh_period", 0.5))))
        self.ticks = 0
        if directory:
            self.set_session(directory)
        self.steps.setCurrentRow(0)
        self.refresh_pages()

    # -- session

    def new_session(self):
        root = os.path.expanduser("~/calib")
        default = os.path.join(root, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        directory, ok = QtWidgets.QInputDialog.getText(self, "新建采集目录", "目录:", text=default)
        if ok and directory:
            os.makedirs(os.path.expanduser(directory), exist_ok=True)
            self.set_session(directory)

    def open_session(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, "打开采集目录", os.path.expanduser("~/calib"))
        if directory:
            self.set_session(directory)

    def clear_session(self):
        self.session = None
        self.records = []
        self.activate_session_camera()
        self.refresh_pages()

    def manage_sessions(self):
        """Rename or delete capture directories under ~/calib."""
        if self.runner.busy():
            QtWidgets.QMessageBox.information(self, "正在运行", "标定或采集还在进行，完成后再管理工程目录。")
            return
        root = os.path.abspath(os.path.expanduser("~/calib"))
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("管理工程目录")
        dialog.resize(520, 380)
        listing = QtWidgets.QListWidget()
        listing.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        hint = QtWidgets.QLabel(root)
        hint.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        hint.setWordWrap(True)

        def fill():
            listing.clear()
            if not os.path.isdir(root):
                return
            names = sorted(name for name in os.listdir(root)
                           if os.path.isdir(os.path.join(root, name)) and not name.startswith("."))
            current = os.path.abspath(self.session.root) if self.session else ""
            for name in names:
                path = os.path.join(root, name)
                text = name + ("（当前）" if os.path.abspath(path) == current else "")
                item = QtWidgets.QListWidgetItem(text)
                item.setData(QtCore.Qt.UserRole, path)
                listing.addItem(item)
            if listing.count():
                listing.setCurrentRow(0)

        def selected_path():
            item = listing.currentItem()
            return item.data(QtCore.Qt.UserRole) if item else ""

        def rename():
            path = selected_path()
            if not path:
                return
            name, ok = QtWidgets.QInputDialog.getText(dialog, "重命名工程目录", "新名称:", text=os.path.basename(path))
            if not ok:
                return
            name = name.strip()
            if not name or name in (".", "..") or os.sep in name or (os.altsep and os.altsep in name):
                QtWidgets.QMessageBox.warning(dialog, "无法重命名", "名称不能为空，也不能包含路径分隔符。")
                return
            destination = os.path.join(root, name)
            if os.path.abspath(destination) == os.path.abspath(path):
                return
            if os.path.exists(destination):
                QtWidgets.QMessageBox.warning(dialog, "无法重命名", "已有同名目录。")
                return
            try:
                os.rename(path, destination)
            except OSError as error:
                QtWidgets.QMessageBox.warning(dialog, "无法重命名", str(error))
                return
            if self.session and os.path.abspath(self.session.root) == os.path.abspath(path):
                self.session.directory = os.path.abspath(destination)
                self.activate_session_camera()
                self.log.appendPlainText("工程目录: " + self.session.root)
                self.refresh_pages()
            fill()

        def delete():
            path = selected_path()
            if not path:
                return
            answer = QtWidgets.QMessageBox.question(
                dialog, "删除工程目录",
                "删除 %s ？\n其中的测量、点云和标定结果都会去掉。" % os.path.basename(path))
            if answer != QtWidgets.QMessageBox.Yes:
                return
            try:
                shutil.rmtree(path)
            except OSError as error:
                QtWidgets.QMessageBox.warning(dialog, "无法删除", str(error))
                return
            self.log.appendPlainText("已删除采集目录: " + path)
            if self.session and os.path.abspath(self.session.root) == os.path.abspath(path):
                self.clear_session()
            fill()

        rename_button = QtWidgets.QPushButton("重命名")
        delete_button = QtWidgets.QPushButton("删除")
        close_button = QtWidgets.QPushButton("关闭")
        rename_button.clicked.connect(rename)
        delete_button.clicked.connect(delete)
        close_button.clicked.connect(dialog.accept)
        listing.itemDoubleClicked.connect(lambda _item: rename())
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(rename_button)
        buttons.addWidget(delete_button)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(hint)
        layout.addWidget(listing, 1)
        layout.addLayout(buttons)
        fill()
        dialog.exec_()

    def set_session(self, directory):
        self.session = Session(directory)
        os.makedirs(self.session.root, exist_ok=True)
        self.log.appendPlainText("工程目录: " + self.session.root)
        self.activate_session_camera()
        self.reload_records()

    def activate_session_camera(self):
        """Uses the current camera's one-camera config when the prepare step has confirmed a choice."""
        setup = self.session.load_setup() if self.session else None
        path = self.session.camera_config_path() if self.session else ""
        if setup and os.path.exists(path):
            self.config = CalibrationConfig(path, self.gui_path, {setup["camera"]: tuple(setup["fov_deg"])})
            robot = setup.get("robot") or {}
            if robot.get("shape"):
                self.config.set_robot(robot["shape"], robot["size"])
            camera = self.config.cameras[0]
            self.live.set_topics({camera.name: camera.topic})
            self.setWindowTitle("深度相机外参标定 — %s" % camera.name)
            return
        self.config = CalibrationConfig(self.template_path, self.gui_path)
        self.config.cameras = []
        self.live.set_topics({})
        self.setWindowTitle("深度相机外参标定")

    def fill_camera_combo(self):
        self._filling_camera_combo = True
        previous = self.camera_combo.currentData()
        self.camera_combo.clear()
        names = self.session.camera_names() if self.session else []
        for name in names:
            self.camera_combo.addItem(name, name)
        current = self.session.current if self.session else ""
        index = self.camera_combo.findData(current or previous)
        if index >= 0:
            self.camera_combo.setCurrentIndex(index)
        self.camera_combo.setEnabled(len(names) > 1)
        self._filling_camera_combo = False

    def _camera_combo_changed(self, _index):
        if self._filling_camera_combo:
            return
        name = self.camera_combo.currentData()
        if not name or self.session is None or name == self.session.current:
            return
        if self.runner.busy():
            QtWidgets.QMessageBox.information(self, "正在运行", "标定或采集还在进行，完成后再切换相机。")
            self.fill_camera_combo()
            return
        self.session.set_current(name)
        self.activate_session_camera()
        self.reload_records()

    def confirm_camera(self, camera, mount, shape, size, params=None):
        if self.session is None:
            return
        if self.runner.busy():
            QtWidgets.QMessageBox.information(self, "正在运行", "标定或采集还在进行，完成后再切换相机。")
            return
        self.session.save_setup(camera, mount, shape, size)
        destination = self.session.camera_config_path()
        write_camera_config(self.template_path, destination, camera, mount, params)
        self.activate_session_camera()
        self.log.appendPlainText("本次标定 %s（%s / %s），配置 %s"
                                 % (mount.camera_name, camera.name, mount.label, destination))
        self.reload_records()

    def reload_records(self):
        try:
            self.records = self.session.load_records() if self.session else []
        except Exception as error:
            QtWidgets.QMessageBox.critical(self, "读取失败", "measurements.yaml 无法读取：%s" % error)
            self.records = []
        self.refresh_pages()

    def save_records(self):
        self.session.save_records(self.records)
        self.refresh_pages()

    def delete_pose(self, name):
        self.records = self.session.delete_pose(self.records, name)
        self.refresh_pages()

    def record(self, name) -> PoseRecord:
        return next(r for r in self.records if r.name == name)

    def results_changed(self):
        self.refresh_pages()

    # -- extrinsics

    def extrinsics_source(self) -> str:
        """initial, or calibrated. auto uses calibrated once any recommended method has a result."""
        key = self.source_combo.currentData()
        if key == "initial":
            return "initial"
        present, _absent = self.calibration_coverage()
        return "calibrated" if present else "initial"

    def calibration_coverage(self):
        """Labels of recommended methods that have a result, and those still missing."""
        mount = self.current_mount()
        modes = list(mount.modes) if mount and mount.modes else [CORNER, SPHERE]
        present, absent = [], []
        for mode, filename, label in CALIBRATION_METHODS:
            if mode not in modes:
                continue
            if self.session and self.session.result_time(filename):
                present.append(label)
            else:
                absent.append(label)
        return present, absent

    def calibrated_result_path(self) -> Optional[str]:
        """One result file for tools that take a path. Prefer the method listed last, which carries z today."""
        if self.session is None:
            return None
        for _mode, filename, _label in reversed(CALIBRATION_METHODS):
            path = self.session.path(filename)
            if os.path.exists(path):
                return path
        return None

    def extrinsics(self) -> Dict[str, Extrinsic]:
        initial = self.config.initial_extrinsics()
        if self.extrinsics_source() == "initial" or self.session is None:
            return initial
        return calibrated_extrinsics(initial, self.session.load_result(CORNER_RESULT_FILE),
                                     self.session.load_result(HEIGHT_RESULT_FILE),
                                     self.session.load_result(GROUND_RESULT_FILE))

    def corner_phi(self, corner: str) -> float:
        angles = corner_angles(self.session.load_result(CORNER_RESULT_FILE)) if self.session else {}
        return math.radians(angles.get(corner, self.config.corner_angle_prior_deg))

    def current_mount(self):
        setup = self.session.load_setup() if self.session else None
        name = (setup or {}).get("mount")
        return find_mount(self.mounts, name) if name else None

    def recommended_corner_poses(self):
        mount = self.current_mount()
        if mount and mount.recommended_corner_poses:
            return mount.recommended_corner_poses
        return [tuple(pose) for pose in self.config.gui.get("recommended_corner_poses", [])]

    # -- tools

    def run_tool(self, args, title, callback):
        if self.runner.busy():
            return
        self.callback = callback
        self.runner.run(args, title)
    # 不区分采集还是标定，只拿出run_tool的callback参数并调用
    def _tool_finished(self, code, output):
        callback, self.callback = self.callback, None
        if callback:
            callback(code, output)

    # -- refresh

    def show_page(self, row):
        self.stack.setCurrentIndex(row)
        self.pages[row].refresh()
        self.pages[row].update_live(self.live.snapshot())

    # 更改顶部状态栏外参来源的显示
    # 执行每个页面的refresh方法
    # 问每个页面的status方法
    def refresh_pages(self):
        self.fill_camera_combo()
        source = self.extrinsics_source()
        present, absent = self.calibration_coverage()
        if source == "initial":
            text = "当前: 配置初值"
            tip = ""
            if self.source_combo.currentData() == "calibrated" and not present:
                text += "（还没有标定结果）"
        else:
            text = "当前: 标定结果"
            tip = ""
            if present and absent:
                text += "（已有%s，还缺%s）" % ("、".join(present), "、".join(absent))
                tip = "安装位置要求 %s，目前只有 %s。未做的部分仍用配置初值。" % (
                    "、".join(present + absent), "、".join(present))
        self.source_label.setText("  %s  " % text)
        self.source_label.setToolTip(tip)
        for page in self.pages:
            page.refresh()
        self.update_steps()

    def update_steps(self):
        for row, page in enumerate(self.pages):
            status = page.status()
            mark, color = LEVEL_STYLE.get(status, ("  ", "#000000"))
            item = self.steps.item(row)
            item.setText("%s %s" % (mark if status else "  ", page.title))
            item.setForeground(QtGui.QColor(color))

    def tick(self):
        self.ticks += 1
        if self.ticks % 4 == 1:
            try:
                pending = (not self.live.node_started) or self.live.needs_resubscribe
                if self.live.ensure_connected() and pending:
                    self.log.appendPlainText("已连接 ROS master，订阅: " + ", ".join(
                        "%s ← %s" % (c.name, c.topic) for c in self.config.cameras))
            except Exception as error:
                self.log.appendPlainText("连接 ROS 失败: %s" % error)
        streams = self.live.snapshot()
        rates = ", ".join("%s %.1f Hz" % (name, s.rate()) for name, s in streams.items())
        self.ros_label.setText("ROS %s | %s " % ("已连接" if self.live.online() else "未连接", rates))
        page = self.pages[self.stack.currentIndex()]
        page.update_live(streams)
        if self.ticks % 4 == 0:
            self.update_steps()

    # 窗口关闭(点击标题栏的叉号)时调用，重写的QMainWindow的closeEvent(虚函数)方法
    def closeEvent(self, event):
        if self.runner.busy():
            if QtWidgets.QMessageBox.question(self, "退出", "还有工具在运行，确定退出？") != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self.runner.process.kill()
        self.live.shutdown()
        event.accept()


def application_icon_path() -> str:
    import rospkg
    return os.path.join(rospkg.RosPack().get_path("sensor_lab_gui"), "icons", "calibration_gui.png")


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
    and are read by scripts/calibration_gui_launch.
    """
    desktop_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "applications")
    desktop_path = os.path.join(desktop_dir, "calibration_gui.desktop")
    try:
        with open(package_file("calibration_gui.desktop")) as stream:
            contents = stream.read()
        contents = contents.replace("@LAUNCHER@", package_file("scripts", "calibration_gui_launch"))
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
    import argparse
    import sys

    from .model import default_config_path, default_gui_config_path

    parser = argparse.ArgumentParser(description="深度相机外参标定向导")
    parser.add_argument("session", nargs="?", help="采集目录，可以是已有目录")
    parser.add_argument("--config", help="cloud_calibration 标定配置，默认 cloud_calibration/config/corner_calibration.yaml")
    parser.add_argument("--gui-config", help="界面配置，默认 sensor_lab_gui/config/calibration_gui.yaml")
    args, qt_args = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    app = QtWidgets.QApplication([sys.argv[0]] + qt_args)
    # 设置应用程序名称和桌面文件名
    app.setApplicationName("calibration_gui")
    app.setDesktopFileName("calibration_gui")
    icon_path = application_icon_path()
    if os.path.isfile(icon_path):
        # 设置应用程序图标
        app.setWindowIcon(QtGui.QIcon(icon_path))
        # 安装启动器
        install_launcher(icon_path)
    # 加载配置文件
    config = CalibrationConfig(os.path.abspath(args.config or default_config_path()),
                               os.path.abspath(args.gui_config or default_gui_config_path()))
    window = MainWindow(config, args.session)
    window.show()
    return app.exec_()
