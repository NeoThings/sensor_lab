"""Step-by-step wizard for the depth camera extrinsic calibration of cloud_calibration."""

import datetime
import math
import os
import re
import shlex
from typing import Dict, List, Optional

from PyQt5 import QtCore, QtGui, QtWidgets

from .live import LiveClouds
from .model import (CAMERA_CONFIG_FILE, CORNER, CORNER_RESULT_FILE, ERROR, HEIGHT_RESULT_FILE, OK, SPHERE, WARN,
                    CalibrationConfig, Check, Extrinsic, PoseRecord, Session, capture_command, corner_angles,
                    corner_pose_checks, corner_progress, corner_result_changes, find_camera, find_mount,
                    height_result_changes, load_camera_library, load_mounts, matched_recommendations,
                    result_extrinsics, sphere_hint, write_camera_config)
from .views import CornerView, SetupView, SphereView

LEVEL_STYLE = {OK: ("✔", "#1e8449"), WARN: ("⚠", "#b9770e"), ERROR: ("✘", "#c0392b")}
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


def number_edit(placeholder: str) -> QtWidgets.QLineEdit:
    edit = QtWidgets.QLineEdit()
    edit.setPlaceholderText(placeholder)
    validator = QtGui.QDoubleValidator()
    validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
    edit.setValidator(validator)
    return edit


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
        self._loading = False
        self.view = SetupView()
        self.view.on_select = self.select_mount

        self.session_label = QtWidgets.QLabel("未选择")
        self.session_label.setWordWrap(True)
        self.session_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        new_button = QtWidgets.QPushButton("新建")
        open_button = QtWidgets.QPushButton("打开已有")
        new_button.clicked.connect(window.new_session)
        open_button.clicked.connect(window.open_session)
        session_row = QtWidgets.QHBoxLayout()
        session_row.addWidget(self.session_label, 1)
        session_row.addWidget(new_button)
        session_row.addWidget(open_button)

        self.brand_combo = QtWidgets.QComboBox()
        for camera in window.library:
            label = camera.name if not camera.description else "%s（%s）" % (camera.name, camera.description)
            self.brand_combo.addItem(label, camera.name)
        self.brand_combo.currentIndexChanged.connect(self.brand_changed)
        brand_box = QtWidgets.QGroupBox("相机品牌 / 型号（共用 FOV 等属性）")
        brand_layout = QtWidgets.QVBoxLayout(brand_box)
        brand_layout.addWidget(self.brand_combo)

        self.mount_list = QtWidgets.QListWidget()
        self.mount_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.mount_list.currentRowChanged.connect(self.mount_list_changed)
        mount_box = QtWidgets.QGroupBox("安装位置（topic / frame / 初值；本次只标定一台）")
        QtWidgets.QVBoxLayout(mount_box).addWidget(self.mount_list)

        self.shape_combo = QtWidgets.QComboBox()
        self.shape_combo.addItem("长方体", "box")
        self.shape_combo.addItem("圆柱体", "cylinder")
        self.size_label = QtWidgets.QLabel()
        self.size_label.setStyleSheet("color:#555")
        self.size_label.setWordWrap(True)
        robot_form = QtWidgets.QFormLayout()
        robot_form.addRow("外形", self.shape_combo)
        robot_form.addRow("尺寸", self.size_label)
        robot_box = QtWidgets.QGroupBox("机器人外形（尺寸取自 calibration_gui.yaml）")
        robot_box.setLayout(robot_form)

        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.confirm_button = QtWidgets.QPushButton("确认此相机和安装位置")
        self.confirm_button.setMinimumHeight(36)
        self.confirm_button.clicked.connect(self.confirm)

        self.ros_label = QtWidgets.QLabel()
        self.ros_label.setWordWrap(True)
        checklist = QtWidgets.QLabel(
            "每次采集机器人必须静止。另一台相机请新建一个采集目录再标定。<br>"
            "球直径 %.0f cm，base_link 离地 %.3f m，每个位姿采集 %d 帧。"
            % (window.config.sphere_radius * 200, window.config.base_link_height,
               window.config.raw.get("capture", {}).get("frames", 30)))
        checklist.setWordWrap(True)
        checklist.setStyleSheet("color:#555")

        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.addLayout(session_row)
        side_layout.addWidget(brand_box)
        side_layout.addWidget(mount_box, 1)
        side_layout.addWidget(robot_box)
        side_layout.addWidget(self.summary)
        side_layout.addWidget(self.confirm_button)
        side_layout.addWidget(self.ros_label)
        side_layout.addWidget(checklist)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.view)
        splitter.addWidget(scroll)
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
            self.size_label.setText("yaml robot.box = [%.3f, %.3f, %.3f] m（长×宽×高）" % tuple(size))
        else:
            self.size_label.setText("yaml robot.cylinder = [%.3f, %.3f] m（半径×高）" % tuple(size))

    def refresh_mounts_for_shape(self):
        """Reload typical_mounts for the selected robot shape; keep the same mount name when possible."""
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
            item = QtWidgets.QListWidgetItem(
                "%s\n%s\n初值 xyz [%s]  rpy [%s]" % (
                    mount.name, mount.camera_topic,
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
            self.summary.setText("选择相机品牌与安装位置，或在三维模型上单击编号改位置。")
        else:
            modes = " ".join("墙角" if mode == CORNER else "标定球" for mode in mount.modes)
            self.summary.setText(
                "<b>%s</b><br>"
                "品牌: %s<br>"
                "FOV: %.0f°×%.0f°<br>"
                "topic: %s<br>"
                "frame: %s<br>"
                "joint: %s<br>"
                "initial xyz: [%s] m<br>"
                "initial rpy: [%s] rad<br>"
                "采集方式: %s"
                % (mount.label, camera.name, camera.fov_deg[0], camera.fov_deg[1], 
                   mount.camera_topic, mount.camera_frame, mount.camera_joint, 
                   " ".join("%.4f" % value for value in mount.xyz),
                   " ".join("%.4f" % value for value in mount.rpy), modes))
        self.redraw()
        self.update_confirm_button()

    def redraw(self):
        camera = self.selected_camera()
        self.view.draw_scene(self.window.config, self.window.mounts, getattr(self, "mount_name", None),
                             camera.fov_deg if camera else None, self.shape_combo.currentData(), self.robot_size())

    def update_confirm_button(self):
        camera = self.selected_camera()
        mount = self.selected_mount()
        size = self.robot_size()
        ready = self.window.session is not None and camera is not None and mount is not None and all(
            math.isfinite(value) and value > 0 for value in size)
        self.confirm_button.setEnabled(ready)
        applied = self.window.session.load_setup() if self.window.session else None
        same = (applied and camera and mount and applied.get("camera") == mount.camera_name
                and applied.get("camera_model") == camera.name
                and applied.get("mount") == mount.name and (applied.get("robot") or {}).get("shape") ==
                self.shape_combo.currentData() and (applied.get("robot") or {}).get("size") ==
                [round(value, 4) for value in size])
        if self.window.session is None:
            self.confirm_button.setText("先新建或打开采集目录")
        elif same:
            self.confirm_button.setText("已确认：%s / %s" % (mount.camera_name, mount.label))
        else:
            self.confirm_button.setText("确认此相机和安装位置")

    def confirm(self):
        camera, mount, size = self.selected_camera(), self.selected_mount(), self.robot_size()
        previous = self.window.config.cameras
        if previous and previous[0].name != mount.camera_name and self.window.records:
            answer = QtWidgets.QMessageBox.question(
                self, "更换相机", "目录里已有采集数据，原来标定的是 %s。换成 %s 后，标定只使用这台相机的点云。继续？"
                % (previous[0].name, mount.camera_name))
            if answer != QtWidgets.QMessageBox.Yes:
                return
        self.window.confirm_camera(camera, mount, self.shape_combo.currentData(), size)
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
        self._loading = False
        self.shape_changed()

    def refresh(self):
        session = self.window.session
        directory = session.directory if session else None
        self.session_label.setText(directory or "未选择（先新建或打开一个采集目录）")
        if directory != self.bound_directory:
            self.bound_directory = directory
            self.load_form()
        else:
            self.update_confirm_button()
            self.redraw()

    def update_live(self, streams):
        connected = self.window.live.node_started
        camera = self.window.config.cameras[0] if self.window.config.cameras else None
        if camera is None:
            self.ros_label.setText("确认相机后开始接收点云。ROS %s。" % ("已连接" if connected else "未连接"))
            return
        stream = streams.get(camera.name)
        if stream is None or stream.rate() <= 0:
            state = "尚无数据"
        elif stream.frame_id and stream.frame_id != camera.frame:
            state = "frame_id 为 %s，配置为 %s" % (stream.frame_id, camera.frame)
        else:
            state = "%.1f Hz，%d 点，frame %s" % (stream.rate(), stream.total_points, stream.frame_id or "-")
        pending = self.selected_mount()
        note = ("（列表中的 %s 还未确认）" % pending.camera_name
                if pending and pending.camera_name != camera.name else "")
        self.ros_label.setText("ROS %s。正在接收已确认的 %s ← %s：%s%s" % (
            "已连接" if connected else "未连接", camera.name, camera.topic, state, note))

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
        self.view = CornerView()

        form_box = QtWidgets.QGroupBox("本次位姿的手工测量")
        form = QtWidgets.QFormLayout(form_box)
        self.corner_edit = QtWidgets.QComboBox()
        self.corner_edit.setEditable(True)
        self.corner_edit.setToolTip("同一个物理墙角用同一个编号，换墙角时输入新编号（如 corner1）")
        self.d_a_edit = number_edit("m，base_link 原点到左墙 A 的垂直距离")
        self.d_b_edit = number_edit("m，base_link 原点到右墙 B 的垂直距离")
        self.theta_mode = QtWidgets.QComboBox()
        self.theta_mode.addItems(["直接输入 theta (°)", "前后两点到墙 A 的距离换算"])
        self.theta_edit = number_edit("°，0 = 平行墙 A，90 = 正对墙 A")
        self.front_edit = number_edit("m，前点到墙 A")
        self.rear_edit = number_edit("m，后点到墙 A")
        self.baseline_edit = number_edit("m，两点间距（沿 base x）")
        self.theta_result = QtWidgets.QLabel()
        form.addRow("墙角编号", self.corner_edit)
        form.addRow("d_a", self.d_a_edit)
        form.addRow("d_b", self.d_b_edit)
        form.addRow("theta 测量方式", self.theta_mode)
        form.addRow("theta", self.theta_edit)
        form.addRow("front", self.front_edit)
        form.addRow("rear", self.rear_edit)
        form.addRow("baseline", self.baseline_edit)
        form.addRow("", self.theta_result)
        self.form = form
        help_label = QtWidgets.QLabel(
            "机器人面对墙角，左边墙为 A、右边墙为 B。theta 推荐用前后距离换算：在底盘上取一条平行于 base x "
            "的直线，量前后两点到墙 A 的距离，theta = asin((rear − front) / baseline)。")
        help_label.setWordWrap(True)
        help_label.setStyleSheet("color:#555")
        form.addRow(help_label)

        self.check_label = QtWidgets.QLabel()
        self.check_label.setWordWrap(True)
        check_box = QtWidgets.QGroupBox("位姿检查（按测量值和当前外参预测）")
        QtWidgets.QVBoxLayout(check_box).addWidget(self.check_label)

        self.recommend_list = QtWidgets.QListWidget()
        self.recommend_list.setMaximumHeight(110)
        self.recommend_list.itemDoubleClicked.connect(self.use_recommendation)
        recommend_box = QtWidgets.QGroupBox("推荐位姿（双击填入作为摆放目标，实际值仍需测量）")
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
        header.addWidget(QtWidgets.QLabel("已采集的墙角位姿（测量值可直接编辑，修改后自动保存）"))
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
        splitter.setStretchFactor(1, 1)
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

    def form_changed(self):
        record = self.current_record()
        theta = record.theta()
        if self.theta_mode.currentIndex() == 1:
            self.theta_result.setText("theta = %.2f°" % math.degrees(theta) if theta is not None else
                                      "theta = ?（需要 |rear − front| ≤ baseline）")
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
        if not self.window.config.cameras:
            self.capture_button.setText("先在“1 准备”中确认要标定的相机")
        elif self.window.session is None:
            self.capture_button.setText("先在“1 准备”中选择采集目录")
        elif self.window.runner.busy():
            self.capture_button.setText("正在运行…")
        else:
            self.capture_button.setText("采集此位姿（%s，机器人静止）" % self.window.config.cameras[0].name)

    # -- capture

    def capture(self):
        record = self.current_record()
        if any(c.level == ERROR for c in self.checks):
            answer = QtWidgets.QMessageBox.question(
                self, "测量值可疑", "位姿检查有错误：\n%s\n\n仍然采集？" % "\n".join(
                    c.text for c in self.checks if c.level == ERROR))
            if answer != QtWidgets.QMessageBox.Yes:
                return
        if not self.window.live.node_started:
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
        elif column == 4:
            record.theta_deg = parse_float(text)
            record.front = record.rear = record.baseline = float("nan")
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
        self.view.draw_scene(self.window.config, self.window.corner_phi(record.corner), record, self.views,
                             [r for r in self.window.records if r.type == CORNER], self.selected_name(),
                             recommended, matches, live, self.window.extrinsics())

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
            self.info.setText("先选择采集目录")
            return
        if not camera:
            self.info.setText("先在“1 准备”中确认要标定的相机。每次只标定一台。")
            return
        if result is None:
            self.info.setText("%d 个有效墙角位姿。标定 %s 的 x、y、roll、pitch、yaw，z 用初值。" % (len(records), camera))
            self.warnings.setText("")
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
            self.info.setText("先选择采集目录")
            return
        if not camera:
            self.info.setText("先在“1 准备”中确认要标定的相机。每次只标定一台。")
            return
        source = ("墙角标定结果 " + CORNER_RESULT_FILE) if session.load_result(CORNER_RESULT_FILE) else \
            "配置初值（还没有墙角标定结果）"
        result = self.result()
        if result is None:
            self.info.setText("%d 个有效标定球位姿。标定 %s 的 z，旋转和 x/y 取自%s。" % (len(records), camera, source))
            self.warnings.setText("")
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
        self.view = SphereView()

        form_box = QtWidgets.QGroupBox("标定球测量")
        form = QtWidgets.QFormLayout(form_box)
        self.top_edit = number_edit("m，球顶离地高度")
        self.top_edit.textChanged.connect(self.form_changed)
        self.center_label = QtWidgets.QLabel()
        self.center_label.setWordWrap(True)
        form.addRow("球顶离地高度", self.top_edit)
        form.addRow("", self.center_label)
        self.mount_guidance = QtWidgets.QLabel()
        self.mount_guidance.setWordWrap(True)
        self.mount_guidance.setStyleSheet("color:#555")
        form.addRow(self.mount_guidance)
        self.hint_label = QtWidgets.QLabel()
        self.hint_label.setWordWrap(True)
        hint_box = QtWidgets.QGroupBox("摆放区域（球在 base x 轴上时）")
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
        splitter.setStretchFactor(1, 1)
        QtWidgets.QHBoxLayout(self).addWidget(splitter)

    def top_height(self) -> float:
        return parse_float(self.top_edit.text())

    def center_height(self) -> Optional[float]:
        top = self.top_height()
        return self.window.config.sphere_center_height(top) if math.isfinite(top) else None

    def form_changed(self):
        config = self.window.config
        mount = self.window.current_mount()
        if mount and mount.sphere_guidance:
            centers = "；".join("(%.2f, %+.2f)" % (x, y) for x, y in mount.recommended_sphere_centers) or "无"
            self.mount_guidance.setText("【%s】%s  推荐球心 (x, y)：%s" % (mount.label, mount.sphere_guidance, centers))
        else:
            self.mount_guidance.setText(
                "球心高度只取决于球顶高度。球周围 15 cm 内不要有其他物体，墙面在球后 0.5 m 以外。")
        center = self.center_height()
        if center is None:
            self.center_label.setText("球心高度 = 球顶 − 半径 %.3f − base_link_height %.3f"
                                      % (config.sphere_radius, config.base_link_height))
            self.hint_label.setText("填写球顶高度后显示")
        else:
            self.center_label.setText("球心在 base_link 中的高度 %.3f m" % center)
            lines = []
            extrinsics = self.window.extrinsics()
            for camera in config.cameras:
                hint = sphere_hint(config, camera, extrinsics.get(camera.name, camera.initial), center)
                if hint:
                    lines.append(Check(OK, "%s: 球心在 base_link 前方 %.2f ~ %.2f m" % (camera.name, *hint)))
                else:
                    lines.append(Check(WARN, "%s: 这个高度下正前方看不到完整的球，调整球的高度" % camera.name))
            self.hint_label.setText(checks_html(lines))
        self.update_capture_button()
        self.redraw()

    def update_capture_button(self):
        ready = (self.window.config.cameras and self.window.session is not None and math.isfinite(self.top_height())
                 and not self.window.runner.busy())
        self.capture_button.setEnabled(bool(ready))
        if not self.window.config.cameras:
            self.capture_button.setText("先在“1 准备”中确认要标定的相机")
        elif self.window.session is None:
            self.capture_button.setText("先在“1 准备”中选择采集目录")
        elif self.window.runner.busy():
            self.capture_button.setText("正在运行…")
        else:
            self.capture_button.setText("采集此位姿（%s，机器人与球静止）" % self.window.config.cameras[0].name)

    def extrinsics_path(self) -> Optional[str]:
        session = self.window.session
        source = self.window.extrinsics_source()
        if source == "initial":
            return None
        path = session.path(HEIGHT_RESULT_FILE if source == "final" else CORNER_RESULT_FILE)
        return path if os.path.exists(path) else None

    def capture(self):
        if not self.window.live.node_started:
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
        records = [r for r in self.window.records if r.type == SPHERE]
        if records and not self.top_edit.text():
            self.top_edit.setText(format_value(records[-1].sphere_top_height, 4))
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
        self.view.draw_scene(self.window.config, extrinsics, self.center_height(), live, centers)

    def update_live(self, streams):
        self.redraw()

    def status(self):
        records = [r for r in self.window.records if r.type == SPHERE and r.enable and r.has_measurements()]
        if not records:
            return ""
        minimum = self.window.config.gui.get("sphere_check", {}).get("min_observations", 3)
        return OK if all(c >= minimum for c in self.observation_counts().values()) else WARN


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
        self.tabs.addTab(self.corner, "墙角")
        self.tabs.addTab(self.sphere, "标定球")
        layout.addWidget(self.tabs, 1)

    def refresh(self):
        mount = self.window.current_mount()
        if mount is None:
            self.banner.setText("先在“1 准备”中确认相机和安装位置。采集方式由 mount 决定。")
            modes = [CORNER, SPHERE]
        else:
            modes = mount.modes or [CORNER, SPHERE]
            self.banner.setText("<b>%s</b>：本 mount 采集 %s。" % (
                mount.label, " + ".join("墙角（5 自由度）" if mode == CORNER else "标定球（z）" for mode in modes)))
        self.tabs.setTabEnabled(0, CORNER in modes)
        self.tabs.setTabEnabled(1, SPHERE in modes)
        if not self.tabs.isTabEnabled(self.tabs.currentIndex()):
            self.tabs.setCurrentIndex(0 if CORNER in modes else 1)
        self.corner.refresh()
        self.sphere.refresh()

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
        if not statuses or any(status == "" for status in statuses):
            return "" if not any(statuses) else WARN
        return OK if all(status == OK for status in statuses) else WARN


class CalibratePage(Page):
    """Step 3: corner extrinsics then sphere z, according to the mount."""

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
        self.tabs.addTab(self.corner, "墙角 → x y roll pitch yaw")
        self.tabs.addTab(self.height, "标定球 → z")
        layout.addWidget(self.tabs, 1)

    def refresh(self):
        mount = self.window.current_mount()
        modes = mount.modes if mount else [CORNER, SPHERE]
        self.banner.setText("先跑墙角标定，再跑 z 标定。" if CORNER in modes and SPHERE in modes else
                            ("只跑墙角标定。" if CORNER in modes else "只跑 z 标定。"))
        self.tabs.setTabEnabled(0, CORNER in modes)
        self.tabs.setTabEnabled(1, SPHERE in modes)
        self.corner.refresh()
        self.height.refresh()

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
        self.table.setMaximumHeight(150)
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
        height = session.load_result(HEIGHT_RESULT_FILE)
        corner = session.load_result(CORNER_RESULT_FILE)
        result = height or corner
        if result is None:
            self.info.setText("还没有标定结果")
            return
        if height is None:
            self.info.setText("<b style='color:#b9770e'>只有墙角标定结果，z 仍为配置初值。</b>")
        elif corner is None:
            self.info.setText("<b style='color:#b9770e'>z 标定使用的是配置初值的旋转和 x/y，没有墙角标定结果。</b>")
        else:
            self.info.setText("x、y、roll、pitch、yaw 来自墙角标定，z 来自标定球。")
        rows = []
        for node in result["cameras"]:
            initial = self.window.config.camera(node["name"]).initial
            rows.append([node["name"], " ".join("%.4f" % v for v in node["xyz"]),
                         " ".join("%.5f" % v for v in node["rpy"]),
                         " ".join("%+.1f" % ((a - b) * 1000) for a, b in zip(node["xyz"], initial.xyz)),
                         " ".join("%+.2f" % math.degrees(a - b) for a, b in zip(node["rpy"], initial.rpy))])
        fill_table(self.table, ["相机", "xyz (m)", "rpy (rad)", "相对初值 xyz (mm)", "相对初值 rpy (°)"], rows)
        self.urdf.setPlainText(result.get("urdf", ""))

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "保存 URDF 片段", "", "XML (*.xml *.urdf *.xacro);;所有文件 (*)")
        if path:
            with open(path, "w") as stream:
                stream.write(self.urdf.toPlainText())

    def status(self):
        session = self.window.session
        return OK if session and session.load_result(HEIGHT_RESULT_FILE) and session.load_result(CORNER_RESULT_FILE) \
            else ""


# ---------------------------------------------------------------- main window


class MainWindow(QtWidgets.QMainWindow):
    SOURCES = [("auto", "自动（最新结果）"), ("initial", "配置初值"), ("corner", "墙角标定结果"), ("final", "z 标定结果")]

    def __init__(self, config: CalibrationConfig, directory: Optional[str]):
        super().__init__()
        self.template_path = config.path
        self.gui_path = config.gui_path
        self.library = load_camera_library(config.gui)
        self.mounts = load_mounts(config.gui, config.robot_shape)
        self.config = config
        self.config.cameras = []
        self.session: Optional[Session] = None
        self.records: List[PoseRecord] = []
        self.setWindowTitle("深度相机外参标定")
        self.resize(1500, 950)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.log.setMaximumBlockCount(5000)
        self.runner = ToolRunner(self.log)
        self.runner.busy_changed.connect(lambda _busy: self.refresh_pages())
        self.callback = None
        self.runner.finished.connect(self._tool_finished)
        live_config = config.gui.get("live_view", {})
        self.live = LiveClouds({}, int(live_config.get("max_points", 4000)))

        toolbar = self.addToolBar("main")
        toolbar.setMovable(False)
        toolbar.addWidget(QtWidgets.QLabel(" 实时点云 / 预测使用的外参: "))
        self.source_combo = QtWidgets.QComboBox()
        for key, label in self.SOURCES:
            self.source_combo.addItem(label, key)
        self.source_combo.currentIndexChanged.connect(lambda _i: self.refresh_pages())
        toolbar.addWidget(self.source_combo)
        self.source_label = QtWidgets.QLabel()
        toolbar.addWidget(self.source_label)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        self.ros_label = QtWidgets.QLabel()
        toolbar.addWidget(self.ros_label)

        self.steps = QtWidgets.QListWidget()
        self.steps.setMaximumWidth(170)
        self.steps.setFont(QtGui.QFont(self.font().family(), 11))
        self.stack = QtWidgets.QStackedWidget()
        self.pages: List[Page] = [PreparePage(self), CapturePage(self), CalibratePage(self), ResultPage(self)]
        for page in self.pages:
            self.steps.addItem(page.title)
            self.stack.addWidget(page)
        self.steps.currentRowChanged.connect(self.show_page)
        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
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

    def set_session(self, directory):
        self.session = Session(directory)
        os.makedirs(self.session.directory, exist_ok=True)
        self.log.appendPlainText("采集目录: " + self.session.directory)
        self.activate_session_camera()
        self.reload_records()

    def activate_session_camera(self):
        """Uses the session's one-camera config when the prepare step has confirmed a choice."""
        setup = self.session.load_setup() if self.session else None
        path = self.session.path(CAMERA_CONFIG_FILE) if self.session else ""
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

    def confirm_camera(self, camera, mount, shape, size):
        destination = self.session.path(CAMERA_CONFIG_FILE)
        write_camera_config(self.template_path, destination, camera, mount)
        self.session.save_setup(camera, mount, shape, size)
        self.activate_session_camera()
        self.log.appendPlainText("本次只标定 %s（%s / %s），配置 %s"
                                 % (mount.camera_name, camera.name, mount.label, destination))
        self.refresh_pages()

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
        key = self.source_combo.currentData()
        if key != "auto":
            return key
        if self.session is None:
            return "initial"
        corner_time = self.session.result_time(CORNER_RESULT_FILE)
        final_time = self.session.result_time(HEIGHT_RESULT_FILE)
        if final_time and final_time >= corner_time:
            return "final"
        return "corner" if corner_time else "initial"

    def extrinsics(self) -> Dict[str, Extrinsic]:
        source = self.extrinsics_source()
        extrinsics = self.config.initial_extrinsics()
        if source != "initial" and self.session is not None:
            loaded = result_extrinsics(self.session.load_result(
                HEIGHT_RESULT_FILE if source == "final" else CORNER_RESULT_FILE))
            if not loaded:
                return extrinsics
            extrinsics.update(loaded)
        return extrinsics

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

    def _tool_finished(self, code, output):
        callback, self.callback = self.callback, None
        if callback:
            callback(code, output)

    # -- refresh

    def show_page(self, row):
        self.stack.setCurrentIndex(row)
        self.pages[row].refresh()
        self.pages[row].update_live(self.live.snapshot())

    def refresh_pages(self):
        labels = {"initial": "配置初值", "corner": "墙角标定结果", "final": "z 标定结果"}
        self.source_label.setText("  当前: %s  " % labels[self.extrinsics_source()])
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
        if not self.live.node_started and self.ticks % 4 == 1:
            try:
                if self.live.connect():
                    self.log.appendPlainText("已连接 ROS master，订阅: " + ", ".join(
                        "%s ← %s" % (c.name, c.topic) for c in self.config.cameras))
            except Exception as error:
                self.log.appendPlainText("连接 ROS 失败: %s" % error)
        streams = self.live.snapshot()
        rates = ", ".join("%s %.1f Hz" % (name, s.rate()) for name, s in streams.items())
        self.ros_label.setText("ROS %s | %s " % ("已连接" if self.live.node_started else "未连接", rates))
        page = self.pages[self.stack.currentIndex()]
        page.update_live(streams)
        if self.ticks % 4 == 0:
            self.update_steps()

    def closeEvent(self, event):
        if self.runner.busy():
            if QtWidgets.QMessageBox.question(self, "退出", "还有工具在运行，确定退出？") != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self.runner.process.kill()
        self.live.shutdown()
        event.accept()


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
    config = CalibrationConfig(os.path.abspath(args.config or default_config_path()),
                               os.path.abspath(args.gui_config or default_gui_config_path()))
    window = MainWindow(config, args.session)
    window.show()
    return app.exec_()
