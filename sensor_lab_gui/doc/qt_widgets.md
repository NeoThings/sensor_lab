### Qt控件

- 本文只说明`sensor_lab_gui`里实际出现的`PyQt5`控件：它们在这个界面里做什么，以及代码里怎么用
- 界面代码在`src/sensor_lab_gui/calibration_gui/gui.py`
- 三维图和俯视图是`Matplotlib`的 `FigureCanvasQTAgg`，它本身是一个`QWidget`，放在布局里的方式和按钮相同，见最后一节

**Python库导入方式：**

```python
from PyQt5 import QtCore, QtGui, QtWidgets
```

- `QtWidgets` 是按钮、标签、布局、对话框
- `QtCore` 是定时器、进程、信号和那些没有单独类名的枚举（对齐、选中、停靠位置）
- `QtGui` 是字体、颜色、输入校验

#### 控件怎么接到窗口上

- 一个可见对象几乎都是`QWidget`或其子类
- 创建之后要放进某个布局，否则它不会出现在窗口里

```python
layout = QtWidgets.QVBoxLayout(self)  # 这个竖直布局属于当前控件
layout.addWidget(self.banner)         # banner的父变成当前控件
```

- 把布局构造函数的参数设成某个控件，就是把布局装到那个控件上。一个控件只能有一个顶层布局。
- `addWidget(控件, 拉伸)` 的第二个参数是多余空间的分配权重，0 表示不抢空间。
- `addStretch(1)` 塞一块弹性空白，用来把后面的按钮推到右侧或底部。

用户操作不会靠轮询发现。控件在事情发生时发出信号，`connect` 把信号接到一个函数上：

```python
new_button.clicked.connect(window.new_session)
self.brand_combo.currentIndexChanged.connect(self.brand_changed)
edit.textChanged.connect(self.form_changed)
```

程序自己改控件内容时也会发出同样的信号。填表、重载下拉框之前用 `blockSignals(True)`，或像墙角表格那样设 `_loading`，避免“程序在刷新”被当成“用户改了数据”。

`main()` 里 `QApplication` 管整个进程的事件、字体和剪贴板。一个进程只建一个。`window.show()` 之后 `app.exec_()` 进入事件循环，鼠标、键盘、定时器和子进程结束都由它分发，直到窗口关闭才返回。

#### 窗口骨架

| 类 | 在本程序里的作用 |
|---|---|
| `QApplication` | 进程级对象。`exec_()` 跑事件循环；`clipboard()` 供结果页复制 URDF |
| `QMainWindow` | 主窗口。中间一个中心控件，四周可以挂工具栏和停靠窗 |
| `QWidget` | 普通容器。向导的每一页、侧栏、表格上方的标题条都是它 |
| `QStackedWidget` | 一叠页面，同一时刻只显示一张。左侧步骤点到第几行，这里就翻到第几页 |
| `QToolBar` | 窗口顶部那一行：外参来源下拉框和 ROS 状态 |
| `QDockWidget` | 可拖动、可浮动的日志区，停在窗口底部 |

`MainWindow` 继承 `QMainWindow`。和普通 `QWidget` 不同，它不用自己的布局去放所有东西，而是：

```python
self.setCentralWidget(central)          # 左步骤列表 + 右当前页
toolbar = self.addToolBar("main")       # 顶部工具栏
self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dock)
```

- `setWindowTitle` 改标题
- `resize(1500, 950)` 给初始大小
- 关掉窗口时 Qt 调用 `closeEvent`。还有标定进程在跑就先询问；确认退出则 `event.accept()`，取消则 `event.ignore()`，窗口留着。
- 工具栏里有一块空白 `QWidget`，`setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)` 让它在水平方向吃掉剩余宽度，ROS 状态文字因此靠右。
- `QStackedWidget` 和左侧 `QListWidget` 配合成四步向导
  - `addWidget(page)` 按加入顺序编号
  - `setCurrentIndex(row)` 显示那一页
  - `currentRowChanged` 把列表的行号传给 `show_page`

- 每一页继承 `Page`，而 `Page` 继承 `QWidget`
  - 页面自己不决定何时显示
  - 主窗口把四个页面都放进堆叠控件，切换时调用页面的 `refresh()`
  - `isVisible()` 用来跳过藏在别的页或别的页签后面的重绘

- `QDockWidget` 里放只读日志
  - `setFeatures` 只保留可移动、可浮动，不能关掉
  - `resizeDocks([dock], [160], Qt.Vertical)` 把停靠区初始高度设为 160 像素

#### 布局

- 这些类不画自己，只决定子控件的位置。窗口变大时由它们重新分配，代码里没有手写坐标
- `QVBoxLayout` 从上到下排。页面主体、侧栏、分组框内部都用它。
- `QHBoxLayout` 从左到右排。主窗口中心（步骤列表 + 当前页）、按钮行、工具栏里的若干控件用它
- `QFormLayout` 是两列：左边文字，右边输入。
- 墙角页的 d_a、d_b、theta，准备页的外形和尺寸，标定球页的球顶高度，都是`addRow("标签", 控件)`。隐藏某一行时，输入框和它左边的标签要一起藏：

```python
edit.setVisible(visible)
self.form.labelForField(edit).setVisible(visible)
```

- `QSplitter` 是用户可以拖的分割条。默认左右分。准备页是左图右表单；采集页先做一个 `QSplitter(Qt.Vertical)` 把图和表格上下分开，再放进左右分割
- `setStretchFactor(0, 3)` 表示变宽时左边拿 3 份、右边拿 2 份
- `setSizes([560, 340])` 给初始像素高度
- `QScrollArea` 包住可能超出窗口的侧栏
- `setWidget(side)` 指定被滚动的内容
- `setWidgetResizable(True)` 让内容跟着视口变宽，否则侧栏会保持自己的原始宽度
- `setMinimumWidth(380)` 保证表单不会被分割条拖得太窄
- `setContentsMargins(0, 0, 0, 0)` 去掉布局默认的一圈空白，用在表格上方那一块，避免和分割条之间再空一截

#### 文字、按钮和输入

- `QLabel` 只显示文字，不接收编辑
- `setWordWrap(True)` 按控件宽度换行
- `setText` 可以吃一小段 HTML，检查结果因此能带颜色。路径、摘要这类文字加上
- `setTextInteractionFlags(Qt.TextSelectableByMouse)`之后可以用鼠标选中复制
- 次要说明用 `setStyleSheet("color:#555")`，只影响这一个标签。
- `QPushButton` 的 `clicked` 信号表示点了一次。
- 主操作按钮 `setMinimumHeight(36)`加高。
- `setEnabled(False)` 变灰且点不了，采集条件不齐、工具正在跑时都这样。按钮上的句子随状态改，例如还没选目录时写成“先在准备页选择采集目录”。
- `QLineEdit` 是单行输入。
- `number_edit()` 统一加上占位提示和 `QDoubleValidator`：

```python
edit.setPlaceholderText(placeholder)
validator = QtGui.QDoubleValidator()
validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
edit.setValidator(validator)
```

- 校验器拒绝科学计数法，挡的是按键。粘贴进来的坏文本仍要由`parse_float`处理，失败时得到`nan`。`textChanged` 在每次修改后做位姿检查并重画。

- `QComboBox` 是下拉框
- `addItem(显示文字, 内部数据)` 把给人看的字和程序用的值分开
- `currentData()` 取出内部值。准备页用它存品牌名和 `"box"` / `"cylinder"`。`findData` 按内部值找行号，打开已有目录时把下拉框设回保存的品牌。`currentIndexChanged` 在换选项时触发。
- 墙角编号那个框`setEditable(True)`，既能选已有编号，也能手打`corner1`。
- 读内容用 `currentText()`，变化信号是 `currentTextChanged`。`setToolTip` 把悬停说明设在控件上
- `QGroupBox` 是带标题的框。构造时传入标题，再往里面放一个布局：

```python
brand_box = QtWidgets.QGroupBox("相机品牌 / 型号（共用 FOV 等属性）")
brand_layout = QtWidgets.QVBoxLayout(brand_box)
```

- 准备页的品牌、安装位置、机器人外形，采集页的测量、检查、推荐位姿，都用它把侧栏分成几块。
- `QPlainTextEdit`是多行纯文本。日志和结果页的`URDF`都用它，并且`setReadOnly(True)`
- 等宽字体来自`QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)`，再`setFont`
- 日志`setMaximumBlockCount(5000)`，超出后丢掉最旧的行。追加用`appendPlainText`，整段替换用`setPlainText`，复制时用 `toPlainText()`

#### 列表、表格和页签

- `QListWidget` 是一列条目。准备页用它列安装位置，墙角页用它列推荐位姿
- `setSelectionMode(QAbstractItemView.SingleSelection)` 限制一次只能选一行
- 每个条目是 `QListWidgetItem`。显示文字可以含换行。程序要记住的名字不写在文字里，而是：

```python
item.setData(QtCore.Qt.UserRole, mount.name)
item.setSizeHint(QtCore.QSize(0, 64))
```

- `UserRole` 是 Qt 留给程序的存储槽，界面上不显示。选中变化走 `currentRowChanged`，用 `currentItem().data(Qt.UserRole)` 取回名字。
- `setCurrentRow` 从三维图点选之后同步列表。
- 推荐位姿的第一行是说明，不是可点的目标。`setFlags(Qt.NoItemFlags)` 去掉启用、可选，双击时再看 `ItemIsEnabled` 决定要不要填表。双击信号是 `itemDoubleClicked`。`setMaximumHeight(110)` 让这个列表不要把侧栏撑得太高。
- `QTableWidget` 是行列格子。三处用法：
  1. 墙角、标定球的已采集位姿：部分列可编辑，改完写入 `measurements.yaml`
  2. 标定结果：只读，由 `fill_table` 整表重填
  3. 结果页的外参摘要：只读，并 `setMaximumHeight(150)`

- 共同设置是 `verticalHeader().hide()` 隐藏行号。位姿表再加：

```python
table.setSelectionBehavior(QtCore.QAbstractItemView.SelectRows)       # 一点选中整行
table.setSelectionMode(QtCore.QAbstractItemView.SingleSelection)
table.itemChanged.connect(self.table_edited)                          # 格子内容变了
table.itemSelectionChanged.connect(self.redraw)                       # 墙角页用选中行重画
```

- `selectionModel().selectedRows()` 取选中的行
- `selectRow(row)` 选中某一行。重填时 `clear()` 会连表头一起清掉，所以接着 `setColumnCount`、`setHorizontalHeaderLabels`、`setRowCount`，再逐格 `setItem`。`resizeColumnsToContents()` 按文字调列宽

每个格子是 `QTableWidgetItem`。名称列去掉可编辑标志：

```python
item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
```

“启用”列换成勾选框。必须带上这几个标志，否则没有勾选框，或者有勾选框但不能点、不能被选成一行：

```python
item.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
item.setCheckState(QtCore.Qt.Checked if record.enable else QtCore.Qt.Unchecked)
```

读回时比较 `checkState() == Qt.Checked`。检查列用 `setForeground(QColor(...))` 上色，`setToolTip` 放下完整的采集日志。`fill_table` 把结果页和标定页的表统一做成不可编辑。

- `QTabWidget` 是页签。数据采集页是“墙角 / 标定球 / 地面”，标定页是“墙角标定 / z 标定 / 地面标定”，标定结果里每种表也是一个页签。某个安装位置不用的页签用 `setTabEnabled` 变灰。
- `addTab(控件, 标题)` 加入，`currentWidget()` 是当前那一页，`currentIndex()` / `setCurrentIndex` 按编号切换。某个安装位置不做球时 `setTabEnabled(1, False)` 把页签变灰。`setTabToolTip` 给“位姿调整”那个页签加悬停说明。

#### 对话框

- 这几个调用会停住当前函数，直到用户关掉对话框。事件循环仍在跑，所以窗口不会整死，但这段 Python 代码不会继续往下走
- `QMessageBox.question` 是 Yes/No。换相机、测量值可疑、删除位姿、退出时还有工具在跑，都用它。返回值要和 `QMessageBox.Yes` 比较。`warning` 报告采集失败或 ROS 没连上，`information` 报告已经保存但墙面没分开，`critical` 报告 `measurements.yaml` 读不了。第一个参数是父控件，对话框会居中在它上面
- `QInputDialog.getText` 问新建目录的路径，返回 `(文字, 是否确定)`。取消时第二个值是假
- `QFileDialog.getExistingDirectory` 选择已有采集目录
- `QFileDialog.getSaveFileName` 把 URDF 另存为文件，返回 `(路径, 选中的过滤器)`，路径为空表示取消。过滤器字符串是 `"XML (*.xml *.urdf *.xacro);;所有文件 (*)"`

#### 和这些控件一起用的类型

- 下面几个不是 `QWidget`，但离开它们，上面的控件在这个程序里跑不起来。
- `QTimer` 挂在主窗口上，`timeout` 接到 `tick`。`start(毫秒)` 之后大约每 0.5 秒刷新一次点云和 ROS 状态，不占用按钮回调。
- `QProcess` 跑 `rosrun`。`start(程序, 参数列表)` 立即返回，输出和结束通过信号送回界面，窗口因此不会冻住。
- `MergedChannels` 把标准错误并进标准输出。
- `readyReadStandardOutput` 有新输出时读取，`finished` 在进程结束时带上退出码，`errorOccurred` 里用 `FailedToStart` 识别程序没启动。
- `deleteLater()` 让 Qt 在这一轮事件处理完后再销毁进程对象。
- `ToolRunner` 继承 `QObject` 而不是 `QWidget`：它要发信号，但没有外观。自定义信号写成类属性：

```python
finished = QtCore.pyqtSignal(int, str)
busy_changed = QtCore.pyqtSignal(bool)
```

- `emit(...)` 时，所有 `connect` 过的函数都会被调用。忙闲变化用来刷新按钮，进程结束再调用这一次采集或标定登记的回调。
- `QtCore.QSize` 只在列表项上设过一次高度
- `QtCore.Qt`下面是标志和枚举，不是控件：`ItemIsEditable`、`UserRole`、`BottomDockWidgetArea`、`Vertical` 都从这里来

#### 嵌进布局的图

- `views.py` 里的 `SetupView`、`PlotCanvas` 继承`Matplotlib`的 `FigureCanvasQTAgg`。这个类是 `QWidget` 的子类，所以 `splitter.addWidget(self.view)` 和放入按钮是同一种操作。图的重画调用 `draw_idle()`，真正绘制推迟到事件循环空闲时；同一次刷新里多次调用会并成一次。
