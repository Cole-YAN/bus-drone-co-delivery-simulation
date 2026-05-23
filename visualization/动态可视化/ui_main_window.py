# visualization/动态可视化/ui_main_window.py
"""主窗口 - 纯绝对定位，浮动面板覆盖全屏地图"""

import sys
import os
from PyQt5.QtWidgets import (QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                             QPushButton, QSlider, QLabel, QComboBox, QCheckBox,
                             QFrame, QGraphicsDropShadowEffect, QSizePolicy)
from PyQt5.QtCore import Qt, QTimer
from styles import *
def get_base_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        # 当前文件在 visualization/动态可视化/ 下，向上三级到项目根目录
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from map_canvas import MapCanvas
from data_processor import DataProcessor
from dialogs import DetailDialog

ROOT_PATH = get_base_dir()
OUTPUTS_DIR = os.path.join(ROOT_PATH, "outputs")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("公交-无人机协同配送仿真")
        self.resize(1400, 900)
        self.setStyleSheet(f"background-color: {BG_COLOR};")

        self.processor = DataProcessor()
        self.current_time = 0.0
        self.max_time = 0.0
        self.is_playing = False
        self.speed_factor = 1

        self.timer = QTimer()
        self.timer.timeout.connect(self._next_frame)

        # 管理非模态弹窗
        self.open_dialogs = {}

        self.legend_expanded = False  # 图例是否展开

        self._init_ui()
        self._build_legend()
        self._scan_experiments()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        # 右上角时钟（字体27）
        self.clock_label = QLabel("0:00", central)
        self.clock_label.setStyleSheet(f"""
            QLabel {{
                background-color: rgba(255, 255, 255, 0.92);
                color: #2c3e50;
                border: 1px solid rgba(0, 0, 0, 0.08);
                border-radius: 12px;
                padding: 10px 20px;
                font-family: {FONT_FAMILY};
                font-size: 27px;
                font-weight: 700;
                letter-spacing: 0.5px;
            }}
        """)
        self.clock_label.setAlignment(Qt.AlignCenter)

        # 添加阴影
        from PyQt5.QtWidgets import QGraphicsDropShadowEffect
        clock_shadow = QGraphicsDropShadowEffect(self)
        clock_shadow.setBlurRadius(12)
        clock_shadow.setOffset(0, 2)
        clock_shadow.setColor(Qt.gray)
        self.clock_label.setGraphicsEffect(clock_shadow)

        self.canvas = MapCanvas(central)
        self.canvas.setGeometry(0, 0, self.width(), self.height())

        # 阴影生成函数（每个控件独立阴影）
        def create_shadow(offset_y):
            shadow = QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(12)
            shadow.setOffset(0, offset_y)
            shadow.setColor(Qt.gray)
            return shadow

        # ---------- 顶部一体化悬浮栏 ----------
        self.top_bar = QFrame(central)
        self.top_bar.setObjectName("topBar")
        self.top_bar.setStyleSheet(f"""
            #topBar {{
                background-color: #ffffff;
                border: 1px solid rgba(0, 0, 0, 0.06);
                border-radius: 14px;
            }}
        """)
        self.top_bar.setGraphicsEffect(create_shadow(1))

        top_layout = QHBoxLayout(self.top_bar)
        top_layout.setContentsMargins(18, 10, 18, 10)
        top_layout.setSpacing(14)

        self.exp_combo = QComboBox()
        self.exp_combo.setMinimumWidth(300)
        self.view_combo = QComboBox()
        self.view_combo.addItems(["全线", "局部"])
        self.name_check = QCheckBox("显示名称")
        self.name_check.setStyleSheet(CHECKBOX_STYLE)  # 确保复选框字体正确

        label_exp = QLabel("算例:")
        label_exp.setStyleSheet(LABEL_STYLE)
        top_layout.addWidget(label_exp)
        top_layout.addWidget(self.exp_combo)
        top_layout.addStretch(1)

        label_view = QLabel("视角:")
        label_view.setStyleSheet(LABEL_STYLE)  # 修正：之前错误地设置了 label_exp
        top_layout.addWidget(label_view)
        top_layout.addWidget(self.view_combo)
        top_layout.addStretch(1)
        top_layout.addWidget(self.name_check)

        # ---------- 底部三个独立悬浮框 ----------
        # 通用样式
        bottom_bar_style = f"""
            #floatBar {{
                background-color: #ffffff;
                border: 1px solid rgba(0, 0, 0, 0.06);
                border-radius: 14px;
            }}
        """

        # 底部框1：播放 + 进度条 + 时间
        self.bottom_bar1 = QFrame(central)
        self.bottom_bar1.setObjectName("floatBar")
        self.bottom_bar1.setStyleSheet(bottom_bar_style)
        self.bottom_bar1.setGraphicsEffect(create_shadow(-1))
        bot1_layout = QHBoxLayout(self.bottom_bar1)
        bot1_layout.setContentsMargins(14, 10, 14, 10)  # 统一内边距
        bot1_layout.setSpacing(10)
        self.play_btn = QPushButton("播放")
        self.play_btn.clicked.connect(self._toggle_play)
        self.progress_slider = QSlider(Qt.Horizontal)
        self.progress_slider.setMinimum(0)
        self.progress_slider.setMaximum(1000)
        self.progress_slider.setMinimumWidth(200)  # 限制最小宽度，但不占用过多空间
        self.progress_slider.setMaximumWidth(600)  # 最大宽度，防止过长
        self.progress_slider.sliderPressed.connect(self._on_slider_pressed)
        self.progress_slider.sliderReleased.connect(self._on_slider_released)
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setMinimumWidth(150)
        self.time_label.setAlignment(Qt.AlignCenter)
        bot1_layout.addWidget(self.play_btn)
        bot1_layout.addWidget(self.progress_slider, 1)
        bot1_layout.addWidget(self.time_label)

        # 底部框2：速度: + 倍速下拉框
        self.bottom_bar2 = QFrame(central)
        self.bottom_bar2.setObjectName("floatBar")
        self.bottom_bar2.setStyleSheet(bottom_bar_style)
        self.bottom_bar2.setGraphicsEffect(create_shadow(-1))
        bot2_layout = QHBoxLayout(self.bottom_bar2)
        bot2_layout.setContentsMargins(14, 10, 14, 10)
        bot2_layout.setSpacing(8)
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.5×", "1×", "2×", "5×", "10×", "20×", "50×"])
        self.speed_combo.setCurrentText("1×")
        label_speed = QLabel("速度:")
        label_speed.setStyleSheet(LABEL_STYLE)  # 修正：之前错误地设置了 label_exp
        bot2_layout.addWidget(label_speed)
        bot2_layout.addWidget(self.speed_combo)

        # 底部框3：已配送（数字带底框）
        self.bottom_bar3 = QFrame(central)
        self.bottom_bar3.setObjectName("floatBar")
        self.bottom_bar3.setStyleSheet(bottom_bar_style)
        self.bottom_bar3.setGraphicsEffect(create_shadow(-1))
        bot3_layout = QHBoxLayout(self.bottom_bar3)
        bot3_layout.setContentsMargins(14, 10, 14, 10)
        bot3_layout.setSpacing(6)
        bot3_layout.setAlignment(Qt.AlignCenter)
        self.status_prefix_label = QLabel("已配送：")
        self.status_prefix_label.setStyleSheet(LABEL_STYLE)  # 修正：添加透明背景、正确字体
        self.status_value_label = QLabel("0/0")
        self.status_value_label.setStyleSheet(f"""
            background-color: #dbeafe;
            color: #1e40af;
            border-radius: 8px;
            padding: 4px 16px;
            font-weight: bold;
            font-size: 22px;
            font-family: {FONT_FAMILY};
        """)
        self.status_value_label.setAlignment(Qt.AlignCenter)
        bot3_layout.addWidget(self.status_prefix_label)
        bot3_layout.addWidget(self.status_value_label)

        # 应用样式
        self.play_btn.setStyleSheet(BUTTON_STYLE)
        self.speed_combo.setStyleSheet(COMBO_STYLE)
        self.exp_combo.setStyleSheet(COMBO_STYLE)
        self.view_combo.setStyleSheet(f"""
            QComboBox {{
                background-color: #ffffff;
                color: {TEXT_COLOR};
                border: 1px solid {PANEL_BORDER};
                border-radius: {BORDER_RADIUS}px;
                padding: 8px 16px;
                font-size: 20px;
                font-family: {FONT_FAMILY};
            }}
            QComboBox:hover {{
                border-color: #2b6ef0;
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 28px;
                border-left: 1px solid {PANEL_BORDER};
                border-top-right-radius: {BORDER_RADIUS}px;
                border-bottom-right-radius: {BORDER_RADIUS}px;
            }}
            QComboBox QAbstractItemView {{
                background-color: #ffffff;
                color: {TEXT_COLOR};
                selection-background-color: #e8f0fe;
                selection-color: {TEXT_COLOR};
                border: 1px solid {PANEL_BORDER};
                border-radius: 4px;
                font-size: 20px;
            }}
        """)
        self.time_label.setStyleSheet(LABEL_STYLE)
        self.name_check.setStyleSheet(CHECKBOX_STYLE)
        self.progress_slider.setStyleSheet(SLIDER_STYLE)

        # 信号连接
        self.exp_combo.currentIndexChanged.connect(self._on_exp_selected)
        self.view_combo.currentTextChanged.connect(self._on_view_changed)
        self.name_check.stateChanged.connect(self._on_name_toggle)
        self.speed_combo.currentTextChanged.connect(self._on_speed_changed)

        self._reposition_bars()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.canvas.setGeometry(0, 0, self.width(), self.height())
        self._reposition_bars()

    def _reposition_bars(self):
        margin = 14
        top_bar_height = 60  # 顶部一体栏高度
        bottom_bar_height = 66  # 底部框高度
        spacing = 20  # 底部模块间距
        clock_width = 200  # 右上角时钟宽度（可容纳三位数分钟）
        clock_height = 40

        # ----- 顶部栏（一体化） -----
        bar_width = min(850, self.width() - 2 * margin)
        self.top_bar.setGeometry(margin, margin, bar_width, top_bar_height)

        # ----- 底部三个框 -----
        # 固定右边两个框的宽度，确保内容完整显示
        bot2_w = 180  # 速度选择框（"速度: " + 下拉框）
        bot3_w = 220  # 已配送框（"已配送： 12/20" 带蓝色底框）

        # 模块1（播放进度条）占据剩余空间，但保持最小可用宽度
        bot1_w = self.width() - 2 * margin - bot2_w - bot3_w - 2 * spacing
        bot1_w = max(bot1_w, 300)  # 进度条模块最小宽度，防止过度压缩

        # 如果总宽度仍然不够（窗口极小），则压缩间距并允许 bot1 更小
        if bot1_w + bot2_w + bot3_w + 2 * spacing > self.width() - 2 * margin:
            spacing = max(4, (self.width() - 2 * margin - bot2_w - bot3_w - 300) // 2)
            bot1_w = self.width() - 2 * margin - bot2_w - bot3_w - 2 * spacing

        bot_x = margin
        self.bottom_bar1.setGeometry(bot_x, self.height() - bottom_bar_height - margin,
                                     bot1_w, bottom_bar_height)
        bot_x += bot1_w + spacing
        self.bottom_bar2.setGeometry(bot_x, self.height() - bottom_bar_height - margin,
                                     bot2_w, bottom_bar_height)
        bot_x += bot2_w + spacing
        self.bottom_bar3.setGeometry(bot_x, self.height() - bottom_bar_height - margin,
                                     bot3_w, bottom_bar_height)

        # 右上角时钟
        self.clock_label.setGeometry(
            self.width() - margin - clock_width,
            margin + (top_bar_height - clock_height) // 2,
            clock_width,
            clock_height
        )

        # 图例（左上角，顶部栏正下方）
        if hasattr(self, 'legend_frame'):
            legend_x = margin
            legend_y = margin + top_bar_height + 10
            self.legend_frame.move(legend_x, legend_y)
            self.legend_frame.raise_()

        # 置顶所有浮动控件
        self.top_bar.raise_()
        for bar in [self.bottom_bar1, self.bottom_bar2, self.bottom_bar3]:
            bar.raise_()
        self.clock_label.raise_()

        # 图例（左上角，顶部栏正下方）
        if hasattr(self, 'legend_frame'):
            legend_x = margin
            legend_y = margin + top_bar_height + 10
            self.legend_frame.move(legend_x, legend_y)
            self.legend_frame.raise_()

        # 置顶所有浮动控件
        self.top_bar.raise_()
        for bar in [self.bottom_bar1, self.bottom_bar2, self.bottom_bar3]:
            bar.raise_()
        self.clock_label.raise_()

    # ====================== 以下全部保持不变 ======================
    def _scan_experiments(self):
        self.exp_combo.blockSignals(True)
        self.exp_combo.clear()

        # 需要扫描的两个实验子目录
        sub_dirs = ["exp1_algorithm_validation", "exp2_customer_pattern_comparison"]

        for sub in sub_dirs:
            full_path = os.path.join(OUTPUTS_DIR, sub)
            if not os.path.exists(full_path):
                continue
            for name in sorted(os.listdir(full_path)):
                # 匹配实验一：exp1_size_{size}_random
                # 匹配实验二：exp2_size_{size}_{pattern}
                if name.startswith("exp1_size_") or name.startswith("exp2_size_"):
                    # 生成显示名称
                    if name.startswith("exp1_size_"):
                        parts = name.split('_')
                        if len(parts) >= 4:
                            size = parts[2]
                            display = f"{size}客户点 (随机分布)"
                        else:
                            display = name
                    else:  # exp2_size_
                        parts = name.split('_')
                        if len(parts) >= 4:
                            size = parts[2]
                            pattern = parts[3]
                            pattern_name = {"random": "随机", "clustered": "集中", "dispersed": "分散"}.get(pattern,
                                                                                                            pattern)
                            display = f"{size}客户点 ({pattern_name}分布)"
                        else:
                            display = name
                    self.exp_combo.addItem(display, os.path.join(full_path, name))

        self.exp_combo.blockSignals(False)
        if self.exp_combo.count() > 0:
            self.exp_combo.setCurrentIndex(0)
            self._load_experiment()

    def _on_exp_selected(self):
        self._stop()
        self._load_experiment()

    def _load_experiment(self):
        path = self.exp_combo.currentData()
        if not path:
            return
        try:
            self.processor.load_experiment(path)
            self.canvas.set_processor(self.processor)
            # 固定最大时间为 180 分钟（所有算例配送完成时间均小于此值）
            self.max_time = 180.0
            self.current_time = 0.0
            self._update_display()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_value_label.setText(f"加载失败: {e}")

    def _on_view_changed(self, text):
        mode = 'full' if text == '全线' else 'local'
        self.canvas.set_view_mode(mode)

    def _toggle_play(self):
        if self.is_playing:
            self._pause()
        else:
            self._play()

    def _play(self):
        if self.current_time >= self.max_time:
            self.current_time = 0.0
        self.is_playing = True
        self.play_btn.setText("暂停")
        interval = max(10, int(1000 / (self.speed_factor * 20)))
        self.timer.start(interval)

    def _pause(self):
        self.is_playing = False
        self.play_btn.setText("播放")
        self.timer.stop()

    def _stop(self):
        self._pause()
        self.current_time = 0.0
        self.canvas.update_frame(0.0)
        self.progress_slider.setValue(0)
        self._update_display()

    def _next_frame(self):
        try:
            if self.current_time >= self.max_time:
                self._pause()
                return
            self.current_time += 0.05 * self.speed_factor
            self._update_display()
            self._update_progress()
            self._update_status()

            # 驱动所有非模态详情窗口实时刷新
            for dlg in list(self.open_dialogs.values()):
                dlg.refresh(self.current_time)

        except Exception as e:
            print(f"[ERROR] _next_frame: {e}")
            import traceback
            traceback.print_exc()
            self._pause()

    def _update_display(self):
        self.canvas.update_frame(self.current_time)
        cur_str = f"{int(self.current_time // 60):02d}:{int(self.current_time % 60):02d}"
        max_str = f"{int(self.max_time // 60):02d}:{int(self.max_time % 60):02d}" if self.max_time > 0 else "00:00"
        self.time_label.setText(f"{cur_str} / {max_str}")
        # 右上角时钟：分钟:秒钟
        minutes = int(self.current_time)
        seconds = int((self.current_time - minutes) * 60)
        self.clock_label.setText(f"{minutes}:{seconds:02d}")

    def _update_progress(self):
        if self.max_time > 0:
            val = int(self.current_time / self.max_time * 1000)
            self.progress_slider.blockSignals(True)
            self.progress_slider.setValue(min(val, 1000))
            self.progress_slider.blockSignals(False)

    def _update_status(self):
        done = sum(1 for c in self.processor.customers.values() if c['status'] == 'delivered')
        total = len(self.processor.customers)
        self.status_value_label.setText(f"{done}/{total}")

    def _on_slider_pressed(self):
        self._pause()

    def _on_slider_released(self):
        if self.max_time > 0:
            self.current_time = (self.progress_slider.value() / 1000.0) * self.max_time
            self._update_display()

    def _on_speed_changed(self, text):
        factor_map = {"0.5×": 0.5, "1×": 1, "2×": 2, "5×": 5, "10×": 10, "20×": 20, "50×": 50}
        self.speed_factor = factor_map.get(text, 1)
        if self.is_playing:
            self.timer.stop()
            interval = max(10, int(1000 / (self.speed_factor * 20)))
            self.timer.start(interval)

    def _on_name_toggle(self, state):
        self.canvas.set_show_names(state == Qt.Checked)

    def show_detail_dialog(self, info):
        key = f"{info['type']}_{info['id']}"
        if key in self.open_dialogs:
            dlg = self.open_dialogs[key]
            dlg.raise_()
            dlg.activateWindow()
            return

        dlg = DetailDialog(self, info, self.processor, self.current_time)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda: self.open_dialogs.pop(key, None))
        self.open_dialogs[key] = dlg
        dlg.show()

    def closeEvent(self, event):
        self._stop()
        for dlg in list(self.open_dialogs.values()):
            dlg.close()
        self.open_dialogs.clear()
        event.accept()

    # ====================== 新增图例相关方法 ======================
    def _build_legend(self):
        central = self.centralWidget()

        # 图例整体框架
        self.legend_frame = QFrame(central)
        self.legend_frame.setObjectName("legendFrame")
        self.legend_frame.setStyleSheet(f"""
            #legendFrame {{
                background-color: rgba(255, 255, 255, 0.94);
                border: 1px solid rgba(0, 0, 0, 0.06);
                border-radius: 12px;
            }}
        """)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(10)
        shadow.setOffset(0, 2)
        shadow.setColor(Qt.gray)
        self.legend_frame.setGraphicsEffect(shadow)
        self.legend_frame.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

        # 主布局
        self.legend_layout = QVBoxLayout(self.legend_frame)
        self.legend_layout.setContentsMargins(0, 0, 0, 0)
        self.legend_layout.setSpacing(0)

        # 标题按钮
        self.legend_title_btn = QPushButton("图例")
        self.legend_title_btn.setCheckable(True)
        self.legend_title_btn.setStyleSheet(f"""
            QPushButton {{
                text-align: left;
                padding: 10px 20px;
                border: none;
                background: transparent;
                font-weight: normal;
                font-size: 22px;
                color: {TEXT_COLOR};
                font-family: "Microsoft YaHei";
                border-top-left-radius: 12px;
                border-top-right-radius: 12px;
            }}
            QPushButton:hover {{
                background-color: rgba(0,0,0,0.02);
            }}
        """)
        self.legend_title_btn.clicked.connect(self._toggle_legend)
        self.legend_layout.addWidget(self.legend_title_btn)

        # 内容区域（初始隐藏）
        self.legend_content = QWidget()
        self.legend_content.setVisible(False)
        content_layout = QHBoxLayout(self.legend_content)
        content_layout.setContentsMargins(16, 12, 16, 16)
        content_layout.setSpacing(50)  # 左右两列间距

        # 图例项（共8项，左4右4）
        items = [
            ("─", "#2b6ef0", "公交线路"),
            ("■", "#2b6ef0", "公交站点"),
            ("◆", "#f0883e", "公交车(装货)"),
            ("◆", "#6f42c1", "公交车(附挂)"),
            ("◆", "#999999", "公交车(不参与)"),
            ("▲", "#000000", "无人机"),
            ("●", "#e0e0e0", "客户待配送"),
            ("●", "#27ae60", "客户已配送"),
        ]

        left_items = items[:4]
        right_items = items[4:]

        def create_column(item_list):
            col_vbox = QVBoxLayout()
            col_vbox.setSpacing(0)  # 行间距紧凑一点
            for icon_char, color, desc in item_list:
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(0)  # 图标与文字间距

                # 设置不同符号的字体大小
                if icon_char == "▲":
                    font_size = 22
                elif icon_char == "◆":
                    font_size = 38  # 菱形增大到38
                else:
                    font_size = 32  # 横线、矩形、圆形

                icon_label = QLabel(icon_char)
                icon_label.setStyleSheet(f"""
                    color: {color};
                    font-size: {font_size}px;
                    font-family: 'Microsoft YaHei';
                    font-weight: bold;
                """)
                icon_label.setFixedWidth(50)  # 固定宽度，保证对齐（菱形更大，宽度加宽）
                icon_label.setAlignment(Qt.AlignCenter)

                text_label = QLabel(desc)
                text_label.setStyleSheet("""
                    color: #555;
                    font-size: 20px;
                    font-family: 'Microsoft YaHei';
                """)
                text_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

                row_layout.addWidget(icon_label)
                row_layout.addWidget(text_label)
                row_layout.addStretch()
                col_vbox.addWidget(row_widget)
            return col_vbox

        left_vbox = create_column(left_items)
        right_vbox = create_column(right_items)

        content_layout.addLayout(left_vbox)
        content_layout.addLayout(right_vbox)
        self.legend_layout.addWidget(self.legend_content)

    def _toggle_legend(self):
        self.legend_expanded = not self.legend_expanded
        self.legend_content.setVisible(self.legend_expanded)
        self.legend_frame.adjustSize()
        self._reposition_bars()