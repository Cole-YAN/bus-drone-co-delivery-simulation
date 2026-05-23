# visualization/动态可视化/dialogs.py
"""详情弹窗 - 现代卡片式设计，实时更新"""

import math
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QGroupBox, QScrollArea, QWidget, QGridLayout,
                             QSizePolicy)   # 新增
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from styles import *


def haversine_distance(lon1, lat1, lon2, lat2):
    R = 6371.0
    dlon = math.radians(lon2 - lon1)
    dlat = math.radians(lat2 - lat1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


class DetailDialog(QDialog):
    def __init__(self, parent, info, processor, current_time):
        super().__init__(parent)
        self.setWindowTitle("详情")
        self.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setMinimumWidth(600)
        self.setMaximumWidth(750)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)

        self.info = info
        self.processor = processor
        self.current_time = current_time

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(24, 20, 24, 20)
        self.main_layout.setSpacing(16)

        self.build_content()
        self.adjustSize()

        self.setStyleSheet(f"""
            QDialog {{
                background-color: #ffffff;
                border: 1px solid #dcdfe6;
                border-radius: 0px;
            }}
            QGroupBox {{
                background-color: #f7f8fc;
                border: 1px solid #e8ecf1;
                border-radius: 12px;
                margin-top: 16px;
                padding-top: 28px;
                font-family: {FONT_FAMILY};
                font-size: 20px;
                color: #1e293b;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 20px;
                padding: 0 12px;
                color: #2563eb;
                font-weight: 700;
                font-size: 24px;
            }}
            QLabel {{
                font-family: {FONT_FAMILY};
                font-size: 20px;
                color: #334155;
                background: transparent;
            }}
        """)

    def build_content(self):
        """根据 info 类型构建所有内容"""
        # 清空旧内容
        while self.main_layout.count():
            child = self.main_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        if self.info['type'] == 'drone':
            self.build_drone()
        elif self.info['type'] == 'bus':
            self.build_bus()
        elif self.info['type'] == 'customer':
            self.build_customer()

        # 注意：此处不再调用 self.adjustSize()

    # -------------------------------------------
    # 无人机详情
    # -------------------------------------------
    def build_drone(self):
        drone_id = self.info['id']
        flight = next((f for f in self.processor.drone_flights if f['id'] == drone_id), None)
        if not flight:
            self.add_label(QLabel("数据丢失"), bold=True)
            return

        status = self._calc_drone_status(flight)

        status_colors = {
            '待起飞': ('#64748b', '#f1f5f9'),
            '配送中': ('#92400e', '#fef3c7'),
            '悬停': ('#5b21b6', '#ede9fe'),
            '已附挂': ('#065f46', '#d1fae5'),
            '已回收': ('#2c3e50', '#ecf0f1')  # 新增
        }
        text_color, bg_color = status_colors.get(status, ('#1e40af', '#dbeafe'))

        # 基础信息组
        group = QGroupBox("无人机信息")
        grid = QGridLayout()
        grid.setSpacing(8)

        self.add_grid_row(grid, 0, "ID", str(drone_id))
        self.add_grid_row(grid, 1, "状态", status, text_color, bg_color)

        if status == '配送中':
            self.add_grid_row(grid, 2, "当前速度", self.calc_speed(flight))
        else:
            self.add_grid_row(grid, 2, "当前速度", "—")

        if status in ('待起飞', '已附挂'):
            self.add_grid_row(grid, 3, "已飞里程", "—")
        else:
            self.add_grid_row(grid, 3, "已飞里程", self.calc_distance(flight))

        group.setLayout(grid)
        self.main_layout.addWidget(group)

        # 配送进度组（标签-值列，两列等宽）
        progress_group = QGroupBox("配送进度")
        progress_grid = QGridLayout()
        progress_grid.setSpacing(8)
        progress_grid.setColumnStretch(0, 1)
        progress_grid.setColumnStretch(1, 1)

        delivered, pending = self.get_customer_lists(flight['path'])

        # 已配送客户行
        key_done = QLabel("已配送")
        key_done.setStyleSheet("font-weight: normal; color: #555555; font-size: 20px;")
        done_widget = QWidget()
        done_widget.setStyleSheet("background: transparent;")
        done_layout = QHBoxLayout(done_widget)
        done_layout.setContentsMargins(0, 0, 0, 0)
        done_layout.setSpacing(6)
        if delivered:
            for cid in delivered:
                lbl = QLabel(str(cid))
                lbl.setStyleSheet("""
                    background-color: #d1fae5;
                    color: #065f46;
                    border-radius: 4px;
                    padding: 4px 14px;
                    font-weight: bold;
                    font-size: 20px;
                """)
                lbl.setAlignment(Qt.AlignCenter)
                done_layout.addWidget(lbl)
        else:
            lbl = QLabel("—")
            lbl.setStyleSheet("color: #999; font-size: 20px;")
            done_layout.addWidget(lbl)
        done_layout.addStretch()
        progress_grid.addWidget(key_done, 0, 0, Qt.AlignTop)
        progress_grid.addWidget(done_widget, 0, 1)

        # 待配送客户行
        key_pend = QLabel("待配送")
        key_pend.setStyleSheet("font-weight: normal; color: #555555; font-size: 20px;")
        pend_widget = QWidget()
        pend_widget.setStyleSheet("background: transparent;")
        pend_layout = QHBoxLayout(pend_widget)
        pend_layout.setContentsMargins(0, 0, 0, 0)
        pend_layout.setSpacing(6)
        if pending:
            for cid in pending:
                lbl = QLabel(str(cid))
                lbl.setStyleSheet("""
                    background-color: #f1f5f9;
                    color: #64748b;
                    border-radius: 4px;
                    padding: 4px 14px;
                    font-weight: bold;
                    font-size: 20px;
                """)
                lbl.setAlignment(Qt.AlignCenter)
                pend_layout.addWidget(lbl)
        else:
            lbl = QLabel("—")
            lbl.setStyleSheet("color: #999; font-size: 20px;")
            pend_layout.addWidget(lbl)
        pend_layout.addStretch()
        progress_grid.addWidget(key_pend, 1, 0, Qt.AlignTop)
        progress_grid.addWidget(pend_widget, 1, 1)

        progress_group.setLayout(progress_grid)
        self.main_layout.addWidget(progress_group)

    # -------------------------------------------
    # 公交车详情
    # -------------------------------------------
    def build_bus(self):
        bus_id = self.info['id']
        schedule = self.processor.bus_schedule.get(bus_id)
        if not schedule:
            self.add_label(QLabel("无时刻表数据"), bold=True)
            return

        stations = list(schedule.keys())
        times = list(schedule.values())

        # ========== 线路信息组 ==========
        route_group = QGroupBox("线路信息")
        route_layout = QVBoxLayout()
        route_layout.setSpacing(8)
        route_layout.setContentsMargins(20, 24, 20, 24)
        route_layout.setAlignment(Qt.AlignTop)

        # 前两行网格，并包含"分配的无人机集合"标题
        info_grid = QGridLayout()
        info_grid.setSpacing(8)

        # 在 build_bus 方法中，找到以下代码块：
        drone_info = self.get_bus_drone_info(bus_id)

        display_type = drone_info['type']  # 直接使用

        color_map = {
            '装载货物': ('#92400e', '#fef3c7'),
            '附挂无人机': ('#5b21b6', '#ede9fe'),
            '不参与配送': ('#64748b', '#f1f5f9')
        }
        fg, bg = color_map.get(display_type, ('#1e40af', '#dbeafe'))

        self.add_grid_row(info_grid, 0, "公交车编号", bus_id)
        self.add_grid_row(info_grid, 1, "参与状态", display_type, fg, bg)

        # 将“分配的无人机集合”标题居中显示
        drone_title = QLabel("分配的无人机集合")
        drone_title.setStyleSheet(
            "font-weight: normal; font-size: 20px; color: #555555; margin-top: 8px;")
        drone_title.setAlignment(Qt.AlignCenter)  # 居中对齐
        info_grid.addWidget(drone_title, 2, 0, 1, 2)  # 行2，列0，跨2列

        route_layout.addLayout(info_grid)

        # 无人机网格（ID 常规、状态加粗、高度统一）
        if drone_info['drones']:
            drones_widget = QWidget()
            drones_widget.setStyleSheet("background: transparent;")
            grid = QGridLayout(drones_widget)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(18)
            grid.setVerticalSpacing(12)

            max_cols = 3
            status_colors = {
                '待起飞': ('#64748b', '#f1f5f9'),
                '配送中': ('#92400e', '#fef3c7'),
                '悬停': ('#5b21b6', '#ede9fe'),
                '已附挂': ('#065f46', '#d1fae5'),
                '已回收': ('#2c3e50', '#ecf0f1')  # 新增
            }

            for idx, d in enumerate(drone_info['drones']):
                status = drone_info['status_map'].get(d, '未知')
                row_idx = idx // max_cols
                col_idx = idx % max_cols
                display_id = f"D{d} " if d < 10 else f"D{d}"

                item_widget = QWidget()
                item_widget.setFixedWidth(150)
                item_layout = QHBoxLayout(item_widget)
                item_layout.setContentsMargins(0, 0, 0, 0)
                item_layout.setSpacing(8)

                # 无人机 ID：常规字重
                id_label = QLabel(display_id)
                id_label.setStyleSheet("font-size: 20px; color: #1e293b; font-weight: normal;")
                id_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

                # 状态标签：加粗，固定高度
                fg, bg = status_colors.get(status, ('#333', '#f1f5f9'))
                status_label = QLabel(status)
                status_label.setFixedWidth(90)
                status_label.setFixedHeight(30)
                status_label.setAlignment(Qt.AlignCenter)
                status_label.setStyleSheet(f"""
                    QLabel {{
                        background-color: {bg};
                        color: {fg};
                        border: 1px solid {fg}40;
                        border-radius: 6px;
                        padding: 0px 8px;
                        font-size: 20px;
                        font-weight: bold;
                    }}
                """)

                item_layout.addWidget(id_label)
                item_layout.addWidget(status_label)
                grid.addWidget(item_widget, row_idx, col_idx)

            route_layout.addWidget(drones_widget)
        else:
            no_drone = QLabel("无")
            no_drone.setStyleSheet("font-size: 20px; color: #334155;")
            no_drone.setAlignment(Qt.AlignCenter)
            route_layout.addWidget(no_drone)

        route_group.setLayout(route_layout)
        route_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.main_layout.addWidget(route_group)

        # ========== 预计到站时间组 ==========
        if stations:
            stop_group = QGroupBox("预计到站时间")
            stop_layout = QVBoxLayout()
            stop_layout.setSpacing(12)
            stop_layout.setContentsMargins(20, 24, 20, 24)
            stop_layout.setAlignment(Qt.AlignTop)

            current_seg = 0
            if self.current_time < times[0]:
                current_seg = 0
            elif self.current_time >= times[-1]:
                current_seg = len(times) - 1
            else:
                for i in range(len(times) - 1):
                    if times[i] <= self.current_time <= times[i + 1]:
                        current_seg = i
                        break

            if current_seg >= len(stations) - 1:
                end_widget = QWidget()
                end_widget.setFixedHeight(42)
                end_layout = QHBoxLayout(end_widget)
                end_layout.setContentsMargins(10, 4, 10, 4)
                end_label = QLabel("车辆已结束行程")
                end_label.setStyleSheet("font-size: 20px; color: #6b7280; font-weight: bold;")
                end_label.setAlignment(Qt.AlignCenter)
                end_layout.addWidget(end_label)
                stop_layout.addWidget(end_widget)
            else:
                for i in range(current_seg, min(current_seg + 5, len(stations))):
                    s_name = stations[i]
                    arr_time = times[i]
                    row_bg = QWidget()
                    row_bg.setFixedHeight(42)
                    row_layout = QHBoxLayout(row_bg)
                    row_layout.setContentsMargins(10, 4, 10, 4)

                    if i == current_seg:
                        row_bg.setStyleSheet("background-color: #dbeafe; border-radius: 6px;")
                        name_style = "font-size: 20px; color: #1e40af; font-weight: bold;"
                        time_style = "font-size: 20px; color: #1e40af; font-weight: bold;"
                    elif i == current_seg + 1:
                        row_bg.setStyleSheet("background-color: #e2e8f0; border-radius: 6px;")
                        name_style = "font-size: 20px; color: #334155;"
                        time_style = "font-size: 20px; color: #64748b;"
                    else:
                        row_bg.setStyleSheet("background: transparent;")
                        name_style = "font-size: 20px; color: #334155;"
                        time_style = "font-size: 20px; color: #64748b;"

                    name_label = QLabel(s_name)
                    name_label.setStyleSheet(name_style)
                    time_label = QLabel(f"{arr_time:.1f} 分钟")
                    time_label.setStyleSheet(time_style)
                    time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

                    row_layout.addWidget(name_label, 1)
                    row_layout.addWidget(time_label)
                    stop_layout.addWidget(row_bg)

            stop_group.setLayout(stop_layout)
            self.main_layout.addWidget(stop_group)


    # -------------------------------------------
    # 客户点详情
    # -------------------------------------------
    def build_customer(self):
        cid = self.info['id']
        cust = self.processor.customers.get(cid)
        if not cust:
            self.add_label(QLabel("数据丢失"), bold=True)
            return

        status = self.processor.customers[cid].get('status', 'pending')
        status_text = "已配送" if status == 'delivered' else "待配送"

        # 状态颜色：已配送绿，待配送灰
        if status == 'delivered':
            text_color, bg_color = '#065f46', '#d1fae5'  # 绿
        else:
            text_color, bg_color = '#64748b', '#f1f5f9'  # 灰

        group = QGroupBox("客户信息")
        grid = QGridLayout()
        grid.setSpacing(6)

        self.add_grid_row(grid, 0, "ID", str(cid))
        self.add_grid_row(grid, 1, "状态", status_text, text_color, bg_color)
        self.add_grid_row(grid, 2, "经度", f"{cust['lon']:.6f}")
        self.add_grid_row(grid, 3, "纬度", f"{cust['lat']:.6f}")

        group.setLayout(grid)
        self.main_layout.addWidget(group)

    # ========== 辅助方法 ==========
    def add_label(self, label, bold=False):
        if bold:
            font = label.font()
            font.setBold(True)
            label.setFont(font)
        self.main_layout.addWidget(label)

    def add_grid_row(self, grid, row, key, value, value_color=None, bg_color=None):
        key_label = QLabel(key)
        key_label.setStyleSheet("font-weight: normal; color: #555555; font-size: 20px;")
        val_label = QLabel(value)
        if bg_color is None:
            bg_color = '#dbeafe'
        if value_color is None:
            value_color = '#1e40af'
        val_label.setStyleSheet(f"""
            background-color: {bg_color};
            color: {value_color};
            border-radius: 4px;
            padding: 4px 16px;
            font-weight: bold;
            font-size: 20px;
        """)
        val_label.setAlignment(Qt.AlignCenter)
        grid.addWidget(key_label, row, 0)
        grid.addWidget(val_label, row, 1)

    def calc_speed(self, flight):
        path = flight['path']
        # 定位当前段
        seg_idx = -1
        for i in range(len(path) - 1):
            if path[i]['time'] <= self.current_time <= path[i + 1]['time']:
                seg_idx = i
                break
        if seg_idx >= 0:
            d = haversine_distance(path[seg_idx]['lon'], path[seg_idx]['lat'],
                                   path[seg_idx + 1]['lon'], path[seg_idx + 1]['lat'])
            t_h = (path[seg_idx + 1]['time'] - path[seg_idx]['time']) / 60.0
            if t_h > 0:
                return f"{d / t_h:.1f} km/h"
        return "—"

    def calc_distance(self, flight):
        path = flight['path']
        dist = 0.0
        seg_idx = -1
        # 尝试找到当前时间所在的段
        for i in range(len(path) - 1):
            if path[i]['time'] <= self.current_time <= path[i + 1]['time']:
                seg_idx = i
                break
        # 如果已超过最后一点，则累加全部路径段（用于悬停、已附挂后显示最大里程）
        if seg_idx == -1 and self.current_time >= path[-1]['time']:
            for i in range(len(path) - 1):
                seg_d = haversine_distance(path[i]['lon'], path[i]['lat'],
                                           path[i + 1]['lon'], path[i + 1]['lat'])
                dist += seg_d
        else:
            # 正常情况：部分段已完成，最后正在进行的段按比例计算
            for i in range(len(path) - 1):
                seg_d = haversine_distance(path[i]['lon'], path[i]['lat'],
                                           path[i + 1]['lon'], path[i + 1]['lat'])
                if i < seg_idx:
                    dist += seg_d
                elif i == seg_idx:
                    ratio = (self.current_time - path[i]['time']) / (path[i + 1]['time'] - path[i]['time'])
                    dist += seg_d * ratio
                    break
        return f"{dist:.2f} km"

    def get_customer_lists(self, path):
        delivered = []
        pending = []
        for pt in path:
            if pt['type'] == 'delivery':
                cid = pt.get('customer_id')
                if cid:
                    if self.processor.customers[cid]['status'] == 'delivered':
                        delivered.append(cid)
                    else:
                        pending.append(cid)
        return delivered, pending

    def get_bus_drone_info(self, bus_id):
        """
        获取公交车详情中显示的无人机集合及参与状态。
        - 无人机集合始终显示（只要有搭载记录），不受运营时间影响。
        - 参与状态动态变化：
            * 不在运营时间内 → 不参与配送
            * 在运营时间内，根据无人机附挂状态判断：
                - 装货运输：有未附挂无人机 → 装载货物；否则 → 不参与配送
                - 附挂运输：有已附挂无人机 → 附挂无人机；否则 → 不参与配送
        """
        info = {'type': '不参与配送', 'drones': [], 'status_map': {}}

        op = self.processor.bus_operation.get(bus_id)
        if not op:
            return info

        # 获取无人机列表（始终显示）
        drone_ids = op.get('drones', [])
        if drone_ids:
            status_map = {}
            for did in drone_ids:
                status = self.processor.get_drone_status(did, self.current_time)
                status_map[did] = status
            info['drones'] = sorted(drone_ids)
            info['status_map'] = status_map

        # 检查是否在运营时间内
        schedule = self.processor.bus_schedule.get(bus_id)
        if schedule:
            times = list(schedule.values())
            if times:
                first_time = min(times)
                last_time = max(times)
                if self.current_time < first_time or self.current_time > last_time:
                    info['type'] = '不参与配送'
                    return info

        # 在运营时间内，根据无人机状态决定参与类型
        if op['type'] == '装货运输':
            if any(s != '已附挂' for s in info['status_map'].values()):
                info['type'] = '装载货物'
            else:
                info['type'] = '不参与配送'
        elif op['type'] == '附挂运输':
            if any(s == '已附挂' for s in info['status_map'].values()):
                info['type'] = '附挂无人机'
            else:
                info['type'] = '不参与配送'
        else:
            info['type'] = '不参与配送'

        return info

    # ========== 实时更新接口 ==========
    def refresh(self, current_time):
        self.current_time = current_time
        self.build_content()
        # 不调用 self.adjustSize()

    def _calc_drone_status(self, flight):
        """根据当前时间精确计算无人机状态：待起飞/配送中/悬停/已附挂"""
        # 已附挂
        if flight['disappear_time'] <= self.current_time:
            return '已附挂'

        # 悬停：已到达就近公交站 (land)，但未附挂
        land_times = [p['time'] for p in flight['path'] if p['type'] == 'land']
        if land_times and land_times[-1] <= self.current_time:
            return '悬停'

        # 配送中：已起飞，但未到达就近公交站
        if flight['path'][0]['time'] <= self.current_time:
            return '配送中'

        # 待起飞
        return '待起飞'