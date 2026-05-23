# visualization/动态可视化/styles.py
"""浅色科技风样式配置"""

# 背景色系
BG_COLOR = '#f5f5f5'
PANEL_BG = '#f8f9fc'
PANEL_BORDER = '#d0d7de'

# 网格
GRID_COLOR = '#e0e0e0'
GRID_ALPHA = 0.8

# 公交元素
BUS_ROUTE_COLOR = '#2b6ef0'
BUS_ROUTE_WIDTH = 2.0
BUS_ROUTE_ALPHA = 0.7

BUS_STATION_COLOR = '#2b6ef0'
BUS_STATION_SIZE = 35

BUS_LOADED_COLOR = '#f0883e'
BUS_EMPTY_COLOR = '#999999'
BUS_HITCHED_COLOR = '#6f42c1'
BUS_MARKER_SIZE = 100

DRONE_COLORS = [
    '#e74c3c', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6', '#16a085'
]
DRONE_MARKER_SIZE = 90

CUSTOMER_PENDING_COLOR = '#e0e0e0'
CUSTOMER_DELIVERED_COLOR = '#27ae60'
CUSTOMER_SIZE = 40

TEXT_COLOR = '#333333'
TEXT_SECONDARY = '#888888'
FONT_FAMILY = '"Consolas", "Microsoft YaHei"'

BORDER_RADIUS = 8

# 按钮（放大字号和内边距）
BUTTON_STYLE = f"""
    QPushButton {{
        background-color: #ffffff;
        color: {TEXT_COLOR};
        border: 1px solid {PANEL_BORDER};
        border-radius: {BORDER_RADIUS}px;
        padding: 8px 18px;
        font-size: 22px;
        font-family: {FONT_FAMILY};
    }}
    QPushButton:hover {{
        background-color: #e8f0fe;
        border-color: #2b6ef0;
    }}
    QPushButton:pressed {{
        background-color: #dbe4f0;
    }}
    QPushButton:disabled {{
        color: {TEXT_SECONDARY};
        border-color: #cccccc;
    }}
"""

# 下拉框
COMBO_STYLE = f"""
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
"""

# 滑块（高度加大）
SLIDER_STYLE = """
    QSlider {
        background: transparent;
        border: none;
    }
    QSlider::groove:horizontal {
        background: #c0c0c0;   /* 更浅的灰色 */
        height: 8px;
        border-radius: 4px;
    }
    QSlider::handle:horizontal {
        background: #2b6ef0;
        width: 20px;
        margin: -6px 0;
        border-radius: 10px;
    }
    QSlider::sub-page:horizontal {
        background: #2b6ef0;
        border-radius: 4px;
    }
"""

# 标签（用于普通 QLabel）
LABEL_STYLE = f"color: {TEXT_COLOR}; font-size: 22px; font-family: {FONT_FAMILY}; background: transparent;"

# 复选框
CHECKBOX_STYLE = f"""
    QCheckBox {{
        color: {TEXT_COLOR};
        font-size: 22px;
        font-family: {FONT_FAMILY};
        spacing: 10px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 20px;
        height: 20px;
        border: 1px solid {PANEL_BORDER};
        border-radius: 4px;
        background-color: #ffffff;
    }}
    QCheckBox::indicator:checked {{
        background-color: #2b6ef0;
        border-color: #2b6ef0;
    }}
"""