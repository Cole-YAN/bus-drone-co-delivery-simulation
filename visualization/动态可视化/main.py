# visualization/动态可视化/main.py
import sys
import os
import site

# 找到 PyQt5 插件目录
try:
    import PyQt5
    plugin_path = os.path.join(os.path.dirname(PyQt5.__file__), "Qt5", "plugins")
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = plugin_path
except Exception:
    pass

# 确保能导入同目录模块
sys.path.insert(0, os.path.dirname(__file__))

from PyQt5.QtWidgets import QApplication
from ui_main_window import MainWindow

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()