"""
学术论文图表美化模板（最终修复版）
解决：字体过小、图例位置不合理、跨平台字体兼容
"""
import matplotlib.pyplot as plt
import platform

# ==================== 论文全局固定配置（100%达标） ====================
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.unicode_minus"] = False

# 字体配置（强制中文宋体 + 英文/数字Times New Roman）
import matplotlib
if platform.system() == 'Windows':
    # 强制设置宋体和Times New Roman
    plt.rcParams["font.sans-serif"] = ["SimSun", "Times New Roman"]
    plt.rcParams["font.family"] = ["SimSun", "Times New Roman"]
    # 确保matplotlib使用指定的字体
    matplotlib.rcParams.update({
        'font.sans-serif': ['SimSun', 'Times New Roman'],
        'font.family': ['SimSun', 'Times New Roman']
    })
elif platform.system() == 'Darwin':
    plt.rcParams["font.sans-serif"] = ["Heiti SC", "Times New Roman"]
    plt.rcParams["font.family"] = ["Heiti SC", "Times New Roman"]
else:
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "Times New Roman"]
    plt.rcParams["font.family"] = ["WenQuanYi Micro Hei", "Times New Roman"]

# ==================== ✅ 核心修复：论文标准字号（彻底解决字体小） ====================
# 标准字号（适用于单图显示）
TITLE_SIZE = 18      # 图标题：18pt 加粗
LABEL_SIZE = 16      # 坐标轴标签：16pt
TICK_SIZE = 15       # 刻度数字：15pt
LEGEND_SIZE = 15     # 图例：15pt

# A4纸并排字号（适用于Word中A4纸横向并排两个图表）
A4_TITLE_SIZE = 18      # 图标题：18pt 加粗
A4_LABEL_SIZE = 16      # 坐标轴标签：16pt
A4_TICK_SIZE = 15       # 刻度数字：15pt
A4_LEGEND_SIZE = 15     # 图例：15pt

# 当前使用的字号配置（默认为标准字号）
CURRENT_TITLE_SIZE = TITLE_SIZE
CURRENT_LABEL_SIZE = LABEL_SIZE
CURRENT_TICK_SIZE = TICK_SIZE
CURRENT_LEGEND_SIZE = LEGEND_SIZE

# 配色方案（保留你原有配色，不改动）
COLOR_SCHEME = {
    'blue': '#2E86AB',      # 改进算法
    'red': '#C73E1D',       # 传统算法
    'green': '#5B8C5A',
    'orange': '#E6AF2E',
    'purple': '#6D5A72',
    'gray': '#8C8C8C',
    'dark_gray': '#4A4A4A',
    'light_blue': '#8FB8DE',
    'light_red': '#F4A259',
}

def set_a4_layout_mode(a4_mode=True):
    """设置A4纸并排模式"""
    global CURRENT_TITLE_SIZE, CURRENT_LABEL_SIZE, CURRENT_TICK_SIZE, CURRENT_LEGEND_SIZE
    if a4_mode:
        CURRENT_TITLE_SIZE = A4_TITLE_SIZE
        CURRENT_LABEL_SIZE = A4_LABEL_SIZE
        CURRENT_TICK_SIZE = A4_TICK_SIZE
        CURRENT_LEGEND_SIZE = A4_LEGEND_SIZE
    else:
        CURRENT_TITLE_SIZE = TITLE_SIZE
        CURRENT_LABEL_SIZE = LABEL_SIZE
        CURRENT_TICK_SIZE = TICK_SIZE
        CURRENT_LEGEND_SIZE = LEGEND_SIZE

def setup_academic_style():
    """设置学术论文图表样式"""
    plt.rcParams.update({
        'figure.autolayout': False,
        'figure.constrained_layout.use': False,  # 关闭冲突布局
    })

def apply_axis_style(ax):
    """应用坐标轴样式"""
    # 隐藏右上边框（学术标准）
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color('#666666')
    ax.spines["bottom"].set_color('#666666')
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # 刻度样式
    ax.tick_params(axis='both', which='major', labelsize=CURRENT_TICK_SIZE, 
                   color='#666666', length=4, width=0.8)

    # 纵向浅色虚线网格
    ax.grid(axis='y', linestyle='--', alpha=0.25, color='#CCCCCC', linewidth=0.8)

    # 刻度数字强制Times New Roman
    for label in ax.get_xticklabels():
        label.set_fontfamily('Times New Roman')
    for label in ax.get_yticklabels():
        label.set_fontfamily('Times New Roman')

def apply_scatter_style(ax):
    """应用散点图样式（与apply_axis_style相同）"""
    apply_axis_style(ax)

def apply_line_style(ax):
    """应用折线图样式（与apply_axis_style相同）"""
    apply_axis_style(ax)

def create_figure(figsize=(10, 6)):
    """创建规范画布"""
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax

def save_figure(fig, filepath, format='png', bbox_inches='tight'):
    """保存高清图表"""
    fig.savefig(filepath, format=format, dpi=300, bbox_inches=bbox_inches)
    plt.close(fig)

def set_title(title, ax=None):
    """设置标题（根据当前模式）"""
    if ax is None:
        ax = plt.gca()
    ax.set_title(title, fontsize=CURRENT_TITLE_SIZE, fontweight='bold', pad=12)

def set_labels(xlabel, ylabel, ax=None):
    """设置坐标轴标签（根据当前模式）"""
    if ax is None:
        ax = plt.gca()
    ax.set_xlabel(xlabel, fontsize=CURRENT_LABEL_SIZE, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=CURRENT_LABEL_SIZE, labelpad=8)

# ==================== ✅ 关键：分图设置图例位置（不统一） ====================
def set_legend(ax=None, loc='best', frameon=False):
    """
    图例位置定制（按图表单独传loc参数）
    常用loc：upper right（右上）、upper left（左上）、lower right（右下）、center right（右中）
    """
    if ax is None:
        ax = plt.gca()
    legend = ax.legend(fontsize=CURRENT_LEGEND_SIZE, frameon=frameon, loc=loc)
    if legend:
        for text in legend.get_texts():
            text.set_fontfamily('sans-serif')

# 折线图绘制（支持marker参数）
def plot_line(x, y, color=None, label=None, linewidth=2.2, marker=None, markersize=None, ax=None):
    if ax is None:
        ax = plt.gca()
    if color is None:
        color = COLOR_SCHEME['blue']
    
    # 构建绘图参数
    plot_kwargs = {'color': color, 'linewidth': linewidth, 'label': label}
    if marker is not None:
        plot_kwargs['marker'] = marker
    if markersize is not None:
        plot_kwargs['markersize'] = markersize
    
    return ax.plot(x, y, **plot_kwargs)

# 散点图绘制（支持zorder）
def plot_scatter(x, y, color=None, label=None, marker='o', s=50, alpha=1.0, zorder=2, ax=None):
    if ax is None:
        ax = plt.gca()
    if color is None:
        color = COLOR_SCHEME['blue']
    return ax.scatter(x, y, c=color, label=label, marker=marker, s=s, alpha=alpha, zorder=zorder)

# 文本标注
def plot_text(x, y, text, fontsize=11, color='black', ha='center', va='center', ax=None):
    if ax is None:
        ax = plt.gca()
    return ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va=va, fontfamily='Times New Roman')

# 线条绘制
def plot_line_segment(x1, y1, x2, y2, color=None, linewidth=1.5, linestyle='-', alpha=1.0, ax=None):
    if ax is None:
        ax = plt.gca()
    if color is None:
        color = COLOR_SCHEME['blue']
    return ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha)