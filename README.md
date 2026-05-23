# 公交+无人机协同配送的交通运行仿真研究

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

## 项目简介

本项目是西南交通大学本科毕业论文《公交+无人机协同配送的交通运行仿真研究》的配套代码实现。

城市末端配送面临"成本-时效-环保"的矛盾：地面运力受限于交通拥堵，无人机单飞又受限于续航能力差。本研究提出了公交车与无人机相结合的末端配送方式：公交车利用现有道路资源以及空闲运力进行干线运输，在公交车站为无人机提供起降平台并搭载其返回。

## 研究内容

- **混合整数规划模型**：以总配送费用最少为目标，考虑飞行成本、机身使用成本和悬停成本
- **GA-VNS-SA混合算法**：结合遗传算法、变邻域下降法和模拟退火技术求解NP-hard问题
- **仿真实验**：以成都10路公交实际运营线路为例进行仿真验证

## 技术栈

- Python 3.8+
- NumPy / Pandas / SciPy
- Matplotlib（数据可视化）
- PyQt5（动态可视化界面）
- GeoPandas / OSMnx（地理数据处理）
- scikit-learn（聚类分析）

## 目录结构

```
├── data/                    # 数据目录
│   ├── customer_datasets/   # 客户点数据集
│   ├── processed/           # 处理后的公交时刻表
│   └── raw/                 # 原始公交数据
├── experiments/             # 实验脚本
│   ├── exp1_algorithm_validation.py    # 算法验证实验
│   ├── exp2_customer_pattern_comparison.py  # 客户分布模式对比
│   ├── exp3_efficiency_comparison.py   # 效率对比实验
│   ├── exp4_sensitivity_analysis.py    # 参数敏感性分析
│   └── experiment_config.py            # 实验参数配置
├── src/                     # 核心代码
│   ├── algorithm/           # 算法模块
│   ├── core/                # 核心模型和配置
│   ├── simulation/          # 仿真模块
│   └── utils/               # 工具函数
├── visualization/           # 可视化模块
├── .gitignore               # Git忽略配置
├── LICENSE                  # MIT许可证
├── README.md                # 项目说明
└── requirements.txt         # Python依赖
```

## 环境准备

### 前置要求

- Python 3.8 或更高版本
- pip（Python 包管理器）

### 安装步骤

1. 克隆项目：

```bash
git clone <repository-url>
cd 仿真2
```

2. 安装 Python 依赖：

```bash
pip install -r requirements.txt
```

### 数据准备

实验运行前需要准备客户点数据集和动态可视化路网文件。公交时刻表由实验脚本自动生成，无需手动操作。

#### 1. 生成客户点数据集

一次性生成全部规模（10, 15, 20, 25, 30, 40, 50, 60, 70, 80）和三种分布模式（随机、集中、分散）的客户点 CSV 文件：

```bash
python -c "from src.data_loader import generate_all_customer_datasets; generate_all_customer_datasets()"
```

生成的 CSV 文件将保存在 `data/customer_datasets/` 目录下。

#### 2. 生成动态可视化路网文件

动态可视化模块需要成都市道路路网数据。运行以下脚本下载 OpenStreetMap 路网并生成 `chengdu_roads.gpkg`：

```bash
python generate_road_network_precise.py
```

> **注意**：该脚本需要互联网连接，首次运行会下载 OpenStreetMap 数据，可能耗时较长。生成的文件会自动放入 `visualization/动态可视化/` 目录。

#### 3. 公交时刻表（自动生成）

公交时刻表（`data/processed/公交时刻表_间隔*.json`）会在**所有实验脚本首次调用 `load_bus_schedule()` 时自动检测并生成**，无需手动操作。

## 运行实验

### 算法验证实验（实验一）
```bash
python experiments/exp1_algorithm_validation.py
```

### 客户分布模式对比实验（实验二）
```bash
python experiments/exp2_customer_pattern_comparison.py
```

### 效率对比实验（实验三）
```bash
python experiments/exp3_efficiency_comparison.py
```

### 参数敏感性分析（实验四）
```bash
python experiments/exp4_sensitivity_analysis.py
```

### 动态可视化
```bash
python visualization/动态可视化/main.py
```

## 实验结果

实验结果将输出到 `outputs/` 目录，包含：
- 算法收敛曲线
- 配送路径图
- 成本分析表格
- 敏感性分析图表

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。

## 作者信息

- **作者**：严新坤
- **院校**：西南交通大学
- **专业**：智慧交通
- **指导老师**：谢军（教授）
- **年份**：2026

## 参考文献

本研究参考了多篇关于无人机配送和智能优化算法的学术论文，详见论文正文。
