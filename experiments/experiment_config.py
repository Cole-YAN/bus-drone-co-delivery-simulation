# experiments/experiment_config.py
"""统一实验参数配置"""

# ==================== 固定参数（所有实验通用） ====================
FIXED_PARAMS = {
    "num_customers": 30,           # 客户规模（统一使用算例30）
    "weight_range": (0.5, 8.0),    # 包裹重量范围(kg)
    "bus_speed": 30.0,             # 公交速度(km/h)
    "stop_duration": 2,            # 站点停靠时长(min)
    "drone_max_range": 25.0,       # 无人机最大航程(km)
    "safe_range_ratio": 0.25,      # 安全冗余比例
    "max_drone_payload": 15.0,     # 最大载重(kg)
    "random_seed": 42,             # 全局随机种子
    "runs": 5,                     # 每组实验独立运行次数
    "bus_interval": 9,              # 公交发车间隔(min)
    "open_stations": 8,            # 开放全部8个起降站点
}

# ==================== 基础实验参数 ====================
BASIC_EXP = {
    "customer_sizes": [30, 50, 70, 90],    # 不同客户规模
    "customer_distribution": "random",     # 随机型客户分布
    "open_stations": 8,                    # 开放全部8个起降站点
    "bus_interval": 9,                     # 公交发车间隔9分钟
    "max_drones": None,                    # 不限制无人机数量
}

# ==================== 模式对比实验参数 ====================
MODE_COMPARE_EXP = {
    "distributions": ["clustered", "random", "dispersed"],  # 三类客户分布
    "modes": ["pure_truck", "truck_drone", "bus_drone"],    # 对比模式
    "bus_interval": 9,                     # 公交发车间隔9分钟
    "open_stations": 8,                    # 开放全部8个起降站点
    "num_customers": 60,                   # 客户规模（新增）
}

# ==================== 公交延误率敏感性分析 ====================
DELAY_RATE_EXP = {
    "gradients": [0, 5, 10, 15, 20, 25],        # 延误率(%) - 0-25均匀分布六个
    "delay_range": (1, 5),                  # 延误时长范围(min)
    "control": {
        "customer_distribution": "random",
        "open_stations": 6,                # 开放6个起降站点
        "bus_interval": 9,                  # 公交发车间隔9分钟
        "max_drones": None,                # 不限制无人机数量
    }
}

# ==================== 其他参数（可选） ====================
# 与参考文献保持一致的参数范围
OTHER_SENSITIVITY = {
    "payload": [10, 12, 14, 16, 18, 20],    # 最大载重(kg) - 10-20均匀分布六个
    "range": [20, 22, 24, 26, 28, 30],      # 续航里程(km) - 20-30均匀分布六个
    "interval": [5, 7, 9, 11, 13, 15],  # 公交发车间隔(min) - 5-15均匀分布六个，中间值9分钟
}

# ==================== 无人机数量限制敏感性分析 ====================
DRONE_LIMIT_EXP = {
    "gradients": [2, 4, 6, 8, 10, 12],        # 无人机数量限制梯度
    "control": {
        "customer_distribution": "random",
        "open_stations": 8,                # 开放全部8个起降站点
        "bus_interval": 9,                  # 公交发车间隔9分钟
    }
}