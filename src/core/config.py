# src/core/config.py
import os

ROOT_PATH = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

# 物流中心（仓库）
WAREHOUSE = {
    "name": "京东快递蛟龙港集配站",
    "lon": 103.912862,  # 修正为正确坐标
    "lat": 30.602818    # 修正为正确坐标
}

# ===================== 数据配置 =====================
DATA_CONFIG = {
    "bus_file": os.path.join(ROOT_PATH, "data", "raw", "成都10路公交.xlsx"),
    "num_customers": 30,          # 正式实验30节点
    "customer_seed": 42,           # 随机种子
    "max_dist_to_bus": 1.0,        # 客户点到公交站最大距离(km)
    "weight_range": (0.5, 8.0),    # 包裹重量范围(kg)
}

# ===================== 公交参数 =====================
BUS_CONFIG = {
    "speed": 40.0,                 # 公交运行速度 (km/h)，与卡车速度一致
    "departure_interval": 9,        # 默认发车间隔 (min)，除敏感性分析外所有实验使用9分钟
    "first_departure": "09:00",
    "last_departure": "20:00",
    "max_cargo_weight": 200.0,      # 公交车最大载重(kg)，考虑城市公交富余运力
    "max_parcel_count": 50          # 公交车最大包裹数量，考虑空间限制
}

# ===================== 碳排放因子 (g/km) =====================
CARBON_EMISSION_FACTORS = {
    "truck": 335.26,        # 卡车碳排放因子 (g/km)
    "bus": 128.0,           # 公交车碳排放因子 (g/km) - 0.128 kg/km = 128 g/km
    "drone": 6.07          # 无人机碳排放因子 (g/km) - 0.00607 kg/km = 6.07 g/km
}

# ===================== 无人机参数 =====================
DRONE_CONFIG = {
    "Q": 15.0,                  # 最大载货质量(kg)，基于JDX20机型最大载重15kg
    "empty_weight": 15.0,
    "Vmax": 98.0,               # 无人机空载飞行速度(km/h)，基于JDX20官方最大飞行速度98km/h
    "V_city_limit": 70.0,
    "speed_weight_coeff": -2.88, # 无人机飞行速度载重影响因子(km/(h·kg))
    "max_range": 25.0,           # 最大飞行距离(km)，与experiment_config.py一致
    "safe_range_ratio": 0.0,     # 不考虑安全冗余
    "battery_capacity": 5.2,
    "hover_power": 0.8,
    "min_remaining_battery": 0.0,  # 不考虑最低剩余电池
    # ==================== 【兼容性补丁】为旧代码添加键 ====================
    "theta": 25.0,               # 单架次最大飞行距离，符合建模要求
    "Etotal": 5.2,              # 电池总容量(kWh)，与 battery_capacity 相同
    "Esafe": 0.0,                # 安全电量阈值设为0
}

# ===================== 卡车参数 =====================
TRUCK_CONFIG = {
    "speed": 40.0,               # 卡车行驶速度 (km/h)，城市道路平均行驶速度
    "max_weight": 500.0,         # 卡车最大载重(kg)，末端微卡标准
    "fuel_cost": 0.84,           # 燃油成本：0.84元/km
    "driver_cost": 45.0,         # 司机工资：45元/小时
    "depreciation_cost": 0.18,   # 车辆折旧：0.18元/km
}

# ===================== 成本系数 =====================
COST_CONFIG = {
    "c1": 0.25,   # 无人机单位飞行成本(元/km)
    "c2": 1.14,   # 无人机单位里程折旧成本(元/km) (购置成本18万元，残值5%，总寿命里程15万km)
    "c3": 1.5,    # 单位人工操作成本(元/次)，基于一键调度放飞和自动装卸货
    "c4": 5.0,    # 无人机在公交站点的单位悬停成本(元/h)，参考文献[4]
}

# ===================== 原算法参数 =====================


ALGO_CONFIG = {
    "population_size": 30,          # 种群规模
    "elite_size": 2,                 # 精英保留数量
    "max_generations": 1500,         # 最大迭代次数增加到1500代
    "pc_min": 0.6,                  # 最小交叉概率
    "pc_max": 0.9,                  # 最大交叉概率
    "pm_min": 0.1,                  # 最小变异概率：0.1（提高探索能力）
    "pm_max": 0.3,                  # 最大变异概率：0.3（提高探索能力）
    "max_no_improve": 100,           # 连续无改进代数终止改为100代
    "kmeans_range": (2, 8),          # 聚类数搜索范围
}

# ==================== 业务硬约束 ====================
BUS_CONSTRAINTS = {
    "customer_max_dist": 3.0,  # 客户点到公交站最大距离(km)，末端配送边界
    "drone_empty_only_on_bus": True  # 无人机仅空载挂载公交，硬约束
}

# ==================== 轻量化GA参数 ====================
GA_CONFIG = {
    "pop_size": 50,                  # 种群大小
    "max_gen": 1500,                  # 最大迭代次数增加到1500代
    "max_no_improve": 100,            # 连续无改进代数终止改为100代
    "pc_min": 0.6,
    "pc_max": 0.9,
    "pm_min": 0.1,                    # 最小变异概率：0.1（提高探索能力）
    "pm_max": 0.3,                    # 最大变异概率：0.3（提高探索能力）
    "elite_size": 2,                 # 精英保留数量
    "initial_temperature": 500.0,     # 模拟退火初始温度
    "final_temperature": 1.0,         # 模拟退火最终温度
    "cooling_rate": 0.95,             # 模拟退火降温速率
}

# ==================== 无人机速度计算函数 ====================
def get_drone_speed(current_weight):
    """根据载重计算无人机当前飞行速度（基于JDX20机型参数）"""
    # 根据载重计算基础速度
    base_speed = DRONE_CONFIG["Vmax"] + DRONE_CONFIG["speed_weight_coeff"] * current_weight
    
    # 不低于安全值30km/h，不超过城市限速70km/h
    safe_speed = max(base_speed, 30.0)
    final_speed = min(safe_speed, DRONE_CONFIG["V_city_limit"])
    
    return final_speed



