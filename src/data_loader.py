# src/data_loader.py
import pandas as pd
import json
import os
import numpy as np
from src.core.config import DATA_CONFIG, BUS_CONFIG
from src.core.utils import haversine_distance, get_nearest_station


def load_bus_raw():
    """加载原始公交数据（用于时刻表生成）"""
    file_path = DATA_CONFIG["bus_file"]
    df = pd.read_excel(file_path)
    df.rename(columns={'下一站实际距离（km）': 'next_dist'}, inplace=True)
    df.sort_values('站点顺序', inplace=True)
    return df


def load_bus_model():
    """加载重命名后的公交数据（用于模型）"""
    from src.core.config import WAREHOUSE
    df = pd.read_excel(DATA_CONFIG["bus_file"])
    df.rename(columns={
        '站点顺序': 'order',
        '站点名称': 'name',
        '经度（GCJ02）': 'lon',
        '纬度（GCJ02）': 'lat',
        '下一站实际距离（km）': 'next_dist'
    }, inplace=True)
    df.sort_values('order', inplace=True)

    # 更新物流站为公交车首站
    if not df.empty:
        first_station = df.iloc[0]
        WAREHOUSE['name'] = first_station['name']
        WAREHOUSE['lon'] = first_station['lon']
        WAREHOUSE['lat'] = first_station['lat']
        print(f"物流站已更新为公交首站：{WAREHOUSE['name']} ({WAREHOUSE['lon']:.6f}, {WAREHOUSE['lat']:.6f})")

    return df


def generate_customers_from_scratch(bus_df, num, seed=42, max_dist=3.0, weight_range=(0.5, 8.0)):
    """根据公交线路生成客户点，用于动态创建不同规模的客户集（保留原有功能）"""
    np.random.seed(seed)
    valid_stations = bus_df.iloc[4:].copy()
    if len(valid_stations) == 0:
        raise ValueError("公交站点不足，无法生成客户点")

    min_lon = valid_stations['lon'].min() - 0.03
    max_lon = valid_stations['lon'].max() + 0.03
    min_lat = valid_stations['lat'].min() - 0.03
    max_lat = valid_stations['lat'].max() + 0.03

    customers = []
    attempts = 0
    max_attempts = num * 100
    while len(customers) < num and attempts < max_attempts:
        station = valid_stations.sample(1).iloc[0]
        lon = station['lon'] + np.random.uniform(-0.01, 0.01)
        lat = station['lat'] + np.random.uniform(-0.01, 0.01)
        if lon < min_lon or lon > max_lon or lat < min_lat or lat > max_lat:
            attempts += 1
            continue
        _, dist = get_nearest_station(lon, lat, bus_df)
        if dist <= max_dist:
            weight = np.random.uniform(weight_range[0], weight_range[1])
            customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
        attempts += 1
    while len(customers) < num:
        lon = np.random.uniform(min_lon, max_lon)
        lat = np.random.uniform(min_lat, max_lat)
        _, dist = get_nearest_station(lon, lat, bus_df)
        if dist <= max_dist:
            weight = np.random.uniform(weight_range[0], weight_range[1])
            customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
        else:
            break
    return pd.DataFrame(customers, columns=['id', 'lon', 'lat', 'weight'])


def load_customers():
    """加载客户点，仅作为文件读取函数"""
    cust_path = os.path.join(os.path.dirname(DATA_CONFIG["bus_file"]), "..", "processed",
                             f"客户点_{DATA_CONFIG['num_customers']}.xlsx")
    if os.path.exists(cust_path):
        return pd.read_excel(cust_path)
    else:
        raise FileNotFoundError(f"客户点文件不存在，请先使用 generate_customers_with_pattern() 生成客户点")


def load_bus_schedule(force_regen=False, interval=None):
    """加载公交时刻表，若不存在则生成"""
    if interval is None:
        interval = BUS_CONFIG["departure_interval"]
    schedule_path = os.path.join(os.path.dirname(DATA_CONFIG["bus_file"]), "..", "processed", f"公交时刻表_间隔{interval}.json")
    
    # 打印使用或生成的公交车时间表
    if not force_regen and os.path.exists(schedule_path):
        print(f"使用公交时刻表: 公交时刻表_间隔{interval}.json")
        with open(schedule_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        print(f"生成公交时刻表: 公交时刻表_间隔{interval}.json")
        from 阶段3_公交时刻表生成 import generate_bus_schedule
        df_raw = load_bus_raw()
        bus_config = BUS_CONFIG.copy()
        bus_config["departure_interval"] = interval
        schedule = generate_bus_schedule(df_raw, bus_config)
        os.makedirs(os.path.dirname(schedule_path), exist_ok=True)
        with open(schedule_path, 'w', encoding='utf-8') as f:
            json.dump(schedule, f, ensure_ascii=False, indent=2)
        return schedule


# ==================== 三类客户算例生成（修正距离计算） ====================
def generate_customers_with_pattern(pattern='random', num=30, seed=42, weight_range=(0.5, 8.0)):
    """
    生成三类客户算例（集中型、随机型、分散型），所有客户点限定在最后8个站点1km范围内
    距离计算使用 haversine_distance
    新增限制：
    1. 客户点之间距离不小于100米
    2. 客户点与最近公交车站距离不小于100米
    """
    from data.auto_gen_data import load_last8_delivery_stations
    from src.core.utils import haversine_distance
    np.random.seed(seed)
    last8_data = load_last8_delivery_stations()
    stations = last8_data["coords"]   # 最后8个站点的坐标

    # 获取所有站点的经纬度范围（用于随机生成时边界控制）
    all_lons = [c[0] for c in stations]
    all_lats = [c[1] for c in stations]
    min_lon, max_lon = min(all_lons) - 0.03, max(all_lons) + 0.03
    min_lat, max_lat = min(all_lats) - 0.03, max(all_lats) + 0.03

    customers = []
    attempts = 0
    max_attempts = num * 1000  # 增加最大尝试次数，因为限制更严格

    # 距离检查辅助函数
    def min_dist_to_last8(lon, lat):
        """计算到最近最后8个站点的距离"""
        return min(haversine_distance(lon, lat, s[0], s[1]) for s in stations)
    
    def min_dist_to_existing_customers(lon, lat, existing_customers):
        """计算到已有客户点的最小距离"""
        if not existing_customers:
            return float('inf')
        return min(haversine_distance(lon, lat, cust[1], cust[2]) for cust in existing_customers)

    # 根据模式生成
    if pattern == 'clustered':
        # 动态选择最后8个中的中间两个站点作为核心
        n_stations = len(stations)
        if n_stations >= 2:
            mid = n_stations // 2
            core_indices = [mid - 1, mid + 1] if n_stations % 2 == 1 else [mid - 1, mid]
            # 确保索引在有效范围内
            core_indices = [max(0, min(i, n_stations-1)) for i in core_indices]
            # 去重，确保两个核心站点不同
            core_indices = list(set(core_indices))
            if len(core_indices) < 2:
                core_indices = [0, 1]  #  fallback to first two stations
        else:
            core_indices = [0, 1] if len(stations) >= 2 else [0]  # fallback
        core_stations = [stations[i] for i in core_indices]
        while len(customers) < num and attempts < max_attempts:
            core = core_stations[np.random.choice(len(core_stations))]
            lon_offset = np.random.normal(0, 0.0009)  # 0.0009度 ≈ 0.1km
            lat_offset = np.random.normal(0, 0.0009)
            lon = core[0] + lon_offset
            lat = core[1] + lat_offset
            # 新增距离限制检查：
            # 1. 与公交车站距离不小于100米（0.1km）
            # 2. 与已有客户点距离不小于100米（0.1km）
            if (min_dist_to_last8(lon, lat) <= 1.0 and 
                min_dist_to_last8(lon, lat) >= 0.1 and
                min_dist_to_existing_customers(lon, lat, customers) >= 0.1):
                weight = np.random.uniform(weight_range[0], weight_range[1])
                customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
            attempts += 1
    elif pattern == 'dispersed':
        per_station = num // len(stations)
        remainder = num % len(stations)
        for i, (s_lon, s_lat) in enumerate(stations):
            n = per_station + (1 if i < remainder else 0)
            for _ in range(n):
                station_attempts = 0
                while station_attempts < 100:  # 每个站点最多尝试100次
                    lon = s_lon + np.random.uniform(-0.009, 0.009)  # 0.009度 ≈ 1km
                    lat = s_lat + np.random.uniform(-0.009, 0.009)
                    # 新增距离限制检查：
                    # 1. 与公交车站距离不小于100米（0.1km）
                    # 2. 与已有客户点距离不小于100米（0.1km）
                    if (min_dist_to_last8(lon, lat) <= 1.0 and 
                        min_dist_to_last8(lon, lat) >= 0.1 and
                        min_dist_to_existing_customers(lon, lat, customers) >= 0.1):
                        weight = np.random.uniform(weight_range[0], weight_range[1])
                        customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
                        break
                    station_attempts += 1
                # 如果该站点无法生成符合条件的点，跳过该站点
                if station_attempts >= 100:
                    print(f"警告：站点{i}无法生成符合条件的客户点，跳过该站点")
                    break
    else:  # random
        while len(customers) < num and attempts < max_attempts:
            lon = np.random.uniform(min_lon, max_lon)
            lat = np.random.uniform(min_lat, max_lat)
            # 新增距离限制检查：
            # 1. 与公交车站距离不小于100米（0.1km）
            # 2. 与已有客户点距离不小于100米（0.1km）
            if (min_dist_to_last8(lon, lat) <= 1.0 and 
                min_dist_to_last8(lon, lat) >= 0.1 and
                min_dist_to_existing_customers(lon, lat, customers) >= 0.1):
                weight = np.random.uniform(weight_range[0], weight_range[1])
                customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
            attempts += 1

    # 如果数量不足，填充随机点（同样应用距离限制）
    while len(customers) < num:
        lon = np.random.uniform(min_lon, max_lon)
        lat = np.random.uniform(min_lat, max_lat)
        # 新增距离限制检查：
        # 1. 与公交车站距离不小于100米（0.1km）
        # 2. 与已有客户点距离不小于100米（0.1km）
        if (min_dist_to_last8(lon, lat) <= 1.0 and 
            min_dist_to_last8(lon, lat) >= 0.1 and
            min_dist_to_existing_customers(lon, lat, customers) >= 0.1):
            weight = np.random.uniform(weight_range[0], weight_range[1])
            customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
        else:
            # 若仍超出，强制用第一个站点生成一个点（但保持距离限制）
            # 在站点附近随机偏移，确保距离限制
            station_attempts = 0
            while station_attempts < 100:
                lon_offset = np.random.uniform(-0.009, 0.009)
                lat_offset = np.random.uniform(-0.009, 0.009)
                lon = stations[0][0] + lon_offset
                lat = stations[0][1] + lat_offset
                if (min_dist_to_last8(lon, lat) <= 1.0 and 
                    min_dist_to_last8(lon, lat) >= 0.1 and
                    min_dist_to_existing_customers(lon, lat, customers) >= 0.1):
                    weight = np.random.uniform(weight_range[0], weight_range[1])
                    customers.append([len(customers) + 1, lon, lat, round(weight, 2)])
                    break
                station_attempts += 1
            # 如果仍然无法生成，强制生成但记录警告
            if station_attempts >= 100:
                print(f"警告：无法生成符合条件的客户点，强制生成在站点附近")
                lon, lat = stations[0]
                weight = np.random.uniform(weight_range[0], weight_range[1])
                customers.append([len(customers) + 1, lon, lat, round(weight, 2)])

    return pd.DataFrame(customers, columns=['id', 'lon', 'lat', 'weight'])


def generate_all_customer_datasets():
    """
    一次性生成不同规模的客户点数据集，供后续所有实验使用
    生成的规模：10, 15, 20, 25, 30, 40, 50, 60, 70, 80
    生成的模式：random, clustered, dispersed
    """
    import os
    from src.core.config import ROOT_PATH
    
    # 创建客户点数据集目录
    data_dir = os.path.join(ROOT_PATH, 'data', 'customer_datasets')
    os.makedirs(data_dir, exist_ok=True)
    
    # 生成不同规模的数据集
    sizes = [10, 15, 20, 25, 30, 40, 50, 60, 70, 80]
    patterns = ['random', 'clustered', 'dispersed']
    seed = 42
    
    for size in sizes:
        for pattern in patterns:
            # 生成客户点
            customers_df = generate_customers_with_pattern(
                pattern=pattern, 
                num=size, 
                seed=seed
            )
            
            # 保存到文件
            filename = f"customers_{pattern}_{size}.csv"
            filepath = os.path.join(data_dir, filename)
            customers_df.to_csv(filepath, index=False)
            print(f"生成并保存客户点数据集: {filename}")
    
    print("\n所有客户点数据集生成完成！")
    return data_dir


def load_customer_dataset(size, pattern='random'):
    """
    加载指定规模和模式的客户点数据集
    """
    import os
    from src.core.config import ROOT_PATH
    
    # 客户点数据集目录
    data_dir = os.path.join(ROOT_PATH, 'data', 'customer_datasets')
    
    # 构建文件路径
    filename = f"customers_{pattern}_{size}.csv"
    filepath = os.path.join(data_dir, filename)
    
    # 打印调用的数据集文件
    print(f"调用客户点数据集: {filename}")
    
    # 检查文件是否存在
    if not os.path.exists(filepath):
        # 如果文件不存在，直接报错
        raise FileNotFoundError(f"客户点数据集文件不存在: {filepath}\n请先运行 generate_all_customer_datasets() 生成数据集")
    
    # 加载数据集
    return pd.read_csv(filepath)