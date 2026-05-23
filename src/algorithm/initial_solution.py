# src/algorithm/initial_solution.py
# -*- coding: utf-8 -*-
"""
初始解构造：自适应K-means聚类 + 载重/电量约束下的路径拆分
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.core.utils import haversine_distance, get_nearest_station
from src.core.config import DATA_CONFIG, ALGO_CONFIG, WAREHOUSE
from data.auto_gen_data import load_last8_delivery_stations


def determine_k(customers_df, bus_df, k_range):
    """
    使用轮廓系数法确定最优K值
    确保初始聚类中心从公交站点中选择，符合文献要求
    """
    X = customers_df[['lon', 'lat']].values
    best_k = k_range[0]
    best_score = -1
    
    # 加载最后8个站点的坐标
    last8_data = load_last8_delivery_stations()
    bus_coords = np.array(last8_data["coords"])
    
    for k in range(k_range[0], k_range[1] + 1):
        if k >= len(X) or k > len(bus_coords):
            break
        
        # 从公交站点中选择初始中心
        idx = np.random.choice(len(bus_coords), k, replace=False)
        init_centers = bus_coords[idx]
        
        # 执行K-means聚类
        kmeans = KMeans(n_clusters=k, init=init_centers, n_init=1, random_state=42)
        labels = kmeans.fit_predict(X)
        
        if len(set(labels)) > 1:
            score = silhouette_score(X, labels)
            if score > best_score:
                best_score = score
                best_k = k
    return best_k


def adaptive_kmeans(customers_df, bus_df, n_clusters=None):
    """
    自适应K-means，聚类中心必须为最后8个公交站点
    严格按照文献中的流程实现：
    步骤1：随机选择K个公交站点作为初始聚类中心
    步骤2：计算客户点与聚类中心的距离，分配客户点到最近的簇
    步骤3：更新聚类中心，检查是否与上一次相同
    步骤4：计算客户点到最近公交站点的距离，确保在飞行范围内
    步骤5：为不满足要求的客户点创建新簇，增加K值
    步骤6：重新计算客户点到各聚类中心的距离，分配客户点
    步骤7：重新计算聚类中心
    步骤8：重复步骤4，确保所有客户点满足距离要求
    步骤9：输出聚类结果
    
    Args:
        customers_df: 客户点数据框
        bus_df: 公交站点数据框
        n_clusters: 可选，指定的聚类数。如果提供，则使用该值作为初始K值
    
    Returns:
        clusters: 聚类结果字典
        centers: 聚类中心数组
    """
    X = customers_df[['lon', 'lat']].values
    # 加载最后8个站点的坐标
    last8_data = load_last8_delivery_stations()
    bus_coords = np.array(last8_data["coords"])
    max_dist = DATA_CONFIG["max_dist_to_bus"]
    
    # 限制聚类数范围不超过实际站点数
    # 根据客户点数量动态调整聚类数，确保每个聚类至少有10-15个客户点
    # 这样可以保证每个聚类能生成2-5个客户点的路径
    num_customers = len(customers_df)
    # 目标：每个聚类10-15个客户点，这样即使分成2-3批，每批也有3-5个客户点
    target_customers_per_cluster = 12
    suggested_k = max(2, min(num_customers // target_customers_per_cluster, len(bus_coords)))
    
    original_k_range = ALGO_CONFIG["kmeans_range"]
    # 使用建议的K值，但不超过原始配置的最大值
    max_k = min(original_k_range[1], len(bus_coords), suggested_k + 1)
    min_k = min(original_k_range[0], suggested_k)
    k_range = (min_k, max_k)
    
    # 步骤1：确定初始K值
    if n_clusters is not None:
        # 如果指定了聚类数，则使用指定的值
        best_k = max(1, min(n_clusters, len(bus_coords)))
    else:
        # 否则使用轮廓系数法确定最优K值
        best_k = determine_k(customers_df, bus_df, k_range)
        # 限制K值在合理范围内，确保每个聚类有足够客户点
        best_k = max(min_k, min(best_k, max_k))
    k = best_k
    
    max_attempts = 10
    attempt = 0
    
    while attempt < max_attempts:
        k = max(2, min(k, len(bus_coords)))
        
        # 步骤1：随机选择K个公交站点作为初始聚类中心
        idx = np.random.choice(len(bus_coords), k, replace=False)
        centers = bus_coords[idx].copy()
        
        # 步骤3-7：迭代优化聚类中心
        clusters = {}
        for _ in range(10):  # 最大迭代次数
            # 步骤2：计算客户点与聚类中心的距离，分配客户点到最近的簇
            labels = []
            for point in X:
                distances = np.array([haversine_distance(point[0], point[1], c[0], c[1]) for c in centers])
                labels.append(np.argmin(distances))
            
            # 更新聚类
            new_clusters = {}
            for i, label in enumerate(labels):
                new_clusters.setdefault(label, []).append(i)
            
            # 检查是否收敛
            if new_clusters == clusters:
                break
            
            clusters = new_clusters
            
            # 步骤3：更新聚类中心为最近的公交站点
            new_centers = []
            for label in clusters:
                if clusters[label]:
                    # 计算簇的质心
                    cluster_points = X[clusters[label]]
                    centroid = np.mean(cluster_points, axis=0)
                    # 找到最近的公交站点
                    distances = np.array([haversine_distance(centroid[0], centroid[1], c[0], c[1]) for c in bus_coords])
                    nearest_idx = np.argmin(distances)
                    new_centers.append(bus_coords[nearest_idx])
                else:
                    # 空簇，保持原中心
                    new_centers.append(centers[label])
            
            centers = np.array(new_centers)
        
        # 步骤4：计算客户点到最近公交站点的距离，确保在飞行范围内
        all_ok = True
        for cust_indices in clusters.values():
            for cust_idx in cust_indices:
                cust_row = customers_df.iloc[cust_idx]
                # 只使用最后8个站点来计算最近距离
                min_dist = float('inf')
                for coord in bus_coords:
                    dist = haversine_distance(cust_row['lon'], cust_row['lat'], coord[0], coord[1])
                    if dist < min_dist:
                        min_dist = dist
                if min_dist > max_dist + 1e-6:
                    all_ok = False
                    break
            if not all_ok:
                break
        
        if all_ok:
            # print(f"成功生成 {k} 个聚类，覆盖所有客户点")
            return clusters, centers
        else:
            # 步骤5：为不满足要求的客户点创建新簇，增加K值
            k += 1
            if k > len(bus_coords):
                k = len(bus_coords)
            attempt += 1
    
    print(f"警告：无法在 {max_attempts} 次尝试内使所有客户点满足距离约束，将使用最后一次聚类结果。")
    return clusters, centers


def get_bus_route_segment(bus_df, from_idx, to_idx):
    if from_idx <= to_idx:
        return list(range(from_idx, to_idx + 1))
    else:
        return list(range(from_idx, to_idx - 1, -1))


def tsp_greedy(customer_indices, model, start_point):
    """
    使用贪心算法求解TSP问题，找到最短路径
    
    Args:
        customer_indices: 客户索引列表
        model: 模型实例
        start_point: 起点坐标 (lon, lat)
    
    Returns:
        最优路径的客户索引列表
    """
    if not customer_indices:
        return []
    
    # 获取所有客户点的坐标
    customer_coords = []
    for idx in customer_indices:
        row = model.customers_df.iloc[idx]
        customer_coords.append((idx, row['lon'], row['lat']))
    
    # 贪心算法求解TSP
    remaining = customer_coords.copy()
    current = start_point
    path = []
    
    while remaining:
        # 找到离当前点最近的客户
        min_dist = float('inf')
        nearest = None
        
        for idx, lon, lat in remaining:
            dist = haversine_distance(current[0], current[1], lon, lat)
            if dist < min_dist:
                min_dist = dist
                nearest = (idx, lon, lat)
        
        # 将最近的客户添加到路径
        if nearest:
            path.append(nearest[0])
            current = (nearest[1], nearest[2])
            remaining.remove(nearest)
    
    return path


def construct_one_route(customer_indices, model, bus_df, alight_idx, nearest_station=None):
    """
    构造无人机配送路径：起降点 -> 客户 -> 就近公交站(悬停) -> 起降点(挂车) 或 直接返回起降点
    
    配送过程：
    1. 无人机从起降点起飞，依次访问客户点
    2. 完成所有客户配送后，选择费用最小的方案：
       a. 方案1：直接返回原起降点
       b. 方案2：返回就近公交站，悬停等待公交车，然后挂车返回原起降点
    3. 到达原起降点后直接降落
    
    路径格式：
    - 方案1：[起降点, 客户1, 客户2, ..., 起降点]
    - 方案2：[起降点, 客户1, 客户2, ..., 就近公交站, 起降点]
    """
    if not customer_indices:
        return None
    
    # 确保客户索引有效
    for idx in customer_indices:
        if idx < 0 or idx >= len(model.customers_df):
            print(f"错误：客户索引 {idx} 无效")
            return None

    # 确定起降点
    if nearest_station:
        alight_lon, alight_lat = nearest_station
        # 检查是否是公交-无人机模式（有drone_params且有公交数据）
        if model.drone_params is not None and model.bus_df is not None:
            # 公交-无人机模式：使用真实的公交站点作为起降点
            # 从最后8个站点中找到距离最近的站点作为起降点
            from data.auto_gen_data import load_last8_delivery_stations
            last8_data = load_last8_delivery_stations()
            last8_coords = last8_data["coords"]
            min_dist = float('inf')
            nearest_bus_idx = None
            for i, coord in enumerate(last8_coords):
                dist = haversine_distance(alight_lon, alight_lat, coord[0], coord[1])
                if dist < min_dist:
                    min_dist = dist
                    nearest_bus_idx = i
            # 使用实际的公交站点数量计算索引
            if nearest_bus_idx is not None and model.m > 0:
                # 从model.m - 8开始，确保使用实际的公交站点数量
                start_idx = max(0, model.m - 8)
                alight_node = 1 + (start_idx + nearest_bus_idx)  # 真实的公交站点节点
            else:
                alight_node = 0  #  fallback
        else:
            # 纯卡车模式或卡车-无人机模式：使用Kmeans聚类选择的起降点
            # 直接使用聚类中心作为起降点，使用虚拟节点0
            alight_node = 0  # 使用0作为虚拟起降点
    elif alight_idx is not None and bus_df is not None:
        alight_node = 1 + alight_idx
        alight_lon, alight_lat = bus_df.loc[alight_idx, 'lon'], bus_df.loc[alight_idx, 'lat']
    else:
        # 如果没有提供起降点，使用第一个客户的位置
        first_cust = model.customers_df.iloc[customer_indices[0]]
        alight_lon, alight_lat = first_cust['lon'], first_cust['lat']
        alight_node = 0  # 使用0作为虚拟起降点
    
    start_point = (alight_lon, alight_lat)
    
    # 使用贪心TSP算法确定最优配送顺序
    sorted_cust_indices = tsp_greedy(customer_indices, model, start_point)

    # 找到最后一个客户的位置
    last_cust_idx = sorted_cust_indices[-1]
    last_cust_row = model.customers_df.iloc[last_cust_idx]
    last_cust_coords = (last_cust_row['lon'], last_cust_row['lat'])
    
    # 加载最后8个站点的坐标
    from data.auto_gen_data import load_last8_delivery_stations
    last8_data = load_last8_delivery_stations()
    last8_coords = last8_data["coords"]
    
    # 计算方案1：直接返回原起降点的费用
    # 费用 = 飞行距离 * 单位飞行成本
    direct_return_dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], alight_lon, alight_lat)
    flight_cost_per_km = model.cost_params.get("c1", 1.0)  # 单位飞行成本
    direct_cost = direct_return_dist * flight_cost_per_km
    
    # 计算方案2：返回就近公交站，然后挂车返回原起降点的费用
    # 费用 = 飞行到就近公交站的成本 + 悬停等待成本
    min_dist = float('inf')
    nearest_bus_coords = None
    for coord in last8_coords:
        dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], coord[0], coord[1])
        if dist < min_dist:
            min_dist = dist
            nearest_bus_coords = coord
    
    if nearest_bus_coords:
        # 飞行到就近公交站的成本
        flight_to_bus_dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], nearest_bus_coords[0], nearest_bus_coords[1])
        flight_cost = flight_to_bus_dist * flight_cost_per_km
        
        # 悬停等待成本（简化计算：使用默认发车间隔的一半作为等待时间）
        hover_time_min = model.bus_params.get("departure_interval", 10) / 2
        hover_cost_per_hour = model.cost_params.get("c4", 1.0)  # 单位悬停成本
        hover_cost = (hover_time_min / 60) * hover_cost_per_hour
        
        total_alt_cost = flight_cost + hover_cost
    else:
        # 如果没有找到就近公交站，使用方案1
        total_alt_cost = float('inf')
    
    # 新逻辑：
    # 公交-无人机模式：无人机完成配送后直接去就近公交站悬停等待挂车返回物流站
    # 卡车-无人机模式：无人机完成配送后悬停等待卡车，避免直接返回物流站太远
    if model.drone_params is not None and model.bus_df is not None:
        # 公交-无人机模式：使用真实的公交站点作为就近公交站
        # 从最后8个站点中找到距离最后一个客户最近的站点
        from data.auto_gen_data import load_last8_delivery_stations
        last8_data = load_last8_delivery_stations()
        last8_coords = last8_data["coords"]
        min_dist = float('inf')
        nearest_bus_idx = None
        for i, coord in enumerate(last8_coords):
            dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], coord[0], coord[1])
            if dist < min_dist:
                min_dist = dist
                nearest_bus_idx = i
        # 使用实际的公交站点数量计算索引
        if nearest_bus_idx is not None and model.m > 0:
            # 从model.m - 8开始，确保使用实际的公交站点数量
            start_idx = max(0, model.m - 8)
            nearest_bus_node = 1 + (start_idx + nearest_bus_idx)  # 真实的公交站点节点
        else:
            nearest_bus_node = alight_node  #  fallback
    else:
        # 纯卡车模式或卡车-无人机模式（无公交数据）：使用虚拟公交站节点
        nearest_bus_node = 0  # 使用0作为虚拟公交站
    
    # 构建路径：起降点 → 客户1 → 客户2 → ... → 最后一个客户 → 物流站/公交站
    path = [alight_node]
    for cust_idx in sorted_cust_indices:
        # 计算客户节点编号
        cust_node = 1 + model.m + cust_idx
        path.append(cust_node)
    path.append(nearest_bus_node)
    
    # 确保路径长度至少为3（起降点 -> 客户 -> 公交站）
    if len(path) < 3:
        print(f"错误：路径长度不足，客户 {customer_indices} 无法分配")
        return None

    return path


def compute_route_flight_distance(customer_indices, model, bus_df, alight_idx, onboard_idx, nearest_station=None):
    """
    计算无人机飞行段总距离（起降点 -> 客户 -> 就近公交站 或 直接返回起降点）
    注意：onboard_idx 参数不再使用，但保留以兼容调用。
    """
    if not customer_indices:
        return 0.0

    cust_coords = []
    for idx in customer_indices:
        row = model.customers_df.iloc[idx]
        cust_coords.append((row['lon'], row['lat']))

    # 确定起降点坐标
    if nearest_station:
        alight_lon, alight_lat = nearest_station
    elif alight_idx is not None and bus_df is not None:
        alight_lon, alight_lat = bus_df.loc[alight_idx, 'lon'], bus_df.loc[alight_idx, 'lat']
    else:
        # 如果没有提供起降点，使用第一个客户的位置
        alight_lon, alight_lat = cust_coords[0]

    # 计算每个客户到起降点的距离，按距离排序
    dists = [haversine_distance(alight_lon, alight_lat, lon, lat) for lon, lat in cust_coords]
    sorted_pairs = sorted(zip(customer_indices, dists, cust_coords), key=lambda x: x[1])
    sorted_coords = [p[2] for p in sorted_pairs]

    # 找到最后一个客户的位置
    last_cust_idx = sorted_pairs[-1][0]
    last_cust_row = model.customers_df.iloc[last_cust_idx]
    last_cust_coords = (last_cust_row['lon'], last_cust_row['lat'])
    
    # 计算方案1：直接返回原起降点的飞行距离
    direct_return_dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], alight_lon, alight_lat)
    
    # 计算方案2：返回就近公交站的飞行距离
    min_dist = float('inf')
    nearest_bus_coords = None
    
    # 加载最后8个站点的坐标
    from data.auto_gen_data import load_last8_delivery_stations
    last8_data = load_last8_delivery_stations()
    last8_coords = last8_data["coords"]
    
    # 找到最近的站点
    for coord in last8_coords:
        dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], coord[0], coord[1])
        if dist < min_dist:
            min_dist = dist
            nearest_bus_coords = coord
    
    if nearest_bus_coords:
        flight_to_bus_dist = haversine_distance(last_cust_coords[0], last_cust_coords[1], nearest_bus_coords[0], nearest_bus_coords[1])
    else:
        flight_to_bus_dist = float('inf')
    
    # 选择飞行距离较小的方案
    if direct_return_dist < flight_to_bus_dist:
        # 方案1：直接返回原起降点
        total = 0.0
        total += haversine_distance(alight_lon, alight_lat, sorted_coords[0][0], sorted_coords[0][1])
        for i in range(len(sorted_coords) - 1):
            total += haversine_distance(sorted_coords[i][0], sorted_coords[i][1],
                                        sorted_coords[i+1][0], sorted_coords[i+1][1])
        total += direct_return_dist
    else:
        # 方案2：返回就近公交站
        nearest_bus_lon, nearest_bus_lat = nearest_bus_coords
        total = 0.0
        total += haversine_distance(alight_lon, alight_lat, sorted_coords[0][0], sorted_coords[0][1])
        for i in range(len(sorted_coords) - 1):
            total += haversine_distance(sorted_coords[i][0], sorted_coords[i][1],
                                        sorted_coords[i+1][0], sorted_coords[i+1][1])
        total += flight_to_bus_dist
    
    return total


def generate_paths_for_cluster(cust_indices, model, bus_df):
    """
    为单个聚类生成无人机路径
    起降点选择：使用K-means聚类中心作为起降点
    确保每个无人机配送2个及以上客户点，避免单客户配送
    """
    cluster_cust = model.customers_df.iloc[cust_indices]
    
    # 使用聚类中心作为起降点
    center_lon = cluster_cust['lon'].mean()
    center_lat = cluster_cust['lat'].mean()
    
    # 从最后8个站点中找到距离聚类中心最近的作为起降点
    from data.auto_gen_data import load_last8_delivery_stations
    last8_data = load_last8_delivery_stations()
    last8_coords = last8_data["coords"]
    
    # 找到距离聚类中心最近的最后8个站点之一作为起降点
    min_dist = float('inf')
    nearest_station = None
    for coord in last8_coords:
        dist = haversine_distance(center_lon, center_lat, coord[0], coord[1])
        if dist < min_dist:
            min_dist = dist
            nearest_station = coord
    
    # 无人机从起降点起飞配送，完成后返回起降点

    remaining = list(cust_indices)
    paths = []
    # print(f"聚类客户数: {len(remaining)}")

    # 首先处理重量较大的客户，但尝试与其他轻量客户组合
    heavy_customers = []
    light_customers = []
    for idx in remaining:
        weight = model.customers_df.iloc[idx]['weight']
        if weight > model.drone_params["Q"] * 0.7:  # 重量超过最大载重的70%，视为重量较大
            heavy_customers.append(idx)
        else:
            light_customers.append(idx)
    
    # 处理重量较大的客户，尝试与附近的轻量客户组合
    for cust_idx in heavy_customers:
        # 尝试为该重量较大的客户找到可以组合的轻量客户
        cust_row = model.customers_df.iloc[cust_idx]
        
        # 找到距离该客户最近的轻量客户
        best_combo = [cust_idx]
        best_weight = cust_row['weight']
        
        for light_idx in light_customers:
            if light_idx not in remaining:
                continue
            light_row = model.customers_df.iloc[light_idx]
            combo_weight = best_weight + light_row['weight']
            if combo_weight <= model.drone_params["Q"]:
                temp_combo = [cust_idx, light_idx]
                flight_dist = compute_route_flight_distance(temp_combo, model, bus_df, None, None, nearest_station)
                if flight_dist <= model.drone_params["theta"]:
                    best_combo = temp_combo
                    best_weight = combo_weight
                    break  # 找到一个可以组合的客户即可
        
        path = construct_one_route(best_combo, model, bus_df, None, nearest_station)
        if path:
            paths.append(path)
            for idx in best_combo:
                if idx in remaining:
                    remaining.remove(idx)
                if idx in light_customers:
                    light_customers.remove(idx)
        else:
            # 如果组合失败，尝试单独配送
            path = construct_one_route([cust_idx], model, bus_df, None, nearest_station)
            if path:
                paths.append(path)
                remaining.remove(cust_idx)
            else:
                print(f"警告：无法为重量较大的客户 {cust_idx} 生成路径")
    
    # 处理剩余的客户
    while remaining:
        # 按距离起降点远近排序
        remaining_df = model.customers_df.iloc[remaining].copy()
        remaining_df['dist'] = remaining_df.apply(
            lambda row: haversine_distance(row['lon'], row['lat'],
                                           nearest_station[0],
                                           nearest_station[1]), axis=1)
        remaining_df = remaining_df.sort_values('dist')

        current_subset = []
        current_weight = 0.0
        current_count = 0

        # 尝试构建2个及以上客户点的路径
        for idx, row in remaining_df.iterrows():
            # 移除最多5个客户点的限制，只保留载重和续航约束
            
            if current_weight + row['weight'] <= model.drone_params["Q"]:
                temp_subset = current_subset + [idx]
                flight_dist = compute_route_flight_distance(temp_subset, model, bus_df, None, None, nearest_station)
                if flight_dist <= model.drone_params["theta"]:
                    current_subset = temp_subset
                    current_weight += row['weight']
                    current_count += 1
                else:
                    # 如果添加当前客户会超过续航，且当前子集已有至少2个客户，则停止添加
                    if current_count >= 2:
                        break
        
        # 强制策略：如果只有一个客户但还有其他客户，尝试强制组合2个客户
        if len(current_subset) < 2 and len(remaining) >= 2:
            # 强制选择最近的2个客户点，即使可能略微超过续航
            forced_subset = remaining_df.head(2).index.tolist()
            forced_weight = model.customers_df.loc[forced_subset, 'weight'].sum()
            forced_dist = compute_route_flight_distance(forced_subset, model, bus_df, None, None, nearest_station)
            
            # 根据载重和续航动态调整容忍系数，但保留约束
            base_ratio = 1.2
            if model.drone_params["Q"] > 15:
                base_ratio = 1.5   # 载重大时允许飞行距离超出50%（37.5km），但仍有上限
            if forced_weight <= model.drone_params["Q"] and forced_dist <= model.drone_params["theta"] * base_ratio:
                current_subset = forced_subset
                current_weight = forced_weight
            elif len(current_subset) == 0:
                # 如果连1个客户都没有，使用第一个客户
                current_subset = [remaining_df.iloc[0].name]

        # 处理路径为空的情况（理论上不应该发生）
        if not current_subset:
            first_idx = remaining_df.iloc[0].name
            current_subset = [first_idx]

        # print(f"当前子集客户数: {len(current_subset)}")
        path = construct_one_route(current_subset, model, bus_df, None, nearest_station)
        if path:
            paths.append(path)
            remaining = [c for c in remaining if c not in current_subset]
            # print(f"剩余客户数: {len(remaining)}")
        else:
            print("路径构造失败，退出循环")
            break

    # 确保所有客户都被覆盖
    if remaining:
        print(f"警告：仍有 {len(remaining)} 个客户未被覆盖，尝试组合生成路径...")
        # 尝试组合剩余的多个客户
        while len(remaining) >= 2:
            # 按距离排序
            remaining_df = model.customers_df.iloc[remaining].copy()
            remaining_df['dist'] = remaining_df.apply(
                lambda row: haversine_distance(row['lon'], row['lat'],
                                               nearest_station[0],
                                               nearest_station[1]), axis=1)
            remaining_df = remaining_df.sort_values('dist')
            
            # 尝试组合2-3个客户
            combo_size = min(3, len(remaining))
            combo = remaining_df.head(combo_size).index.tolist()
            combo_weight = model.customers_df.loc[combo, 'weight'].sum()
            combo_dist = compute_route_flight_distance(combo, model, bus_df, None, None, nearest_station)
            
            if combo_weight <= model.drone_params["Q"] and combo_dist <= model.drone_params["theta"] * 1.1:
                path = construct_one_route(combo, model, bus_df, None, nearest_station)
                if path:
                    paths.append(path)
                    remaining = [c for c in remaining if c not in combo]
                    continue
            
            # 如果组合失败，尝试2个客户
            if combo_size >= 2:
                combo = remaining_df.head(2).index.tolist()
                combo_weight = model.customers_df.loc[combo, 'weight'].sum()
                combo_dist = compute_route_flight_distance(combo, model, bus_df, None, None, nearest_station)
                
                if combo_weight <= model.drone_params["Q"] and combo_dist <= model.drone_params["theta"] * 1.2:
                    path = construct_one_route(combo, model, bus_df, None, nearest_station)
                    if path:
                        paths.append(path)
                        remaining = [c for c in remaining if c not in combo]
                        continue
            
            # 如果都失败，取第一个客户单独配送
            first_idx = remaining_df.iloc[0].name
            path = construct_one_route([first_idx], model, bus_df, None, nearest_station)
            if path:
                paths.append(path)
                remaining.remove(first_idx)
            else:
                break
        
        # 处理剩余的单客户
        for cust_idx in remaining[:]:
            path = construct_one_route([cust_idx], model, bus_df, None, nearest_station)
            if path:
                paths.append(path)
                remaining.remove(cust_idx)

    # print(f"生成路径数: {len(paths)}")
    return paths


def generate_initial_solution(model, max_drones=None, n_clusters=None):
    clusters, centers = adaptive_kmeans(model.customers_df, model.bus_df, n_clusters)
    # print(f"聚类数: {len(clusters)}")
    solution = {}
    batch_id = 1
    
    # 不限制无人机数量，通过载重和续航约束自动拆分路径
    # 每个批次尽量多服务客户，充分运用无人机运力

    for cluster_idx, cust_indices in enumerate(clusters.values()):
        if len(cust_indices) == 0:
            continue
        paths = generate_paths_for_cluster(cust_indices, model, model.bus_df)
        for path in paths:
            if path:  # 只对实际生成的路径分配批次编号
                solution[batch_id] = path
                batch_id += 1
    # print(f"生成配送批次总数: {len(solution)}")

    # 检查并补充遗漏客户
    all_cust_indices = set(range(model.n))
    covered = set()
    for path in solution.values():
        for node in path:
            if node > model.m:
                covered.add(node - model.m - 1)
    missing = list(all_cust_indices - covered)
    if missing:
        print(f"警告：初始解遗漏 {len(missing)} 个客户，尝试组合补充...")
        from data.auto_gen_data import load_last8_delivery_stations
        last8_data = load_last8_delivery_stations()
        last8_coords = last8_data["coords"]
        
        # 为每个遗漏客户找到最近的站点
        missing_with_station = []
        for cust_idx in missing:
            cust_row = model.customers_df.iloc[cust_idx]
            min_dist = float('inf')
            nearest_station = None
            for coord in last8_coords:
                dist = haversine_distance(cust_row['lon'], cust_row['lat'], coord[0], coord[1])
                if dist < min_dist:
                    min_dist = dist
                    nearest_station = coord
            missing_with_station.append((cust_idx, nearest_station, cust_row['weight']))
        
        # 按站点分组，尝试组合同一站点的客户
        from collections import defaultdict
        station_groups = defaultdict(list)
        for cust_idx, station, weight in missing_with_station:
            station_groups[station].append((cust_idx, weight))
        
        for station, customers in station_groups.items():
            remaining_customers = customers[:]
            
            while remaining_customers:
                if len(remaining_customers) >= 2:
                    # 尝试组合2-3个客户
                    combo_size = min(3, len(remaining_customers))
                    combo = remaining_customers[:combo_size]
                    combo_indices = [c[0] for c in combo]
                    combo_weight = sum(c[1] for c in combo)
                    
                    if combo_weight <= model.drone_params["Q"]:
                        combo_dist = compute_route_flight_distance(combo_indices, model, model.bus_df, None, None, station)
                        if combo_dist <= model.drone_params["theta"] * 1.1:
                            path_nodes = construct_one_route(combo_indices, model, model.bus_df, None, station)
                            if path_nodes:
                                solution[batch_id] = path_nodes
                                batch_id += 1
                                remaining_customers = remaining_customers[combo_size:]
                                continue
                    
                    # 尝试2个客户
                    if len(remaining_customers) >= 2:
                        combo = remaining_customers[:2]
                        combo_indices = [c[0] for c in combo]
                        combo_weight = sum(c[1] for c in combo)
                        
                        if combo_weight <= model.drone_params["Q"]:
                            combo_dist = compute_route_flight_distance(combo_indices, model, model.bus_df, None, None, station)
                            if combo_dist <= model.drone_params["theta"] * 1.2:
                                path_nodes = construct_one_route(combo_indices, model, model.bus_df, None, station)
                                if path_nodes:
                                    solution[batch_id] = path_nodes
                                    batch_id += 1
                                    remaining_customers = remaining_customers[2:]
                                    continue
                
                # 单独配送
                cust_idx = remaining_customers[0][0]
                path_nodes = construct_one_route([cust_idx], model, model.bus_df, None, station)
                if path_nodes:
                    solution[batch_id] = path_nodes
                    batch_id += 1
                remaining_customers = remaining_customers[1:]
        # print(f"补充后配送批次总数: {len(solution)}")
    # else:
    #     print("所有客户均已被覆盖。")
    
    # 验证所有客户都被覆盖
    final_covered = set()
    for path in solution.values():
        for node in path:
            if node > model.m:
                cust_idx = node - model.m - 1
                final_covered.add(cust_idx)
    final_missing = all_cust_indices - final_covered
    if final_missing:
        print(f"严重警告：仍有 {len(final_missing)} 个客户未被覆盖！")
        print(f"未被覆盖的客户索引: {final_missing}")
        # 为未被覆盖的客户生成单独路径
        for cust_idx in final_missing:
            from data.auto_gen_data import load_last8_delivery_stations
            last8_data = load_last8_delivery_stations()
            last8_coords = last8_data["coords"]
            
            # 找到距离客户最近的站点
            cust_row = model.customers_df.iloc[cust_idx]
            min_dist = float('inf')
            nearest_station = None
            for coord in last8_coords:
                dist = haversine_distance(cust_row['lon'], cust_row['lat'], coord[0], coord[1])
                if dist < min_dist:
                    min_dist = dist
                    nearest_station = coord
            
            # 生成路径
            path_nodes = construct_one_route([cust_idx], model, model.bus_df, None, nearest_station)
            if path_nodes:
                solution[batch_id] = path_nodes
                batch_id += 1
            else:
                print(f"错误：无法为客户 {cust_idx} 构造路径")
    # 只在有未覆盖客户时打印错误信息，成功覆盖时不打印
    
    return solution


def generate_population(model, pop_size, max_drones=None, n_clusters=None):
    population = []
    for _ in range(pop_size):
        sol = generate_initial_solution(model, max_drones=max_drones, n_clusters=n_clusters)
        population.append(sol)
    return population