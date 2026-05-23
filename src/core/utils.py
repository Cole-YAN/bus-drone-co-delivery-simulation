# src/core/utils.py
import numpy as np
import math
from math import radians, sin, cos, sqrt, asin

def haversine_distance(lon1, lat1, lon2, lat2):
    """计算两点间的球面距离 (km)"""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371
    return round(c * r, 3)

def rotate_coordinates(lon, lat, angle_degrees):
    """旋转坐标点"""
    angle_radians = math.radians(angle_degrees)
    center_lon = 104.0668
    center_lat = 30.5728
    rel_lon = lon - center_lon
    rel_lat = lat - center_lat
    cos_theta = math.cos(angle_radians)
    sin_theta = math.sin(angle_radians)
    rotated_lon = rel_lon * cos_theta + rel_lat * sin_theta
    rotated_lat = -rel_lon * sin_theta + rel_lat * cos_theta
    rotated_lon += center_lon
    rotated_lat += center_lat
    return rotated_lon, rotated_lat

def calculate_manhattan_distance(lon1, lat1, lon2, lat2, rotate_angle=45):
    """计算两个经纬度点之间的曼哈顿距离（单位：km），支持坐标旋转"""
    straight_distance = haversine_distance(lon1, lat1, lon2, lat2)
    if rotate_angle != 0:
        lon1_rot, lat1_rot = rotate_coordinates(lon1, lat1, rotate_angle)
        lon2_rot, lat2_rot = rotate_coordinates(lon2, lat2, rotate_angle)
    else:
        lon1_rot, lat1_rot = lon1, lat1
        lon2_rot, lat2_rot = lon2, lat2
    lon_diff = abs(lon2_rot - lon1_rot)
    mid_lat = (lat1_rot + lat2_rot) / 2
    lat_rad = math.radians(mid_lat)
    lon_km_per_degree = 111.320 * math.cos(lat_rad)
    lon_distance = lon_diff * lon_km_per_degree
    lat_diff = abs(lat2_rot - lat1_rot)
    lat_km_per_degree = 110.574
    lat_distance = lat_diff * lat_km_per_degree
    manhattan_distance = lon_distance + lat_distance
    if min(lon_distance, lat_distance) < 0.01:
        return straight_distance
    return manhattan_distance

# ========== 专用距离函数 ==========
def drone_distance(lon1, lat1, lon2, lat2):
    """无人机专用：Haversine 直线距离"""
    return haversine_distance(lon1, lat1, lon2, lat2)

def truck_distance(lon1, lat1, lon2, lat2):
    """卡车专用：旋转曼哈顿距离"""
    return calculate_manhattan_distance(lon1, lat1, lon2, lat2, rotate_angle=45)



def flight_time(distance, weight, drone_params):
    """计算飞行时间 (min)"""
    v = drone_params.get("a", drone_params.get("speed_weight_coeff", -3.0)) * weight + drone_params.get("v_max", drone_params.get("Vmax", 98.0))
    v = max(v, 5.0)
    time_h = distance / v
    return time_h * 60

def haversine_dist_vectorized(coords1, coords2):
    """向量化计算两组经纬度坐标之间的球面距离矩阵"""
    lon1 = np.radians(coords1[:, 0][:, np.newaxis])
    lat1 = np.radians(coords1[:, 1][:, np.newaxis])
    lon2 = np.radians(coords2[:, 0][np.newaxis, :])
    lat2 = np.radians(coords2[:, 1][np.newaxis, :])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371
    return c * r

def get_nearest_station(point_lon, point_lat, stations_df):
    """返回最近公交站点的索引和距离 (km)"""
    min_dist = float('inf')
    nearest_idx = None
    for idx, row in stations_df.iterrows():
        dist = haversine_distance(point_lon, point_lat, row['lon'], row['lat'])
        if dist < min_dist:
            min_dist = dist
            nearest_idx = idx
    return nearest_idx, min_dist

def get_next_bus_time(current_time, station_name, bus_schedule):
    """获取未来最早到达某站的公交时刻（分钟）和公交车信息"""
    bus_times = []
    for bus_id, schedule in bus_schedule.items():
        t = schedule.get(station_name)
        if t is not None and t >= current_time - 1e-6:
            bus_times.append((t, bus_id))
    if bus_times:
        bus_times.sort()
        return bus_times[0]
    return None, None

def estimate_truck_cost(model):
    """该函数已废弃，仅保留占位"""
    return 0.0, 0.0