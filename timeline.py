# -*- coding: utf-8 -*-
"""
时间线生成模块：根据最优解生成详细的配送过程时间线（每秒状态）
"""
import numpy as np
import pandas as pd
from src.core.utils import haversine_distance, get_next_bus_time
from src.core.config import WAREHOUSE, DRONE_CONFIG, BUS_CONSTRAINTS




def get_node_coord(node_idx, model):
    if node_idx == 0:
        return (WAREHOUSE['lon'], WAREHOUSE['lat'])
    elif node_idx <= model.m:
        idx = node_idx - 1
        return (model.bus_df.iloc[idx]['lon'], model.bus_df.iloc[idx]['lat'])
    else:
        idx = node_idx - 1 - model.m
        return (model.customers_df.iloc[idx]['lon'], model.customers_df.iloc[idx]['lat'])

def check_bus_constraints(current_time, current_cargo_count, current_cargo_weight, current_drone_onboard):
    """检查公交动态约束：行李区容量、载重限制"""
    # 移除挂载数量限制
    # 从配置中读取公交车最大包裹数量
    from src.core.config import BUS_CONFIG
    max_parcel_count = BUS_CONFIG.get("max_parcel_count", 50)
    # 使用80%的最大容量作为可用容量，确保有足够的空间
    available = int(max_parcel_count * 0.8)
    if current_cargo_count > available:
        print(f"❌ 约束违规：行李区包裹数{current_cargo_count} > 可用容量{available}")
        return False
    # 检查载重限制（从配置中获取，默认为200kg）
    max_cargo_weight = BUS_CONFIG.get("max_cargo_weight", 200.0)
    if current_cargo_weight > max_cargo_weight:
        print(f"❌ 约束违规：公交载重{current_cargo_weight:.2f}kg > 最大载重{max_cargo_weight:.2f}kg")
        return False
    return True

def check_drone_constraints(drone_state, current_cargo_weight):
    """检查无人机动态约束：空载挂载、载重限制"""
    if drone_state == "on_bus" and current_cargo_weight > 1e-3:
        print(f"❌ 约束违规：无人机挂载公交时载重{current_cargo_weight}kg ≠0")
        return False
    if drone_state == "flying" and current_cargo_weight > DRONE_CONFIG["Q"]:
        print(f"❌ 约束违规：无人机飞行时载重{current_cargo_weight}kg > 10kg")
        return False
    return True





from src.core.utils import haversine_distance

def compute_drone_path_stats(drone_id, path, model, bus_schedule, delay_rate=0.0):
    """
    与 simulate_drone 完全相同的计算逻辑，返回飞行距离(km)、悬停时间(min)和关键事件列表
    """
    flight_distance = 0.0
    hover_time = 0.0
    events = []
    start_delay = (drone_id - 1) * 5.0
    current_time = start_delay
    current_weight = 0.0

    for node in path:
        if model.get_node_type(node) == 'customer':
            current_weight += model.get_customer_weight(node)

    events.append({
        'type': 'takeoff',
        'drone_id': drone_id,
        'time': current_time,
        'node': path[0],
        'station_name': model.get_node_name(path[0]) if path[0] > 0 else '物流中心'
    })

    for i in range(len(path)-1):
        from_node = path[i]
        to_node = path[i+1]
        from_type = model.get_node_type(from_node)
        to_type = model.get_node_type(to_node)

        # 使用无人机专用距离
        dist = model.get_drone_distance(from_node, to_node)

        if from_type == 'bus' and to_type == 'bus':
            travel_time = dist / model.bus_params["speed"] * 60
            current_time += travel_time
            events.append({
                'type': 'bus_travel',
                'drone_id': drone_id,
                'time': current_time,
                'from_node': from_node,
                'to_node': to_node,
                'travel_time': travel_time,
                'station_name': model.get_node_name(to_node)
            })
            continue

        # 飞行段
        drone_speed = model.calculate_drone_speed(current_weight)
        fly_time = 60 * dist / drone_speed
        flight_distance += dist
        current_time += fly_time

        if to_type == 'customer':
            current_weight -= model.get_customer_weight(to_node)
            cust_idx = model.get_customer_index(to_node)
            events.append({
                'type': 'delivery',
                'drone_id': drone_id,
                'time': current_time,
                'node': to_node,
                'customer_id': cust_idx,
                'customer_weight': model.get_customer_weight(to_node)
            })

        if to_type == 'bus' and from_type == 'customer':
            station_name = model.get_node_name(to_node)
            arrival_time = current_time
            events.append({
                'type': 'arrive_bus',
                'drone_id': drone_id,
                'time': arrival_time,
                'node': to_node,
                'station_name': station_name
            })

            if bus_schedule and station_name:
                next_bus_time, next_bus_id = get_next_bus_time(arrival_time, station_name, bus_schedule)
                if next_bus_time is not None and next_bus_time > arrival_time:
                    interval = model.bus_params.get("departure_interval", 9)
                    delay = interval * (delay_rate / 100.0)
                    wait = max(0, next_bus_time - arrival_time + delay)
                else:
                    wait = model.bus_params.get("departure_interval", 10) / 2
            else:
                wait = model.bus_params.get("departure_interval", 10) / 2

            hover_time += wait
            current_time += wait

            events.append({
                'type': 'attach_bus',
                'drone_id': drone_id,
                'time': current_time,
                'node': to_node,
                'station_name': station_name,
                'bus_id': next_bus_id if bus_schedule else None,
                'wait_time': wait
            })

    return flight_distance, hover_time, events


def simulate_drone(drone_id, path, model, bus_schedule, dt=1.0):
    """
    模拟无人机配送过程，返回详细的仿真记录
    
    Args:
        drone_id: 无人机编号
        path: 无人机路径
        model: 模型对象
        bus_schedule: 公交车时刻表
        dt: 时间步长（分钟）
        
    Returns:
        list: 包含每个时间步的无人机状态记录
    """
    records = []
    start_delay = (drone_id - 1) * 5.0
    current_time = start_delay
    current_weight = 0.0
    current_position = path[0] if path else 0
    
    # 计算初始载重
    for node in path:
        if model.get_node_type(node) == 'customer':
            current_weight += model.get_customer_weight(node)

    # 初始状态
    records.append({
        'time': current_time,
        'drone_id': drone_id,
        'position': current_position,
        'weight': current_weight,
        'status': 'waiting',
        'speed': 0.0
    })

    for i in range(len(path)-1):
        from_node = path[i]
        to_node = path[i+1]
        from_type = model.get_node_type(from_node)
        to_type = model.get_node_type(to_node)
        dist = model.get_drone_distance(from_node, to_node)

        # 公交随行段
        if from_type == 'bus' and to_type == 'bus':
            travel_time = dist / model.bus_params["speed"] * 60
            
            # 模拟公交随行过程
            time_elapsed = 0
            while time_elapsed < travel_time:
                current_time += dt
                time_elapsed += dt
                records.append({
                    'time': current_time,
                    'drone_id': drone_id,
                    'position': from_node,  # 在公交车上，位置不变
                    'weight': current_weight,
                    'status': 'on_bus',
                    'speed': model.bus_params["speed"]
                })
            
            # 到达新站点
            current_position = to_node
            records.append({
                'time': current_time,
                'drone_id': drone_id,
                'position': current_position,
                'weight': current_weight,
                'status': 'on_bus',
                'speed': 0.0
            })
            continue

        # 飞行段
        drone_speed = model.calculate_drone_speed(current_weight)
        fly_time = 60 * dist / drone_speed
        
        # 模拟飞行过程
        time_elapsed = 0
        while time_elapsed < fly_time:
            current_time += dt
            time_elapsed += dt
            records.append({
                'time': current_time,
                'drone_id': drone_id,
                'position': from_node,  # 飞行中位置不变
                'weight': current_weight,
                'status': 'flying',
                'speed': drone_speed
            })
        
        # 到达目标点
        current_position = to_node
        
        # 配送事件
        if to_type == 'customer':
            current_weight -= model.get_customer_weight(to_node)
            records.append({
                'time': current_time,
                'drone_id': drone_id,
                'position': current_position,
                'weight': current_weight,
                'status': 'delivering',
                'speed': 0.0
            })
        
        # 到达公交站
        if to_type == 'bus':
            station_name = model.get_node_name(to_node)
            arrival_time = current_time
            
            # 等待公交车
            if bus_schedule and station_name:
                next_bus_time, next_bus_id = get_next_bus_time(arrival_time, station_name, bus_schedule)
                if next_bus_time is not None and next_bus_time > arrival_time:
                    wait = next_bus_time - arrival_time
                else:
                    wait = model.bus_params.get("departure_interval", 10) / 2
            else:
                wait = model.bus_params.get("departure_interval", 10) / 2
            
            # 模拟等待过程
            time_elapsed = 0
            while time_elapsed < wait:
                current_time += dt
                time_elapsed += dt
                records.append({
                    'time': current_time,
                    'drone_id': drone_id,
                    'position': current_position,
                    'weight': current_weight,
                    'status': 'waiting_bus',
                    'speed': 0.0
                })
            
            # 上车
            records.append({
                'time': current_time,
                'drone_id': drone_id,
                'position': current_position,
                'weight': current_weight,
                'status': 'on_bus',
                'speed': 0.0
            })
        
        # 其他情况（如到达物流中心）
        else:
            records.append({
                'time': current_time,
                'drone_id': drone_id,
                'position': current_position,
                'weight': current_weight,
                'status': 'arrived',
                'speed': 0.0
            })

    return records