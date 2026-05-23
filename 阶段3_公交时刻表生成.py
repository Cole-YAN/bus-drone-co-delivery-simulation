# -*- coding: utf-8 -*-
"""
阶段3：公交时刻表生成
- 根据公交数据和发车间隔生成每趟车的到站时间
- 保存为JSON文件
"""
import pandas as pd
import numpy as np
import json
import os
import sys
# 添加项目根目录到路径，以便导入 src
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.core.config import BUS_CONFIG, ROOT_PATH

def generate_bus_schedule(df_bus, bus_params):
    """
    生成公交时刻表
    参数:
        df_bus: 公交站点DataFrame，必须包含 '站点名称' 和 'next_dist' 列
        bus_params: 公交参数，必须包含 'speed' 和 'departure_interval'
    返回:
        bus_schedule: 字典 {bus_id: {station_name: arrival_time}}
    """
    # 计算站点间行驶时间 (min)
    travel_times = []
    stop_duration = bus_params.get("stop_duration", 0.5)  # 默认停靠时间为0.5分钟/站（30秒）
    # 假设每公里平均有2个红绿灯，每个红绿灯平均等待时间为1分钟
    traffic_light_time_per_km = 2 * 1.0  # 每个红绿灯平均等待1分钟
    
    for i in range(len(df_bus)-1):
        dist = df_bus.iloc[i]['next_dist']
        # 基础行驶时间
        base_time = dist / bus_params["speed"] * 60
        # 加上红绿灯等待时间
        traffic_light_time = dist * traffic_light_time_per_km
        total_time = base_time + traffic_light_time
        travel_times.append(total_time)
    
    cum_times = [0]
    for i, t in enumerate(travel_times):
        cum_times.append(cum_times[-1] + t + stop_duration)

    # 反向行驶时间计算
    reverse_travel_times = []
    for i in range(len(df_bus)-1, 0, -1):
        dist = df_bus.iloc[i-1]['next_dist']
        # 基础行驶时间
        base_time = dist / bus_params["speed"] * 60
        # 加上红绿灯等待时间
        traffic_light_time = dist * traffic_light_time_per_km
        total_time = base_time + traffic_light_time
        reverse_travel_times.append(total_time)
    reverse_cum_times = [0]
    for i, t in enumerate(reverse_travel_times):
        reverse_cum_times.append(reverse_cum_times[-1] + t + stop_duration)

    start_time = 0  # 抽象时间，从0分钟开始
    end_time = 660  # 运行11小时，足够覆盖实验需求
    interval = bus_params["departure_interval"]
    bus_schedule = {}
    bus_id = 0
    
    # 生成正向班次（从首站出发）
    t = start_time
    forward_bus_id = 1
    while t <= end_time:
        schedule = {}
        for i, cum in enumerate(cum_times):
            schedule[df_bus.iloc[i]['站点名称']] = round(t + cum, 1)
        bus_schedule[f'上行-{forward_bus_id}'] = schedule
        forward_bus_id += 1
        t += interval
    
    # 生成反向班次（从末站出发）
    t = start_time
    reverse_bus_id = 1
    while t <= end_time:
        schedule = {}
        for i, cum in enumerate(reverse_cum_times):
            schedule[df_bus.iloc[len(df_bus)-1-i]['站点名称']] = round(t + cum, 1)
        bus_schedule[f'下行-{reverse_bus_id}'] = schedule
        reverse_bus_id += 1
        t += interval
    
    return bus_schedule

# ====================== 主程序（直接运行时生成时刻表并保存） ======================
if __name__ == "__main__":
    # 从新数据目录读取原始文件
    df_bus = pd.read_excel(os.path.join(ROOT_PATH, "data", "raw", "成都10路公交.xlsx"))
    # 确保列名正确
    df_bus.rename(columns={
        '经度（GCJ02）': 'lon',
        '纬度（GCJ02）': 'lat',
        '下一站实际距离（km）': 'next_dist'
    }, inplace=True)
    df_bus.sort_values('站点顺序', inplace=True)

    # 使用 BUS_CONFIG 作为参数
    bus_schedule = generate_bus_schedule(df_bus, BUS_CONFIG)

    # 保存到新数据目录
    output_dir = os.path.join(ROOT_PATH, "data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "公交时刻表.json"), 'w', encoding='utf-8') as f:
        json.dump(bus_schedule, f, indent=2, ensure_ascii=False)
    print(f"✅ 公交时刻表已生成并保存至 {output_dir}，共 {len(bus_schedule)} 趟班次。")