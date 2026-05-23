# src/simulation/simulator.py
import copy
import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.core.model import Model
from src.algorithm.ga_vns import GA_VNS_SA
from src.core.config import ALGO_CONFIG, CARBON_EMISSION_FACTORS
from src.core.config import DRONE_CONFIG, BUS_CONSTRAINTS


def get_start_delay(drone_id):
    """
    计算无人机启动延迟，与 timeline.py 中一致
    """
    return (drone_id - 1) * 5.0

# ==================== 站点名称匹配与公交车距离计算辅助函数（从 data_exporter 迁移） ====================

def match_station_name(name, station_df_col):
    """
    匹配站点名称，支持去除空格、忽略大小写、全半角转换
    返回匹配到的第一个标准名称，若未找到返回 None
    """
    if not name:
        return None

    # 全角转半角
    def full2half(s):
        return s.translate(str.maketrans("０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
                                           "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))

    target = full2half(str(name).strip().lower())
    best_match = None
    best_ratio = 0.0

    for std_name in station_df_col:
        std = full2half(str(std_name).strip().lower())
        # 精确匹配
        if target == std:
            return std_name
        # 包含匹配
        if target in std or std in target:
            if best_match is None or len(std) > len(str(best_match).strip()):
                best_match = std_name
                best_ratio = 0.9
        else:
            # 相似度匹配
            from difflib import SequenceMatcher
            ratio = SequenceMatcher(None, target, std).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = std_name

    return best_match if best_ratio > 0.7 else None


def calculate_actual_bus_distance_for_operation(start_station, end_station):
    """
    基于实际公交站距离计算公交车运行距离，使用 ROOT_PATH 定位文件
    """
    try:
        from src.core.config import ROOT_PATH
        import pandas as pd
        bus_data_path = os.path.join(ROOT_PATH, 'data', 'raw', '成都10路公交.xlsx')
        if not os.path.exists(bus_data_path):
            print(f"错误：公交车数据文件不存在: {bus_data_path}")
            return 10.0

        df_bus = pd.read_excel(bus_data_path)

        # 使用现有的 match_station_name 函数进行匹配
        start_match = match_station_name(start_station, df_bus['站点名称'])
        end_match = match_station_name(end_station, df_bus['站点名称'])

        if start_match is None or end_match is None:
            print(f"⚠️  公交车站点匹配失败: '{start_station}' → '{end_station}'")
            return 10.0

        # 获取原始索引
        start_idx = df_bus[df_bus['站点名称'] == start_match].index[0]
        end_idx = df_bus[df_bus['站点名称'] == end_match].index[0]

        # 计算两个车站间的距离（累加中间站点的距离）
        distance = 0.0
        if start_idx < end_idx:
            for i in range(start_idx, end_idx):
                if '下一站实际距离（km）' in df_bus.columns:
                    distance += df_bus.iloc[i]['下一站实际距离（km）']
        else:
            for i in range(end_idx, start_idx):
                if '下一站实际距离（km）' in df_bus.columns:
                    distance += df_bus.iloc[i]['下一站实际距离（km）']

        return distance

    except Exception as e:
        print(f"计算公交车运行距离时出错: {e}")
        import traceback
        traceback.print_exc()
        return 10.0

def export_solution_from_events(model, solution, details, scenario_name, output_dir, enable_validation=True):
    """
    基于 evaluate_solution 返回的 details 中的 'events' 导出所有表格
    统一使用绝对时间 + 真实客户 id
    修复：站点精确匹配、装货运输按实际起降站点拆分
    """
    import pandas as pd
    import os
    from src.core.config import CARBON_EMISSION_FACTORS

    DRONE_EMISSION_FACTOR = CARBON_EMISSION_FACTORS["drone"] / 1000
    BUS_EMISSION_FACTOR = CARBON_EMISSION_FACTORS["bus"] / 1000

    # 获取公交时刻表
    bus_schedule = model.bus_schedule
    if not bus_schedule:
        print("警告：无公交时刻表，无法计算起降点起飞及附挂时间")
        return

    # 构建无人机出发公交车和出发时间映射
    drone_departure_bus = {}
    drone_departure_time = {}
    bus_batches_info = details.get('bus_batches', [])
    cumulative = 0
    for batch in bus_batches_info:
        batch_drones = batch.get('drone_batches', 0)
        bus_id = batch.get('bus_id', '上行-1')
        dep_time = batch.get('departure_time', 0.0)
        for idx in range(cumulative + 1, cumulative + batch_drones + 1):
            drone_departure_bus[idx] = bus_id
            drone_departure_time[idx] = dep_time
        cumulative += batch_drones

    # ========== 修复1：精确+最长匹配函数 ==========
    def _match_station_time(bus_id, station_name):
        """返回公交车到达指定站点的绝对时间，优先精确匹配，再最长匹配"""
        if bus_id not in bus_schedule:
            return None
        # 防御：station_name 为 None 或空字符串时直接返回 None
        if not station_name:
            return None
        schedule = bus_schedule[bus_id]
        # 精确匹配
        if station_name in schedule:
            return schedule[station_name]
        # 模糊匹配：选择名称最长的匹配项（最具体）
        best_match = None
        best_time = None
        for s, t in schedule.items():
            if not s:
                continue
            if station_name in s or s in station_name:
                if best_match is None or len(s) > len(best_match):
                    best_match = s
                    best_time = t
        return best_time

    # 辅助函数：查询公交车到达某站的绝对时间（使用修复后的匹配）
    def get_bus_arrival(bus_id, station_name):
        if not station_name:  # 防御
            return None
        return _match_station_time(bus_id, station_name)

    # 辅助函数：查询下行方向最近一班车的绝对时间和车辆编号
    def get_next_down_bus(arrival_time, station_name):
        if not station_name:  # 防御
            return None, None
        candidates = []
        for bus_id, schedule in bus_schedule.items():
            if not bus_id.startswith('下行-'):
                continue
            t = _match_station_time(bus_id, station_name)
            if t is not None and t >= arrival_time - 1e-6:
                candidates.append((t, bus_id))
        if not candidates:
            return None, None
        candidates.sort()
        return candidates[0][1], candidates[0][0]

    if enable_validation:
        # 可保留原有的数据一致性验证逻辑，此处省略以节省篇幅
        pass

    events = details.get('events', [])
    if not events:
        print("警告：无事件数据，无法导出详细表格")
        return

    # 按无人机分组事件
    drone_events = {}
    for ev in events:
        drone_events.setdefault(ev['drone_id'], []).append(ev)

    # ========================= 1. flights_info.csv =========================
    flights_data = []
    for drone_id, ev_list in drone_events.items():
        takeoff_ev = next((e for e in ev_list if e['type'] == 'takeoff'), None)
        if takeoff_ev is None:
            continue
        takeoff_rel = takeoff_ev['time']
        takeoff_station = takeoff_ev.get('station_name', '')

        up_bus = drone_departure_bus.get(drone_id, '上行-1')
        departure_abs = drone_departure_time.get(drone_id, 0.0)

        takeoff_abs = get_bus_arrival(up_bus, takeoff_station)
        if takeoff_abs is None:
            takeoff_abs = departure_abs + (takeoff_rel - 0)

        deliveries = sorted([e for e in ev_list if e['type'] == 'delivery'], key=lambda x: x['time'])
        delivery_customers = []
        for d in deliveries:
            idx = d['customer_id']
            if 0 <= idx < len(model.customers_df):
                real_id = model.customers_df.iloc[idx]['id']
                delivery_customers.append(str(real_id))
            else:
                delivery_customers.append(str(idx))

        delivery_abs_times = []
        for d in deliveries:
            d_rel = d['time']
            d_abs = takeoff_abs + (d_rel - takeoff_rel)
            delivery_abs_times.append(d_abs)
        avg_delivery_abs = sum(delivery_abs_times) / len(delivery_abs_times) if delivery_abs_times else 0.0

        arrive_ev = next((e for e in ev_list if e['type'] == 'arrive_bus'), None)
        if arrive_ev is not None:
            arrive_rel = arrive_ev['time']
            arrival_abs = takeoff_abs + (arrive_rel - takeoff_rel)
            nearest_station = arrive_ev.get('station_name', '')
        else:
            arrival_abs = 0.0
            nearest_station = ''

        if nearest_station and arrival_abs > 0:
            down_bus, attach_abs = get_next_down_bus(arrival_abs, nearest_station)
            if down_bus is None:
                down_bus = 'null'
                attach_abs = 0.0
        else:
            down_bus = 'null'
            attach_abs = 0.0

        flight_dist = details.get('drone_flight_dists', {}).get(drone_id, 0.0)

        flights_data.append({
            "实验场景": scenario_name,
            "无人机ID": drone_id,
            "起降站点": takeoff_station,
            "配送客户点": ",".join(delivery_customers),
            "订单顺序": ",".join(delivery_customers),
            "最后客户点最近公交站": nearest_station,
            "出发搭乘的公交车编号": up_bus,
            "返回时附挂公交车": down_bus,
            "从物流中心出发时刻(分钟)": departure_abs,
            "起降点起飞时刻(分钟)": takeoff_abs,
            "平均配送完成时刻(分钟)": avg_delivery_abs,
            "到达就近公交站时刻(分钟)": arrival_abs,
            "附挂上车时刻(分钟)": attach_abs,
            "运行距离(km)": flight_dist,
            "碳排放量(kg)": flight_dist * DRONE_EMISSION_FACTOR
        })
    if flights_data:
        pd.DataFrame(flights_data).to_csv(os.path.join(output_dir, "flights_info.csv"), index=False, encoding='utf-8-sig')

    # ========================= 2. customer_allocation.csv =========================
    cust_data = []
    for ev in events:
        if ev['type'] == 'delivery':
            cust_idx = ev['customer_id']
            if 0 <= cust_idx < len(model.customers_df):
                row = model.customers_df.iloc[cust_idx]
                lon, lat = row['lon'], row['lat']
                weight = row['weight']
                real_cust_id = row['id']
            else:
                lon, lat, weight = 0.0, 0.0, 0.0
                real_cust_id = cust_idx

            same_drone = [e for e in events if e['type'] == 'delivery' and e['drone_id'] == ev['drone_id'] and e['time'] <= ev['time']]
            seq = len(same_drone)

            takeoff = next((e for e in events if e['type'] == 'takeoff' and e['drone_id'] == ev['drone_id']), None)
            takeoff_station = takeoff.get('station_name', '') if takeoff else ''

            bus_id = "上行-1"
            cum = 0
            for batch in bus_batches_info:
                cum += batch.get('drone_batches', 0)
                if ev['drone_id'] <= cum:
                    bus_id = batch.get('bus_id', '上行-1')
                    break

            takeoff_rel = takeoff['time'] if takeoff else 0.0
            takeoff_abs = None
            for f in flights_data:
                if f["无人机ID"] == ev['drone_id']:
                    takeoff_abs = f["起降点起飞时刻(分钟)"]
                    break
            if takeoff_abs is None:
                takeoff_abs = drone_departure_time.get(ev['drone_id'], 0.0) + (takeoff_rel - 0)
            delivery_abs = takeoff_abs + (ev['time'] - takeoff_rel)

            if delivery_abs < takeoff_abs:
                print(f"警告：无人机{ev['drone_id']} 客户{real_cust_id} 送达时间({delivery_abs})早于起飞时间({takeoff_abs})")
                delivery_abs = takeoff_abs + 5.0

            cust_data.append({
                "实验场景": scenario_name,
                "客户订单编号": real_cust_id,
                "客户订单坐标": f"({lon:.6f}, {lat:.6f})",
                "客户订单质量": weight,
                "分配的起降点公交车站": takeoff_station,
                "分配的无人机架次编号": ev['drone_id'],
                "配送序号": seq,
                "出发公交车编号": bus_id,
                "送达时间(分钟)": delivery_abs
            })
    if cust_data:
        pd.DataFrame(cust_data).to_csv(os.path.join(output_dir, "customer_allocation.csv"), index=False, encoding='utf-8-sig')

    # ========================= 3. time_calculation_details.csv =========================
    time_data = []
    for ev in events:
        if ev['type'] == 'takeoff':
            drone_id = ev['drone_id']
            dep_abs = drone_departure_time.get(drone_id, 0.0)
            time_data.append({
                "实验场景": scenario_name,
                "无人机ID": drone_id,
                "类型": "无人机整体",
                "关联公交车": "",
                "事件": "从物流中心出发",
                "时刻(分钟)": dep_abs
            })
            takeoff_abs = 0.0
            for f in flights_data:
                if f["无人机ID"] == drone_id:
                    takeoff_abs = f["起降点起飞时刻(分钟)"]
                    break
            time_data.append({
                "实验场景": scenario_name,
                "无人机ID": drone_id,
                "类型": "无人机整体",
                "关联公交车": drone_departure_bus.get(drone_id, '上行-1'),
                "事件": "起降点起飞",
                "时刻(分钟)": takeoff_abs
            })
        elif ev['type'] == 'delivery':
            drone_id = ev['drone_id']
            takeoff_abs = None
            for f in flights_data:
                if f["无人机ID"] == drone_id:
                    takeoff_abs = f["起降点起飞时刻(分钟)"]
                    break
            takeoff_rel = next((e['time'] for e in events if e['type'] == 'takeoff' and e['drone_id'] == drone_id), 0.0)
            if takeoff_abs is None:
                takeoff_abs = drone_departure_time.get(drone_id, 0.0) + (takeoff_rel - 0)
            delivery_abs = takeoff_abs + (ev['time'] - takeoff_rel)
            time_data.append({
                "实验场景": scenario_name,
                "无人机ID": drone_id,
                "类型": "客户配送",
                "关联公交车": "",
                "事件": f"配送客户{ev['customer_id']}完成",
                "时刻(分钟)": delivery_abs
            })
        elif ev['type'] == 'arrive_bus':
            drone_id = ev['drone_id']
            takeoff_abs = None
            for f in flights_data:
                if f["无人机ID"] == drone_id:
                    takeoff_abs = f["起降点起飞时刻(分钟)"]
                    break
            takeoff_rel = next((e['time'] for e in events if e['type'] == 'takeoff' and e['drone_id'] == drone_id), 0.0)
            if takeoff_abs is None:
                takeoff_abs = drone_departure_time.get(drone_id, 0.0) + (takeoff_rel - 0)
            arrival_abs = takeoff_abs + (ev['time'] - takeoff_rel)
            time_data.append({
                "实验场景": scenario_name,
                "无人机ID": drone_id,
                "类型": "无人机整体",
                "关联公交车": "",
                "事件": "到达就近公交站",
                "时刻(分钟)": arrival_abs
            })
        elif ev['type'] == 'attach_bus':
            drone_id = ev['drone_id']
            attach_abs = 0.0
            ret_bus = ''
            for f in flights_data:
                if f["无人机ID"] == drone_id:
                    attach_abs = f["附挂上车时刻(分钟)"]
                    ret_bus = f["返回时附挂公交车"]
                    break
            time_data.append({
                "实验场景": scenario_name,
                "无人机ID": drone_id,
                "类型": "无人机整体",
                "关联公交车": ret_bus,
                "事件": "附挂上车",
                "时刻(分钟)": attach_abs
            })
    if time_data:
        pd.DataFrame(time_data).to_csv(os.path.join(output_dir, "time_calculation_details.csv"), index=False, encoding='utf-8-sig')

    # ========================= 4. stations_info.csv =========================
    stations_info = {}
    for flight in flights_data:
        station = flight["起降站点"]
        if station not in stations_info:
            stations_info[station] = {"station": station, "flights": []}
        stations_info[station]["flights"].append({
            "drone_id": flight["无人机ID"],
            "delivery_customers": flight["配送客户点"].split(",")
        })
    stations_rows = []
    for station, info in stations_info.items():
        for flight in info["flights"]:
            stations_rows.append({
                "实验场景": scenario_name,
                "起降站点": station,
                "无人机ID": flight["drone_id"],
                "运输订单": ",".join(flight["delivery_customers"])
            })
    if stations_rows:
        pd.DataFrame(stations_rows).to_csv(os.path.join(output_dir, "stations_info.csv"), index=False, encoding='utf-8-sig')

    # ========================= 5. bus_operation_details.csv =========================
    # 修复：装货运输改为按公交车实际停靠顺序累加距离，而不是每个起降站点独立计算
    # 首先读取公交站点顺序（用于计算距离）
    bus_data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                 'data', 'raw', '成都10路公交.xlsx')
    if os.path.exists(bus_data_path):
        df_order = pd.read_excel(bus_data_path)
        # 标准化站点名称后再作为字典键
        station_order = {}
        for idx, row in df_order.iterrows():
            raw_name = row['站点名称']
            # 使用与后续相同的标准化函数
            std_name = match_station_name(raw_name, model.bus_df['name'])
            if std_name is None:
                std_name = raw_name  # 回退到原始名称
            station_order[std_name] = idx
    else:
        station_order = {}
        print("警告：未找到公交顺序文件，无法计算实际距离，使用默认距离")

    # ---------- 装货运输（修正版）----------
    # 收集每个公交车需要停靠的所有起降站点
    bus_stations_map = {}  # bus_id -> set of stations (标准化后)
    bus_drones_map = {}  # bus_id -> set of drone_ids
    # 预先加载标准名称映射
    station_std_map = {}
    for flight in flights_data:
        bus_id = flight["出发搭乘的公交车编号"]
        raw_station = flight["起降站点"]
        # 标准化站点名称
        if raw_station not in station_std_map:
            station_std_map[raw_station] = match_station_name(raw_station, model.bus_df['name']) or raw_station
        std_station = station_std_map[raw_station]
        drone_id = flight["无人机ID"]
        if bus_id == "null":
            continue
        bus_stations_map.setdefault(bus_id, set()).add(std_station)
        bus_drones_map.setdefault(bus_id, set()).add(drone_id)

    bus_ops = []
    for bus_id, stations in bus_stations_map.items():
        if not stations:
            continue
        # 将站点按公交线路顺序排序（升序）
        sorted_stations = sorted(stations, key=lambda s: station_order.get(s, float('inf')))
        # 计算总距离：蛟龙港海滨城站 → 第一个站点 → ... → 最后一个站点
        total_dist = 0.0
        prev = "蛟龙港海滨城站"
        for curr in sorted_stations:
            dist = calculate_actual_bus_distance_for_operation(prev, curr)
            total_dist += dist
            prev = curr
        # 该公交车搭载的所有无人机ID
        drone_ids = sorted(bus_drones_map.get(bus_id, set()))
        bus_ops.append({
            "公交车编号": bus_id,
            "搭载无人机ID": ",".join(map(str, drone_ids)),
            "上车车站": "蛟龙港海滨城站",
            "下车车站": sorted_stations[-1],  # 最远站点（或最后一个站点）
            "运行类型": "装货运输",
            "运行距离(km)": total_dist,
            "碳排放量(kg)": total_dist * BUS_EMISSION_FACTOR
        })

    # ---------- 附挂运输（按公交车合并，取最远站点）----------
    # 确保站点名称标准化（复用装货运输部分已经创建的 station_std_map）
    # 如果之前没有创建 station_std_map，则需要先创建
    if 'station_std_map' not in locals():
        station_std_map = {}
        for flight in flights_data:
            raw_station = flight.get("起降站点", "")
            if raw_station and raw_station not in station_std_map:
                std = match_station_name(raw_station, model.bus_df['name'])
                station_std_map[raw_station] = std if std else raw_station

    down_buses = {}  # bus_id -> {'stations': set(), 'drones': set()}
    for flight in flights_data:
        bus_id = flight["返回时附挂公交车"]
        raw_station = flight["最后客户点最近公交站"]
        if bus_id == "null" or not raw_station:
            continue
        # 标准化站点名称
        if raw_station not in station_std_map:
            std_station = match_station_name(raw_station, model.bus_df['name'])
            station_std_map[raw_station] = std_station if std_station else raw_station
        else:
            std_station = station_std_map[raw_station]

        if bus_id not in down_buses:
            down_buses[bus_id] = {'stations': set(), 'drones': set()}
        down_buses[bus_id]['stations'].add(std_station)
        down_buses[bus_id]['drones'].add(flight["无人机ID"])

    for bus_id, info in down_buses.items():
        if not info['stations']:
            continue
        # 找到距离物流中心最远的站点（按实际道路距离）
        # 注意：calculate_actual_bus_distance_for_operation 内部已调用 match_station_name，但为保险仍传递标准化后的名称
        farthest = max(info['stations'], key=lambda s: calculate_actual_bus_distance_for_operation(s, "蛟龙港海滨城站"))
        dist = calculate_actual_bus_distance_for_operation(farthest, "蛟龙港海滨城站")
        drone_ids = sorted(info['drones'])
        bus_ops.append({
            "公交车编号": bus_id,
            "搭载无人机ID": ",".join(map(str, drone_ids)),
            "上车车站": farthest,
            "下车车站": "蛟龙港海滨城站",
            "运行类型": "附挂运输",
            "运行距离(km)": dist,
            "碳排放量(kg)": dist * BUS_EMISSION_FACTOR
        })

    if bus_ops:
        pd.DataFrame(bus_ops).to_csv(os.path.join(output_dir, "bus_operation_details.csv"), index=False,
                                     encoding='utf-8-sig')

def export_cost_breakdown(details, output_dir, run_number):
    """导出单次运行的成本明细到 CSV（公交-无人机协同模式）"""
    import pandas as pd
    flight = details.get("flight_cost", 0)
    hover = details.get("hover_cost", 0)
    depreciation = details.get("depreciation_cost", 0)
    labor = details.get("labor_cost", 0)
    total = flight + hover + depreciation + labor
    data = {
        "指标": ["总成本", "飞行成本", "悬停成本", "折旧成本", "人工成本", "无人机数量"],
        "数值": [total, flight, hover, depreciation, labor, details.get("drone_used", 0)],
        "单位": ["元", "元", "元", "元", "元", "架"]
    }
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(output_dir, "cost_breakdown.csv"), index=False, encoding='utf-8-sig')

class Simulator:
    def __init__(self, name, bus_df, customers_df, bus_schedule, drone_config, cost_config, bus_config):
        self.name = name
        self.model = Model(bus_df, customers_df, drone_config, cost_config, bus_config, bus_schedule)
        self.model.scenario_name = name
        self.drone_config = drone_config
        self.cost_config = cost_config
        self.carbon_factors = CARBON_EMISSION_FACTORS

    def calculate_carbon_emissions(self, timeline_df, details):
        """计算碳排放量"""
        carbon_emissions = {
            "truck_emission": 0.0,
            "bus_emission": 0.0,
            "drone_emission": 0.0,
            "total_emission": 0.0
        }

        # 计算卡车碳排放（纯卡车配送模式）
        if "truck_distance" in details:
            carbon_emissions["truck_emission"] = details["truck_distance"] * self.carbon_factors["truck"] / 1000

        # 初始化公交车行驶距离
        bus_cargo_distance = 0.0
        bus_attach_distance = 0.0

        # 如果 timeline_df 不为 None，先尝试从 details 中提取已有精确距离
        if timeline_df is not None:
            if isinstance(details, dict) and "bus_cargo_distance" in details:
                bus_cargo_distance = details["bus_cargo_distance"]
            if isinstance(details, dict) and "bus_attach_distance" in details:
                bus_attach_distance = details["bus_attach_distance"]

        # 如果没有精确距离，使用实际公交车站距离数据计算
        if bus_cargo_distance == 0:
            bus_cargo_distance = self.calculate_actual_bus_distance(details, "cargo")
            if bus_cargo_distance == 0:
                raise ValueError("公交车装货距离计算为0，请检查实际距离计算逻辑")

        if bus_attach_distance == 0:
            bus_attach_distance = self.calculate_actual_bus_distance(details, "attach")
            if bus_attach_distance == 0:
                raise ValueError("公交车附挂距离计算为0，请检查实际距离计算逻辑")

        # 总公交车行驶距离（无论是否从 details 提取，都执行）
        total_bus_distance = bus_cargo_distance + bus_attach_distance
        carbon_emissions["bus_emission"] = total_bus_distance * self.carbon_factors["bus"] / 1000

        # 计算无人机碳排放
        drone_emission = 0.0
        if isinstance(details, dict) and "flight_dist" in details:
            drone_emission = details["flight_dist"] * self.carbon_factors["drone"] / 1000
        elif isinstance(details, dict) and "flight_distance" in details:
            drone_emission = details["flight_distance"] * self.carbon_factors["drone"] / 1000
        elif isinstance(details, dict) and "flight_paths" in details:
            flight_paths = details["flight_paths"]
            total_flight_distance = 0.0
            for path in flight_paths:
                total_flight_distance += self.calculate_actual_flight_distance(path)
            drone_emission = total_flight_distance * self.carbon_factors["drone"] / 1000
        else:
            raise ValueError("无法获取无人机飞行距离数据，请检查算法实现")

        carbon_emissions["drone_emission"] = drone_emission

        # 计算总碳排放
        carbon_emissions["total_emission"] = (
                carbon_emissions["truck_emission"] +
                carbon_emissions["bus_emission"] +
                carbon_emissions["drone_emission"]
        )

        return carbon_emissions

    def run(self, max_drones=None, runs=3, export_events_path=None, export_best_solution_path=None,
            n_clusters=None, enable_clustering_analysis=False, export_run_convergence=True):
        """
        runs: 运行次数
        export_events_path: 若提供，则导出 events.json 到此目录（使用第一次运行的最优解）
        export_best_solution_path: 若提供，则导出所有运行中成本最低的最优解到此目录
        n_clusters: 可选，指定的聚类数。如果提供，则使用该值作为初始K值
        enable_clustering_analysis: 是否启用聚类分析（新增功能）
        """
        model_temp = copy.deepcopy(self.model)

        # 新增：聚类分析功能（如果启用）
        actual_clusters = None
        actual_centers = None
        if enable_clustering_analysis and export_best_solution_path is not None:
            # 先执行一次聚类分析，获取实际的聚类结果
            from src.algorithm.initial_solution import adaptive_kmeans
            actual_clusters, actual_centers = adaptive_kmeans(model_temp.customers_df, model_temp.bus_df, n_clusters=n_clusters)
            # 使用实际的聚类结果进行展示
            self._run_clustering_analysis_with_given_clusters(model_temp, export_best_solution_path, actual_clusters, actual_centers)

        all_costs = []
        all_details = []
        all_solutions = []
        all_histories = []
        for i in range(runs):
            ga = GA_VNS_SA(model_temp, ALGO_CONFIG, max_drones=max_drones, n_clusters=n_clusters)
            best_sol, history = ga.run()
            total_cost, details = model_temp.evaluate_solution(best_sol)
            all_costs.append(total_cost)
            all_details.append(details)
            all_solutions.append(best_sol)
            all_histories.append(history)

        mean_cost = np.mean(all_costs)
        std_cost = np.std(all_costs)
        # 计算平均 details，跳过非数值类型的键
        avg_details = {}
        for k in all_details[0].keys():
            # 跳过非数值类型的键，如bus_batches
            if isinstance(all_details[0][k], (int, float, np.number)):
                avg_details[k] = np.mean([d[k] for d in all_details])

        # 时间线生成已弃用，直接使用默认 metrics（不影响主要数据导出）
        metrics = {"total_duration": 0, "hover_ratio": 0, "avg_utilization": 0}

        # 获取成本最低的最优解
        best_idx = np.argmin(all_costs)
        best_sol = all_solutions[best_idx]
        best_cost = all_costs[best_idx]
        best_details = all_details[best_idx]
        
        # 构建路径信息
        paths_info = []
        for drone_id, path in best_sol.items():
            path_str = "-".join([str(node) for node in path])
            paths_info.append({
                "drone_id": drone_id,
                "path": path_str
            })

        result = {
            "name": self.name,
            "mean_cost": mean_cost,
            "std_cost": std_cost,
            "best_solution": best_sol,
            "best_cost": best_cost,
            "best_details": best_details,
            "avg_details": avg_details,
            "metrics": metrics,
            "drone_count": len(best_sol),
            "paths": paths_info,
            "histories": all_histories,
            "all_costs": all_costs,  # 新增
            "all_details": all_details  # 新增
        }

        # 如果指定了导出路径，则导出 CSV 文件（使用第一次运行的最优解）
        if export_events_path is not None and len(all_solutions) > 0 and len(all_details) > 0:
            os.makedirs(export_events_path, exist_ok=True)
            export_solution_from_events(model_temp, all_solutions[0], all_details[0],
                                      self.name, export_events_path)
            print(f"✅ CSV 文件已导出至 {export_events_path}")

        # 新增：为每次运行创建详细的文件夹结构
        if export_best_solution_path is not None and len(all_solutions) > 0 and len(all_details) > 0:
            # 根据算法类型创建不同的文件夹结构
            if "improved" in self.name:
                algorithm_type = "改进"
            elif "traditional" in self.name:
                algorithm_type = "传统"
            else:
                algorithm_type = "算法"
            
            # 为每次运行创建单独的文件夹
            # ... 确定 algorithm_type ...
            for i, (sol, details) in enumerate(zip(all_solutions, all_details)):
                run_dir = os.path.join(export_best_solution_path, f"{algorithm_type}-{i + 1}")
                os.makedirs(run_dir, exist_ok=True)
                export_solution_from_events(model_temp, sol, details, f"{self.name}_运行{i + 1}", run_dir)
                export_cost_breakdown(details, run_dir, i + 1)
                if export_run_convergence and i < len(all_histories):  # 增加条件
                    self._export_convergence_data(all_histories[i], run_dir, i + 1)
            
            print(f"✅ {algorithm_type}算法五次运行详细结果已导出至 {export_best_solution_path}")
            
            # 新增：在所有运行完成后导出最优解（确保最优解判断正确）
            best_idx = np.argmin(all_costs)
            best_sol = all_solutions[best_idx]
            best_details = all_details[best_idx]
            os.makedirs(export_best_solution_path, exist_ok=True)
            export_solution_from_events(model_temp, best_sol, best_details,
                                      self.name, export_best_solution_path)
            print(f"✅ 最佳解 CSV 文件已导出至 {export_best_solution_path}（对应运行{best_idx+1}）")
            


        return result

    def _export_convergence_data(self, history, output_dir, run_number):
        """导出单次运行的收敛数据"""
        import pandas as pd
        import matplotlib.pyplot as plt
        
        # 检查history数据的格式
        if isinstance(history, (int, float, np.number)):
            # 如果history是单个数值，则跳过导出
            print(f"⚠️ 运行{run_number}的收敛数据为单个数值，跳过收敛数据导出")
            return
        elif len(history) == 0:
            # 如果history为空，则跳过导出
            print(f"⚠️ 运行{run_number}的收敛数据为空，跳过收敛数据导出")
            return
        
        # 生成收敛数据CSV
        convergence_data = []
        for gen, cost_value in enumerate(history):
            # 处理不同的history格式
            if isinstance(cost_value, (tuple, list)) and len(cost_value) >= 2:
                # 格式为(best_cost, avg_cost)
                best_cost, avg_cost = cost_value[0], cost_value[1]
            else:
                # 格式为单个最优成本值
                best_cost = cost_value
                avg_cost = cost_value  # 平均成本设为与最优成本相同
            
            convergence_data.append({
                '迭代次数': gen + 1,
                '最优成本': best_cost,
                '平均成本': avg_cost
            })
        
        df_convergence = pd.DataFrame(convergence_data)
        csv_path = os.path.join(output_dir, f'convergence_data_run_{run_number}.csv')
        df_convergence.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        # 生成收敛图（使用与实验一相同的视觉风格）
        plt.figure(figsize=(10, 6))
        plt.plot(df_convergence['迭代次数'], df_convergence['最优成本'], 'b-', linewidth=2, label='最优成本')
        
        # 只有当最优成本和平均成本不同时才绘制平均成本线
        if '平均成本' in df_convergence.columns and not df_convergence['最优成本'].equals(df_convergence['平均成本']):
            plt.plot(df_convergence['迭代次数'], df_convergence['平均成本'], 'r--', linewidth=2, label='平均成本')
        
        plt.xlabel('迭代次数', fontsize=12)
        plt.ylabel('成本 (元)', fontsize=12)
        plt.title(f'算法收敛曲线 - 运行{run_number}', fontsize=14)
        plt.legend(frameon=False)  # 移除图例边框
        plt.grid(False)  # 移除网格线
        
        # 设置字体
        plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
        plt.rcParams['font.family'] = ['SimSun', 'Times New Roman']
        
        img_path = os.path.join(output_dir, f'convergence_run_{run_number}.png')
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 运行{run_number}的收敛数据已导出: {csv_path}")

    def _run_clustering_analysis_with_given_clusters(self, model, output_dir, clusters, centers):
        """使用给定的聚类结果执行聚类分析展示（确保与算法实际使用的聚类结果一致）"""
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from sklearn.metrics import silhouette_score
        
        print(f"\n{'='*70}")
        print(f"聚类分析（基于算法实际使用的聚类结果） - {model.scenario_name}")
        print(f"{'='*70}")
        
        df_bus = model.bus_df
        df_cust = model.customers_df
        
        # 计算实际的K值
        actual_k = len(clusters)
        print(f"算法实际使用的K值: {actual_k}")
        
        # 直接使用给定的聚类结果进行展示
        self._display_clustering_results(model, output_dir, clusters, centers, actual_k)
    
    def _display_clustering_results(self, model, output_dir, clusters, centers, k_value):
        """显示聚类结果（使用给定的聚类结果）"""
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import os
        from sklearn.metrics import silhouette_score
        from src.algorithm.initial_solution import adaptive_kmeans
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置字体：中文宋体 + 英文Times New Roman
        plt.rcParams['font.family'] = ['SimSun', 'Times New Roman', 'serif']
        plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 添加字体缓存清除，彻底解决字体警告问题
        import matplotlib.font_manager as fm
        # 不同版本的matplotlib可能有不同的方法，使用try-except避免错误
        try:
            if hasattr(fm, '_rebuild'):
                fm._rebuild()
            elif hasattr(fm, 'fontManager'):
                fm.fontManager._rebuild()
        except:
            pass  # 如果重建失败，继续使用现有字体设置
        
        # 设置中文字体，彻底解决字体警告问题
        try:
            # 严格使用宋体和Times New Roman
            plt.rcParams['font.family'] = ['SimSun', 'Times New Roman', 'serif']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            # 如果失败，使用默认字体
            plt.rcParams['font.family'] = ['SimSun', 'Times New Roman', 'serif']
            plt.rcParams['axes.unicode_minus'] = False
        
        df_bus = model.bus_df
        df_cust = model.customers_df
        
        # 0. 原始算例客户点分布图
        print("\n0. 原始算例客户点分布图")
        from src.utils.chart_style import (
            setup_academic_style, apply_scatter_style, create_figure, 
            set_title, set_labels, set_legend, save_figure, plot_scatter, plot_line, COLOR_SCHEME,
            set_a4_layout_mode
        )
        
        # 设置学术样式（启用A4纸并排模式）
        setup_academic_style()
        set_a4_layout_mode(True)  # 启用A4纸并排字体大小
        
        fig, ax = create_figure(figsize=(12, 8))
        
        # 绘制公交路线（统一使用深蓝色，线宽2.5）
        plot_line(df_bus['lon'], df_bus['lat'], 
                 color='#1f4e79', linewidth=2.5, label='公交路线', ax=ax)
        
        # 绘制公交站点（所有站点使用正方形，包括首站）
        plot_scatter(df_bus['lon'], df_bus['lat'], 
                    color='#1f4e79', s=80, marker='s', label='公交站点', ax=ax, zorder=1)
        
        # 绘制顾客点（置于最上层）
        plot_scatter(df_cust['lon'], df_cust['lat'], 
                    color=COLOR_SCHEME['red'], s=50, marker='o', label='顾客点', ax=ax, zorder=3)
        
        # 绘制物流分拨中心（在公交车首站上方，三角形，亮蓝色）
        first_station_lon, first_station_lat = df_bus['lon'].iloc[0], df_bus['lat'].iloc[0]
        # 物流分拨中心在首站上方，距离类似聚类中心编号的距离
        logistics_center_lon = first_station_lon
        logistics_center_lat = first_station_lat + 0.002  # 向上偏移0.002度
        plot_scatter([logistics_center_lon], [logistics_center_lat], 
                    color='#1E90FF', s=120, marker='^', 
                    label='物流分拨中心', ax=ax, zorder=10)
        
        # 应用学术样式
        apply_scatter_style(ax)
        set_labels('经度', '纬度', ax)
        set_title(f'原始算例客户点分布图 - {model.scenario_name}', ax)
        
        # 图例放在左上角空白处（与聚类结果图统一）
        set_legend(ax, frameon=False, loc='upper left')
        
        # 保存图表
        save_figure(fig, os.path.join(output_dir, 'location_schematic.png'))
        print("原始算例客户点分布图已生成并保存")
        
        # 1. 轮廓系数随 K 值变化图（补充缺失的功能）
        print("\n1. 轮廓系数随 K 值变化图")
        k_values = range(2, min(9, len(df_bus) + 1))  # 修改为2-8，因为只有8个公交车站
        silhouette_scores = []
        
        for k in k_values:
            # 执行K-means聚类
            try:
                test_clusters, test_centers = adaptive_kmeans(df_cust, df_bus, n_clusters=k)
                
                # 将clusters字典转换为标签数组
                labels = np.zeros(len(df_cust), dtype=int)
                for cluster_label, customer_indices in test_clusters.items():
                    for cust_idx in customer_indices:
                        labels[cust_idx] = cluster_label
                
                # 计算轮廓系数
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(df_cust[['lon', 'lat']].values, labels)
                    silhouette_scores.append(score)
                    print(f"K={k}, 轮廓系数={score:.4f}")
                else:
                    silhouette_scores.append(0)
                    print(f"K={k}, 轮廓系数=0（只有一个簇）")
            except Exception as e:
                silhouette_scores.append(0)
                print(f"K={k}, 计算失败: {e}")
        
        # 绘制轮廓系数图（使用学术规范样式）
        from src.utils.chart_style import (
            setup_academic_style, apply_line_style, create_figure, 
            set_title, set_labels, set_legend, save_figure, plot_line, COLOR_SCHEME
        )
        
        # 设置学术样式
        setup_academic_style()
        
        fig, ax = create_figure(figsize=(10, 6))
        
        # 绘制轮廓系数折线
        plot_line(k_values, silhouette_scores, 
                 color=COLOR_SCHEME['green'], linewidth=2.5, 
                 marker='o', markersize=8, label='轮廓系数', ax=ax)
        
        # 应用学术样式
        apply_line_style(ax)
        set_labels('K 值', '轮廓系数', ax)
        set_title(f'轮廓系数随 K 值变化图 - {model.scenario_name}', ax)
        
        # 保存图表
        save_figure(fig, os.path.join(output_dir, 'silhouette_score.png'))
        print("轮廓系数图已生成并保存")
        
        # 导出轮廓系数原始数据
        silhouette_data = pd.DataFrame({
            'K_value': k_values,
            'silhouette_score': silhouette_scores
        })
        silhouette_data.to_csv(os.path.join(output_dir, 'silhouette_scores_data.csv'), index=False, encoding='utf-8-sig')
        print("轮廓系数原始数据已导出")
        
        # 2. K-means 聚类结果（使用给定的聚类结果）
        print("\n2. K-means 聚类结果（算法实际使用的聚类）")
        print(f"最优 K 值: {k_value}")
        
        # 将clusters字典转换为标签数组
        labels = np.zeros(len(df_cust), dtype=int)
        for cluster_label, customer_indices in clusters.items():
            for cust_idx in customer_indices:
                labels[cust_idx] = cluster_label
        
        # 输出聚类详情（按照提供的格式）
        print("\n聚类结果表：")
        print(f"\n{'顾客编号':<10}{'所属簇':<8}{'簇中心站点':<12}")
        print("-" * 30)
        
        cluster_details = []
        customer_cluster_mapping = []
        
        # 获取公交站点名称和坐标
        bus_station_names = df_bus['name'].tolist()
        bus_station_coords = list(zip(df_bus['lon'], df_bus['lat']))
        
        for cluster_label, customer_indices in clusters.items():
            customer_ids = [df_cust.iloc[idx]['id'] for idx in customer_indices]
            center_lon = centers[cluster_label][0]
            center_lat = centers[cluster_label][1]
            cluster_size = len(customer_indices)
            
            # 找到离聚类中心最近的公交站点
            from src.core.utils import haversine_distance
            min_dist = float('inf')
            nearest_station = f"中心{cluster_label}"
            
            for i, (station_lon, station_lat) in enumerate(bus_station_coords):
                dist = haversine_distance(center_lon, center_lat, station_lon, station_lat)
                if dist < min_dist:
                    min_dist = dist
                    nearest_station = bus_station_names[i]
            
            # 为每个客户点添加映射，使用最近的公交站点名称
            for cust_id in customer_ids:
                customer_cluster_mapping.append({
                    '顾客编号': cust_id,
                    '所属簇': cluster_label,
                    '簇中心站点': nearest_station
                })

            # 将 customer_ids 转换为纯整数，并用逗号连接
            clean_ids = ','.join(str(int(x)) for x in customer_ids)
            cluster_details.append({
                '簇标签': cluster_label,
                '客户数量': cluster_size,
                '中心点经度': center_lon,
                '中心点纬度': center_lat,
                '客户点ID': clean_ids  # 输出 "1,2,3,4,5"
            })
        
        # 按顾客编号排序输出
        customer_cluster_mapping.sort(key=lambda x: x['顾客编号'])
        for mapping in customer_cluster_mapping:
            print(f"{mapping['顾客编号']:<10}{mapping['所属簇']:<8}{mapping['簇中心站点']:<12}")
        
        # 保存聚类详情到CSV
        cluster_df = pd.DataFrame(cluster_details)
        cluster_csv_path = os.path.join(output_dir, 'cluster_details.csv')
        cluster_df.to_csv(cluster_csv_path, index=False, encoding='utf-8-sig')
        print(f"聚类详情已保存至: {cluster_csv_path}")
        
        # 绘制聚类结果图（使用学术规范样式）
        from src.utils.chart_style import (
            setup_academic_style, apply_scatter_style, create_figure, 
            set_title, set_labels, set_legend, save_figure, plot_scatter,
            set_a4_layout_mode
        )
        
        # 设置学术样式（启用A4纸并排模式）
        setup_academic_style()
        set_a4_layout_mode(True)  # 启用A4纸并排字体大小
        
        fig, ax = create_figure(figsize=(12, 8))
        
        # 绘制公交路线（统一使用深蓝色，线宽2.5）
        plot_line(df_bus['lon'], df_bus['lat'], 
                 color='#1f4e79', linewidth=2.5, label='公交路线', ax=ax)
        
        # 绘制公交站点（所有站点使用正方形，包括首站）
        plot_scatter(df_bus['lon'], df_bus['lat'], 
                    color='#1f4e79', s=80, marker='s', label='公交站点', ax=ax, zorder=1)
        
        # 绘制顾客点，按簇着色（使用莫兰迪色系，避免与公交线路和聚类中心撞色）
        # 特别注意：彻底避免红色，使用指定的莫兰迪色系颜色
        cluster_colors = ['#d89c7a', '#d6c38b', '#849b91', '#686789', '#979771', 
                         '#b4746b', '#99857e', '#88878d', '#91a0a5', '#b57c82', 
                         '#9a7549', '#9aa690', '#724e52', '#8a95a9']
        for i in range(k_value):
            cluster_points = df_cust[labels == i]
            if not cluster_points.empty:
                plot_scatter(cluster_points['lon'], cluster_points['lat'], 
                           color=cluster_colors[i % len(cluster_colors)], 
                           s=50, marker='o', label=f'簇{i+1}', ax=ax, zorder=3)  # 客户点在最上层
        
        # 绘制聚类中心（红色正方形，比公交车站大两号）
        for i, center in enumerate(centers):
            center_lon, center_lat = center[0], center[1]
            # 使用红色正方形，大小比公交车站大两号
            plot_scatter([center_lon], [center_lat], 
                        color=COLOR_SCHEME['red'], s=150, marker='s',
                        label='聚类中心' if i == 0 else "", ax=ax, zorder=2)  # 聚类中心在公交车站上层
            
            # 添加聚类中心编号（数字右移，留出足够间隙，字体15pt）
            ax.text(center_lon + 0.002, center_lat, f'{i+1}', 
                   fontsize=15, fontweight='bold', ha='left', va='center',
                   fontfamily='Times New Roman', zorder=4)  # 文字在最上层
        
        # 绘制物流分拨中心（在公交车首站上方，三角形，亮蓝色）
        first_station_lon, first_station_lat = df_bus['lon'].iloc[0], df_bus['lat'].iloc[0]
        # 物流分拨中心在首站上方，距离类似聚类中心编号的距离
        logistics_center_lon = first_station_lon
        logistics_center_lat = first_station_lat + 0.002  # 向上偏移0.002度
        plot_scatter([logistics_center_lon], [logistics_center_lat], 
                    color='#1E90FF', s=120, marker='^', 
                    label='物流分拨中心', ax=ax, zorder=2)  # 物流分拨中心与聚类中心同层
        
        # 应用学术样式
        apply_scatter_style(ax)
        set_labels('经度', '纬度', ax)
        set_title(f'K-means 聚类结果（K={k_value}） - {model.scenario_name}', ax)
        
        # 图例放在左上角空白处（与位置图统一）
        set_legend(ax, frameon=False, loc='upper left')
        
        # 保存图表
        save_figure(fig, os.path.join(output_dir, 'clustering_result.png'))
        print("聚类结果图已生成并保存")
        
        print("✅ 聚类分析完成")
    
    def _run_clustering_analysis(self, model, output_dir):
        """执行完整的聚类分析（新增功能）"""
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import platform
        from src.algorithm.initial_solution import adaptive_kmeans
        from sklearn.metrics import silhouette_score
        
        # 健壮的字体设置
        try:
            if platform.system() == 'Windows':
                plt.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Times New Roman']
            elif platform.system() == 'Darwin':  # macOS
                plt.rcParams['font.sans-serif'] = ['Heiti SC', 'STHeiti', 'Times New Roman']
            else:  # Linux
                plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans', 'Times New Roman']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            # 字体设置失败时的回退方案
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
            print("字体设置警告：使用默认字体，中文可能显示异常")
        
        print(f"\n{'='*70}")
        print(f"聚类分析 - {model.scenario_name}")
        print(f"{'='*70}")
        
        df_bus = model.bus_df
        df_cust = model.customers_df
        
        # 0. 原始算例客户点分布图
        print("\n0. 原始算例客户点分布图")
        from src.utils.chart_style import (
            setup_academic_style, apply_scatter_style, create_figure, 
            set_title, set_labels, set_legend, save_figure, plot_scatter, COLOR_SCHEME
        )
        
        # 设置学术样式
        setup_academic_style()
        
        fig, ax = create_figure(figsize=(12, 8))
        
        # 绘制公交路线（使用更深的蓝色，避免荧光）
        ax.plot(df_bus['lon'], df_bus['lat'], color='#1f4e79', linewidth=2.5, label='公交路线')
        
        # 绘制公交站点（统一使用正方形）
        plot_scatter(df_bus['lon'], df_bus['lat'], 
                    color='#1f4e79', s=80, marker='s', label='公交站点', ax=ax)
        
        # 绘制顾客点
        plot_scatter(df_cust['lon'], df_cust['lat'], 
                    color=COLOR_SCHEME['red'], s=50, marker='o', label='顾客点', ax=ax)
        
        # 绘制物流分拨中心（与聚类结果图统一）
        first_station_lon, first_station_lat = df_bus['lon'].iloc[0], df_bus['lat'].iloc[0]
        # 计算物流分拨中心位置（首发站下方偏移，与聚类结果图统一）
        logistics_center_lon = first_station_lon
        logistics_center_lat = first_station_lat - 0.005  # 向下偏移0.005度，距离公交车首站一个公交车站图例的距离
        plot_scatter([logistics_center_lon], [logistics_center_lat], 
                    color='darkgray', s=120, marker='s', 
                    label='物流分拨中心', ax=ax)
        
        # 添加物流分拨中心标注
        ax.text(logistics_center_lon + 0.001, logistics_center_lat, "物流分拨中心", 
                fontsize=10, ha='left', va='center', fontfamily='sans-serif')
        
        # 应用学术样式
        apply_scatter_style(ax)
        set_labels('经度', '纬度', ax)
        set_title(f'原始算例客户点分布图 - {model.scenario_name}', ax)
        
        # 图例放在左上角空白处
        set_legend(ax, frameon=False, loc='upper left')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_figure(fig, os.path.join(output_dir, 'location_schematic.png'))
        print("原始算例客户点分布图已生成并保存")
        
        # 1. 轮廓系数随 K 值变化图
        print("\n1. 轮廓系数随 K 值变化图")
        k_values = range(2, min(9, len(df_bus) + 1))  # 修改为2-8，因为只有8个公交车站
        silhouette_scores = []
        
        for k in k_values:
            # 执行K-means聚类
            try:
                clusters, centers = adaptive_kmeans(df_cust, df_bus, n_clusters=k)
                
                # 将clusters字典转换为标签数组
                labels = np.zeros(len(df_cust), dtype=int)
                for cluster_label, customer_indices in clusters.items():
                    for cust_idx in customer_indices:
                        labels[cust_idx] = cluster_label
                
                if len(set(labels)) > 1:  # 至少有两个簇
                    # 计算轮廓系数
                    score = silhouette_score(df_cust[['lon', 'lat']], labels)
                    silhouette_scores.append(score)
                    print(f"K={k}, 轮廓系数={score:.4f}")
                else:
                    silhouette_scores.append(0)
                    print(f"K={k}, 轮廓系数=0（只有一个簇）")
            except Exception as e:
                print(f"K={k}, 计算失败: {e}")
                silhouette_scores.append(0)
        
        # 绘制轮廓系数图
        plt.figure(figsize=(10, 6))
        plt.plot(k_values, silhouette_scores, 'o-', linewidth=2, color='green')
        plt.xlabel('K 值')
        plt.ylabel('轮廓系数')
        plt.title(f'轮廓系数随 K 值变化图 - {model.scenario_name}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'silhouette_score.png'), dpi=300)
        plt.close()
        print("轮廓系数图已生成并保存")
        
        # 2. K-means 聚类结果
        print("\n2. K-means 聚类结果")
        # 选择最优K值（轮廓系数最大的）
        if silhouette_scores:
            best_k = k_values[np.argmax(silhouette_scores)]
            print(f"最优 K 值: {best_k}")
            
            # 执行最优K值的聚类
            try:
                clusters, centers = adaptive_kmeans(df_cust, df_bus, n_clusters=best_k)
                
                # 将clusters字典转换为标签数组
                labels = np.zeros(len(df_cust), dtype=int)
                for cluster_label, customer_indices in clusters.items():
                    for cust_idx in customer_indices:
                        labels[cust_idx] = cluster_label
                
                # 输出聚类详情（按照提供的格式）
                print("\n聚类结果表：")
                print(f"\n{'顾客编号':<10}{'所属簇':<8}{'簇中心站点':<12}")
                print("-" * 30)
                
                cluster_details = []
                customer_cluster_mapping = []
                
                # 获取公交站点名称
                bus_station_names = df_bus['name'].tolist()
                
                for cluster_label, customer_indices in clusters.items():
                    customer_ids = [df_cust.iloc[idx]['id'] for idx in customer_indices]
                    center_lon = centers[cluster_label][0]
                    center_lat = centers[cluster_label][1]
                    cluster_size = len(customer_indices)
                    
                    # 为每个客户点添加映射，使用实际的公交站点名称
                    for cust_id in customer_ids:
                        # 使用簇标签对应的公交站点名称
                        station_name = bus_station_names[cluster_label] if cluster_label < len(bus_station_names) else f"中心{cluster_label}"
                        customer_cluster_mapping.append({
                            '顾客编号': cust_id,
                            '所属簇': cluster_label,
                            '簇中心站点': station_name
                        })
                    
                    cluster_details.append({
                        '簇标签': cluster_label,
                        '客户数量': cluster_size,
                        '中心点经度': center_lon,
                        '中心点纬度': center_lat,
                        '客户点ID': str(customer_ids)
                    })
                
                # 按顾客编号排序输出
                customer_cluster_mapping.sort(key=lambda x: x['顾客编号'])
                for mapping in customer_cluster_mapping:
                    print(f"{mapping['顾客编号']:<10}{mapping['所属簇']:<8}{mapping['簇中心站点']:<12}")
                
                # 保存聚类详情到CSV
                cluster_df = pd.DataFrame(cluster_details)
                cluster_csv_path = os.path.join(output_dir, 'cluster_details.csv')
                cluster_df.to_csv(cluster_csv_path, index=False, encoding='utf-8-sig')
                print(f"聚类详情已保存至: {cluster_csv_path}")
                
                # 绘制聚类结果图（使用学术规范样式）
                from src.utils.chart_style import (
                    setup_academic_style, apply_scatter_style, create_figure, 
                    set_title, set_labels, set_legend, save_figure, plot_scatter
                )
                
                # 设置学术样式
                setup_academic_style()
                
                fig, ax = create_figure(figsize=(12, 8))
                
                # 绘制公交路线（使用与位置图相同的深蓝色）
                ax.plot(df_bus['lon'], df_bus['lat'], color='#1f4e79', linewidth=2.5, alpha=0.8, label='公交路线')
                
                # 绘制公交站点（统一使用正方形，与位置图保持一致）
                plot_scatter(df_bus['lon'], df_bus['lat'], 
                            color='#1f4e79', s=80, marker='s', label='公交站点', ax=ax)
                
                # 绘制顾客点，按簇着色（使用低饱和色系）
                cluster_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                                 '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
                for i in range(best_k):
                    cluster_points = df_cust[labels == i]
                    if not cluster_points.empty:
                        plot_scatter(cluster_points['lon'], cluster_points['lat'], 
                                   color=cluster_colors[i % len(cluster_colors)], 
                                   s=50, marker='o', label=f'簇{i+1}', ax=ax)
                
                # 绘制聚类中心（统一红色正方形，数字区分）
                for i, center in enumerate(centers):
                    center_lon, center_lat = center[0], center[1]
                    plot_scatter([center_lon], [center_lat], 
                                color='red', s=120, marker='s', 
                                label='聚类中心' if i == 0 else "", ax=ax, zorder=10)  # zorder=10置于顶层
                    
                    # 添加聚类中心编号（数字右移，避免重叠）
                    ax.text(center_lon + 0.001, center_lat, f'{i+1}', 
                           fontsize=10, fontweight='bold', ha='left', va='center',
                           fontfamily='Times New Roman', zorder=11)
                
                # 绘制物流分拨中心（三角形，亮蓝色）
                first_station_lon, first_station_lat = df_bus['lon'].iloc[0], df_bus['lat'].iloc[0]
                logistics_center_lon = first_station_lon
                logistics_center_lat = first_station_lat - 0.005  # 向下偏移0.005度，距离公交车首站一个公交车站图例的距离
                plot_scatter([logistics_center_lon], [logistics_center_lat], 
                            color='#1E90FF', s=120, marker='^', 
                            label='物流分拨中心', ax=ax, zorder=10)
                
                # 应用学术样式
                apply_scatter_style(ax)
                set_labels('经度', '纬度', ax)
                set_title(f'K-means 聚类结果（K={best_k}） - {model.scenario_name}', ax)
                
                # 图例放在左上角空白处（与位置图统一）
                set_legend(ax, frameon=False, loc='upper left')
                
                # 保存图表
                save_figure(fig, os.path.join(output_dir, 'clustering_result.png'))
                print("聚类结果图已生成并保存")
                
            except Exception as e:
                print(f"最优K值聚类失败: {e}")
        
        print("✅ 聚类分析完成")

    def _compute_metrics(self, timeline_df, customers_df):
        default_metrics = {
            "total_duration": 0.0,
            "hover_ratio": 0.0,
            "avg_utilization": 0.0
        }
        if timeline_df.empty:
            return default_metrics
        delivered = timeline_df[timeline_df["status"] == "delivering"]
        if delivered.empty:
            return default_metrics
        last_delivery = delivered["time"].max()
        first_depart = timeline_df["time"].min()
        total_duration = last_delivery - first_depart

        # 计算悬停时间占比：按无人机分别计算后平均
        drone_hover_ratios = []
        for drone_id in timeline_df[timeline_df["entity_type"]=="drone"]["entity_id"].unique():
            df = timeline_df[(timeline_df["entity_type"]=="drone") & (timeline_df["entity_id"]==drone_id)]
            if df.empty:
                continue
            # 按时间排序
            df = df.sort_values("time")
        # 计算悬停时间（已移除悬停逻辑，始终为0）
        hover_ratio = 0.0

        # 计算无人机平均利用率
        flight_time = {}
        total_time = {}
        for drone_id in timeline_df[timeline_df["entity_type"]=="drone"]["entity_id"].unique():
            df = timeline_df[(timeline_df["entity_type"]=="drone") & (timeline_df["entity_id"]==drone_id)]
            if df.empty:
                continue
            # 按时间排序
            df = df.sort_values("time")
            # 累加飞行状态的时间
            flying = 0.0
            for i in range(len(df)-1):
                if df.iloc[i]["status"] == "flying":
                    flying += df.iloc[i+1]["time"] - df.iloc[i]["time"]
            total = df["time"].max() - df["time"].min()
            flight_time[drone_id] = flying
            total_time[drone_id] = total
        # 避免除零
        utilizations = [flight_time[d]/total_time[d] for d in flight_time if total_time[d] > 0]
        avg_utilization = np.mean(utilizations) if utilizations else 0

        return {
            "total_duration": total_duration,
            "hover_ratio": hover_ratio,
            "avg_utilization": avg_utilization
        }

    def calculate_actual_bus_distance(self, details, distance_type):
        """
        基于成都10路公交.xlsx中的实际车站间距离计算公交车运输距离
        
        Args:
            details: 算法返回的详细信息
            distance_type: "cargo" - 装货距离, "attach" - 附挂距离
            
        Returns:
            实际公交车行驶距离（km）
        """
        try:
            # 读取成都10路公交.xlsx文件
            bus_data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                        'data', 'raw', '成都10路公交.xlsx')
            df_bus = pd.read_excel(bus_data_path)
            
            # 检查是否有下一站实际距离列
            if '下一站实际距离（km）' not in df_bus.columns:
                raise ValueError("成都10路公交.xlsx中缺少'下一站实际距离（km）'列")
            
            # 公交车运行路径：物流中心（蛟龙港海滨城站）→ 太平园站 → 各起降点
            # 根据distance_type计算不同路径的距离
            if distance_type == "cargo":
                # 装货距离：物流中心到太平园站 + 太平园站到起降点
                # 物流中心到太平园站：使用实际车站间距离累加
                total_distance = 0.0
                
                # 找到物流中心（蛟龙港海滨城站）和太平园站的位置
                logistics_center_idx = None
                taipingyuan_idx = None
                
                for idx, row in df_bus.iterrows():
                    if '蛟龙港海滨城站' in str(row['站点名称']):
                        logistics_center_idx = idx
                    if '太平园站' in str(row['站点名称']):
                        taipingyuan_idx = idx
                
                if logistics_center_idx is None or taipingyuan_idx is None:
                    raise ValueError("无法找到物流中心或太平园站的位置")
                
                # 计算物流中心到太平园站的实际距离
                if logistics_center_idx < taipingyuan_idx:
                    # 正向计算距离
                    for i in range(logistics_center_idx, taipingyuan_idx):
                        if i < len(df_bus) - 1:
                            total_distance += df_bus.iloc[i]['下一站实际距离（km）']
                else:
                    # 反向计算距离
                    for i in range(taipingyuan_idx, logistics_center_idx):
                        if i < len(df_bus) - 1:
                            total_distance += df_bus.iloc[i]['下一站实际距离（km）']
                
                # 太平园站到起降点的平均距离（基于实际公交车站距离）
                # 使用最后8个站点的平均距离作为起降点距离
                last8_stations = df_bus.tail(8)
                avg_takeoff_distance = last8_stations['下一站实际距离（km）'].mean()
                
                total_distance += avg_takeoff_distance
                
            elif distance_type == "attach":
                # 附挂距离：起降点到太平园站 + 太平园站到物流中心
                # 使用与装货距离相同的逻辑，但路径相反
                total_distance = 0.0
                
                # 找到物流中心（蛟龙港海滨城站）和太平园站的位置
                logistics_center_idx = None
                taipingyuan_idx = None
                
                for idx, row in df_bus.iterrows():
                    if '蛟龙港海滨城站' in str(row['站点名称']):
                        logistics_center_idx = idx
                    if '太平园站' in str(row['站点名称']):
                        taipingyuan_idx = idx
                
                if logistics_center_idx is None or taipingyuan_idx is None:
                    raise ValueError("无法找到物流中心或太平园站的位置")
                
                # 计算太平园站到物流中心的实际距离
                if taipingyuan_idx < logistics_center_idx:
                    # 正向计算距离
                    for i in range(taipingyuan_idx, logistics_center_idx):
                        if i < len(df_bus) - 1:
                            total_distance += df_bus.iloc[i]['下一站实际距离（km）']
                else:
                    # 反向计算距离
                    for i in range(logistics_center_idx, taipingyuan_idx):
                        if i < len(df_bus) - 1:
                            total_distance += df_bus.iloc[i]['下一站实际距离（km）']
                
                # 起降点到太平园站的平均距离
                last8_stations = df_bus.tail(8)
                avg_takeoff_distance = last8_stations['下一站实际距离（km）'].mean()
                
                total_distance += avg_takeoff_distance
                
            else:
                raise ValueError(f"未知的距离类型: {distance_type}")
            
            # 根据公交车批次数量调整总距离
            bus_batch_count = len(details.get("bus_batches", [])) if isinstance(details, dict) and "bus_batches" in details else 1
            total_distance *= bus_batch_count
            
            return total_distance
            
        except Exception as e:
            print(f"计算公交车实际距离时出错: {e}")
            # 如果计算失败，使用默认值（应该尽量避免这种情况）
            return 15.8 * (len(details.get("bus_batches", [])) if isinstance(details, dict) and "bus_batches" in details else 1)

    def calculate_actual_flight_distance(self, flight_path):
        """
        基于实际坐标计算无人机飞行距离
        
        Args:
            flight_path: 飞行路径，包含起降点、配送客户点、最后客户点最近公交站的坐标
            
        Returns:
            实际飞行距离（km）
        """
        try:
            # 检查flight_path格式
            if not isinstance(flight_path, (list, tuple)) or len(flight_path) < 2:
                raise ValueError("飞行路径格式不正确")
            
            # 使用haversine公式计算两点间距离
            from src.core.utils import haversine_distance
            
            total_distance = 0.0
            
            # 计算路径上相邻点之间的距离
            for i in range(len(flight_path) - 1):
                point1 = flight_path[i]
                point2 = flight_path[i + 1]
                
                # 检查坐标格式
                if len(point1) != 2 or len(point2) != 2:
                    raise ValueError(f"坐标格式不正确: {point1} -> {point2}")
                
                lon1, lat1 = point1
                lon2, lat2 = point2
                
                # 计算两点间距离
                distance = haversine_distance(lon1, lat1, lon2, lat2)
                total_distance += distance
            
            return total_distance
            
        except Exception as e:
            print(f"计算无人机飞行距离时出错: {e}")
            # 如果计算失败，使用默认值（应该尽量避免这种情况）
            return 0.0