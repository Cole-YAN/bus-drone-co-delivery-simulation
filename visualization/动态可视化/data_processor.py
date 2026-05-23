# visualization/动态可视化/data_processor.py
"""数据处理器 - 加载、解析并管理所有仿真数据（已修正起飞/附挂时间）"""

import os
import json
import re
import pandas as pd
import numpy as np
import math
import sys
def get_base_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        # 当前文件在 visualization/动态可视化/ 下，向上三级到项目根目录
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT_PATH = get_base_dir()
DATA_RAW = os.path.join(ROOT_PATH, "data", "raw")
DATA_PROCESSED = os.path.join(ROOT_PATH, "data", "processed")
CUSTOMER_DIR = os.path.join(ROOT_PATH, "data", "customer_datasets")

def gcj02_to_wgs84(lng, lat):
    """
    GCJ-02 (火星坐标系) 转 WGS84
    输入：GCJ-02 经度、纬度
    输出：(wgs84_lng, wgs84_lat)
    """
    a = 6378245.0
    ee = 0.00669342162296594323

    def transform_lat(x, y):
        ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
        return ret

    def transform_lng(x, y):
        ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
        return ret

    dlat = transform_lat(lng - 105.0, lat - 35.0)
    dlng = transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1 - ee * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1 - ee)) / (magic * sqrtmagic) * math.pi)
    dlng = (dlng * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    wgs_lng = lng - dlng
    wgs_lat = lat - dlat
    return wgs_lng, wgs_lat

class DataProcessor:
    def __init__(self):
        self.bus_stations = {}
        self.bus_station_order = []
        self.bus_schedule = {}
        self.customers = {}
        self.drone_flights = []
        self.bus_operation = {}
        self.max_time = 0
        self.bus_warehouse_arrival_time = {}  # 公交车到达物流中心的时间

    # ======================== 主加载接口 ========================
    def load_experiment(self, exp_dir):
        self._clear()
        self._load_bus_stations()
        self._load_bus_schedule()
        self._load_customers(exp_dir)
        self._load_bus_operation(exp_dir)
        self._build_drone_flights(exp_dir)
        self._calc_max_time()

    def _clear(self):
        self.bus_stations.clear()
        self.bus_station_order.clear()
        self.bus_schedule.clear()
        self.customers.clear()
        self.drone_flights.clear()
        self.bus_operation.clear()
        self.max_time = 0

    # ======================== 公交站点 ========================
    def _load_bus_stations(self):
        excel_path = os.path.join(DATA_RAW, "成都10路公交.xlsx")
        if not os.path.exists(excel_path):
            raise FileNotFoundError(f"公交站点文件不存在: {excel_path}")
        df = pd.read_excel(excel_path)
        df.rename(columns={
            '经度（GCJ02）': 'lon',
            '纬度（GCJ02）': 'lat',
            '站点名称': 'name',
            '站点顺序': 'order'
        }, inplace=True)
        df.sort_values('order', inplace=True)
        self.bus_station_order = df['name'].tolist()
        self.bus_stations = {}
        self.bus_stations_wgs84 = {}  # 新增：存储 WGS84 坐标
        for _, row in df.iterrows():
            lon_gcj = float(row['lon'])
            lat_gcj = float(row['lat'])
            self.bus_stations[row['name']] = (lon_gcj, lat_gcj)
            lon_wgs, lat_wgs = gcj02_to_wgs84(lon_gcj, lat_gcj)
            self.bus_stations_wgs84[row['name']] = (lon_wgs, lat_wgs)

    # ======================== 公交时刻表 ========================
    def _load_bus_schedule(self):
        schedule_path = os.path.join(DATA_PROCESSED, "公交时刻表_间隔9.json")
        if not os.path.exists(schedule_path):
            raise FileNotFoundError(f"公交时刻表不存在: {schedule_path}")
        with open(schedule_path, 'r', encoding='utf-8') as f:
            raw_schedule = json.load(f)
        # 替换中文为拼音，避免 Matplotlib 字体警告
        self.bus_schedule = {}
        for k, v in raw_schedule.items():
            new_k = k.replace('上行', 'UP').replace('下行', 'DOWN')
            self.bus_schedule[new_k] = v
        # 构建公交车到达物流中心的时间映射
        self.bus_warehouse_arrival_time = {}
        warehouse_station = "蛟龙港海滨城站"
        for bus_id, schedule in self.bus_schedule.items():
            if warehouse_station in schedule:
                self.bus_warehouse_arrival_time[bus_id] = schedule[warehouse_station]
            else:
                # 模糊匹配（避免站点名称差异）
                for s, t in schedule.items():
                    if '蛟龙港海滨城站' in s:
                        self.bus_warehouse_arrival_time[bus_id] = t
                        break

    # ======================== 客户点 ========================
    def _load_customers(self, exp_dir):
        base = os.path.basename(exp_dir)
        # 支持 exp1_size_{size}_random 和 exp2_size_{size}_{pattern}
        if base.startswith("exp1_size_"):
            parts = base.split('_')
            if len(parts) >= 4:
                size = parts[2]
                pattern = parts[3]  # 实验一始终为 random
            else:
                raise ValueError(f"无法从实验目录名解析参数: {exp_dir}")
        elif base.startswith("exp2_size_"):
            parts = base.split('_')
            if len(parts) >= 4:
                size = parts[2]
                pattern = parts[3]
            else:
                raise ValueError(f"无法从实验目录名解析参数: {exp_dir}")
        else:
            raise ValueError(f"不支持的实验目录格式: {exp_dir}")

        csv_name = f"customers_{pattern}_{size}.csv"
        customer_path = os.path.join(CUSTOMER_DIR, csv_name)
        if not os.path.exists(customer_path):
            raise FileNotFoundError(f"客户数据文件不存在: {customer_path}")

        df = pd.read_csv(customer_path)
        self.customers = {}
        self.customers_wgs84 = {}
        self.customer_idx_to_id = {}  # 新增：DataFrame行索引 -> 客户ID

        for idx, row in df.iterrows():
            cid = int(row['id'])
            lon_gcj = float(row['lon'])
            lat_gcj = float(row['lat'])
            self.customers[cid] = {
                'lon': lon_gcj,
                'lat': lat_gcj,
                'weight': float(row['weight']),
                'status': 'pending'
            }
            lon_wgs, lat_wgs = gcj02_to_wgs84(lon_gcj, lat_gcj)
            self.customers_wgs84[cid] = (lon_wgs, lat_wgs)
            self.customer_idx_to_id[idx] = cid  # 建立索引到真实ID的映射

        self.customer_id_list = sorted(self.customers.keys())

    # ======================== 公交车运行类型 ========================
    def _load_bus_operation(self, exp_dir):
        op_path = os.path.join(exp_dir, "bus_operation_details.csv")
        if not os.path.exists(op_path):
            print(f"[警告] 未找到公交车运行详情文件: {op_path}，所有公交车将视为空车")
            return

        df = pd.read_csv(op_path, encoding='utf-8-sig')
        bus_ops = {}
        for _, row in df.iterrows():
            bus_id = str(row['公交车编号']).strip()
            bus_id = bus_id.replace('上行', 'UP').replace('下行', 'DOWN')
            run_type = str(row['运行类型']).strip()
            drones_str = str(row['搭载无人机ID']).strip()
            on_station = str(row['上车车站']).strip() if '上车车站' in row else None
            off_station = str(row['下车车站']).strip() if '下车车站' in row else None

            drone_ids = []
            if drones_str and drones_str.lower() != 'nan':
                drone_ids = [int(x.strip()) for x in drones_str.split(',') if x.strip().isdigit()]

            if bus_id not in bus_ops:
                bus_ops[bus_id] = {
                    'type': run_type,
                    'drones': set(drone_ids),
                    'on_station': on_station,
                    'off_station': off_station
                }
            else:
                # 如果当前类型是装货运输，而已有类型不是装货运输，则更新类型（优先装货运输）
                if run_type == '装货运输' and bus_ops[bus_id]['type'] != '装货运输':
                    bus_ops[bus_id]['type'] = run_type
                # 合并无人机ID
                bus_ops[bus_id]['drones'].update(drone_ids)

        self.bus_operation = {}
        for bus_id, data in bus_ops.items():
            self.bus_operation[bus_id] = {
                'type': data['type'],
                'drones': sorted(data['drones']),
                'on_station': data.get('on_station'),
                'off_station': data.get('off_station')
            }

    # ======================== 精确站点匹配辅助方法 ========================
    def _get_exact_bus_arrival(self, bus_id, station_name):
        if bus_id not in self.bus_schedule:
            return None
        schedule = self.bus_schedule[bus_id]
        # 精确匹配
        if station_name in schedule:
            return schedule[station_name]
        # 可选：去除空格、统一括号等模糊匹配
        normalized = station_name.replace('（', '(').replace('）', ')').strip()
        for s, t in schedule.items():
            if s.replace('（', '(').replace('）', ')').strip() == normalized:
                return t
        return None

    def _get_next_down_bus_time(self, arrival_time, station_name):
        """精确匹配：获取未来最早到达该站的下行公交车和时间（已消除站点名差异）"""
        candidates = []
        station_name_clean = station_name.strip()
        for bus_id, schedule in self.bus_schedule.items():
            if not bus_id.startswith('DOWN-'):
                continue
            for s, t in schedule.items():
                if s.strip() == station_name_clean:
                    if t >= arrival_time - 1e-6:
                        candidates.append((t, bus_id))
        if not candidates:
            return None, None
        candidates.sort()
        return candidates[0][1], candidates[0][0]  # 返回 (bus_id, time)

    # ======================== 无人机路径构建（已修正） ========================
    def _build_drone_flights(self, exp_dir):
        flights_path = os.path.join(exp_dir, "flights_info.csv")
        details_path = os.path.join(exp_dir, "time_calculation_details.csv")

        if not os.path.exists(flights_path) or not os.path.exists(details_path):
            raise FileNotFoundError("缺少无人机飞行数据文件")

        df_flights = pd.read_csv(flights_path, encoding='utf-8-sig')
        df_details = pd.read_csv(details_path, encoding='utf-8-sig')

        def extract_customer_idx(event_str):
            m = re.search(r'配送客户(\d+)', str(event_str))
            if m:
                return int(m.group(1))
            return pd.NA

        df_details['customer_idx'] = df_details['事件'].apply(extract_customer_idx)

        for _, flight_row in df_flights.iterrows():
            drone_id = int(flight_row['无人机ID'])
            takeoff_station = str(flight_row['起降站点']).strip()
            bus_id_raw = str(flight_row['出发搭乘的公交车编号']).strip()
            bus_id = bus_id_raw.replace('上行', 'UP').replace('下行', 'DOWN')
            last_station = str(flight_row['最后客户点最近公交站']).strip()

            # 直接使用 CSV 中的时间（已正确）
            takeoff_time = float(flight_row['起降点起飞时刻(分钟)'])
            disappear_time = float(flight_row['附挂上车时刻(分钟)'])

            # 获取无人机相关事件
            drone_events = df_details[df_details['无人机ID'] == drone_id].copy()
            drone_events.sort_values('时刻(分钟)', inplace=True)

            path = []
            for _, evt in drone_events.iterrows():
                t = float(evt['时刻(分钟)'])  # 直接使用 CSV 时间，不加偏移
                evt_type = str(evt['类型']).strip()
                event_desc = str(evt['事件']).strip()

                if evt_type == '无人机整体':
                    if '起降点起飞' in event_desc:
                        coord = self.bus_stations_wgs84.get(takeoff_station)
                        if coord:
                            path.append({'time': t, 'lon': coord[0], 'lat': coord[1], 'type': 'takeoff'})
                    elif '到达就近公交站' in event_desc:
                        coord = self.bus_stations_wgs84.get(last_station)
                        if coord:
                            path.append({'time': t, 'lon': coord[0], 'lat': coord[1], 'type': 'land'})
                elif evt_type == '客户配送':
                    cust_idx = evt['customer_idx']
                    if pd.notna(cust_idx):
                        cust_idx = int(cust_idx)
                        real_id = self.customer_idx_to_id.get(cust_idx)
                        if real_id is not None and real_id in self.customers_wgs84:
                            lon_wgs, lat_wgs = self.customers_wgs84[real_id]
                            path.append({
                                'time': t,
                                'lon': lon_wgs,
                                'lat': lat_wgs,
                                'type': 'delivery',
                                'customer_id': real_id
                            })

            path.sort(key=lambda p: p['time'])

            # 确保路径以起飞事件开头
            if not path or path[0]['type'] != 'takeoff':
                coord = self.bus_stations_wgs84.get(takeoff_station)
                if coord:
                    path.insert(0, {'time': takeoff_time, 'lon': coord[0], 'lat': coord[1], 'type': 'takeoff'})

            # 确保有降落事件
            if not any(p['type'] == 'land' for p in path):
                for _, evt in drone_events.iterrows():
                    if str(evt['事件']).strip() == '到达就近公交站':
                        t = float(evt['时刻(分钟)'])
                        coord = self.bus_stations_wgs84.get(last_station)
                        if coord:
                            path.append({'time': t, 'lon': coord[0], 'lat': coord[1], 'type': 'land'})
                        break

            # 附挂公交车信息直接从 CSV 读取（已正确）
            attached_bus = None
            raw_ret_bus = str(flight_row.get('返回时附挂公交车', '')).strip()
            if raw_ret_bus and raw_ret_bus.lower() != 'null':
                attached_bus = raw_ret_bus.replace('下行', 'DOWN').replace('上行', 'UP')

            if disappear_time <= path[0]['time']:
                disappear_time = path[0]['time'] + 5.0

            # 存储航班
            self.drone_flights.append({
                'id': drone_id,
                'path': path,
                'disappear_time': disappear_time,
                'last_station': last_station,
                'attached_bus': attached_bus,
                'departure_bus_id': bus_id  # 恢复出发公交车编号（已转换格式）
            })

        # 记录客户配送时间（用于状态更新）
        self.customer_delivery_time = {}
        for flight in self.drone_flights:
            for point in flight['path']:
                if point['type'] == 'delivery' and 'customer_id' in point:
                    cid = point['customer_id']
                    if cid not in self.customer_delivery_time or point['time'] < self.customer_delivery_time[cid]:
                        self.customer_delivery_time[cid] = point['time']

    # ======================== 辅助函数 ========================
    def _calc_max_time(self):
        max_t = 0
        for sch in self.bus_schedule.values():
            if sch:
                max_t = max(max_t, max(sch.values()))
        for f in self.drone_flights:
            max_t = max(max_t, f['disappear_time'])
        self.max_time = max_t + 5

    def get_bus_color(self, bus_id):
        if bus_id in self.bus_operation:
            op = self.bus_operation[bus_id]
            if op['type'] == '装货运输':
                return '#ffaa00'
            elif op['type'] == '附挂运输':
                return '#d500f9'
        return '#666666'

    def update_customer_status(self, current_time):
        for cid, time_thresh in self.customer_delivery_time.items():
            if current_time >= time_thresh:
                self.customers[cid]['status'] = 'delivered'
            else:
                self.customers[cid]['status'] = 'pending'

    def get_drone_status(self, drone_id, current_time):
        flight = next((f for f in self.drone_flights if f['id'] == drone_id), None)
        if not flight:
            return '未知'

        # 检查是否已回收（附挂公交车已到达物流中心）
        attached_bus = flight.get('attached_bus')
        if attached_bus and attached_bus in self.bus_warehouse_arrival_time:
            warehouse_arrival = self.bus_warehouse_arrival_time[attached_bus]
            if current_time >= warehouse_arrival:
                return '已回收'

        if flight['disappear_time'] <= current_time:
            return '已附挂'
        land_times = [p['time'] for p in flight['path'] if p['type'] == 'land']
        if land_times and land_times[-1] <= current_time:
            return '悬停'
        if flight['path'][0]['time'] <= current_time:
            return '配送中'
        return '待起飞'