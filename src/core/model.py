# src/core/model.py
import numpy as np
from src.core.utils import haversine_dist_vectorized, get_next_bus_time, flight_time
from src.core.config import WAREHOUSE, DRONE_CONFIG, BUS_CONSTRAINTS, COST_CONFIG, get_drone_speed
from data.auto_gen_data import load_last8_delivery_stations
from timeline import compute_drone_path_stats  # 新增导入

class Model:
    def __init__(self, bus_df, customers_df, drone_params, cost_params, bus_params, bus_schedule=None):
        # 加载末端站点数据
        try:
            self.last8_data = load_last8_delivery_stations()
            self.station_coords = self.last8_data["coords"]
            self.customer_max_dist = BUS_CONSTRAINTS["customer_max_dist"]
        except Exception as e:
            print(f"⚠️  末端站点加载失败：{e}，使用模拟数据")
            self.station_coords = [(104.0762, 30.6218), (104.0781, 30.6182)]
            self.customer_max_dist = 3.0

        # 确保 drone_params 包含必要键
        if drone_params is None:
            drone_params = {}
        if "Q" not in drone_params:
            drone_params["Q"] = DRONE_CONFIG["Q"]
        if "theta" not in drone_params:
            theta = DRONE_CONFIG["max_range"]  # 直接使用最大航程，不加安全冗余
            drone_params["theta"] = theta
        if "Etotal" not in drone_params:
            drone_params["Etotal"] = DRONE_CONFIG["battery_capacity"]
        if "Esafe" not in drone_params:
            drone_params["Esafe"] = 0.0

        self.bus_df = bus_df
        self.customers_df = customers_df
        self.drone_params = drone_params
        self.cost_params = cost_params
        self.bus_params = bus_params
        self.bus_schedule = bus_schedule
        self.scenario_name = None

        self.m = len(bus_df) if bus_df is not None else 0
        self.n = len(customers_df)
        self.total_nodes = 1 + self.m + self.n

        # 构建节点信息
        self.nodes = []
        self.nodes.append(('warehouse', WAREHOUSE['lon'], WAREHOUSE['lat'], 0))
        if bus_df is not None:
            for _, row in bus_df.iterrows():
                self.nodes.append(('bus', row['lon'], row['lat'], 0))
        for _, row in customers_df.iterrows():
            self.nodes.append(('customer', row['lon'], row['lat'], row['weight']))

        # 记录太平园站节点索引（用于卡车固定段）
        self.taipingyuan_node = None
        if bus_df is not None:
            for idx, row in bus_df.iterrows():
                if row['name'] == '太平园站':
                    self.taipingyuan_node = 1 + idx
                    break
        if self.taipingyuan_node is None and self.m > 0:
            # 根据Excel，太平园站是第25个站点（索引24），节点编号=1+24=25
            self.taipingyuan_node = 25

    def bin_packing_drone_batches(self, batch_weights, max_cargo_weight):
        """
        使用首次适应递减算法进行公交车批次划分
        
        参数:
            batch_weights: 无人机批次重量列表
            max_cargo_weight: 公交车最大载重限制
            
        返回:
            bus_batches: 公交车批次信息列表，包含公交车编号、无人机批次数量、总重量等
        """
        # 如果所有批次总重量不超过公交车载重，直接使用一个公交车
        total_weight = sum(batch_weights)
        if total_weight <= max_cargo_weight:
            return [{
                "bus_id": "上行-1",  # 默认使用第一班上行公交车
                "drone_batches": len(batch_weights),
                "weight": total_weight,
                "batch_weights": batch_weights
            }]
        
        # 按重量降序排序
        sorted_weights = sorted(batch_weights, reverse=True)
        
        # 初始化公交车批次
        bus_batches = []
        
        # 首次适应递减算法
        for weight in sorted_weights:
            assigned = False
            # 从第一个公交车开始尝试
            for i in range(len(bus_batches)):
                if bus_batches[i]["weight"] + weight <= max_cargo_weight:
                    # 当前公交车可以容纳
                    bus_batches[i]["batch_weights"].append(weight)
                    bus_batches[i]["weight"] += weight
                    bus_batches[i]["drone_batches"] += 1
                    assigned = True
                    break
            
            if not assigned:
                # 开新公交车，按顺序分配公交车编号
                bus_id = f"上行-{len(bus_batches) + 1}"
                bus_batches.append({
                    "bus_id": bus_id,
                    "drone_batches": 1,
                    "weight": weight,
                    "batch_weights": [weight]
                })
        
        return bus_batches


    def get_node_type(self, node_idx):
        if node_idx < 0 or node_idx >= len(self.nodes):
            return 'invalid'
        return self.nodes[node_idx][0]

    def get_customer_weight(self, node_idx):
        if self.get_node_type(node_idx) == 'customer':
            return self.nodes[node_idx][3]
        return 0

    def get_node_name(self, node_idx):
        if self.get_node_type(node_idx) == 'bus' and self.bus_df is not None:
            idx = node_idx - 1
            return self.bus_df.iloc[idx]['name']
        return None

    def get_customer_index(self, node_idx):
        """
        根据客户节点编号获取客户在customers_df中的索引
        
        节点编号规则：
        - 仓库节点：0
        - 公交站点：1 到 m (m为公交站点数量)
        - 客户点：m+1 到 m+n (n为客户数量)
        """
        if self.get_node_type(node_idx) != 'customer':
            return -1
        
        # 客户节点编号从 m+1 开始
        customer_idx = node_idx - self.m - 1
        
        # 验证索引是否在有效范围内
        if 0 <= customer_idx < self.n:
            return customer_idx
        else:
            # 如果索引超出范围，尝试其他计算方法
            # 遍历所有节点找到对应的客户索引
            for i, node in enumerate(self.nodes):
                if node[0] == 'customer' and i == node_idx:
                    # 计算这是第几个客户节点
                    customer_count = 0
                    for j in range(1, node_idx):  # 从1开始跳过仓库节点
                        if self.get_node_type(j) == 'customer':
                            customer_count += 1
                    return customer_count
            return -1  # 未找到

    def calculate_drone_speed(self, current_weight):
        return get_drone_speed(current_weight)

    def evaluate_solution(self, solution, return_violations=False):
        # 检查所有客户是否都被服务
        served_customers = set()
        for drone_id, path in solution.items():
            for node in path:
                if self.get_node_type(node) == 'customer':
                    served_customers.add(node)
        unserved = self.n - len(served_customers)
        if unserved > 0:
            penalty = unserved * 1e6
            if return_violations:
                return penalty, {"unserved_customers": unserved}, {"unserved_customers": True}
            else:
                return penalty, {"unserved_customers": unserved}

        # 检查重复客户
        customer_count = {}
        for drone_id, path in solution.items():
            for node in path:
                if self.get_node_type(node) == 'customer':
                    cust_idx = node - self.m - 1
                    customer_count[cust_idx] = customer_count.get(cust_idx, 0) + 1
        duplicate_customers = [c for c, cnt in customer_count.items() if cnt > 1]
        if duplicate_customers:
            penalty = len(duplicate_customers) * 1e6
            if return_violations:
                return penalty, {"duplicate_customers": duplicate_customers}, {"duplicate_customers": True}
            else:
                return penalty, {"duplicate_customers": duplicate_customers}

        # 静态约束校验
        valid, msg = self.static_feasibility_check(solution)
        if not valid:
            if return_violations:
                return 1e10, {"error": msg}, {}
            else:
                return 1e10, {"error": msg}

        is_pure_truck = self.drone_params is None
        is_bus_drone = self.bus_df is not None
        is_truck_drone = not is_pure_truck and not is_bus_drone

        # 初始化
        flight_dist = 0.0
        drone_used = 0
        hover_time = 0.0
        details = {}
        violations = {
            'weight_exceed': False,
            'max_distance_exceed': False,
            'speed_violation': False
        }

        # 存储所有关键事件
        all_events = []
        # 存储每架无人机的飞行距离
        drone_flight_dists = {}

        # 使用 compute_drone_path_stats 计算每架无人机的飞行距离、悬停时间和事件
        for drone_id, path in solution.items():
            if len(path) < 3:
                continue

            if not is_pure_truck:
                drone_used += 1

            # 计算初始载重（用于速度计算，但速度已由模型内部处理）
            # compute_drone_path_stats 内部会使用 get_drone_distance 计算距离
            delay_rate = self.bus_params.get("arrival_delay_rate", 0.0)
            fd, ht, events = compute_drone_path_stats(drone_id, path, self, self.bus_schedule, delay_rate)
            flight_dist += fd
            hover_time += ht
            all_events.extend(events)
            drone_flight_dists[drone_id] = fd

            # 检查是否超过最大航程
            if fd > self.drone_params["theta"] + 1e-6:
                violations['max_distance_exceed'] = True

            # 检查重量是否超过载重（可从路径中计算，但 compute_drone_path_stats 未返回，需重新计算）
            weight_sum = 0.0
            for node in path:
                if self.get_node_type(node) == 'customer':
                    weight_sum += self.get_customer_weight(node)
            if weight_sum > self.drone_params["Q"] + 1e-6:
                violations['weight_exceed'] = True

        # 成本计算
        flight_cost = flight_dist * self.cost_params["c1"] if not is_pure_truck else 0
        depreciation_cost = flight_dist * self.cost_params["c2"] if not is_pure_truck else 0
        labor_cost = drone_used * self.cost_params["c3"] if not is_pure_truck else 0
        hover_cost = (hover_time / 60) * self.cost_params["c4"] if not is_pure_truck else 0

        # 卡车成本
        truck_cost = 0.0
        if is_pure_truck:
            truck_distance = 0.0
            for path in solution.values():
                for i in range(len(path) - 1):
                    from_node, to_node = path[i], path[i + 1]
                    truck_distance += self.get_truck_distance(from_node, to_node)
            truck_speed = 40.0
            truck_time_h = truck_distance / truck_speed
            truck_cost = truck_distance * 0.7 + truck_time_h * 100 + 80  # 燃油+司机+折旧
        elif is_truck_drone:
            truck_distance = 0.0
            takeoff_nodes = []
            for path in solution.values():
                if len(path) > 0:
                    takeoff_nodes.append(path[0])
            if takeoff_nodes:
                truck_distance += self.get_truck_distance(0, takeoff_nodes[0])
                for i in range(len(takeoff_nodes) - 1):
                    truck_distance += self.get_truck_distance(takeoff_nodes[i], takeoff_nodes[i + 1])
                truck_distance += self.get_truck_distance(takeoff_nodes[-1], 0)
            truck_cost = truck_distance * 0.7

        # 公交车批次划分（用于导出）
        batch_weights = []
        for path in solution.values():
            batch_weight = 0.0
            for node in path:
                if self.get_node_type(node) == 'customer':
                    batch_weight += self.get_customer_weight(node)
            batch_weights.append(batch_weight)
        max_cargo_weight = self.bus_params.get("max_cargo_weight", 200.0)
        bus_batches_info = self.bin_packing_drone_batches(batch_weights, max_cargo_weight)

        penalty = 0.0
        for batch_info in bus_batches_info:
            if batch_info["weight"] > max_cargo_weight:
                excess = batch_info["weight"] - max_cargo_weight
                penalty += 100 * excess
                violations['bus_cargo_weight_exceed'] = True

        # 计算客户平均送达时间（从 events 中提取 delivery 事件）
        delivery_times = [ev['time'] for ev in all_events if ev['type'] == 'delivery']
        avg_delivery_time = sum(delivery_times) / len(delivery_times) if delivery_times else 0.0

        total_without_penalty = flight_cost + depreciation_cost + labor_cost + hover_cost + truck_cost
        total_with_penalty = total_without_penalty + penalty

        # 构建公交车批次信息（用于导出）
        bus_batch_info = []
        available_buses = []
        if hasattr(self, 'bus_schedule') and self.bus_schedule:
            bus_ids = [b for b in self.bus_schedule.keys() if '上行' in b]

            def extract_num(bid):
                try:
                    return int(bid.split('-')[1])
                except:
                    return float('inf')

            available_buses = sorted(bus_ids, key=extract_num)

        for i, batch in enumerate(bus_batches_info):
            if available_buses and i < len(available_buses):
                bus_id = available_buses[i]
            else:
                bus_id = f"上行-{i + 1}"
            departure_time = 0.0
            if hasattr(self, 'bus_schedule') and self.bus_schedule and bus_id in self.bus_schedule:
                stations = list(self.bus_schedule[bus_id].keys())
                if stations:
                    departure_time = self.bus_schedule[bus_id][stations[0]]
            bus_batch_info.append({
                "batch_id": i + 1,
                "weight": batch["weight"],
                "drone_batches": batch["drone_batches"],
                "bus_id": bus_id,
                "departure_time": departure_time
            })

        details = {
            "flight_cost": flight_cost,
            "depreciation_cost": depreciation_cost,
            "labor_cost": labor_cost,
            "hover_cost": hover_cost,
            "truck_cost": truck_cost,
            "flight_dist": flight_dist,
            "hover_time": hover_time,
            "drone_used": drone_used,
            "penalty": penalty,
            "total_time": avg_delivery_time,
            "bus_batches": bus_batch_info,
            "bus_batches_count": len(bus_batches_info),
            "events": all_events,
            "drone_flight_dists": drone_flight_dists
        }
        self.last_details = details

        if return_violations:
            return total_with_penalty, details, violations
        else:
            return total_without_penalty, details

    def static_feasibility_check(self, solution):
        # 提取无人机路径
        drone_routes = []
        for path in solution.values():
            cust_indices = [n for n in path if n > self.m]
            if not cust_indices:
                continue
            start_bus = None
            for n in path:
                if 0 < n <= self.m:
                    start_bus = n - 1
                    break
            if start_bus is None:
                continue
            drone_routes.append([start_bus] + cust_indices)

        if not drone_routes:
            return True, "无有效路径"

        customer_coords = [self.nodes[i][1:3] for i in range(self.m + 1, self.m + 1 + self.n)]
        customer_weights = [self.nodes[i][3] for i in range(self.m + 1, self.m + 1 + self.n)]

        # 载重约束 - 对应约束条件（3-15）
        for i, route in enumerate(drone_routes):
            if len(route) < 2:
                continue
            total_weight = sum(customer_weights[c - (self.m + 1)] for c in route[1:])
            if total_weight > self.drone_params["Q"] + 1e-6:
                return False, f"路径{i}载重{total_weight:.2f}kg > {self.drone_params['Q']}kg"
            
            # 检查速度约束 - 对应约束条件（3-11）
            drone_speed = self.calculate_drone_speed(total_weight)
            if drone_speed < 30.0 or drone_speed > 70.0:
                return False, f"路径{i}速度{drone_speed:.2f}km/h 超出安全范围"

        # 公交车班次变量约束（r_bk）- 对应约束条件（3-21）和（3-22）
        # 这里假设solution中的每个批次对应一个无人机路径，且每个路径都有对应的公交班次
        # 实际实现中，需要根据具体的变量定义来调整

        return True, "所有静态约束满足"

    def _get_coords(self, node_idx):
        """返回节点经纬度 (lon, lat)"""
        node = self.nodes[node_idx]
        return node[1], node[2]

    def get_drone_distance(self, node_i, node_j):
        """无人机飞行直线距离 (Haversine)"""
        from src.core.utils import haversine_distance
        lon1, lat1 = self._get_coords(node_i)
        lon2, lat2 = self._get_coords(node_j)
        return haversine_distance(lon1, lat1, lon2, lat2)

    def get_truck_distance(self, node_i, node_j):
        """卡车距离：固定段 11.8km 或 旋转曼哈顿距离"""
        # 固定段：仓库(0) 与 太平园站之间
        if (node_i == 0 and node_j == self.taipingyuan_node) or (node_i == self.taipingyuan_node and node_j == 0):
            return 11.8
        # 其他情况：旋转曼哈顿距离
        from src.core.utils import calculate_manhattan_distance
        lon1, lat1 = self._get_coords(node_i)
        lon2, lat2 = self._get_coords(node_j)
        return calculate_manhattan_distance(lon1, lat1, lon2, lat2, rotate_angle=45)