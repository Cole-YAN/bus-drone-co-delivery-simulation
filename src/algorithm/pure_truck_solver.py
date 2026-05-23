"""
pure_truck_solver.py - 纯卡车配送求解器（单车配送，无载重限制）
修改：距离计算改为直线 Haversine，删除固定段和曼哈顿距离。
"""

import numpy as np
import pandas as pd
import random
import copy
from typing import List, Dict, Any, Tuple

from src.core.utils import haversine_distance
from src.core.config import CARBON_EMISSION_FACTORS, WAREHOUSE


class PureTruckSolver:
    # 常量定义
    TRUCK_SPEED_KPH = 40.0                # 卡车速度 km/h
    TRUCK_FUEL_COST_PER_KM = 0.84         # 燃油成本 元/km
    TRUCK_DEPRECIATION_PER_KM = 0.18      # 折旧成本 元/km
    DRIVER_HOURLY_WAGE = 45.0             # 司机工资 元/小时

    def __init__(self, customers_df: pd.DataFrame):
        """
        初始化求解器
        customers_df: 必须包含 lon, lat, weight 列，建议包含 customer_id 列
        """
        self.customers_df = customers_df.reset_index(drop=True)
        self.n = len(customers_df)

        # 仓库坐标（物流中心）
        self.warehouse_lon = WAREHOUSE['lon']
        self.warehouse_lat = WAREHOUSE['lat']

    def _haversine_distance_between_customers(self, i: int, j: int) -> float:
        """计算两个客户点之间的直线距离（km）"""
        row_i = self.customers_df.iloc[i]
        row_j = self.customers_df.iloc[j]
        return haversine_distance(row_i['lon'], row_i['lat'], row_j['lon'], row_j['lat'])

    def _warehouse_to_customer_distance(self, cust_idx: int) -> float:
        """仓库到客户点的直线距离（km）"""
        row = self.customers_df.iloc[cust_idx]
        return haversine_distance(self.warehouse_lon, self.warehouse_lat, row['lon'], row['lat'])

    def _total_distance_for_order(self, order: List[int]) -> float:
        """
        给定客户点访问顺序（客户索引列表），计算完整路径总距离：
        仓库 -> 客户1 -> 客户2 -> ... -> 客户N -> 仓库
        """
        if not order:
            return 0.0

        total = self._warehouse_to_customer_distance(order[0])         # 仓库 -> 第一个客户
        for i in range(len(order) - 1):
            total += self._haversine_distance_between_customers(order[i], order[i+1])
        total += self._warehouse_to_customer_distance(order[-1])       # 最后一个客户 -> 仓库
        return total

    def _cost_from_distance(self, distance_km: float) -> Tuple[float, float]:
        """根据距离计算成本（元）和时间（分钟）"""
        time_h = distance_km / self.TRUCK_SPEED_KPH
        fuel_cost = distance_km * self.TRUCK_FUEL_COST_PER_KM
        depreciation = distance_km * self.TRUCK_DEPRECIATION_PER_KM
        driver_cost = time_h * self.DRIVER_HOURLY_WAGE
        total_cost = fuel_cost + depreciation + driver_cost
        time_min = time_h * 60
        return total_cost, time_min

    # ========== 遗传算法（优化客户点顺序） ==========
    class GAOptimizer:
        def __init__(self, solver, pop_size=50, max_gen=200, elite=2,
                     pc=0.8, pm=0.1, no_improve_limit=30):
            self.solver = solver
            self.pop_size = pop_size
            self.max_gen = max_gen
            self.elite = elite
            self.pc = pc
            self.pm = pm
            self.no_improve_limit = no_improve_limit
            self.n = solver.n

        def _random_order(self) -> List[int]:
            if self.n == 0:
                return []
            order = list(range(self.n))
            random.shuffle(order)
            return order

        def _fitness(self, order: List[int]) -> float:
            dist = self.solver._total_distance_for_order(order)
            return 1.0 / (dist + 1e-8)

        def _crossover(self, p1, p2):
            """顺序交叉（OX）"""
            if self.n < 2:
                return copy.copy(p1), copy.copy(p2)
            start, end = sorted(random.sample(range(self.n), 2))
            child1 = [None] * self.n
            child2 = [None] * self.n
            child1[start:end+1] = p1[start:end+1]
            child2[start:end+1] = p2[start:end+1]

            def fill(child, parent):
                idx = 0
                for gene in parent:
                    if gene not in child:
                        while child[idx] is not None:
                            idx += 1
                        child[idx] = gene
                return child

            child1 = fill(child1, p2)
            child2 = fill(child2, p1)
            return child1, child2

        def _mutate(self, order):
            if self.n >= 2 and random.random() < self.pm:
                i, j = random.sample(range(self.n), 2)
                order[i], order[j] = order[j], order[i]
            return order

        def run(self) -> Tuple[List[int], float]:
            if self.n == 0:
                return [], 0.0

            population = [self._random_order() for _ in range(self.pop_size)]
            best_order = None
            best_dist = float('inf')
            no_improve = 0

            for gen in range(self.max_gen):
                fitness = [self._fitness(ind) for ind in population]
                sorted_idx = np.argsort(fitness)[::-1]
                elite_inds = [population[i] for i in sorted_idx[:self.elite]]

                total_fit = sum(fitness)
                if total_fit == 0:
                    selected = random.choices(population, k=self.pop_size)
                else:
                    probs = [f / total_fit for f in fitness]
                    selected = random.choices(population, weights=probs, k=self.pop_size)

                offspring = []
                for i in range(0, len(selected), 2):
                    if i+1 < len(selected) and random.random() < self.pc:
                        c1, c2 = self._crossover(selected[i], selected[i+1])
                        offspring.extend([c1, c2])
                    else:
                        offspring.append(selected[i])
                        if i+1 < len(selected):
                            offspring.append(selected[i+1])
                offspring = [self._mutate(copy.copy(ind)) for ind in offspring]
                population = elite_inds + offspring[:self.pop_size - self.elite]

                current_best = min(population, key=lambda x: self.solver._total_distance_for_order(x))
                current_dist = self.solver._total_distance_for_order(current_best)
                if current_dist < best_dist - 1e-6:
                    best_dist = current_dist
                    best_order = copy.copy(current_best)
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= self.no_improve_limit:
                    break

            return best_order, best_dist

    # ========== 主求解方法 ==========
    def solve(self) -> Dict[str, Any]:
        ga = self.GAOptimizer(self)
        best_order, total_distance = ga.run()

        total_cost, total_time = self._cost_from_distance(total_distance)

        # 构建分段详情（节点编号：0=仓库，1+客户索引）
        details = self._build_route_details(best_order)

        # 平均送达时间：从 details 中提取客户点的到达时间
        delivery_times = [step['到达时间(分钟)'] for step in details if step['节点类型'] == '客户点']
        avg_delivery_time = np.mean(delivery_times) if delivery_times else 0.0

        return {
            'total_cost': total_cost,
            'total_duration': total_time,
            'avg_delivery_time': avg_delivery_time,
            'total_distance': total_distance,
            'route_nodes': [0] + [2 + idx for idx in best_order] + [0],  # 0:仓库, 2+idx:客户点节点编号
            'customer_order': [2 + idx for idx in best_order],
            'details': details,
            'truck_count': 1,
            'truck_routes': [{
                'truck_id': 1,
                'route_nodes': [0] + [2 + idx for idx in best_order] + [0],
                'distance': total_distance,
                'cost': total_cost,
                'duration': total_time,
                'weight': self.customers_df['weight'].sum(),
                'details': details
            }]
        }

    def _build_route_details(self, order: List[int]) -> List[Dict]:
        """根据客户顺序生成每个到达点的详细信息"""
        if not order:
            return []

        details = []
        current_time = 0.0
        speed_km_min = self.TRUCK_SPEED_KPH / 60

        # 仓库 -> 第一个客户
        first_cust_idx = order[0]
        first_dist = self._warehouse_to_customer_distance(first_cust_idx)
        travel_min = first_dist / speed_km_min
        current_time += travel_min
        details.append({
            "配送顺序": 1,
            "节点类型": "客户点",
            "节点编号": str(self.customers_df.iloc[first_cust_idx].get('customer_id', f"客户{first_cust_idx+1}")),
            "到达时间(分钟)": round(current_time, 2),
            "到上一节点距离(km)": round(first_dist, 3)
        })

        # 客户点之间
        for i in range(len(order) - 1):
            from_idx = order[i]
            to_idx = order[i+1]
            seg_dist = self._haversine_distance_between_customers(from_idx, to_idx)
            travel_min = seg_dist / speed_km_min
            current_time += travel_min
            details.append({
                "配送顺序": i+2,
                "节点类型": "客户点",
                "节点编号": str(self.customers_df.iloc[to_idx].get('customer_id', f"客户{to_idx+1}")),
                "到达时间(分钟)": round(current_time, 2),
                "到上一节点距离(km)": round(seg_dist, 3)
            })

        # 最后一个客户 -> 仓库
        last_cust_idx = order[-1]
        last_dist = self._warehouse_to_customer_distance(last_cust_idx)
        travel_min = last_dist / speed_km_min
        current_time += travel_min
        details.append({
            "配送顺序": len(order)+1,
            "节点类型": "仓库",
            "节点编号": "仓库",
            "到达时间(分钟)": round(current_time, 2),
            "到上一节点距离(km)": round(last_dist, 3)
        })

        return details


def estimate_pure_truck_cost_with_details(customers_df: pd.DataFrame) -> Dict[str, Any]:
    solver = PureTruckSolver(customers_df)
    return solver.solve()