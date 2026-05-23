# src/algorithm/ga_vns.py
"""
GA-VNS-SA混合算法
"""

import numpy as np
import copy
import random
from src.algorithm.initial_solution import generate_population, construct_one_route
from src.core.config import GA_CONFIG
from src.core.utils import get_next_bus_time


class GA_VNS_SA:
    def __init__(self, model, params, max_drones=None, n_clusters=None):
        self.model = model
        self.max_drones = max_drones
        self.n_clusters = n_clusters

        config = GA_CONFIG

        # 使用配置中的参数覆盖原 params
        self.pop_size = config.get("pop_size", params.get("population_size", 50))
        self.max_gen = config.get("max_gen", params.get("max_generations", 180))
        self.max_no_improve = config.get("max_no_improve", params.get("max_no_improve", 30))
        self.pc_min = config.get("pc_min", params.get("pc_min", 0.6))
        self.pc_max = config.get("pc_max", params.get("pc_max", 0.9))
        self.pm_min = config.get("pm_min", params.get("pm_min", 0.1))  # 提高变异概率
        self.pm_max = config.get("pm_max", params.get("pm_max", 0.3))  # 提高变异概率
        self.elite_size = config.get("elite_size", params.get("elite_size", 2))

        # 模拟退火参数
        self.initial_temperature = config.get("initial_temperature", 500.0)
        self.final_temperature = config.get("final_temperature", 1.0)
        self.cooling_rate = config.get("cooling_rate", 0.95)

        self.population = []
        self.best_solution = None
        self.best_cost = float('inf')
        self.history = []



    def encode_solution(self, solution):
        """
        增强版染色体编码：支持公交约束的多模式路径规划
        
        染色体结构：
        {
            "模式": "bus_drone" | "truck_drone",
            "路径": [
                {"类型": "bus" | "flight" | "takeoff" | "landing", 
                 "节点": 节点索引,
                 "时间": 时间戳,
                 "客户": [客户列表],
                 "顺序": [配送顺序]}
            ],
            "公交匹配": {公交ID: [起降时间列表]}
        }
        """
        if not solution:
            return None
            
        # 检查是否是公交-无人机模式
        is_bus_drone = self.model.bus_df is not None
        
        encoded = {
            "模式": "bus_drone" if is_bus_drone else "truck_drone",
            "路径": [],
            "公交匹配": {}
        }
        
        for drone_id, path in solution.items():
            if len(path) < 3:
                continue
                
            # 解析路径段
            current_time = 0.0
            current_weight = sum([self.model.get_customer_weight(node) 
                                for node in path 
                                if self.model.get_node_type(node) == 'customer'])
            
            for i in range(len(path) - 1):
                from_node = path[i]
                to_node = path[i + 1]
                from_type = self.model.get_node_type(from_node)
                to_type = self.model.get_node_type(to_node)
                
                segment = {
                    "类型": "",
                    "节点": from_node,
                    "时间": current_time,
                    "客户": [],
                    "顺序": []
                }
                
                # 判断段类型
                if from_type == 'bus' and to_type == 'bus':
                    segment["类型"] = "bus"
                    # 公交段：计算时间
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / self.model.bus_params["speed"] * 60
                    current_time += travel_time
                    
                    # 记录公交匹配
                    from_station = self.model.get_node_name(from_node)
                    to_station = self.model.get_node_name(to_node)
                    if from_station and to_station:
                        bus_segment = (from_station, to_station)
                        if bus_segment not in encoded["公交匹配"]:
                            encoded["公交匹配"][bus_segment] = []
                        encoded["公交匹配"][bus_segment].append(current_time)
                        
                elif (from_type == 'warehouse' or from_type == 'customer') and \
                     (to_type == 'warehouse' or to_type == 'customer'):
                    segment["类型"] = "truck"
                    # 卡车段
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / 40 * 60  # 卡车速度40km/h
                    current_time += travel_time
                    
                else:
                    segment["类型"] = "flight"
                    # 飞行段
                    dist = self.model.get_drone_distance(from_node, to_node)
                    drone_speed = self.model.calculate_drone_speed(current_weight)
                    fly_time = 60 * dist / drone_speed
                    current_time += fly_time
                    
                    # 如果是客户点，记录配送
                    if to_type == 'customer':
                        segment["客户"].append(to_node)
                        segment["顺序"].append(len(segment["客户"]))
                        current_weight -= self.model.get_customer_weight(to_node)
                
                encoded["路径"].append(segment)
        
        return encoded

    def decode_solution(self, encoded_solution):
        """解码增强版染色体为路径方案"""
        if not encoded_solution:
            return {}
            
        solution = {}
        drone_id = 0
        current_path = []
        
        for segment in encoded_solution["路径"]:
            current_path.append(segment["节点"])
            
            # 如果是飞行段的结束，开始新的无人机路径
            if segment["类型"] == "flight" and segment["客户"]:
                solution[drone_id] = current_path[:]
                drone_id += 1
                current_path = [segment["节点"]]  # 从当前节点开始新路径
        
        # 处理最后一条路径
        if current_path:
            solution[drone_id] = current_path
            
        return solution

    def cost(self, solution, return_details=False):
        total, details, violations = self.model.evaluate_solution(solution, return_violations=True)
        
        penalty = 0.0
        if self.max_drones is not None:
            used = len(solution)
            if used > self.max_drones:
                penalty += (used - self.max_drones) * 1000
        
        if violations.get('weight_exceed', False):
            penalty += 1000
        if violations.get('max_distance_exceed', False):
            penalty += 1000
            
        total_with_penalty = total + penalty
        
        if return_details:
            return total_with_penalty, details, violations
        else:
            return total_with_penalty







    def evaluate_population(self, pop=None):
        if pop is None:
            pop = self.population
        fitness = []
        for sol in pop:
            c = self.cost(sol)
            # 防止除以零：如果成本极大，适应度设为极小正数
            if c >= 1e10:
                fitness.append(1e-10)
            else:
                fitness.append(1.0 / (c + 1e-10))
        return fitness

    def selection(self, fitness):
        total_fit = sum(fitness)
        # 如果所有适应度都为0（或极小），则使用均匀选择
        if total_fit < 1e-10:
            indices = np.random.choice(len(self.population), size=self.pop_size, replace=True)
        else:
            probs = [f / total_fit for f in fitness]
            indices = np.random.choice(len(self.population), size=self.pop_size, p=probs)
        return [copy.deepcopy(self.population[i]) for i in indices]

    def tournament_selection(self, pop, k):
        selected = []
        for _ in range(k):
            a, b = random.sample(pop, 2)
            if self.cost(a) < self.cost(b):
                selected.append(copy.deepcopy(a))
            else:
                selected.append(copy.deepcopy(b))
        return selected

    def adaptive_crossover_prob(self, f1, f2, avg_f, max_f):
        f_prime = max(f1, f2)
        if f_prime >= avg_f:
            return self.pc_max - (self.pc_max - self.pc_min) * (f_prime - avg_f) / (max_f - avg_f + 1e-10)
        else:
            return self.pc_max

    def adaptive_mutation_prob(self, f, avg_f, max_f):
        if f >= avg_f:
            return self.pm_max - (self.pm_max - self.pm_min) * (f - avg_f) / (max_f - avg_f + 1e-10)
        else:
            return self.pm_max

    def crossover(self, parents, fitness):
        offspring = []
        avg_f = np.mean(fitness)
        max_f = np.max(fitness)
        for i in range(0, len(parents), 2):
            if i + 1 >= len(parents):
                offspring.append(copy.deepcopy(parents[i]))
                break
            p1 = parents[i]
            p2 = parents[i + 1]
            f1 = fitness[i]
            f2 = fitness[i + 1]
            pc = self.adaptive_crossover_prob(f1, f2, avg_f, max_f)
            if random.random() < pc:
                common_ids = set(p1.keys()) & set(p2.keys())
                if common_ids:
                    # 按路径中公交站的数量排序，选择差异最小的
                    similar_id = min(common_ids, key=lambda d: abs(len([n for n in p1[d] if self.model.get_node_type(n)=='bus']) -
                                                                    len([n for n in p2[d] if self.model.get_node_type(n)=='bus'])))
                    drone_id = similar_id
                    child1 = copy.deepcopy(p1)
                    child2 = copy.deepcopy(p2)
                    child1[drone_id], child2[drone_id] = child2[drone_id], child1[drone_id]
                    offspring.append(child1)
                    offspring.append(child2)
                else:
                    offspring.append(copy.deepcopy(p1))
                    offspring.append(copy.deepcopy(p2))
            else:
                offspring.append(copy.deepcopy(p1))
                offspring.append(copy.deepcopy(p2))
        # 修复所有子代个体
        for i in range(len(offspring)):
            offspring[i] = self.repair_solution(offspring[i])
        return offspring

    def mutation(self, offspring):
        fitness = self.evaluate_population(self.population)
        avg_f = np.mean(fitness)
        max_f = np.max(fitness)
        for sol in offspring:
            c = self.cost(sol)
            f = 1.0 / (c + 1e-10) if c < 1e10 else 1e-10
            pm = self.adaptive_mutation_prob(f, avg_f, max_f)
            if random.random() < pm:
                cust_nodes = []
                for d_id, path in sol.items():
                    for pos, node in enumerate(path):
                        if self.model.get_node_type(node) == 'customer':
                            cust_nodes.append((d_id, pos))
                if len(cust_nodes) >= 2:
                    idx1, idx2 = random.sample(cust_nodes, 2)
                    d1, pos1 = idx1
                    d2, pos2 = idx2
                    sol[d1][pos1], sol[d2][pos2] = sol[d2][pos2], sol[d1][pos1]
        # 修复所有子代个体
        for i in range(len(offspring)):
            offspring[i] = self.repair_solution(offspring[i])
        return offspring

    def bus_aware_merge(self, solution):
        """合并两条无人机路径，减少架次"""
        if len(solution) < 2:
            return None
        
        drone_ids = list(solution.keys())
        drone1, drone2 = random.sample(drone_ids, 2)
        path1 = solution[drone1]
        path2 = solution[drone2]
        
        # 提取两个路径中的客户索引
        merged_customers = []
        for node in path1:
            if self.model.get_node_type(node) == 'customer':
                cust_idx = node - self.model.m - 1
                if 0 <= cust_idx < self.model.n:
                    merged_customers.append(cust_idx)
        
        for node in path2:
            if self.model.get_node_type(node) == 'customer':
                cust_idx = node - self.model.m - 1
                if 0 <= cust_idx < self.model.n:
                    merged_customers.append(cust_idx)
        
        if not merged_customers:
            return None
            
        # 获取起降点信息
        takeoff_station = self.model.get_node_name(path1[0])
        if not takeoff_station or self.model.bus_df is None:
            return None
            
        # 查找起降点坐标
        station_row = self.model.bus_df[self.model.bus_df['name'] == takeoff_station]
        if station_row.empty:
            return None
            
        nearest_station = (station_row.iloc[0]['lon'], station_row.iloc[0]['lat'])
        
        # 重新生成合并后的路径
        new_path_nodes = construct_one_route(merged_customers, self.model, self.model.bus_df, None, nearest_station)
        if new_path_nodes is None:
            return None
            
        # 创建新解：删除原drone2，替换drone1
        new_solution = copy.deepcopy(solution)
        new_solution[drone1] = new_path_nodes
        del new_solution[drone2]
        
        # 检查约束和成本改进
        if self.validate_bus_constraints(new_solution):
            if self.cost(new_solution) < self.cost(solution):
                return new_solution
        return None

    def bus_aware_split(self, solution):
        """拆分一条路径，增加一架次（用于SA跳出局部最优）"""
        if len(solution) < 1:
            return None
            
        drone_id = random.choice(list(solution.keys()))
        path = solution[drone_id]
        
        # 提取客户索引
        cust_indices = []
        for node in path:
            if self.model.get_node_type(node) == 'customer':
                cust_idx = node - self.model.m - 1
                if 0 <= cust_idx < self.model.n:
                    cust_indices.append(cust_idx)
                    
        if len(cust_indices) < 3:
            return None
            
        # 随机分割点
        split_idx = random.randint(1, len(cust_indices)-1)
        group1 = cust_indices[:split_idx]
        group2 = cust_indices[split_idx:]
        
        # 获取起降点信息
        takeoff_station = self.model.get_node_name(path[0])
        if not takeoff_station or self.model.bus_df is None:
            return None
            
        station_row = self.model.bus_df[self.model.bus_df['name'] == takeoff_station]
        if station_row.empty:
            return None
            
        nearest_station = (station_row.iloc[0]['lon'], station_row.iloc[0]['lat'])
        
        # 生成两条新路径
        new_path1 = construct_one_route(group1, self.model, self.model.bus_df, None, nearest_station)
        new_path2 = construct_one_route(group2, self.model, self.model.bus_df, None, nearest_station)
        
        if new_path1 is None or new_path2 is None:
            return None
            
        new_solution = copy.deepcopy(solution)
        new_solution[drone_id] = new_path1
        new_solution[max(new_solution.keys())+1] = new_path2
        
        if self.validate_bus_constraints(new_solution):
            # 拆分通常会增加成本，但SA允许接受劣解
            return new_solution
        return None

    def bus_aware_variable_neighborhood_search(self, solution, max_iterations=25):  # 增加迭代数到25
        """公交约束感知的变邻域搜索（增强版，带抖动机制）"""
        current_solution = copy.deepcopy(solution)
        current_cost = self.cost(current_solution)
        
        # 公交约束感知的邻域结构（增加合并操作）
        neighborhood_structures = [
            self.bus_aware_merge,  # 优先尝试合并操作，减少架次
            self.bus_aware_2opt,
            self.bus_aware_customer_swap,
            self.bus_aware_drone_swap,
            self.bus_aware_insertion
        ]
        
        k = 0
        iteration = 0
        no_improve_count = 0   # 记录连续无改进的次数

        while k < len(neighborhood_structures) and iteration < max_iterations:
            neighbor_solution = neighborhood_structures[k](current_solution)
            
            if neighbor_solution is not None:
                neighbor_cost = self.cost(neighbor_solution)
                
                if neighbor_cost < current_cost:
                    current_solution = neighbor_solution
                    current_cost = neighbor_cost
                    k = 0
                    no_improve_count = 0
                else:
                    k += 1
                    no_improve_count += 1
            else:
                k += 1
                no_improve_count += 1
            
            iteration += 1

            # 抖动：连续3次无改进则进行微扰（允许一定概率接受非改进邻域）
            if no_improve_count >= 3:
                perturbed = self._shake_solution(current_solution)
                if perturbed is not None:
                    perturbed_cost = self.cost(perturbed)
                    if perturbed_cost < current_cost:
                        current_solution = perturbed
                        current_cost = perturbed_cost
                        no_improve_count = 0
                        k = 0   # 重新从第一个邻域结构开始
                    else:
                        # 即使不更好，也以20%概率接受（增加多样性）
                        if random.random() < 0.2:
                            current_solution = perturbed
                            current_cost = perturbed_cost
                            no_improve_count = 0
                            k = 0
                no_improve_count = 0   # 重置计数器（抖动后）
        
        return current_solution

    def _shake_solution(self, solution):
        """轻量级抖动：随机交换两个客户点（在满足约束前提下）"""
        # 复用已有的 bus_aware_customer_swap，只是强制返回交换后的解（即使成本未变）
        # 为避免破坏约束，使用已有函数生成有效解
        new_sol = self.bus_aware_customer_swap(solution)
        if new_sol is None:
            # 如果交换失败，尝试随机移动一个客户到另一架无人机
            new_sol = self.bus_aware_insertion(solution)
        return new_sol

    def bus_aware_2opt(self, solution):
        """公交约束感知的2-opt优化"""
        new_solution = copy.deepcopy(solution)
        
        for drone_id, path in new_solution.items():
            if len(path) < 4:
                continue
            # 随机选择两个不同位置（排除首尾节点）
            i, j = sorted(random.sample(range(1, len(path)-1), 2))
            new_path = path[:i] + path[i:j+1][::-1] + path[j+1:]
            if self.validate_bus_constraints({drone_id: new_path}):
                temp_solution = copy.deepcopy(solution)
                temp_solution[drone_id] = new_path
                if self.cost(temp_solution) < self.cost(solution):
                    new_solution[drone_id] = new_path
                    return new_solution
        return None

    def bus_aware_customer_swap(self, solution):
        """公交约束感知的客户点交换"""
        new_solution = copy.deepcopy(solution)
        for drone_id, path in new_solution.items():
            # 只处理包含公交段的路径（可选，但保留原逻辑）
            has_bus_segment = any(self.model.get_node_type(path[i]) == 'bus' 
                                for i in range(len(path)))
            if has_bus_segment:
                customer_positions = [i for i, node in enumerate(path) 
                                    if self.model.get_node_type(node) == 'customer']
                if len(customer_positions) >= 2:
                    i, j = random.sample(customer_positions, 2)
                    new_path = path[:]
                    new_path[i], new_path[j] = new_path[j], new_path[i]
                    if self.validate_bus_constraints({drone_id: new_path}):
                        # 关键：构造完整解再比较
                        temp_solution = copy.deepcopy(solution)
                        temp_solution[drone_id] = new_path
                        if self.cost(temp_solution) < self.cost(solution):
                            new_solution[drone_id] = new_path
                            return new_solution
        return None

    def bus_aware_drone_swap(self, solution):
        """公交约束感知的无人机间交换"""
        if len(solution) < 2:
            return None
        
        drone_ids = list(solution.keys())
        drone1, drone2 = random.sample(drone_ids, 2)
        
        path1 = solution[drone1]
        path2 = solution[drone2]
        
        # 找出两个路径中的客户点
        cust1_positions = [i for i, node in enumerate(path1) 
                          if self.model.get_node_type(node) == 'customer']
        cust2_positions = [i for i, node in enumerate(path2) 
                          if self.model.get_node_type(node) == 'customer']
        
        if not cust1_positions or not cust2_positions:
            return None
        
        i = random.choice(cust1_positions)
        j = random.choice(cust2_positions)
        
        new_solution = copy.deepcopy(solution)
        new_path1 = path1[:]
        new_path2 = path2[:]
        
        new_path1[i], new_path2[j] = new_path2[j], new_path1[i]
        
        new_solution[drone1] = new_path1
        new_solution[drone2] = new_path2
        
        # 检查公交约束
        if self.validate_bus_constraints(new_solution):
            if self.cost(new_solution) < self.cost(solution):
                return new_solution
        
        return None

    def bus_aware_insertion(self, solution):
        """公交约束感知的插入操作"""
        if len(solution) < 2:
            return None
        drone_ids = list(solution.keys())
        source_drone, target_drone = random.sample(drone_ids, 2)
        
        source_path = solution[source_drone]
        target_path = solution[target_drone]
        
        source_cust_positions = [i for i, node in enumerate(source_path) 
                               if self.model.get_node_type(node) == 'customer']
        if not source_cust_positions:
            return None
        
        source_idx = random.choice(source_cust_positions)
        customer = source_path[source_idx]
        
        # 在目标路径中随机选择插入位置（允许插入到客户点之间或末尾）
        insert_pos = random.randint(1, len(target_path)-1) if len(target_path) > 2 else 1
        
        new_solution = copy.deepcopy(solution)
        new_source_path = source_path[:source_idx] + source_path[source_idx+1:]
        new_target_path = target_path[:insert_pos] + [customer] + target_path[insert_pos:]
        
        new_solution[source_drone] = new_source_path
        new_solution[target_drone] = new_target_path
        
        if self.validate_bus_constraints(new_solution):
            if self.cost(new_solution) < self.cost(solution):
                return new_solution
        return None

    def validate_bus_constraints(self, solution):
        """验证公交约束"""
        if not self.model.bus_schedule:
            return True
            
        for drone_id, path in solution.items():
            current_time = 0.0
            
            for i in range(len(path) - 1):
                from_node = path[i]
                to_node = path[i + 1]
                from_type = self.model.get_node_type(from_node)
                to_type = self.model.get_node_type(to_node)
                
                # 公交段的时间约束验证
                if from_type == 'bus' and to_type == 'bus':
                    from_station = self.model.get_node_name(from_node)
                    to_station = self.model.get_node_name(to_node)
                    
                    if from_station and to_station:
                        # 计算公交段时间
                        dist = self.model.get_drone_distance(from_node, to_node)
                        travel_time = dist / self.model.bus_params["speed"] * 60
                        arrival_time = current_time + travel_time
                        
                        # 检查是否匹配公交时刻表
                        if self.model.bus_schedule:
                            next_bus_time, _ = get_next_bus_time(current_time, from_station, self.model.bus_schedule)
                            if next_bus_time:
                                time_diff = abs(arrival_time - next_bus_time)
                                if time_diff > 30:  # 允许30分钟误差
                                    return False
                        
                        current_time = arrival_time
                
                # 飞行段时间计算
                elif (from_type == 'warehouse' or from_type == 'customer') and \
                     (to_type == 'warehouse' or to_type == 'customer'):
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / 40 * 60
                    current_time += travel_time
                else:
                    # 飞行段
                    current_weight = sum([self.model.get_customer_weight(node) 
                                        for node in path[i+1:] 
                                        if self.model.get_node_type(node) == 'customer'])
                    dist = self.model.get_drone_distance(from_node, to_node)
                    drone_speed = self.model.calculate_drone_speed(current_weight)
                    fly_time = 60 * dist / drone_speed
                    current_time += fly_time
        
        return True

    def repair_solution(self, solution):
        """
        修复解中的重复客户，确保每个客户只出现一次，且所有客户都被覆盖。
        返回一个新的合法解。
        """
        if not solution:
            return solution
        
        # 第1步：记录每个客户第一次出现的位置，并构建不含重复客户的新路径
        assigned = {}          # cust_idx -> (drone_id, position)
        new_solution = {}
        for drone_id, path in solution.items():
            if len(path) < 2:
                continue
            new_path = [path[0]]   # 保留起降点
            for node in path[1:]:
                if self.model.get_node_type(node) == 'customer':
                    cust_idx = node - self.model.m - 1
                    if cust_idx not in assigned:
                        assigned[cust_idx] = (drone_id, len(new_path))
                        new_path.append(node)
                    # 重复客户：跳过（不加入新路径）
                else:
                    new_path.append(node)
            # 确保路径长度至少为3（起降点 -> 客户 -> 公交站），若不满足则补充起降点
            if len(new_path) < 3:
                new_path.append(path[0])   # 添加起降点作为占位
            new_solution[drone_id] = new_path
        
        # 第2步：找出未被覆盖的客户
        all_cust = set(range(self.model.n))
        covered = set(assigned.keys())
        missing = all_cust - covered
        if missing:
            # 将缺失客户随机插入到某个路径的合适位置（倒数第二个之前）
            for cust_idx in missing:
                cust_node = 1 + self.model.m + cust_idx
                # 选择第一个有空间的路径
                for drone_id, path in new_solution.items():
                    # 插入位置：倒数第二个之前（避免插在起降点或最后一个公交站之后）
                    insert_pos = max(1, len(path) - 1)
                    if insert_pos < len(path):
                        new_solution[drone_id].insert(insert_pos, cust_node)
                        break
                else:
                    # 如果所有路径都无法插入（理论上不会发生），则创建新路径
                    # 使用第一个路径的起降点作为起降点
                    first_drone = list(new_solution.keys())[0]
                    takeoff_node = new_solution[first_drone][0]
                    new_solution[max(new_solution.keys()) + 1] = [takeoff_node, cust_node, takeoff_node]
        return new_solution

    def variable_neighborhood_search(self, solution, max_iterations=10):
        """变邻域搜索主函数"""
        current_solution = copy.deepcopy(solution)
        current_cost = self.cost(current_solution)
        
        # 定义邻域结构序列
        neighborhood_structures = [
            self.neighborhood_2opt,           # 2-opt路径优化
            self.neighborhood_customer_swap,  # 客户点交换
            self.neighborhood_drone_swap,     # 无人机间交换
            self.neighborhood_insertion       # 插入操作
        ]
        
        k = 0  # 当前邻域结构索引
        iteration = 0
        
        while k < len(neighborhood_structures) and iteration < max_iterations:
            # 在当前邻域结构中搜索
            neighbor_solution = neighborhood_structures[k](current_solution)
            
            if neighbor_solution is not None:
                neighbor_cost = self.cost(neighbor_solution)
                
                # 如果找到更好的解，移动到该解并重置邻域结构
                if neighbor_cost < current_cost:
                    current_solution = neighbor_solution
                    current_cost = neighbor_cost
                    k = 0  # 重置到第一个邻域结构
                else:
                    k += 1  # 切换到下一个邻域结构
            else:
                k += 1
            
            iteration += 1
        
        return current_solution

    def neighborhood_2opt(self, solution):
        """邻域结构1：2-opt路径优化"""
        new_solution = copy.deepcopy(solution)
        improved = False
        
        for drone_id, path in new_solution.items():
            # 只对包含客户点的路径进行2-opt优化
            customer_positions = [i for i, node in enumerate(path) 
                                if self.model.get_node_type(node) == 'customer']
            
            if len(customer_positions) >= 3:
                # 随机选择两个客户点位置进行2-opt交换
                if len(customer_positions) >= 2:
                    i, j = random.sample(customer_positions, 2)
                    if i > j:
                        i, j = j, i
                    
                    # 执行2-opt交换
                    new_path = path[:i] + path[i:j+1][::-1] + path[j+1:]
                    
                    # 检查新路径是否有效
                    temp_sol = {drone_id: new_path}
                    if self.cost(temp_sol) < self.cost({drone_id: path}):
                        new_solution[drone_id] = new_path
                        improved = True
        
        return new_solution if improved else None

    def neighborhood_customer_swap(self, solution):
        """邻域结构2：同一无人机内客户点交换"""
        new_solution = copy.deepcopy(solution)
        
        for drone_id, path in new_solution.items():
            customer_positions = [i for i, node in enumerate(path) 
                                if self.model.get_node_type(node) == 'customer']
            
            if len(customer_positions) >= 2:
                # 随机交换两个客户点
                i, j = random.sample(customer_positions, 2)
                new_path = path[:]
                new_path[i], new_path[j] = new_path[j], new_path[i]
                
                # 检查改进
                temp_sol = {drone_id: new_path}
                if self.cost(temp_sol) < self.cost({drone_id: path}):
                    new_solution[drone_id] = new_path
                    return new_solution
        
        return None

    def neighborhood_drone_swap(self, solution):
        """邻域结构3：不同无人机间客户点交换"""
        if len(solution) < 2:
            return None
        
        drone_ids = list(solution.keys())
        drone1, drone2 = random.sample(drone_ids, 2)
        
        path1 = solution[drone1]
        path2 = solution[drone2]
        
        # 找出两个路径中的客户点
        cust1_positions = [i for i, node in enumerate(path1) 
                          if self.model.get_node_type(node) == 'customer']
        cust2_positions = [i for i, node in enumerate(path2) 
                          if self.model.get_node_type(node) == 'customer']
        
        if not cust1_positions or not cust2_positions:
            return None
        
        # 随机选择客户点进行交换
        i = random.choice(cust1_positions)
        j = random.choice(cust2_positions)
        
        new_solution = copy.deepcopy(solution)
        new_path1 = path1[:]
        new_path2 = path2[:]
        
        new_path1[i], new_path2[j] = new_path2[j], new_path1[i]
        
        new_solution[drone1] = new_path1
        new_solution[drone2] = new_path2
        
        # 检查改进
        if self.cost(new_solution) < self.cost(solution):
            return new_solution
        
        return None

    def neighborhood_insertion(self, solution):
        """邻域结构4：客户点插入操作"""
        if len(solution) < 2:
            return None
        
        drone_ids = list(solution.keys())
        source_drone, target_drone = random.sample(drone_ids, 2)
        
        source_path = solution[source_drone]
        target_path = solution[target_drone]
        
        # 找出源路径中的客户点
        source_cust_positions = [i for i, node in enumerate(source_path) 
                               if self.model.get_node_type(node) == 'customer']
        
        if not source_cust_positions:
            return None
        
        # 随机选择客户点进行移动
        source_idx = random.choice(source_cust_positions)
        customer = source_path[source_idx]
        
        # 在目标路径中随机选择插入位置
        target_positions = [i for i, node in enumerate(target_path) 
                          if self.model.get_node_type(node) == 'customer']
        
        if target_positions:
            insert_pos = random.choice(target_positions)
        else:
            # 如果没有客户点，插入到起降点之后
            insert_pos = 1 if len(target_path) > 1 else 0
        
        new_solution = copy.deepcopy(solution)
        
        # 从源路径移除客户点
        new_source_path = source_path[:source_idx] + source_path[source_idx+1:]
        
        # 插入到目标路径
        new_target_path = target_path[:insert_pos] + [customer] + target_path[insert_pos:]
        
        new_solution[source_drone] = new_source_path
        new_solution[target_drone] = new_target_path
        
        # 检查改进
        if self.cost(new_solution) < self.cost(solution):
            return new_solution
        
        return None

    def simulated_annealing(self, solution, temperature=None):
        """模拟退火跳出局部最优机制"""
        if temperature is None:
            temperature = self.initial_temperature
        
        current_solution = copy.deepcopy(solution)
        current_cost = self.cost(current_solution)
        
        # SA迭代次数（优化为10次）
        sa_iterations = 10
        
        for iteration in range(sa_iterations):
            # 在当前温度下生成邻域解
            neighbor_solution = self.generate_sa_neighbor(current_solution)
            
            if neighbor_solution is not None:
                neighbor_cost = self.cost(neighbor_solution)
                
                # 计算成本差
                delta_cost = neighbor_cost - current_cost
                
                # 如果新解更好，直接接受
                if delta_cost < 0:
                    current_solution = neighbor_solution
                    current_cost = neighbor_cost
                else:
                    # 如果新解更差，以一定概率接受（跳出局部最优）
                    acceptance_probability = np.exp(-delta_cost / temperature)
                    if random.random() < acceptance_probability:
                        current_solution = neighbor_solution
                        current_cost = neighbor_cost
            
            # 降温
            temperature *= self.cooling_rate
            
            # 如果温度降到阈值以下，停止
            if temperature < self.final_temperature:
                break
        
        return current_solution

    def generate_sa_neighbor(self, solution):
        """为模拟退火生成邻域解（允许生成劣解）"""
        # 随机选择一种邻域操作（增加拆分操作）
        operations = [
            self.sa_swap_operation,
            self.sa_insert_operation, 
            self.sa_reverse_operation,
            self.sa_drone_swap_operation,
            self.bus_aware_split  # 增加拆分操作，帮助跳出局部最优
        ]
        
        operation = random.choice(operations)
        return operation(solution)

    def sa_swap_operation(self, solution):
        """SA邻域操作1：随机交换两个客户点"""
        new_solution = copy.deepcopy(solution)
        
        # 随机选择一个无人机
        drone_id = random.choice(list(new_solution.keys()))
        path = new_solution[drone_id]
        
        # 找出客户点位置
        customer_positions = [i for i, node in enumerate(path) 
                            if self.model.get_node_type(node) == 'customer']
        
        if len(customer_positions) >= 2:
            i, j = random.sample(customer_positions, 2)
            new_path = path[:]
            new_path[i], new_path[j] = new_path[j], new_path[i]
            new_solution[drone_id] = new_path
            return new_solution
        
        return None

    def sa_insert_operation(self, solution):
        """SA邻域操作2：随机插入客户点"""
        if len(solution) < 2:
            return None
        
        drone_ids = list(solution.keys())
        source_drone, target_drone = random.sample(drone_ids, 2)
        
        source_path = solution[source_drone]
        target_path = solution[target_drone]
        
        # 找出源路径中的客户点
        source_cust_positions = [i for i, node in enumerate(source_path) 
                               if self.model.get_node_type(node) == 'customer']
        
        if not source_cust_positions:
            return None
        
        # 随机选择客户点
        source_idx = random.choice(source_cust_positions)
        customer = source_path[source_idx]
        
        # 在目标路径中随机选择插入位置
        new_solution = copy.deepcopy(solution)
        
        # 从源路径移除
        new_source_path = source_path[:source_idx] + source_path[source_idx+1:]
        
        # 插入到目标路径的随机位置
        insert_pos = random.randint(0, len(target_path))
        new_target_path = target_path[:insert_pos] + [customer] + target_path[insert_pos:]
        
        new_solution[source_drone] = new_source_path
        new_solution[target_drone] = new_target_path
        
        return new_solution

    def sa_reverse_operation(self, solution):
        """SA邻域操作3：随机反转路径段"""
        new_solution = copy.deepcopy(solution)
        
        drone_id = random.choice(list(new_solution.keys()))
        path = new_solution[drone_id]
        
        customer_positions = [i for i, node in enumerate(path) 
                            if self.model.get_node_type(node) == 'customer']
        
        if len(customer_positions) >= 2:
            i, j = random.sample(customer_positions, 2)
            if i > j:
                i, j = j, i
            
            # 反转路径段
            new_path = path[:i] + path[i:j+1][::-1] + path[j+1:]
            new_solution[drone_id] = new_path
            return new_solution
        
        return None

    def sa_drone_swap_operation(self, solution):
        """SA邻域操作4：无人机间客户点交换"""
        if len(solution) < 2:
            return None
        
        drone_ids = list(solution.keys())
        drone1, drone2 = random.sample(drone_ids, 2)
        
        path1 = solution[drone1]
        path2 = solution[drone2]
        
        # 找出客户点
        cust1_positions = [i for i, node in enumerate(path1) 
                          if self.model.get_node_type(node) == 'customer']
        cust2_positions = [i for i, node in enumerate(path2) 
                          if self.model.get_node_type(node) == 'customer']
        
        if not cust1_positions or not cust2_positions:
            return None
        
        i = random.choice(cust1_positions)
        j = random.choice(cust2_positions)
        
        new_solution = copy.deepcopy(solution)
        new_path1 = path1[:]
        new_path2 = path2[:]
        
        new_path1[i], new_path2[j] = new_path2[j], new_path1[i]
        
        new_solution[drone1] = new_path1
        new_solution[drone2] = new_path2
        
        return new_solution

    def run(self):
        """完整的GA-VNS-SA混合算法主函数"""
        from src.algorithm.initial_solution import generate_population
        
        # 1. 初始化种群
        self.population = generate_population(self.model, self.pop_size, 
                                             max_drones=self.max_drones, 
                                             n_clusters=self.n_clusters)
        
        # 修复初始种群中的所有个体，确保无重复
        for i in range(len(self.population)):
            self.population[i] = self.repair_solution(self.population[i])
        
        no_improve = 0
        temperature = self.initial_temperature  # 初始化模拟退火温度

        print(f"[GA-VNS-SA] 开始混合算法优化，种群大小: {self.pop_size}, 最大迭代: {self.max_gen}")

        for gen in range(self.max_gen):
            # 2. 遗传算法进化
            fitness = self.evaluate_population()
            parents = self.selection(fitness)
            offspring = self.crossover(parents, fitness)
            offspring = self.mutation(offspring)
            
            # 精英保留
            combined = self.population + offspring
            combined_with_cost = [(sol, self.cost(sol)) for sol in combined]
            combined_with_cost.sort(key=lambda x: x[1])
            
            new_pop = [copy.deepcopy(combined_with_cost[i][0]) for i in range(self.elite_size)]
            remaining = [copy.deepcopy(combined_with_cost[i][0]) for i in
                         range(self.elite_size, len(combined_with_cost))]
            
            while len(new_pop) < self.pop_size:
                if len(remaining) >= 2:
                    selected = self.tournament_selection(remaining, 1)
                    new_pop.extend(selected)
                else:
                    break
            
            self.population = new_pop
            
            # 修复新种群
            for i in range(len(self.population)):
                self.population[i] = self.repair_solution(self.population[i])

            # 3. 变邻域搜索优化（对当前最优解）
            current_best_sol = min(self.population, key=self.cost)
            vns_improved_sol = self.bus_aware_variable_neighborhood_search(current_best_sol)
            
            # 如果VNS找到更好的解，替换当前最优
            if vns_improved_sol and self.cost(vns_improved_sol) < self.cost(current_best_sol):
                # 在种群中替换最差的解
                worst_sol = max(self.population, key=self.cost)
                worst_idx = self.population.index(worst_sol)
                self.population[worst_idx] = copy.deepcopy(vns_improved_sol)
                current_best_sol = vns_improved_sol

            current_best_cost = self.cost(current_best_sol)

            # 计算不带惩罚的成本，用于历史记录
            current_best_cost_no_penalty, _ = self.model.evaluate_solution(current_best_sol)
            
            self.history.append(current_best_cost_no_penalty)
            
            if current_best_cost < self.best_cost:
                improvement = self.best_cost - current_best_cost
                self.best_cost = current_best_cost
                self.best_solution = copy.deepcopy(current_best_sol)
                no_improve = 0
                
                if improvement > 10 and gen > 0:  # 只在显著改进时输出
                    print(f"[优化] 第{gen}代: 发现新最优解，成本降低 {improvement:.2f}")
            else:
                no_improve += 1

            # 4. 模拟退火跳出局部最优（更积极的触发）
            if gen % 3 == 0 or (no_improve >= 2 and gen % 2 == 0):
                temperature = self.initial_temperature * (self.cooling_rate ** (gen // 3))
                sa_improved_sol = self.simulated_annealing(current_best_sol, temperature)
                if sa_improved_sol and self.cost(sa_improved_sol) < current_best_cost:
                    worst_sol = max(self.population, key=self.cost)
                    worst_idx = self.population.index(worst_sol)
                    self.population[worst_idx] = copy.deepcopy(sa_improved_sol)
                    if self.cost(sa_improved_sol) < self.best_cost:
                        self.best_cost = self.cost(sa_improved_sol)
                        self.best_solution = copy.deepcopy(sa_improved_sol)
                        no_improve = 0
                        print(f"[SA] 第{gen}代: 模拟退火跳出局部最优")

            # 输出进度信息
            if gen % 50 == 0:
                print(f"[进度] 第{gen}代: 当前最优成本 {current_best_cost:.2f}")

            # 提前终止判断
            if no_improve >= self.max_no_improve:
                print(f"[终止] 连续 {self.max_no_improve} 代无改进，算法提前终止于第{gen}代")
                break

        final_cost_no_penalty, _ = self.model.evaluate_solution(self.best_solution)
        print(f"[完成] GA-VNS-SA混合算法优化完成，最终成本: {final_cost_no_penalty:.2f}")
        
        return self.best_solution, self.history