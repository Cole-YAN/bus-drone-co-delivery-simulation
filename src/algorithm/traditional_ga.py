# src/algorithm/traditional_ga.py
"""
传统遗传算法
"""

import numpy as np
import copy
import random
from src.algorithm.initial_solution import generate_population
from src.core.config import GA_CONFIG
from src.core.utils import get_next_bus_time


class TraditionalGA:
    def __init__(self, model, params, max_drones=None, n_clusters=None):
        self.model = model
        self.max_drones = max_drones
        self.n_clusters = n_clusters

        # 使用 GA_CONFIG 中的参数覆盖原 params
        self.pop_size = GA_CONFIG.get("pop_size", params.get("population_size", 50))
        self.max_gen = GA_CONFIG.get("max_gen", params.get("max_generations", 180))
        self.max_no_improve = GA_CONFIG.get("max_no_improve", params.get("max_no_improve", 30))
        self.pc_min = GA_CONFIG.get("pc_min", params.get("pc_min", 0.6))
        self.pc_max = GA_CONFIG.get("pc_max", params.get("pc_max", 0.9))
        self.pm_min = GA_CONFIG.get("pm_min", params.get("pm_min", 0.1))  # 提高变异概率
        self.pm_max = GA_CONFIG.get("pm_max", params.get("pm_max", 0.3))  # 提高变异概率
        self.elite_size = params.get("elite_size", 2)

        # 不设置固定随机种子，保持种群多样性
        # seed = GA_CONFIG.get("seed", 42)
        # np.random.seed(seed)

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
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / self.model.bus_params["speed"] * 60
                    current_time += travel_time
                    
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
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / 40 * 60
                    current_time += travel_time
                    
                else:
                    segment["类型"] = "flight"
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
        """
        增强版适应度函数
        参考文献加权和法思想，但使用我们模型已有的综合成本函数
        避免与模型目标函数冲突
        """
        # 直接使用模型提供的综合成本评估
        total, details, violations = self.model.evaluate_solution(solution, return_violations=True)
        
        # 添加无人机数量约束惩罚
        penalty = 0.0
        if self.max_drones is not None:
            used = len(solution)
            if used > self.max_drones:
                penalty += (used - self.max_drones) * 1000
        
        # 硬约束惩罚（模型已包含，这里作为额外保障）
        if violations.get('weight_exceed', False):
            penalty += 1000
        if violations.get('max_distance_exceed', False):
            penalty += 1000
            
        total_with_penalty = total + penalty
        
        if return_details:
            return total_with_penalty, details, violations
        else:
            return total_with_penalty

    def calculate_time_penalty(self, solution):
        """计算时间成本惩罚（公交时刻表匹配度）"""
        penalty = 0.0
        
        if not self.model.bus_schedule:
            return penalty
            
        for drone_id, path in solution.items():
            current_time = 0.0
            
            for i in range(len(path) - 1):
                from_node = path[i]
                to_node = path[i + 1]
                from_type = self.model.get_node_type(from_node)
                to_type = self.model.get_node_type(to_node)
                
                # 公交段的时间匹配惩罚
                if from_type == 'bus' and to_type == 'bus':
                    from_station = self.model.get_node_name(from_node)
                    to_station = self.model.get_node_name(to_node)
                    
                    if from_station and to_station:
                        dist = self.model.get_drone_distance(from_node, to_node)
                        travel_time = dist / self.model.bus_params["speed"] * 60
                        arrival_time = current_time + travel_time
                        
                        if self.model.bus_schedule:
                            next_bus_time, _ = get_next_bus_time(current_time, from_station, self.model.bus_schedule)
                            if next_bus_time:
                                time_diff = abs(arrival_time - next_bus_time)
                                if time_diff > 10:
                                    penalty += time_diff * 10
                        
                        current_time = arrival_time
                
                elif (from_type == 'warehouse' or from_type == 'customer') and \
                     (to_type == 'warehouse' or to_type == 'customer'):
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / 40 * 60
                    current_time += travel_time
                else:
                    current_weight = sum([self.model.get_customer_weight(node) 
                                        for node in path[i+1:] 
                                        if self.model.get_node_type(node) == 'customer'])
                    dist = self.model.get_drone_distance(from_node, to_node)
                    drone_speed = self.model.calculate_drone_speed(current_weight)
                    fly_time = 60 * dist / drone_speed
                    current_time += fly_time
        
        return penalty

    def calculate_bus_utilization_bonus(self, solution):
        """计算公交利用率奖励"""
        if not self.model.bus_df:
            return 0.0
            
        bonus = 0.0
        bus_usage = {}
        
        for drone_id, path in solution.items():
            for node in path:
                if self.model.get_node_type(node) == 'bus':
                    station_name = self.model.get_node_name(node)
                    if station_name:
                        if station_name not in bus_usage:
                            bus_usage[station_name] = 0
                        bus_usage[station_name] += 1
        
        # 公交利用率越高，奖励越大
        total_stations = len(self.model.bus_df)
        used_stations = len(bus_usage)
        utilization_ratio = used_stations / total_stations if total_stations > 0 else 0
        
        bonus = utilization_ratio * 100  # 每10%利用率奖励10
        
        return bonus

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
                    drone_id = random.choice(list(common_ids))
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
                        dist = self.model.get_drone_distance(from_node, to_node)
                        travel_time = dist / self.model.bus_params["speed"] * 60
                        arrival_time = current_time + travel_time
                        
                        if self.model.bus_schedule:
                            next_bus_time, _ = get_next_bus_time(current_time, from_station, self.model.bus_schedule)
                            if next_bus_time:
                                time_diff = abs(arrival_time - next_bus_time)
                                if time_diff > 30:
                                    return False
                        
                        current_time = arrival_time
                
                elif (from_type == 'warehouse' or from_type == 'customer') and \
                     (to_type == 'warehouse' or to_type == 'customer'):
                    dist = self.model.get_drone_distance(from_node, to_node)
                    travel_time = dist / 40 * 60
                    current_time += travel_time
                else:
                    current_weight = sum([self.model.get_customer_weight(node) 
                                        for node in path[i+1:] 
                                        if self.model.get_node_type(node) == 'customer'])
                    dist = self.model.get_drone_distance(from_node, to_node)
                    drone_speed = self.model.calculate_drone_speed(current_weight)
                    fly_time = 60 * dist / drone_speed
                    current_time += fly_time
        
        return True

    def run(self):
        """传统遗传算法主函数"""
        from src.algorithm.initial_solution import generate_population
        
        # 初始化种群
        self.population = generate_population(self.model, self.pop_size, 
                                             max_drones=self.max_drones, 
                                             n_clusters=self.n_clusters)
        
        # 修复初始种群中的所有个体，确保无重复
        for i in range(len(self.population)):
            self.population[i] = self.repair_solution(self.population[i])
        
        no_improve = 0

        print(f"[传统GA] 开始算法优化，种群大小: {self.pop_size}, 最大迭代: {self.max_gen}")

        for gen in range(self.max_gen):
            # 遗传算法进化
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

            # 更新最优解
            current_best_sol = min(self.population, key=self.cost)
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

            # 输出进度信息
            if gen % 50 == 0:
                print(f"[进度] 第{gen}代: 当前最优成本 {current_best_cost:.2f}")

            # 提前终止判断
            if no_improve >= self.max_no_improve:
                print(f"[终止] 连续 {self.max_no_improve} 代无改进，算法提前终止于第{gen}代")
                break

        final_cost_no_penalty, _ = self.model.evaluate_solution(self.best_solution)
        print(f"[完成] 传统遗传算法优化完成，最终成本: {final_cost_no_penalty:.2f}")
        
        return self.best_solution, self.history
    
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