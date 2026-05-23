# experiments/exp3_efficiency_comparison.py
# 效率对比实验：纯卡车 VS 公交-无人机协同

import sys
import os
import random
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_bus_model, load_customer_dataset, load_bus_schedule, generate_customers_with_pattern
from src.core.config import DRONE_CONFIG, COST_CONFIG, BUS_CONFIG, CARBON_EMISSION_FACTORS
from src.simulation.simulator import Simulator
from experiment_config import FIXED_PARAMS
from src.algorithm.pure_truck_solver import estimate_pure_truck_cost_with_details
import math

def gcj02_to_wgs84(lng, lat):
    """GCJ-02 转 WGS84"""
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
    return lng - dlng, lat - dlat

# 设置字体（用于路径图）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def check_and_generate_customer_dataset(size, pattern='random'):
    import os
    from src.core.config import ROOT_PATH
    data_dir = os.path.join(ROOT_PATH, 'data', 'customer_datasets')
    os.makedirs(data_dir, exist_ok=True)
    filename = f"customers_{pattern}_{size}.csv"
    filepath = os.path.join(data_dir, filename)
    if not os.path.exists(filepath):
        print(f"⚠️ 客户点数据集不存在: {filename}")
        customers_df = generate_customers_with_pattern(pattern=pattern, num=size, seed=FIXED_PARAMS["random_seed"])
        customers_df.to_csv(filepath, index=False)
        print(f"✅ 已生成客户点数据集: {filename}")
    else:
        print(f"✅ 客户点数据集已存在: {filename}")
    return filepath


def main():
    print("开始执行 exp3_efficiency_comparison.py")

    df_bus = load_bus_model()
    print(f"公交模型加载完成，共 {len(df_bus)} 个站点")
    bus_schedule = load_bus_schedule()
    print("公交时刻表加载完成")

    cases = [
        {"size": 30, "pattern": "random", "name": "算例1：30客户点"},
        {"size": 50, "pattern": "random", "name": "算例2：50客户点"},
        {"size": 70, "pattern": "random", "name": "算例3：70客户点"},
        {"size": 90, "pattern": "random", "name": "算例4：90客户点"}
    ]
    all_results = []

    for case in cases:
        print(f"\n{'='*70}\n{case['name']}\n{'='*70}")
        size = case["size"]
        pattern = case["pattern"]
        check_and_generate_customer_dataset(size, pattern)
        df_cust = load_customer_dataset(size=size, pattern=pattern)
        print(f"客户点数量: {len(df_cust)}, 总重量: {df_cust['weight'].sum():.2f} kg")

        # ========== 1. 纯卡车配送（五次实验，保存每次详情，根目录最优） ==========
        truck_out_dir = os.path.join(OUTPUT_DIR, "exp3_efficiency_comparison", f"exp3_truck_size_{size}_random")
        os.makedirs(truck_out_dir, exist_ok=True)

        all_truck_results = []
        all_truck_costs = []
        all_truck_avg_times = []
        all_truck_distances = []
        all_truck_emissions = []

        for run in range(FIXED_PARAMS["runs"]):
            print(f"  卡车运行{run+1}...", end=" ")
            res = estimate_pure_truck_cost_with_details(df_cust)
            cost = res['total_cost']
            avg_time = res['avg_delivery_time']
            distance = res['total_distance']
            emission = distance * (CARBON_EMISSION_FACTORS["truck"] / 1000)   # kg
            all_truck_results.append(res)
            all_truck_costs.append(cost)
            all_truck_avg_times.append(avg_time)
            all_truck_distances.append(distance)
            all_truck_emissions.append(emission)
            print(f"成本={cost:.2f}元, 平均送达={avg_time:.2f}分钟")

            # 保存每次运行详情到子文件夹
            run_dir = os.path.join(truck_out_dir, f"卡车-{run+1}")
            os.makedirs(run_dir, exist_ok=True)
            details_df = pd.DataFrame(res['details'])
            details_df.to_csv(os.path.join(run_dir, "truck_operation_details.csv"), index=False, encoding='utf-8-sig')
            # 保存成本明细
            cost_breakdown = pd.DataFrame({
                "指标": ["总成本(元)", "平均送达时间(分钟)", "总行驶距离(km)", "碳排放量(kg)"],
                "数值": [cost, avg_time, distance, emission],
                "单位": ["元", "分钟", "km", "kg"]
            })
            cost_breakdown.to_csv(os.path.join(run_dir, "cost_breakdown.csv"), index=False, encoding='utf-8-sig')

        # 计算纯卡车平均值
        pure_truck_avg_cost = np.mean(all_truck_costs)
        pure_truck_avg_avg_time = np.mean(all_truck_avg_times)
        pure_truck_avg_distance = np.mean(all_truck_distances)
        pure_truck_avg_emission = np.mean(all_truck_emissions)

        # 找出最优一次（成本最低）并复制到根目录
        best_idx = np.argmin(all_truck_costs)
        best_truck = all_truck_results[best_idx]
        best_details_df = pd.DataFrame(best_truck['details'])
        best_details_df.to_csv(os.path.join(truck_out_dir, "truck_operation_details.csv"), index=False, encoding='utf-8-sig')

        print(f"纯卡车配送 - 平均成本: {pure_truck_avg_cost:.2f}元, 平均送达时间: {pure_truck_avg_avg_time:.2f}分钟")
        print(f"纯卡车配送 - 平均行驶距离: {pure_truck_avg_distance:.2f}km, 平均碳排放: {pure_truck_avg_emission:.2f}kg")

        # ========== 2. 公交-无人机协同配送 ==========
        bd_out_dir = os.path.join(OUTPUT_DIR, "exp3_efficiency_comparison", f"exp3_bus_drone_size_{size}_random")
        # 创建 Simulator 实例，名字中包含 "improved" 以使子文件夹命名为“改进-X”
        sim = Simulator("improved_公交-无人机协同", df_bus, df_cust, bus_schedule,
                        DRONE_CONFIG, COST_CONFIG, BUS_CONFIG)
        result_bd = sim.run(runs=FIXED_PARAMS["runs"],
                            export_best_solution_path=bd_out_dir,
                            enable_clustering_analysis=False,          # 不生成聚类分析图
                            export_run_convergence=False)              # 不生成收敛曲线图

        # 提取公交-无人机平均值
        bd_mean_cost = result_bd['mean_cost']
        bd_std_cost = result_bd['std_cost']
        bd_drone_count = result_bd['drone_count']
        avg_details = result_bd['avg_details']
        bd_avg_flight_cost = avg_details.get('flight_cost', 0)
        bd_avg_hover_cost = avg_details.get('hover_cost', 0)
        bd_avg_depreciation = avg_details.get('depreciation_cost', 0)
        bd_avg_labor = avg_details.get('labor_cost', 0)
        bd_avg_body_cost = bd_avg_depreciation + bd_avg_labor

        # 计算公交-无人机平均碳排放（从每次运行的 bus_operation_details.csv 累加）
        # 计算公交-无人机平均碳排放和平均送达时间（统一从CSV读取）
        all_bd_emissions = []
        all_bd_avg_times = []
        for i in range(FIXED_PARAMS["runs"]):
            run_dir = os.path.join(bd_out_dir, f"改进-{i + 1}")

            # 1. 无人机碳排放
            flights_csv = os.path.join(run_dir, "flights_info.csv")
            drone_em = 0.0
            if os.path.exists(flights_csv):
                df_flight = pd.read_csv(flights_csv)
                if "碳排放量(kg)" in df_flight.columns:
                    drone_em = df_flight["碳排放量(kg)"].sum()

            # 2. 公交车碳排放
            bus_csv = os.path.join(run_dir, "bus_operation_details.csv")
            bus_em = 0.0
            if os.path.exists(bus_csv):
                df_bus_op = pd.read_csv(bus_csv)
                if "碳排放量(kg)" in df_bus_op.columns:
                    bus_em = df_bus_op["碳排放量(kg)"].sum()

            total_em = drone_em + bus_em
            all_bd_emissions.append(total_em)

            # 3. 平均送达时间
            cust_csv = os.path.join(run_dir, "customer_allocation.csv")
            avg_time = 0.0
            if os.path.exists(cust_csv):
                df_cust_alloc = pd.read_csv(cust_csv)
                if "送达时间(分钟)" in df_cust_alloc.columns:
                    avg_time = df_cust_alloc["送达时间(分钟)"].mean()
            all_bd_avg_times.append(avg_time)

        bd_avg_emission = np.mean(all_bd_emissions) if all_bd_emissions else 0
        bd_avg_delivery_time = np.mean(all_bd_avg_times) if all_bd_avg_times else 0

        print(f"公交-无人机协同配送 - 平均成本: {bd_mean_cost:.2f}元, 平均送达时间: {bd_avg_delivery_time:.2f}分钟")
        print(f"公交-无人机协同配送 - 平均碳排放: {bd_avg_emission:.2f}kg")

        # 计算碳排放减少率（基于平均值）
        emission_reduction_rate = ((pure_truck_avg_emission - bd_avg_emission) / pure_truck_avg_emission * 100) if pure_truck_avg_emission > 0 else 0

        # 记录汇总数据（全中文）
        all_results.append({
            "算例名称": case["name"],
            "客户规模": size,
            "纯卡车平均成本(元)": pure_truck_avg_cost,
            "纯卡车平均配送时间(分钟)": pure_truck_avg_avg_time,
            "纯卡车平均行驶距离(km)": pure_truck_avg_distance,
            "纯卡车平均碳排放量(kg)": pure_truck_avg_emission,
            "公交无人机平均成本(元)": bd_mean_cost,
            "公交无人机平均配送时间(分钟)": bd_avg_delivery_time,
            "公交无人机平均碳排放量(kg)": bd_avg_emission,
            "公交无人机无人机数量(架)": bd_drone_count,
            "公交无人机平均飞行成本(元)": bd_avg_flight_cost,
            "公交无人机平均悬停成本(元)": bd_avg_hover_cost,
            "公交无人机平均机身成本(元)": bd_avg_body_cost,
            "碳排放减少率(%)": emission_reduction_rate
        })

        # 打印算例对比（控制台）
        print("\n=== 算例对比结果（平均值） ===")
        print(f"算例: {case['name']}")
        print("-" * 60)
        print(f"| 指标              | 纯卡车配送     | 公交-无人机协同 |")
        print("-" * 60)
        print(f"| 成本 (元)         | {pure_truck_avg_cost:8.2f}     | {bd_mean_cost:8.2f}       |")
        print(f"| 时间 (分钟)       | {pure_truck_avg_avg_time:8.2f}     | {bd_avg_delivery_time:8.2f}       |")
        print(f"| 碳排放量 (kg)     | {pure_truck_avg_emission:8.2f}     | {bd_avg_emission:8.2f}       |")
        print(f"| 碳排放减少率 (%)  | -            | {emission_reduction_rate:7.2f}  |")
        print("-" * 60)

    # ========== 保存汇总表格（中文列名） ==========
    df_summary = pd.DataFrame(all_results)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "efficiency_comparison.csv"), index=False, encoding='utf-8-sig')

    print("\n" + "=" * 70)
    print("实验三完成")
    print("=" * 70)
    print(f"汇总结果已保存至 {os.path.join(OUTPUT_DIR, 'efficiency_comparison.csv')}")
    print("所有对比图表已禁用（不再生成 outputs 根目录下的图片）")
    print("卡车和公交-无人机每次运行详情均已保存在对应的子文件夹中（卡车-X、改进-X）")
    print("公交-无人机碳排放量已从 CSV 中准确累加（含公交车部分）")


if __name__ == "__main__":
    main()