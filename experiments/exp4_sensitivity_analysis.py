# experiments/exp4_sensitivity_analysis.py
"""
实验四：参数敏感性分析
包含五个敏感性分析：
1. 无人机续航里程
2. 无人机最大载重
3. 公交车发车间隔（客户规模60）
4. 公交车到站延误率
5. 公交车最大载重限制（客户规模60）

所有指标统一从五次运行的CSV文件中读取并计算平均值。
输出五个独立的CSV文件，不生成图表。
子文件夹命名：改进-1, 改进-2, ...（与实验三一致）
"""

import sys
import os
import random

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ==================== 设置全局随机种子（保证实验可复现性） ====================
import numpy as np
np.random.seed(42)
random.seed(42)

import pandas as pd
import copy
from src.data_loader import load_bus_model, load_customer_dataset, load_bus_schedule, generate_customers_with_pattern
from src.core.config import DRONE_CONFIG, COST_CONFIG, BUS_CONFIG
from src.simulation.simulator import Simulator
from experiment_config import FIXED_PARAMS, OTHER_SENSITIVITY


# ==================== 辅助函数 ====================

def check_and_generate_customer_dataset(size, pattern='random', seed=None):
    """检查并自动生成客户点数据集"""
    from src.core.config import ROOT_PATH
    if seed is None:
        seed = FIXED_PARAMS["random_seed"]
    data_dir = os.path.join(ROOT_PATH, 'data', 'customer_datasets')
    os.makedirs(data_dir, exist_ok=True)
    filename = f"customers_{pattern}_{size}.csv"
    filepath = os.path.join(data_dir, filename)
    if not os.path.exists(filepath):
        print(f"⚠️ 客户点数据集不存在: {filename}")
        customers_df = generate_customers_with_pattern(pattern=pattern, num=size, seed=seed)
        customers_df.to_csv(filepath, index=False)
        print(f"✅ 已生成客户点数据集: {filename}")
    else:
        print(f"✅ 客户点数据集已存在: {filename}")
    return filepath


def run_experiment(name, df_bus, df_cust, bus_schedule, drone_config, bus_config, export_path=None):
    """
    使用 Simulator 运行实验五次，返回结果（包含平均成本、平均明细、平均无人机数量等）
    导出子文件夹名称：改进-1, 改进-2, ...（与实验三一致）
    自动导出 cost_breakdown.csv 等所有文件。
    """
    sim = Simulator(name, df_bus, df_cust, bus_schedule, drone_config, COST_CONFIG, bus_config)
    result = sim.run(runs=FIXED_PARAMS["runs"],
                     export_best_solution_path=export_path,
                     enable_clustering_analysis=False,
                     export_run_convergence=False)

    # 计算五次运行的平均无人机数量：从 all_details 中获取每次运行的 drone_used
    drone_counts = [details.get('drone_used', 0) for details in result['all_details']]
    mean_drone_count = np.mean(drone_counts)
    result['mean_drone_count'] = mean_drone_count

    return result


def compute_metrics_from_runs(export_path, runs=FIXED_PARAMS["runs"]):
    """
    从指定路径下的五次运行子文件夹（改进-1, 改进-2, ...）中读取CSV，
    计算平均送达时间和平均碳排放量
    返回:
        avg_delivery_time: 平均送达时间（分钟）
        avg_total_emission: 平均总碳排放（kg）
        avg_bus_emission: 平均公交车碳排放（kg）
        avg_drone_emission: 平均无人机碳排放（kg）
    """
    all_avg_times = []
    all_total_emissions = []
    all_bus_emissions = []
    all_drone_emissions = []

    for i in range(runs):
        run_dir = os.path.join(export_path, f"改进-{i+1}")
        if not os.path.exists(run_dir):
            continue

        # 平均送达时间
        cust_csv = os.path.join(run_dir, "customer_allocation.csv")
        avg_time = 0.0
        if os.path.exists(cust_csv):
            df_cust_alloc = pd.read_csv(cust_csv)
            if "送达时间(分钟)" in df_cust_alloc.columns:
                avg_time = df_cust_alloc["送达时间(分钟)"].mean()
        all_avg_times.append(avg_time)

        # 无人机碳排放
        flights_csv = os.path.join(run_dir, "flights_info.csv")
        drone_em = 0.0
        if os.path.exists(flights_csv):
            df_flight = pd.read_csv(flights_csv)
            if "碳排放量(kg)" in df_flight.columns:
                drone_em = df_flight["碳排放量(kg)"].sum()
        all_drone_emissions.append(drone_em)

        # 公交车碳排放
        bus_csv = os.path.join(run_dir, "bus_operation_details.csv")
        bus_em = 0.0
        if os.path.exists(bus_csv):
            df_bus_op = pd.read_csv(bus_csv)
            if "碳排放量(kg)" in df_bus_op.columns:
                bus_em = df_bus_op["碳排放量(kg)"].sum()
        all_bus_emissions.append(bus_em)

        all_total_emissions.append(drone_em + bus_em)

    avg_delivery_time = np.mean(all_avg_times) if all_avg_times else 0
    avg_total_emission = np.mean(all_total_emissions) if all_total_emissions else 0
    avg_bus_emission = np.mean(all_bus_emissions) if all_bus_emissions else 0
    avg_drone_emission = np.mean(all_drone_emissions) if all_drone_emissions else 0

    return avg_delivery_time, avg_total_emission, avg_bus_emission, avg_drone_emission


# ==================== 敏感性分析函数 ====================

def vary_endurance():
    """无人机续航里程敏感性分析（参数从配置文件读取）"""
    df_bus = load_bus_model()
    size = FIXED_PARAMS["num_customers"]
    pattern = "random"
    check_and_generate_customer_dataset(size, pattern)
    df_cust = load_customer_dataset(size=size, pattern=pattern)
    bus_schedule = load_bus_schedule()
    endurance_vals = OTHER_SENSITIVITY["range"]   # [20,22,24,26,28,30]
    results = []

    print("=" * 70)
    print("开始续航里程敏感性分析（导出五次运行详细结果）")
    print("=" * 70)

    for val in endurance_vals:
        drone_config = copy.deepcopy(DRONE_CONFIG)
        drone_config["theta"] = val
        drone_config["Q"] = 20.0

        export_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'exp4_sensitivity_analysis',
                                   f'exp4_size_{size}_random_endurance_{val}')
        print(f"\n🔍 开始分析续航{val}km...")
        print(f"   无人机配置: 续航={val}km, 载重=20kg")
        print(f"   输出路径: {export_path}")

        res = run_experiment(f"improved_续航{val}km", df_bus, df_cust, bus_schedule,
                             drone_config, BUS_CONFIG, export_path=export_path)

        avg_delivery_time, avg_total_emission, avg_bus_emission, avg_drone_emission = compute_metrics_from_runs(export_path)
        mean_details = res.get("avg_details", {})

        results.append({
            "参数类型": "续航里程",
            "参数值": val,
            "平均成本(元)": res["mean_cost"],
            "平均送达时间(分钟)": avg_delivery_time,
            "平均总碳排放量(kg)": avg_total_emission,
            "平均飞行成本(元)": mean_details.get("flight_cost", 0),
            "平均机身成本(元)": mean_details.get("depreciation_cost", 0) + mean_details.get("labor_cost", 0),
            "平均悬停成本(元)": mean_details.get("hover_cost", 0),
            "无人机数量(架)": res["mean_drone_count"],
            "平均无人机碳排放量(kg)": avg_drone_emission,
            "平均公交车碳排放量(kg)": avg_bus_emission,
        })
        print(f"✅ 续航{val}km 分析完成")

    # ========== 立即保存该分析的 CSV 文件 ==========
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "endurance_sensitivity.csv"), index=False, encoding='utf-8-sig')
    print("✅ 续航敏感性分析结果已保存至 endurance_sensitivity.csv")

    return results


def vary_weight():
    """无人机最大载重敏感性分析（参数从配置文件读取）"""
    df_bus = load_bus_model()
    size = FIXED_PARAMS["num_customers"]
    pattern = "random"
    check_and_generate_customer_dataset(size, pattern)
    df_cust = load_customer_dataset(size=size, pattern=pattern)
    bus_schedule = load_bus_schedule()
    weight_vals = OTHER_SENSITIVITY["payload"]   # [10,12,14,16,18,20]
    results = []

    print("=" * 70)
    print("开始最大载重敏感性分析（导出五次运行详细结果）")
    print("=" * 70)

    for val in weight_vals:
        drone_config = copy.deepcopy(DRONE_CONFIG)
        drone_config["Q"] = val
        drone_config["theta"] = 30.0

        export_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'exp4_sensitivity_analysis',
                                   f'exp4_size_{size}_random_weight_{val}')
        print(f"\n🔍 开始分析载重{val}kg...")
        print(f"   无人机配置: 载重={val}kg, 续航=30km")
        print(f"   输出路径: {export_path}")

        res = run_experiment(f"improved_载重{val}kg", df_bus, df_cust, bus_schedule,
                             drone_config, BUS_CONFIG, export_path=export_path)

        avg_delivery_time, avg_total_emission, avg_bus_emission, avg_drone_emission = compute_metrics_from_runs(export_path)
        mean_details = res.get("avg_details", {})

        results.append({
            "参数类型": "最大载重",
            "参数值": val,
            "平均成本(元)": res["mean_cost"],
            "平均送达时间(分钟)": avg_delivery_time,
            "平均总碳排放量(kg)": avg_total_emission,
            "平均飞行成本(元)": mean_details.get("flight_cost", 0),
            "平均机身成本(元)": mean_details.get("depreciation_cost", 0) + mean_details.get("labor_cost", 0),
            "平均悬停成本(元)": mean_details.get("hover_cost", 0),
            "无人机数量(架)": res["mean_drone_count"],
            "平均无人机碳排放量(kg)": avg_drone_emission,
            "平均公交车碳排放量(kg)": avg_bus_emission,
        })
        print(f"✅ 载重{val}kg 分析完成")

    # ========== 立即保存该分析的 CSV 文件 ==========
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "weight_sensitivity.csv"), index=False, encoding='utf-8-sig')
    print("✅ 载重敏感性分析结果已保存至 weight_sensitivity.csv")

    return results


def vary_bus_interval():
    """公交车发车间隔敏感性分析（客户规模30，随机型）"""
    df_bus = load_bus_model()
    size = 30  # 改为30
    pattern = "random"
    check_and_generate_customer_dataset(size, pattern)
    df_cust = load_customer_dataset(size=size, pattern=pattern)

    intervals = [5, 7, 9, 11, 13, 15]
    results = []

    print("=" * 70)
    print("开始公交车发车间隔敏感性分析（客户规模30）")
    print("=" * 70)

    for interval in intervals:
        bus_config = copy.deepcopy(BUS_CONFIG)
        bus_config["max_cargo_weight"] = 200.0
        bus_schedule = load_bus_schedule(interval=interval)

        export_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'exp4_sensitivity_analysis',
                                   f'exp4_size_30_random_interval_{interval}')  # 路径中的size改为30
        print(f"\n🔍 开始分析发车间隔{interval}分钟...")
        print(f"   公交车配置: 最大载重=200kg, 发车间隔={interval}分钟")
        print(f"   输出路径: {export_path}")

        res = run_experiment(f"improved_发车间隔{interval}min", df_bus, df_cust, bus_schedule,
                             DRONE_CONFIG, bus_config, export_path=export_path)

        avg_delivery_time, avg_total_emission, avg_bus_emission, avg_drone_emission = compute_metrics_from_runs(export_path)
        mean_details = res.get("avg_details", {})

        results.append({
            "参数类型": "发车间隔",
            "参数值": interval,
            "平均成本(元)": res["mean_cost"],
            "平均送达时间(分钟)": avg_delivery_time,
            "平均总碳排放量(kg)": avg_total_emission,
            "平均飞行成本(元)": mean_details.get("flight_cost", 0),
            "平均机身成本(元)": mean_details.get("depreciation_cost", 0) + mean_details.get("labor_cost", 0),
            "平均悬停成本(元)": mean_details.get("hover_cost", 0),
            "无人机数量(架)": res["mean_drone_count"],
            "平均无人机碳排放量(kg)": avg_drone_emission,
            "平均公交车碳排放量(kg)": avg_bus_emission,
        })
        print(f"✅ 发车间隔{interval}分钟 分析完成")

    # 保存CSV（文件名不变）
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "bus_interval_sensitivity.csv"), index=False, encoding='utf-8-sig')
    print("✅ 发车间隔敏感性分析结果已保存至 bus_interval_sensitivity.csv")

    return results


def vary_arrival_delay_rate():
    """公交车到站延误率敏感性分析（参数硬编码为0-50%）"""
    df_bus = load_bus_model()
    size = FIXED_PARAMS["num_customers"]
    pattern = "random"
    check_and_generate_customer_dataset(size, pattern)
    df_cust = load_customer_dataset(size=size, pattern=pattern)
    bus_schedule = load_bus_schedule()
    delay_rates = [0, 10, 20, 30, 40, 50]   # 统一为0-50%
    results = []

    print("=" * 70)
    print("开始到站延误率敏感性分析")
    print("=" * 70)

    for rate in delay_rates:
        bus_config = copy.deepcopy(BUS_CONFIG)
        bus_config["arrival_delay_rate"] = rate

        export_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'exp4_sensitivity_analysis',
                                   f'exp4_size_{size}_random_delay_rate_{rate}')
        print(f"\n🔍 开始分析到站延误率{rate}%...")
        print(f"   输出路径: {export_path}")

        res = run_experiment(f"improved_延误率{rate}%", df_bus, df_cust, bus_schedule,
                             DRONE_CONFIG, bus_config, export_path=export_path)

        avg_delivery_time, avg_total_emission, avg_bus_emission, avg_drone_emission = compute_metrics_from_runs(export_path)
        mean_details = res.get("avg_details", {})

        results.append({
            "参数类型": "到站延误率",
            "参数值": rate,
            "平均成本(元)": res["mean_cost"],
            "平均送达时间(分钟)": avg_delivery_time,
            "平均总碳排放量(kg)": avg_total_emission,
            "平均飞行成本(元)": mean_details.get("flight_cost", 0),
            "平均机身成本(元)": mean_details.get("depreciation_cost", 0) + mean_details.get("labor_cost", 0),
            "平均悬停成本(元)": mean_details.get("hover_cost", 0),
            "无人机数量(架)": res["mean_drone_count"],
            "平均无人机碳排放量(kg)": avg_drone_emission,
            "平均公交车碳排放量(kg)": avg_bus_emission,
        })
        print(f"✅ 到站延误率{rate}% 分析完成")

    # ========== 立即保存该分析的 CSV 文件 ==========
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "delay_rate_sensitivity.csv"), index=False, encoding='utf-8-sig')
    print("✅ 到站延误率敏感性分析结果已保存至 delay_rate_sensitivity.csv")

    return results


def vary_bus_capacity():
    """公交车最大载重限制敏感性分析（客户规模60，参数硬编码）"""
    df_bus = load_bus_model()
    size = 60
    pattern = "random"
    check_and_generate_customer_dataset(size, pattern)
    df_cust = load_customer_dataset(size=size, pattern=pattern)
    bus_schedule = load_bus_schedule(interval=9)   # 固定发车间隔9分钟
    capacity_vals = [50, 100, 150, 200, 250]
    results = []

    print("=" * 70)
    print("开始公交车最大载重限制敏感性分析（客户规模60）")
    print("=" * 70)

    for cap in capacity_vals:
        bus_config = copy.deepcopy(BUS_CONFIG)
        bus_config["max_cargo_weight"] = cap

        export_path = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'exp4_sensitivity_analysis',
                                   f'exp4_size_60_random_bus_capacity_{cap}')
        print(f"\n🔍 开始分析公交车载重限制{cap}kg...")
        print(f"   公交车配置: 最大载重={cap}kg, 发车间隔=9分钟")
        print(f"   输出路径: {export_path}")

        res = run_experiment(f"improved_公交车载重{cap}kg", df_bus, df_cust, bus_schedule,
                             DRONE_CONFIG, bus_config, export_path=export_path)

        avg_delivery_time, avg_total_emission, avg_bus_emission, avg_drone_emission = compute_metrics_from_runs(export_path)
        mean_details = res.get("avg_details", {})

        results.append({
            "参数类型": "公交车载重限制",
            "参数值": cap,
            "平均成本(元)": res["mean_cost"],
            "平均送达时间(分钟)": avg_delivery_time,
            "平均总碳排放量(kg)": avg_total_emission,
            "平均飞行成本(元)": mean_details.get("flight_cost", 0),
            "平均机身成本(元)": mean_details.get("depreciation_cost", 0) + mean_details.get("labor_cost", 0),
            "平均悬停成本(元)": mean_details.get("hover_cost", 0),
            "无人机数量(架)": res["mean_drone_count"],
            "平均无人机碳排放量(kg)": avg_drone_emission,
            "平均公交车碳排放量(kg)": avg_bus_emission,
        })
        print(f"✅ 公交车载重限制{cap}kg 分析完成")

    # ========== 立即保存该分析的 CSV 文件 ==========
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "bus_capacity_sensitivity.csv"), index=False, encoding='utf-8-sig')
    print("✅ 公交车载重限制敏感性分析结果已保存至 bus_capacity_sensitivity.csv")

    return results


# ==================== 主函数 ====================

def main():
    print("=" * 70)
    print("实验四：参数敏感性分析（五个实验）")
    print("=" * 70)

    # 运行五个敏感性分析（每个分析内部会自动保存自己的 CSV）
    endurance_results = vary_endurance()
    weight_results = vary_weight()
    interval_results = vary_bus_interval()
    delay_results = vary_arrival_delay_rate()
    capacity_results = vary_bus_capacity()

    # 生成汇总总表（读取已保存的 CSV 文件合并）
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    summary_list = []

    files = [
        ("endurance_sensitivity.csv", "无人机续航里程"),
        ("weight_sensitivity.csv", "无人机最大载重"),
        ("bus_interval_sensitivity.csv", "公交车发车间隔"),
        ("delay_rate_sensitivity.csv", "公交车到站延误率"),
        ("bus_capacity_sensitivity.csv", "公交车载重限制")
    ]

    for filename, sens_type in files:
        filepath = os.path.join(output_dir, filename)
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            df.insert(0, "敏感性类型", sens_type)
            summary_list.append(df)
        else:
            print(f"⚠️ 未找到 {filename}，跳过汇总")

    if summary_list:
        summary_df = pd.concat(summary_list, ignore_index=True)
        summary_df.to_csv(os.path.join(output_dir, "sensitivity_summary.csv"), index=False, encoding='utf-8-sig')
        print("✅ 汇总总表已保存至 sensitivity_summary.csv")
    else:
        print("⚠️ 未生成任何汇总数据")

    print("\n实验四完成，各敏感性分析结果已分别保存至 outputs/")


if __name__ == "__main__":
    main()