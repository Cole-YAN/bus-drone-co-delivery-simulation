# experiments/exp1_algorithm_validation.py - 最终版（综合所有修改）
import sys
import os
import random

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ==================== 设置全局随机种子 ====================
import numpy as np
np.random.seed(42)
random.seed(42)

import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_bus_model, load_bus_schedule, load_customer_dataset, generate_customers_with_pattern
from src.core.config import DRONE_CONFIG, COST_CONFIG, BUS_CONFIG, ALGO_CONFIG
from src.simulation.simulator import Simulator, export_solution_from_events, export_cost_breakdown
from src.algorithm.traditional_ga import TraditionalGA
from experiment_config import FIXED_PARAMS, BASIC_EXP


# ==================== 辅助函数 ====================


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


def _export_convergence_data_for_traditional(history, output_dir, run_number):
    """导出传统遗传算法的收敛数据"""
    if isinstance(history, (int, float, np.number)) or len(history) == 0:
        print(f"⚠️ 传统算法运行{run_number}的收敛数据无效，跳过")
        return
    convergence_data = []
    for gen, cost_value in enumerate(history):
        if isinstance(cost_value, (tuple, list)) and len(cost_value) >= 2:
            best_cost, avg_cost = cost_value[0], cost_value[1]
        else:
            best_cost = cost_value
            avg_cost = cost_value
        convergence_data.append({'迭代次数': gen+1, '最优成本': best_cost, '平均成本': avg_cost})
    df_convergence = pd.DataFrame(convergence_data)
    csv_path = os.path.join(output_dir, f'convergence_data_run_{run_number}.csv')
    df_convergence.to_csv(csv_path, index=False, encoding='utf-8-sig')
    plt.figure(figsize=(10,6))
    plt.plot(df_convergence['迭代次数'], df_convergence['最优成本'], 'b-', linewidth=2, label='最优成本')
    if '平均成本' in df_convergence.columns and not df_convergence['最优成本'].equals(df_convergence['平均成本']):
        plt.plot(df_convergence['迭代次数'], df_convergence['平均成本'], 'r--', linewidth=2, label='平均成本')
    plt.xlabel('迭代次数', fontsize=12)
    plt.ylabel('成本 (元)', fontsize=12)
    plt.title(f'传统遗传算法收敛曲线 - 运行{run_number}', fontsize=14)
    plt.legend(frameon=False)
    plt.grid(False)
    plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
    plt.rcParams['font.family'] = ['SimSun', 'Times New Roman']
    img_path = os.path.join(output_dir, f'convergence_run_{run_number}.png')
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 传统算法运行{run_number}的收敛数据已导出: {csv_path}")


# ==================== 运行模型函数 ====================

def run_cooperative_model_with_simulator(df_bus, df_cust, bus_schedule, scenario_name, export_path):
    """改进遗传算法（使用Simulator）"""
    print(f"\n运行改进遗传算法 - {scenario_name}")
    simulator = Simulator(scenario_name, df_bus, df_cust, bus_schedule, DRONE_CONFIG, COST_CONFIG, BUS_CONFIG)
    result = simulator.run(runs=FIXED_PARAMS["runs"],
                           export_best_solution_path=export_path,
                           enable_clustering_analysis=True)
    result['details'] = result.get('best_details', {})
    print(f"✅ 改进算法运行完成 - {scenario_name}")
    print(f"平均成本: {result['mean_cost']:.2f} ± {result['std_cost']:.2f}元")
    print(f"无人机数量: {result['drone_count']}")
    if 'best_details' in result:
        d = result['best_details']
        print(f"成本明细(最优解): 飞行={d.get('flight_cost',0):.2f} 悬停={d.get('hover_cost',0):.2f} 折旧={d.get('depreciation_cost',0):.2f} 人工={d.get('labor_cost',0):.2f}")
    return result


def run_traditional_ga_with_simulator(df_bus, df_cust, bus_schedule, scenario_name, export_path):
    """传统遗传算法"""
    print(f"\n运行传统遗传算法 - {scenario_name}")
    from src.core.model import Model
    model = Model(df_bus, df_cust, DRONE_CONFIG, COST_CONFIG, BUS_CONFIG, bus_schedule)
    model.scenario_name = scenario_name + "_traditional"

    all_costs, all_details, all_solutions, all_histories = [], [], [], []
    for i in range(FIXED_PARAMS["runs"]):
        traditional_ga = TraditionalGA(model, ALGO_CONFIG)
        best_sol, history = traditional_ga.run()
        total_cost, details = model.evaluate_solution(best_sol)
        all_costs.append(total_cost)
        all_details.append(details)
        all_solutions.append(best_sol)
        all_histories.append(history)

    mean_cost = np.mean(all_costs)
    std_cost = np.std(all_costs)
    avg_details = {}
    for k in all_details[0].keys():
        if isinstance(all_details[0][k], (int, float, np.number)):
            avg_details[k] = np.mean([d[k] for d in all_details])

    best_idx = np.argmin(all_costs)
    best_sol = all_solutions[best_idx]
    best_details = all_details[best_idx]

    result = {
        "name": scenario_name,
        "mean_cost": mean_cost,
        "best_cost": all_costs[best_idx],
        "std_cost": std_cost,
        "details": avg_details,
        "drone_count": len(best_sol),
        "best_solution": best_sol,
        "histories": all_histories,
        "all_costs": all_costs,
        "all_details": all_details
    }

    # 导出最优解到 "传统GA" 文件夹，使用 best_details
    if export_path is not None:
        traditional_export_path = os.path.join(export_path, "传统GA")
        os.makedirs(traditional_export_path, exist_ok=True)
        export_solution_from_events(model, best_sol, best_details, scenario_name, traditional_export_path, enable_validation=False)

        # 导出每次运行的详细结果和成本明细
        for i, (sol, details) in enumerate(zip(all_solutions, all_details)):
            run_dir = os.path.join(export_path, f"传统-{i+1}")
            os.makedirs(run_dir, exist_ok=True)
            export_solution_from_events(model, sol, details, f"{scenario_name}_运行{i+1}", run_dir)
            export_cost_breakdown(details, run_dir, i+1)
            if i < len(all_histories):
                _export_convergence_data_for_traditional(all_histories[i], run_dir, i+1)
        print(f"✅ 传统算法五次运行详细结果已导出至 {export_path}")

    print(f"✅ 传统算法运行完成 - {scenario_name}")
    print(f"平均成本: {result['mean_cost']:.2f} ± {result['std_cost']:.2f}元")
    print(f"最优成本: {result['best_cost']:.2f}元")
    print(f"无人机数量: {result['drone_count']}")
    if 'details' in result:
        d = result['details']
        print(f"成本明细(平均值): 飞行={d.get('flight_cost',0):.2f} 悬停={d.get('hover_cost',0):.2f} 折旧={d.get('depreciation_cost',0):.2f} 人工={d.get('labor_cost',0):.2f}")
    return result


# ==================== 收敛曲线绘图 ====================

def generate_convergence_plots(histories_improved, histories_traditional, size, export_dir):
    from matplotlib.ticker import MaxNLocator
    from src.utils.chart_style import (
        setup_academic_style, apply_line_style, create_figure,
        set_title, set_labels, set_legend, save_figure, plot_line, COLOR_SCHEME
    )
    setup_academic_style()

    # 改进GA收敛图
    if histories_improved:
        fig, ax = create_figure(figsize=(10,6))
        best_run_idx = np.argmin([min(h) if h else float('inf') for h in histories_improved])
        best_history = histories_improved[best_run_idx]
        iterations = range(1, len(best_history)+1)
        plot_line(iterations, best_history, color=COLOR_SCHEME['blue'],
                  label='改进遗传算法（GA-VNS-SA）', linewidth=2.2, ax=ax)
        min_c, max_c = min(best_history), max(best_history)
        margin = max((max_c-min_c)*0.1, 0.5)
        ax.set_ylim(min_c-margin, max_c+margin)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=False))
        apply_line_style(ax)
        set_labels('迭代次数', '最优成本 (元)', ax)
        set_title(f'改进遗传算法收敛曲线（客户规模：{size}）', ax)
        set_legend(ax, loc='upper right', frameon=False)
        save_figure(fig, os.path.join(export_dir, f'convergence_{size}.png'))
        pd.DataFrame({'iteration': iterations, 'best_cost_improved': best_history}).to_csv(
            os.path.join(export_dir, f'convergence_data_improved_{size}.csv'), index=False, encoding='utf-8-sig')
        print(f"改进遗传算法收敛曲线已生成（客户规模：{size}）")

    # 传统GA收敛图
    if histories_traditional:
        fig, ax = create_figure(figsize=(10,6))
        best_run_idx = np.argmin([min(h) if h else float('inf') for h in histories_traditional])
        best_history = histories_traditional[best_run_idx]
        iterations = range(1, len(best_history)+1)
        plot_line(iterations, best_history, color=COLOR_SCHEME['red'],
                  label='传统遗传算法', linewidth=2.2, ax=ax)
        min_c, max_c = min(best_history), max(best_history)
        margin = max((max_c-min_c)*0.1, 0.5)
        ax.set_ylim(min_c-margin, max_c+margin)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=False))
        apply_line_style(ax)
        set_labels('迭代次数', '最优成本 (元)', ax)
        set_title(f'传统遗传算法收敛曲线（客户规模：{size}）', ax)
        set_legend(ax, loc='upper right', frameon=False)
        save_figure(fig, os.path.join(export_dir, f'traditional_ga_convergence_{size}.png'))
        pd.DataFrame({'iteration': iterations, 'best_cost_traditional': best_history}).to_csv(
            os.path.join(export_dir, f'convergence_data_traditional_{size}.csv'), index=False, encoding='utf-8-sig')
        print(f"传统遗传算法收敛曲线已生成（客户规模：{size}）")

    # 对比图
    if histories_improved and histories_traditional:
        fig, ax = create_figure(figsize=(10,6))
        best_imp = histories_improved[np.argmin([min(h) for h in histories_improved])]
        best_trad = histories_traditional[np.argmin([min(h) for h in histories_traditional])]
        plot_line(range(1,len(best_imp)+1), best_imp, color=COLOR_SCHEME['blue'],
                  label='改进遗传算法（GA-VNS-SA）', linewidth=2.2, ax=ax)
        plot_line(range(1,len(best_trad)+1), best_trad, color=COLOR_SCHEME['red'],
                  label='传统遗传算法', linewidth=2.2, ax=ax)
        all_vals = best_imp + best_trad
        min_c, max_c = min(all_vals), max(all_vals)
        margin = max((max_c-min_c)*0.1, 0.5)
        ax.set_ylim(min_c-margin, max_c+margin)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=False))
        apply_line_style(ax)
        set_labels('迭代次数', '最优成本 (元)', ax)
        set_title(f'算法迭代对比示意图（客户规模：{size}）', ax)
        set_legend(ax, loc='upper right', frameon=False)
        save_figure(fig, os.path.join(export_dir, f'algorithm_comparison_{size}.png'))
        max_len = max(len(best_imp), len(best_trad))
        comp_df = pd.DataFrame({'iteration': range(1, max_len+1)})
        comp_df['best_cost_improved'] = best_imp + [np.nan]*(max_len-len(best_imp))
        comp_df['best_cost_traditional'] = best_trad + [np.nan]*(max_len-len(best_trad))
        comp_df.to_csv(os.path.join(export_dir, f'algorithm_comparison_data_{size}.csv'), index=False, encoding='utf-8-sig')
        print(f"算法迭代对比示意图已生成（客户规模：{size}）")


# ==================== 静态路径图 ====================

def generate_static_route_map(df_bus, df_cust, result, size, output_dir, algorithm_type, optimal_dir=None):
    import matplotlib.pyplot as plt
    import pandas as pd
    import os

    # 样式设置
    plt.rcParams['font.family'] = ['SimSun', 'Times New Roman', 'serif']
    plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
    plt.rcParams['axes.unicode_minus'] = False
    import matplotlib.font_manager as fm
    try:
        if hasattr(fm, '_rebuild'):
            fm._rebuild()
        elif hasattr(fm, 'fontManager'):
            fm.fontManager._rebuild()
    except:
        pass

    def apply_axis_style(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color('#666666')
        ax.spines["bottom"].set_color('#666666')
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)

    drone_colors = ['#FF8181', '#D081FF', '#8196FF', '#81CCFF',
                    '#6DEC82', '#CEEC6D', '#ECB16D', '#EC73D0', '#ACDE47']

    if optimal_dir is None:
        optimal_dir = f"{algorithm_type}-1"
    root = os.path.join(output_dir, optimal_dir)

    flights_file = os.path.join(root, 'flights_info.csv')
    if not os.path.exists(flights_file):
        print(f"⚠️ 未找到航班信息文件: {flights_file}，跳过路径图生成")
        return
    df_flights = pd.read_csv(flights_file)

    customer_file = os.path.join(root, 'customer_allocation.csv')
    if not os.path.exists(customer_file):
        print(f"⚠️ 未找到客户分配文件: {customer_file}，跳过路径图生成")
        return
    df_customers = pd.read_csv(customer_file)

    fig, ax = plt.subplots(figsize=(12,8))

    bus_stations_coords = {row['name']: (row['lon'], row['lat']) for _, row in df_bus.iterrows()}
    customer_coords_map = {}
    customer_lons, customer_lats = [], []
    for _, row in df_customers.iterrows():
        cid = str(row['客户订单编号']).replace('.0', '')
        coord_str = row['客户订单坐标'].strip('()')
        try:
            lon, lat = map(float, coord_str.split(','))
            customer_coords_map[cid] = (lon, lat)
            customer_lons.append(lon)
            customer_lats.append(lat)
        except:
            continue

    # 1. 公交路线
    ax.plot(df_bus['lon'], df_bus['lat'], color='#1f4e79', linewidth=2.5, label='公交路线', zorder=1)
    # 2. 公交站点
    ax.scatter(df_bus['lon'], df_bus['lat'], color='#1f4e79', s=80, marker='s', label='公交站点', zorder=3)
    # 3. 顾客点
    if customer_lons:
        ax.scatter(customer_lons, customer_lats, color='#CCCCCC', s=50, marker='o', label='顾客点', zorder=5)

    # 4. 无人机路径
    drone_legend_added = False
    for i, row in df_flights.iterrows():
        takeoff_station = row['起降站点']
        delivery_customers = row['配送客户点']
        last_station = row.get('最后客户点最近公交站', '')
        if isinstance(delivery_customers, str):
            cust_list = [c.strip().replace('.0', '') for c in delivery_customers.split(',') if c.strip()]
        else:
            cust_list = []
        path_lon, path_lat = [], []
        if takeoff_station in bus_stations_coords:
            lon, lat = bus_stations_coords[takeoff_station]
            path_lon.append(lon); path_lat.append(lat)
        for cid in cust_list:
            if cid in customer_coords_map:
                lon, lat = customer_coords_map[cid]
                path_lon.append(lon); path_lat.append(lat)
        if last_station in bus_stations_coords:
            lon, lat = bus_stations_coords[last_station]
            path_lon.append(lon); path_lat.append(lat)
        if len(path_lon) >= 2:
            color = drone_colors[i % len(drone_colors)]
            if not drone_legend_added:
                ax.plot([], [], color='black', linestyle='--', linewidth=1.5, label='无人机路径')
                drone_legend_added = True
            ax.plot(path_lon, path_lat, color=color, linestyle='--', linewidth=1.5, zorder=2)

    # 5. 聚类中心（起降站点）
    takeoff_stations = df_flights['起降站点'].unique()
    for idx, station in enumerate(takeoff_stations):
        if station in bus_stations_coords:
            lon, lat = bus_stations_coords[station]
            ax.scatter(lon, lat, color='#C73E1D', s=150, marker='s',
                       label='聚类中心' if idx == 0 else "", zorder=3)

    # 6. 物流分拨中心
    first_lon, first_lat = df_bus['lon'].iloc[0], df_bus['lat'].iloc[0]
    logistics_lat = first_lat + 0.002
    ax.scatter(first_lon, logistics_lat, color='#1E90FF', s=120, marker='^',
               label='物流分拨中心', zorder=3)

    apply_axis_style(ax)
    ax.set_xlabel('经度', fontsize=16)
    ax.set_ylabel('纬度', fontsize=16)
    ax.set_title(f'无人机配送路径图 - {size}客户点 ({algorithm_type}算法)', fontsize=18)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)

    if customer_lons:
        ax.set_xlim(min(customer_lons)-0.01, max(customer_lons)+0.005)
        ax.set_ylim(min(customer_lats)-0.005, max(customer_lats)+0.005)

    ax.legend(frameon=False, loc='upper left', fontsize=15)

    output_path = os.path.join(output_dir, f'static_route_map_{algorithm_type}_{size}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 无人机路径图已生成: {output_path}")


# ==================== 基础实验（四个算例算法对比） ====================

def basic_experiment():
    print("开始基础实验：不同客户规模下的算法对比")
    df_bus = load_bus_model()
    bus_schedule = load_bus_schedule()
    is_quick_test = (FIXED_PARAMS["runs"] == 1)
    customer_sizes = [30] if is_quick_test else BASIC_EXP["customer_sizes"]

    results = []
    for size in customer_sizes:
        print(f"\n{'='*70}\n客户规模：{size}\n{'='*70}")
        pattern = BASIC_EXP["customer_distribution"]
        check_and_generate_customer_dataset(size, pattern)
        df_cust = load_customer_dataset(size=size, pattern=pattern)

        output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs',
                                  'exp1_algorithm_validation', f'exp1_size_{size}_random')
        os.makedirs(output_dir, exist_ok=True)

        # 改进遗传算法
        result_improved = run_cooperative_model_with_simulator(
            df_bus, df_cust, bus_schedule, f"exp1_size_{size}_random_improved", output_dir)
        # 传统遗传算法
        result_traditional = run_traditional_ga_with_simulator(
            df_bus, df_cust, bus_schedule, f"exp1_size_{size}_random_traditional", output_dir)

        # 生成收敛曲线图
        if 'histories' in result_improved and 'histories' in result_traditional:
            generate_convergence_plots(result_improved['histories'], result_traditional['histories'], size, output_dir)

        # 改进幅度（基于平均成本）
        dap_mean = ((result_traditional['mean_cost'] - result_improved['mean_cost']) /
                    result_traditional['mean_cost']) * 100 if result_traditional['mean_cost'] > 0 else 0
        print(f"\n算法改进幅度（平均成本）：{dap_mean:.2f}%")

        # 保存汇总数据
        results.append({
            "size": size,
            "improved_mean": result_improved['mean_cost'],
            "improved_best": result_improved['best_cost'],
            "improved_std": result_improved['std_cost'],
            "improved_drone_count": result_improved['drone_count'],
            "improved_flight_cost": result_improved['avg_details'].get('flight_cost', 0),
            "improved_hover_cost": result_improved['avg_details'].get('hover_cost', 0),
            "improved_depreciation_cost": result_improved['avg_details'].get('depreciation_cost', 0),
            "improved_labor_cost": result_improved['avg_details'].get('labor_cost', 0),
            "traditional_mean": result_traditional['mean_cost'],
            "traditional_best": result_traditional['best_cost'],
            "traditional_std": result_traditional['std_cost'],
            "traditional_drone_count": result_traditional['drone_count'],
            "traditional_flight_cost": result_traditional['details'].get('flight_cost', 0),
            "traditional_hover_cost": result_traditional['details'].get('hover_cost', 0),
            "traditional_depreciation_cost": result_traditional['details'].get('depreciation_cost', 0),
            "traditional_labor_cost": result_traditional['details'].get('labor_cost', 0),
            "DAP": dap_mean
        })

        # 打印对比表格
        print(f"\n仿真结果统计表（客户规模：{size}）：")
        print("=" * 120)
        print(f"{'算法类型':<20}{'无人机数量':<12}{'最优解 (元)':<14}{'平均解 (元)':<14}{'飞行成本 (元)':<16}{'悬停成本 (元)':<16}{'机身成本 (元)':<16}")
        print("=" * 120)
        print(f"{'改进遗传算法':<20}{result_improved['drone_count']:<12}{result_improved['best_cost']:<14.2f}{result_improved['mean_cost']:<14.2f}{result_improved['details'].get('flight_cost',0):<16.2f}{result_improved['details'].get('hover_cost',0):<16.2f}{result_improved['details'].get('depreciation_cost',0):<16.2f}")
        print(f"{'传统遗传算法':<20}{result_traditional['drone_count']:<12}{result_traditional['best_cost']:<14.2f}{result_traditional['mean_cost']:<14.2f}{result_traditional['details'].get('flight_cost',0):<16.2f}{result_traditional['details'].get('hover_cost',0):<16.2f}{result_traditional['details'].get('depreciation_cost',0):<16.2f}")
        print("=" * 120)
        print(f"算法改进幅度（平均成本）: {dap_mean:.2f}%")
        print("=" * 120)

        # 生成无人机路径图（改进算法从根目录读取，传统算法从“传统GA”读取）
        generate_static_route_map(df_bus, df_cust, result_improved, size, output_dir, "改进", optimal_dir=".")
        generate_static_route_map(df_bus, df_cust, result_traditional, size, output_dir, "传统", optimal_dir="传统GA")

    # 保存汇总CSV（中文列名，并注明“平均”）
    results_df = pd.DataFrame(results)
    column_mapping = {
        "size": "客户规模",
        "improved_mean": "改进GA平均成本(元)",
        "improved_best": "改进GA最优成本(元)",
        "improved_std": "改进GA成本标准差",
        "improved_drone_count": "改进GA无人机数量",
        "improved_flight_cost": "改进GA平均飞行成本(元)",
        "improved_hover_cost": "改进GA平均悬停成本(元)",
        "improved_depreciation_cost": "改进GA平均折旧成本(元)",
        "improved_labor_cost": "改进GA平均人工成本(元)",
        "traditional_mean": "传统GA平均成本(元)",
        "traditional_best": "传统GA最优成本(元)",
        "traditional_std": "传统GA成本标准差",
        "traditional_drone_count": "传统GA无人机数量",
        "traditional_flight_cost": "传统GA平均飞行成本(元)",
        "traditional_hover_cost": "传统GA平均悬停成本(元)",
        "traditional_depreciation_cost": "传统GA平均折旧成本(元)",
        "traditional_labor_cost": "传统GA平均人工成本(元)",
        "DAP": "改进幅度(%)"
    }
    results_df.rename(columns=column_mapping, inplace=True)
    results_csv_path = os.path.join(os.path.dirname(__file__), '..', 'outputs',
                                    'exp1_algorithm_validation', 'algorithm_comparison.csv')
    results_df.to_csv(results_csv_path, index=False, encoding='utf-8-sig')
    print(f"\n实验结果已保存至: {results_csv_path}")
    return results


# ==================== 主函数 ====================

def main():
    print("开始实验一：算法验证实验")
    basic_results = basic_experiment()

    # 最终汇总打印（控制台）
    print("\n" + "=" * 120)
    print("实验一最终汇总表")
    print("=" * 120)
    print(f"{'客户规模':<12}{'算法类型':<20}{'无人机数量':<12}{'最优解 (元)':<14}{'平均解 (元)':<14}{'飞行成本 (元)':<16}{'悬停成本 (元)':<16}{'机身成本 (元)':<16}{'改进幅度 (%)':<14}")
    print("=" * 120)
    for result in basic_results:
        size = result['size']
        print(f"{size:<12}{'改进遗传算法':<20}{result['improved_drone_count']:<12}{result['improved_best']:<14.2f}{result['improved_mean']:<14.2f}{result['improved_flight_cost']:<16.2f}{result['improved_hover_cost']:<16.2f}{result['improved_depreciation_cost']:<16.2f}{result['DAP']:<14.2f}")
        print(f"{size:<12}{'传统遗传算法':<20}{result['traditional_drone_count']:<12}{result['traditional_best']:<14.2f}{result['traditional_mean']:<14.2f}{result['traditional_flight_cost']:<16.2f}{result['traditional_hover_cost']:<16.2f}{result['traditional_depreciation_cost']:<16.2f}{'-':<14}")
        print(f"{'':<12}{'':<20}{'':<12}{'':<14}{'':<14}{'':<16}{'':<16}{'':<16}{'':<14}")
    print("=" * 120)

    print("\n✅ 实验一全部完成")


if __name__ == "__main__":
    main()