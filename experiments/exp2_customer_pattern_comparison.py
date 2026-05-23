# experiments/exp2_customer_pattern_comparison.py
import sys
import os
import random

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_bus_model, load_bus_schedule, load_customer_dataset, generate_customers_with_pattern
from src.core.config import DRONE_CONFIG, COST_CONFIG, BUS_CONFIG
from src.simulation.simulator import Simulator
from experiment_config import FIXED_PARAMS, MODE_COMPARE_EXP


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


def generate_static_route_map(df_bus, df_cust, result, pattern, output_dir, optimal_dir=None):
    """生成静态无人机路径图（复用实验一的样式）"""
    import matplotlib.pyplot as plt
    import pandas as pd
    import os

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
        optimal_dir = "改进-1"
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

    fig, ax = plt.subplots(figsize=(12, 8))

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

    ax.plot(df_bus['lon'], df_bus['lat'], color='#1f4e79', linewidth=2.5, label='公交路线', zorder=1)
    ax.scatter(df_bus['lon'], df_bus['lat'], color='#1f4e79', s=80, marker='s', label='公交站点', zorder=3)
    if customer_lons:
        ax.scatter(customer_lons, customer_lats, color='#CCCCCC', s=50, marker='o', label='顾客点', zorder=5)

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
            path_lon.append(lon)
            path_lat.append(lat)
        for cid in cust_list:
            if cid in customer_coords_map:
                lon, lat = customer_coords_map[cid]
                path_lon.append(lon)
                path_lat.append(lat)
        if last_station in bus_stations_coords:
            lon, lat = bus_stations_coords[last_station]
            path_lon.append(lon)
            path_lat.append(lat)
        if len(path_lon) >= 2:
            color = drone_colors[i % len(drone_colors)]
            if not drone_legend_added:
                ax.plot([], [], color='black', linestyle='--', linewidth=1.5, label='无人机路径')
                drone_legend_added = True
            ax.plot(path_lon, path_lat, color=color, linestyle='--', linewidth=1.5, zorder=2)

    takeoff_stations = df_flights['起降站点'].unique()
    for idx, station in enumerate(takeoff_stations):
        if station in bus_stations_coords:
            lon, lat = bus_stations_coords[station]
            ax.scatter(lon, lat, color='#C73E1D', s=150, marker='s',
                       label='聚类中心' if idx == 0 else "", zorder=3)

    first_lon, first_lat = df_bus['lon'].iloc[0], df_bus['lat'].iloc[0]
    logistics_lat = first_lat + 0.002
    ax.scatter(first_lon, logistics_lat, color='#1E90FF', s=120, marker='^',
               label='物流分拨中心', zorder=3)

    apply_axis_style(ax)
    ax.set_xlabel('经度', fontsize=16)
    ax.set_ylabel('纬度', fontsize=16)
    ax.set_title(f'无人机配送路径图 - {pattern}分布', fontsize=18)
    ax.tick_params(axis='both', which='major', labelsize=15)
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)

    if customer_lons:
        ax.set_xlim(min(customer_lons) - 0.01, max(customer_lons) + 0.005)
        ax.set_ylim(min(customer_lats) - 0.005, max(customer_lats) + 0.005)

    ax.legend(frameon=False, loc='upper left', fontsize=15)

    output_path = os.path.join(output_dir, f'static_route_map_改进_{pattern}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 无人机路径图已生成: {output_path}")


def run_experiment_for_pattern(df_bus, df_cust, bus_schedule, pattern, output_dir):
    print(f"\n运行改进遗传算法 - 分布模式: {pattern}")
    simulator = Simulator(f"exp2_size_60_{pattern}", df_bus, df_cust, bus_schedule,
                          DRONE_CONFIG, COST_CONFIG, BUS_CONFIG)
    result = simulator.run(runs=FIXED_PARAMS["runs"],
                           export_best_solution_path=output_dir,
                           enable_clustering_analysis=True,      # 保留聚类分析图
                           export_run_convergence=False)

    # 导出路径图（使用最优解所在文件夹，即根目录）
    generate_static_route_map(df_bus, df_cust, result, pattern, output_dir, optimal_dir=".")

    # 计算碳排放和平均送达时间的五次运行平均值
    all_total_emissions = []      # 总碳排放（无人机+公交车）
    all_drone_emissions = []      # 无人机碳排放
    all_bus_emissions = []        # 公交车碳排放
    all_avg_delivery_times = []   # 平均送达时间

    for i in range(FIXED_PARAMS["runs"]):
        run_dir = os.path.join(output_dir, f"算法-{i+1}")
        # 无人机碳排放
        flights_csv = os.path.join(run_dir, "flights_info.csv")
        drone_em = 0.0
        if os.path.exists(flights_csv):
            df_flight = pd.read_csv(flights_csv)
            if "碳排放量(kg)" in df_flight.columns:
                drone_em = df_flight["碳排放量(kg)"].sum()
        # 公交车碳排放
        bus_csv = os.path.join(run_dir, "bus_operation_details.csv")
        bus_em = 0.0
        if os.path.exists(bus_csv):
            df_bus_op = pd.read_csv(bus_csv)
            if "碳排放量(kg)" in df_bus_op.columns:
                bus_em = df_bus_op["碳排放量(kg)"].sum()
        total_em = drone_em + bus_em
        all_drone_emissions.append(drone_em)
        all_bus_emissions.append(bus_em)
        all_total_emissions.append(total_em)

        # 平均送达时间
        cust_csv = os.path.join(run_dir, "customer_allocation.csv")
        avg_time = 0.0
        if os.path.exists(cust_csv):
            df_cust_alloc = pd.read_csv(cust_csv)
            if "送达时间(分钟)" in df_cust_alloc.columns:
                avg_time = df_cust_alloc["送达时间(分钟)"].mean()
        all_avg_delivery_times.append(avg_time)

    avg_total_emission = np.mean(all_total_emissions) if all_total_emissions else 0
    avg_drone_emission = np.mean(all_drone_emissions) if all_drone_emissions else 0
    avg_bus_emission = np.mean(all_bus_emissions) if all_bus_emissions else 0
    avg_delivery_time = np.mean(all_avg_delivery_times) if all_avg_delivery_times else 0

    # 将碳排放和送达时间附加到 result 中，以便主函数使用
    result['avg_total_emission'] = avg_total_emission
    result['avg_drone_emission'] = avg_drone_emission
    result['avg_bus_emission'] = avg_bus_emission
    result['avg_delivery_time'] = avg_delivery_time

    return result


def main():
    print("开始实验二：客户点模式对比实验")
    df_bus = load_bus_model()
    bus_schedule = load_bus_schedule()

    patterns = MODE_COMPARE_EXP["distributions"]
    size = MODE_COMPARE_EXP["num_customers"]  # 通常为60
    results = []

    for pattern in patterns:
        print(f"\n{'=' * 70}")
        print(f"客户分布模式：{pattern}")
        print(f"{'=' * 70}")

        check_and_generate_customer_dataset(size, pattern)
        df_cust = load_customer_dataset(size=size, pattern=pattern)

        output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs',
                                  'exp2_customer_pattern_comparison', f'exp2_size_{size}_{pattern}')
        os.makedirs(output_dir, exist_ok=True)

        result = run_experiment_for_pattern(df_bus, df_cust, bus_schedule, pattern, output_dir)

        # 记录汇总数据（使用平均值）
        results.append({
            "分布模式": pattern,
            "平均成本(元)": result['mean_cost'],
            "成本标准差": result['std_cost'],
            "无人机数量": result['drone_count'],
            "平均飞行成本(元)": result['avg_details'].get('flight_cost', 0),
            "平均悬停成本(元)": result['avg_details'].get('hover_cost', 0),
            "平均折旧成本(元)": result['avg_details'].get('depreciation_cost', 0),
            "平均人工成本(元)": result['avg_details'].get('labor_cost', 0),
            "平均碳排放量(kg)": result['avg_total_emission'],
            "平均无人机碳排放量(kg)": result['avg_drone_emission'],
            "平均公交车碳排放量(kg)": result['avg_bus_emission'],
            "平均送达时间(分钟)": result['avg_delivery_time']
        })

        print(f"✅ 模式 {pattern} 完成")
        print(f"   平均成本: {result['mean_cost']:.2f} ± {result['std_cost']:.2f} 元")
        print(f"   无人机数量: {result['drone_count']}")
        print(f"   平均碳排放: {result['avg_total_emission']:.3f} kg (无人机: {result['avg_drone_emission']:.3f}, 公交车: {result['avg_bus_emission']:.3f})")
        print(f"   平均送达时间: {result['avg_delivery_time']:.2f} 分钟")

    # 保存汇总CSV（中文列名）
    results_df = pd.DataFrame(results)
    column_order = [
        "分布模式", "平均成本(元)", "成本标准差", "无人机数量",
        "平均飞行成本(元)", "平均悬停成本(元)", "平均折旧成本(元)", "平均人工成本(元)",
        "平均碳排放量(kg)", "平均无人机碳排放量(kg)", "平均公交车碳排放量(kg)", "平均送达时间(分钟)"
    ]
    results_df = results_df[column_order]
    results_csv_path = os.path.join(os.path.dirname(__file__), '..', 'outputs',
                                    'exp2_customer_pattern_comparison', 'customer_pattern_comparison.csv')
    results_df.to_csv(results_csv_path, index=False, encoding='utf-8-sig')
    print(f"\n实验结果汇总已保存至: {results_csv_path}")

    # 控制台打印汇总表
    print("\n" + "=" * 140)
    print("实验二汇总表（客户点模式对比）")
    print("=" * 140)
    print(f"{'分布模式':<16}{'无人机数量':<12}{'平均成本(元)':<16}{'成本标准差':<16}{'飞行成本(元)':<16}{'悬停成本(元)':<16}{'折旧成本(元)':<16}{'人工成本(元)':<16}{'总碳排放(kg)':<16}{'无人机碳(kg)':<14}{'公交车碳(kg)':<14}{'送达时间(min)':<16}")
    print("=" * 140)
    for _, row in results_df.iterrows():
        print(f"{row['分布模式']:<16}{row['无人机数量']:<12}{row['平均成本(元)']:<16.2f}{row['成本标准差']:<16.2f}{row['平均飞行成本(元)']:<16.2f}{row['平均悬停成本(元)']:<16.2f}{row['平均折旧成本(元)']:<16.2f}{row['平均人工成本(元)']:<16.2f}{row['平均碳排放量(kg)']:<16.3f}{row['平均无人机碳排放量(kg)']:<14.3f}{row['平均公交车碳排放量(kg)']:<14.3f}{row['平均送达时间(分钟)']:<16.2f}")
    print("=" * 140)
    print("\n✅ 实验二全部完成")


if __name__ == "__main__":
    main()