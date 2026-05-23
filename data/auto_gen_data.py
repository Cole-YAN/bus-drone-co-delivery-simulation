# data/auto_gen_data.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.data_loader import load_customers, load_bus_schedule

if __name__ == "__main__":
    print("开始自动生成处理后数据...")
    from src.data_loader import generate_customers_with_pattern
    df_cust = generate_customers_with_pattern(
        pattern="random", num=30, seed=42
    )
    print(f"客户点已生成，共{len(df_cust)}个")
    # 保存客户点供后续使用
    cust_path = os.path.join(os.path.dirname(__file__), "processed", "客户点_30.xlsx")
    os.makedirs(os.path.dirname(cust_path), exist_ok=True)
    df_cust.to_excel(cust_path, index=False)
    print(f"客户点已保存至 {cust_path}")
    schedule = load_bus_schedule()
    print(f"公交时刻表已生成/加载，共{len(schedule)}趟车")
    print("✅ 数据生成完成")

# ==================== 公交线路与末端站点加载 ====================
import pandas as pd
import numpy as np

# 获取Excel路径：复用原有DATA_CONFIG（若不存在则使用相对路径）
try:
    from src.core.config import DATA_CONFIG
    _EXCEL_PATH = DATA_CONFIG["bus_file"]
except ImportError:
    _EXCEL_PATH = os.path.join(os.path.dirname(__file__), "raw", "成都10路公交.xlsx")


_EXCEL_COLUMNS = ["站点顺序", "站点名称", "经度（GCJ02）", "纬度（GCJ02）", "下一站实际距离（km）"]

def load_full_bus_line():
    """加载完整公交线路数据（用于可视化、全线路说明）"""
    try:
        df = pd.read_excel(_EXCEL_PATH, usecols=_EXCEL_COLUMNS)
        df = df.dropna(subset=["站点顺序"]).sort_values("站点顺序").reset_index(drop=True)
        return {
            "station_ids": df["站点顺序"].tolist(),
            "station_names": df["站点名称"].tolist(),
            "coords": list(zip(df["经度（GCJ02）"], df["纬度（GCJ02）"])),
            "distance_between": df["下一站实际距离（km）"].tolist(),
            "total_distance": df["下一站实际距离（km）"].sum()
        }
    except Exception as e:
        raise Exception(f"完整公交线路加载失败：{str(e)}")

def load_last8_delivery_stations():
    """加载最后8个末端配送站点数据（核心模型/实验使用）"""
    try:
        df = pd.read_excel(_EXCEL_PATH, usecols=_EXCEL_COLUMNS)
        df = df.dropna(subset=["站点顺序"]).sort_values("站点顺序").reset_index(drop=True)
        # 取最后8个末端站点
        df_last8 = df.tail(8).reset_index(drop=True)

        # 数据类型强制转换，避免非数值报错
        df_last8["经度（GCJ02）"] = pd.to_numeric(df_last8["经度（GCJ02）"], errors="coerce")
        df_last8["纬度（GCJ02）"] = pd.to_numeric(df_last8["纬度（GCJ02）"], errors="coerce")
        df_last8["下一站实际距离（km）"] = pd.to_numeric(df_last8["下一站实际距离（km）"], errors="coerce")

        # 填充终点站的缺失值（终点站无下一站距离，设为0）
        df_last8["下一站实际距离（km）"] = df_last8["下一站实际距离（km）"].fillna(0.0)
        # 若经纬度有缺失，用前一个站点的经纬度填充（兜底）
        df_last8["经度（GCJ02）"] = df_last8["经度（GCJ02）"].ffill()
        df_last8["纬度（GCJ02）"] = df_last8["纬度（GCJ02）"].ffill()

        if df_last8.isnull().any().any():
            raise ValueError("最后8个站点数据仍存在缺失值，请手动检查Excel！")

        return {
            "station_ids": df_last8["站点顺序"].tolist(),
            "station_names": df_last8["站点名称"].tolist(),
            "coords": list(zip(df_last8["经度（GCJ02）"], df_last8["纬度（GCJ02）"])),
            "distance_between": df_last8["下一站实际距离（km）"].tolist(),
            "total_distance": df_last8["下一站实际距离（km）"].sum()
        }
    except Exception as e:
        raise Exception(f"末端配送站点加载失败：{str(e)}")



