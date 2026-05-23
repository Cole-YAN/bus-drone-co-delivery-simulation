# generate_road_network_precise.py
import os
import sys
import math
import pandas as pd
import osmnx as ox
import geopandas as gpd

# ======================== 坐标转换函数 ========================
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

# ======================== 读取数据并计算 WGS84 坐标范围 ========================
print("正在读取数据...")

# 读取公交站点（Excel）
bus_df = pd.read_excel("data/raw/成都10路公交.xlsx")
bus_lons_gcj = bus_df['经度（GCJ02）'].values
bus_lats_gcj = bus_df['纬度（GCJ02）'].values
bus_lons_wgs, bus_lats_wgs = [], []
for lon, lat in zip(bus_lons_gcj, bus_lats_gcj):
    wlon, wlat = gcj02_to_wgs84(lon, lat)
    bus_lons_wgs.append(wlon)
    bus_lats_wgs.append(wlat)

# 读取客户点（CSV）
cust_df = pd.read_csv("data/customer_datasets/customers_random_30.csv")
cust_lons_gcj = cust_df['lon'].values
cust_lats_gcj = cust_df['lat'].values
cust_lons_wgs, cust_lats_wgs = [], []
for lon, lat in zip(cust_lons_gcj, cust_lats_gcj):
    wlon, wlat = gcj02_to_wgs84(lon, lat)
    cust_lons_wgs.append(wlon)
    cust_lats_wgs.append(wlat)

# 合并所有坐标
all_lons = bus_lons_wgs + cust_lons_wgs
all_lats = bus_lats_wgs + cust_lats_wgs

min_lon = min(all_lons)
max_lon = max(all_lons)
min_lat = min(all_lats)
max_lat = max(all_lats)

# 预留 5% 空白
lon_margin = (max_lon - min_lon) * 0.4
lat_margin = (max_lat - min_lat) * 2
west = min_lon - lon_margin
east = max_lon + lon_margin
south = min_lat - lat_margin
north = max_lat + lat_margin

print(f"数据范围 (WGS84):")
print(f"  经度: {min_lon:.6f} ~ {max_lon:.6f}  跨度: {max_lon - min_lon:.6f}")
print(f"  纬度: {min_lat:.6f} ~ {max_lat:.6f}  跨度: {max_lat - min_lat:.6f}")
print(f"扩展后 (+5%):")
print(f"  west={west:.6f}, south={south:.6f}, east={east:.6f}, north={north:.6f}")

# ======================== 下载 OSM 路网（兼容新旧版本） ========================
print("\n正在下载 OSM 路网数据（drive 类型），可能需要几十秒...")
try:
    # 方法1：旧版本方式（4个位置参数，顺序 west, south, east, north）
    G = ox.graph_from_bbox(west, south, east, north, network_type='drive', simplify=True)
    print("使用旧版参数调用成功")
except TypeError:
    try:
        # 方法2：新版本方式（bbox 元组）
        G = ox.graph_from_bbox(bbox=(west, south, east, north), network_type='drive', simplify=True)
        print("使用 bbox 元组调用成功")
    except Exception as e:
        print(f"所有调用方式均失败: {e}")
        sys.exit(1)
except Exception as e:
    print(f"下载失败: {e}")
    sys.exit(1)

# 转换为 GeoDataFrame
gdf_edges = ox.graph_to_gdfs(G, nodes=False, edges=True)
print(f"下载完成，共 {len(gdf_edges)} 条路段")

# ======================== 保存到指定目录 ========================
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, "visualization", "动态可视化")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "chengdu_roads.gpkg")
gdf_edges.to_file(output_path, driver="GPKG")
print(f"\n路网文件已保存至: {output_path}")