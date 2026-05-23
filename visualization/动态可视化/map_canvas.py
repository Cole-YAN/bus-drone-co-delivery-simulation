# visualization/动态可视化/map_canvas.py
import numpy as np
import matplotlib.pyplot as plt
import warnings
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from matplotlib.collections import LineCollection
from styles import *
import sys
import math


# ======================== 坐标转换（GCJ-02 → WGS84）========================
def gcj02_to_wgs84(lng, lat):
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


# ======================== 拐点数据（高德 GCJ-02 → WGS84）========================
# 原始拐点（GCJ-02），键为全局站点顺序索引 (start_idx, end_idx)（正向）
WAYPOINTS_GCJ = {
    (2, 3): [(103.940477, 30.603159)],  # 3-4
    (4, 5): [(103.962264, 30.612857), (103.964245, 30.609688)],  # 5-6
    (6, 7): [(103.968458, 30.611513)],  # 7-8
    (7, 8): [(103.972029, 30.605414)],  # 8-9
    (12, 13): [(103.987416, 30.612308)],  # 13-14
    (13, 14): [(103.989688, 30.607844)],  # 14-15
    (15, 16): [(103.994495, 30.61027)],  # 16-17
    (18, 19): [(104.000967, 30.603723)],  # 19-20
    (27, 28): [(104.031598, 30.635814)],  # 28-29
    (30, 31): [(104.04131, 30.627602)]  # 31-32
}
# 转换为 WGS84 坐标，同时存储正向和反向键（便于下行查找）
WAYPOINTS_WGS = {}
for (i, j), pts in WAYPOINTS_GCJ.items():
    WAYPOINTS_WGS[(i, j)] = [gcj02_to_wgs84(lon, lat) for lon, lat in pts]
    # 同时添加反向键，方便下行线路查找
    WAYPOINTS_WGS[(j, i)] = WAYPOINTS_WGS[(i, j)]

warnings.filterwarnings('ignore', message='.*fixed y limits.*')
warnings.filterwarnings('ignore', message='.*fixed x limits.*')


class MapCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(facecolor=BG_COLOR)
        self.ax = self.fig.add_subplot(111, facecolor=BG_COLOR)
        super().__init__(self.fig)
        self.setParent(parent)

        self.processor = None
        self.current_time = 0.0
        self.show_names = False
        self.view_mode = 'full'

        # 静态元素（仅初始化时创建，后续不变）
        self.route_line = None

        # 公交站点（散点图，只创建一次）
        self.station_scatter = None

        # 客户点（Circle 对象，只创建一次，后续只改颜色）
        self.customer_circles = {}  # cid -> Circle

        # 动态元素（每帧更新位置/颜色）
        self.bus_scatter = None
        self.drone_scatter = None
        self.bus_labels = []
        self.drone_labels = []
        self.drone_path_lines = {}  # did -> Line2D

        self.pickable_artists = {}
        self.roads_gdf = None
        self.roads_loaded = False

        # 存储每条公交线路的带拐点路径点列表（用于插值）
        self.route_points = {}  # bus_id -> [(lon, lat, time), ...]

        self._init_axes()
        self.ax.set_position([0, 0, 1, 1])
        self.fig.canvas.mpl_connect('pick_event', self._on_pick)
        self.fig.canvas.mpl_connect('resize_event', self._on_resize)

        self.visible_buses = []
        self.visible_drones = []
        self.scale_factor = 1.0

        self.depot_scatter = None
        self.depot_label = None
        self.depot_fixed_pos = None

        self._bg_cache = None

    def _init_axes(self):
        self.ax.grid(True, color=GRID_COLOR, alpha=GRID_ALPHA, linewidth=0.5)
        self.ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)
        self.ax.set_xticklabels([])
        self.ax.set_yticklabels([])
        for spine in self.ax.spines.values():
            spine.set_visible(False)

        self.border_rect = Rectangle((0, 0), 1, 1, transform=self.ax.transAxes,
                                     facecolor='none', edgecolor=PANEL_BORDER,
                                     linewidth=1.5, clip_on=False)
        self.ax.add_patch(self.border_rect)

    def set_processor(self, processor):
        self.processor = processor
        self._clear_all()
        # 为所有公交线路构建带拐点的路径点列表
        self._build_all_route_points()
        self._draw_static_base()
        self._init_station_scatter()  # 创建站点散点（一次性）
        self._init_customer_circles()  # 创建客户点圆圈（一次性）
        self._capture_background()
        self.update_frame(0.0)

    def _build_route_points_for_bus(self, bus_id):
        """为单辆公交车构建带拐点的路径点列表（含时间）"""
        schedule = self.processor.bus_schedule.get(bus_id)
        if not schedule:
            return []
        # 使用该公交线路自己的站点顺序（schedule 的键的顺序）
        stations = list(schedule.keys())  # 实际行驶顺序
        times = [schedule[s] for s in stations]
        # 构建原始站点点集
        points = []
        for name in stations:
            lon, lat = self.processor.bus_stations_wgs84[name]
            # 需要对应时间，所以顺序和 stations 一致
            # 先填充占位，稍后赋时间
            points.append([lon, lat, None])
        # 为了按时间排序，先按时间顺序构建
        # 实际上 stations 的顺序就是时间递增的顺序，但下行可能是递减？原数据中时间应该是递增的（从起点到终点）
        # 为了保证时间单调递增，我们根据 times 排序（但 times 本身应该是单调的）
        # 直接按 stations 顺序构建
        for i, name in enumerate(stations):
            points[i][2] = times[i]

        # 构建全局站点名到索引的映射（用于查找拐点）
        name_to_global_idx = {name: idx for idx, name in enumerate(self.processor.bus_station_order)}

        # 插入拐点
        new_points = []
        for i in range(len(points) - 1):
            start = points[i]
            end = points[i + 1]
            new_points.append(tuple(start))
            # 获取相邻两个站点在全局顺序中的索引
            idx1 = name_to_global_idx[stations[i]]
            idx2 = name_to_global_idx[stations[i + 1]]
            # 查找正向或反向的拐点
            key = (idx1, idx2)
            if key in WAYPOINTS_WGS:
                for wlon, wlat in WAYPOINTS_WGS[key]:
                    # 按直线距离比例插值时间
                    dx1 = wlon - start[0]
                    dy1 = wlat - start[1]
                    dx2 = end[0] - wlon
                    dy2 = end[1] - wlat
                    dist1 = math.hypot(dx1, dy1)
                    dist2 = math.hypot(dx2, dy2)
                    total = dist1 + dist2
                    ratio = dist1 / total if total > 0 else 0.5
                    wtime = start[2] + ratio * (end[2] - start[2])
                    new_points.append((wlon, wlat, wtime))
            new_points.append(tuple(end))
        return new_points

    def _build_all_route_points(self):
        """为所有公交车构建路径点（用于插值和画线）"""
        self.route_points.clear()
        for bus_id in self.processor.bus_schedule.keys():
            self.route_points[bus_id] = self._build_route_points_for_bus(bus_id)

    def _init_station_scatter(self):
        """创建公交站点散点图（一次性）"""
        if not self.processor:
            return
        lons = [self.processor.bus_stations_wgs84[n][0] for n in self.processor.bus_station_order]
        lats = [self.processor.bus_stations_wgs84[n][1] for n in self.processor.bus_station_order]
        self.station_scatter = self.ax.scatter(lons, lats,
                                               color=BUS_STATION_COLOR,
                                               s=BUS_STATION_SIZE,
                                               marker='s',
                                               edgecolors='none',
                                               zorder=3,
                                               picker=5,
                                               gid='station_scatter')

    def _init_customer_circles(self):
        """创建所有客户点的 Circle 对象（一次性）"""
        if not self.processor:
            return
        self.customer_circles.clear()
        for cid, (lon_wgs, lat_wgs) in self.processor.customers_wgs84.items():
            circle = Circle((lon_wgs, lat_wgs), radius=0.0006,
                            facecolor=CUSTOMER_PENDING_COLOR,
                            edgecolor='black', linewidth=0.3, alpha=1.0,
                            zorder=5, picker=5, gid=f'customer_{cid}')
            self.ax.add_patch(circle)
            self.customer_circles[cid] = circle
            self.pickable_artists[f'customer_{cid}'] = {'type': 'customer', 'id': cid}

    def _capture_background(self):
        self.draw()
        self._bg_cache = self.copy_from_bbox(self.ax.bbox)

    def _invalidate_bg_cache(self):
        self._bg_cache = None

    def _on_resize(self, event):
        self._invalidate_bg_cache()

    def _clear_all(self):
        # 清除动态元素
        if self.bus_scatter:
            self.bus_scatter.remove()
            self.bus_scatter = None
        if self.drone_scatter:
            self.drone_scatter.remove()
            self.drone_scatter = None
        for lbl in self.bus_labels + self.drone_labels:
            lbl.remove()
        self.bus_labels.clear()
        self.drone_labels.clear()
        for line in self.drone_path_lines.values():
            line.remove()
        self.drone_path_lines.clear()
        # 客户点圆圈（一次性创建，但清除时需全部移除）
        for circle in self.customer_circles.values():
            circle.remove()
        self.customer_circles.clear()
        if self.station_scatter:
            self.station_scatter.remove()
            self.station_scatter = None
        self.pickable_artists.clear()
        if self.depot_scatter:
            self.depot_scatter.remove()
            self.depot_scatter = None
        if self.depot_label:
            self.depot_label.remove()
            self.depot_label = None
        self.depot_fixed_pos = None
        if self.route_line:
            self.route_line.remove()
            self.route_line = None
        if hasattr(self, '_osm_lines_collection'):
            self._osm_lines_collection.remove()
            del self._osm_lines_collection
        self.route_points.clear()

    def _draw_static_base(self):
        if not self.processor:
            return
        # 路网
        self._load_osm_roads()
        self._draw_osm_roads()

        # 公交路线：使用任意一条公交的路径点绘制（因为物理路线相同，上下行只是方向相反，
        # 但为了视觉效果，我们取上行线路的路径点，因为上行方向就是正向）
        # 优先找一个上行线路（包含"UP-"）
        sample_bus_id = None
        for bid in self.route_points.keys():
            if "UP-" in bid:
                sample_bus_id = bid
                break
        if sample_bus_id is None and self.route_points:
            sample_bus_id = next(iter(self.route_points.keys()))
        if sample_bus_id:
            points = self.route_points[sample_bus_id]
            lons = [p[0] for p in points]
            lats = [p[1] for p in points]
            self.route_line, = self.ax.plot(lons, lats,
                                            color=BUS_ROUTE_COLOR,
                                            linewidth=BUS_ROUTE_WIDTH,
                                            alpha=BUS_ROUTE_ALPHA,
                                            zorder=1)

        # 设置地图范围
        self._set_map_limits()

        # 物流中心
        self._init_depot()
        self._draw_depot()

    def _set_map_limits(self):
        if not self.processor:
            return

        # 固定范围常量（基于用户满意的一次运行结果）
        FULL_XLIM = (103.907785, 104.048412)
        FULL_YLIM = (30.572721, 30.678191)
        LOCAL_XLIM = (103.999380, 104.058358)
        LOCAL_YLIM = (30.612943, 30.650857)

        if self.view_mode == 'full':
            self.ax.set_xlim(FULL_XLIM[0], FULL_XLIM[1])
            self.ax.set_ylim(FULL_YLIM[0], FULL_YLIM[1])
            self.scale_factor = 1.0
        else:  # local
            self.ax.set_xlim(LOCAL_XLIM[0], LOCAL_XLIM[1])
            self.ax.set_ylim(LOCAL_YLIM[0], LOCAL_YLIM[1])
            # 计算局部视角相对于全线视角的缩放因子（用于图标放大）
            full_span = (FULL_XLIM[1] - FULL_XLIM[0]) + (FULL_YLIM[1] - FULL_YLIM[0])
            local_span = (LOCAL_XLIM[1] - LOCAL_XLIM[0]) + (LOCAL_YLIM[1] - LOCAL_YLIM[0])
            if local_span > 0:
                self.scale_factor = min(max(full_span / local_span, 1.0), 3.0)
            else:
                self.scale_factor = 1.0

        self.ax.set_aspect('equal', adjustable='datalim')
        self.ax.set_position([0, 0, 1, 1])
        self._update_static_sizes()

    def set_view_mode(self, mode):
        self.view_mode = mode
        if self.processor:
            self._set_map_limits()
            self._init_depot()
            self._draw_depot()
            # 更新站点大小（因为缩放因子改变）
            if self.station_scatter:
                sizes = np.full(len(self.processor.bus_station_order), BUS_STATION_SIZE * self.scale_factor)
                self.station_scatter.set_sizes(sizes)
            self._invalidate_bg_cache()
            self.update_frame(self.current_time)

    def update_frame(self, time_min):
        if not self.processor:
            return
        self.current_time = time_min
        self.processor.update_customer_status(time_min)

        # 更新客户点颜色（只改颜色，不重建）
        for cid, circle in self.customer_circles.items():
            status = self.processor.customers[cid]['status']
            color = CUSTOMER_DELIVERED_COLOR if status == 'delivered' else CUSTOMER_PENDING_COLOR
            circle.set_facecolor(color)

        # 背景缓存逻辑
        if self._bg_cache is None:
            self._clear_dynamic_elements(keep_station_and_customers=True)
            self.draw()
            self._capture_background()
        else:
            self.restore_region(self._bg_cache)

        # 清除除站点和客户点以外的动态元素（标签、公交车、无人机、路径线）
        self._clear_dynamic_elements(keep_station_and_customers=True)

        # 更新公交车、无人机、标签
        self._update_buses()
        self._update_drones()
        self._update_labels()

        # 收集所有需要绘制的动态艺术家（站点、客户点、bus、drone、标签、路径线）
        artists = self._collect_dynamic_artists()
        # 按 zorder 升序排序，保证低 zorder 先绘制，高 zorder 后绘制
        artists.sort(key=lambda a: a.get_zorder())
        for artist in artists:
            self.ax.draw_artist(artist)
        self.blit(self.ax.bbox)
        self.flush_events()

    def _collect_dynamic_artists(self):
        artists = []
        if self.station_scatter:
            artists.append(self.station_scatter)
        if self.bus_scatter:
            artists.append(self.bus_scatter)
        if self.drone_scatter:
            artists.append(self.drone_scatter)
        artists.extend(self.bus_labels)
        artists.extend(self.drone_labels)
        artists.extend(self.customer_circles.values())
        artists.extend(self.drone_path_lines.values())
        if self.depot_label:
            artists.append(self.depot_label)
        return artists

    def _clear_dynamic_elements(self, keep_station_and_customers=False):
        """清除动态元素，可选保留站点和客户点"""
        if self.bus_scatter:
            self.bus_scatter.remove()
            self.bus_scatter = None
        if self.drone_scatter:
            self.drone_scatter.remove()
            self.drone_scatter = None
        for lbl in self.bus_labels + self.drone_labels:
            lbl.remove()
        self.bus_labels.clear()
        self.drone_labels.clear()
        for line in self.drone_path_lines.values():
            line.remove()
        self.drone_path_lines.clear()
        if not keep_station_and_customers:
            if self.station_scatter:
                self.station_scatter.remove()
                self.station_scatter = None
            for circle in self.customer_circles.values():
                circle.remove()
            self.customer_circles.clear()
        if self.depot_label:
            self.depot_label.remove()
            self.depot_label = None

    def _get_bus_position(self, bus_id, current_time):
        """根据预构建的路径点插值公交车位置"""
        points = self.route_points.get(bus_id)
        if not points:
            return None
        # 注意：points 已经按照行驶顺序排列，时间单调递增（下行也递增，因为时刻表时间从起点到终点是递增的）
        for i in range(len(points) - 1):
            t1 = points[i][2]
            t2 = points[i + 1][2]
            if t1 <= current_time <= t2:
                ratio = (current_time - t1) / (t2 - t1) if t2 != t1 else 0
                lon = points[i][0] + ratio * (points[i + 1][0] - points[i][0])
                lat = points[i][1] + ratio * (points[i + 1][1] - points[i][1])
                return (lon, lat)
        return None

    def _update_buses(self):
        if not self.processor:
            return
        bus_data = []
        visible_buses = []
        for bus_id, schedule in self.processor.bus_schedule.items():
            times = list(schedule.values())
            if not times:
                continue
            if times[0] <= self.current_time <= times[-1]:
                pos = self._get_bus_position(bus_id, self.current_time)
                if pos:
                    color = self._get_dynamic_bus_color(bus_id)
                    bus_data.append((pos[0], pos[1], color))
                    visible_buses.append(bus_id)
        if bus_data:
            lons = [d[0] for d in bus_data]
            lats = [d[1] for d in bus_data]
            colors = [d[2] for d in bus_data]
            if self.bus_scatter:
                self.bus_scatter.set_offsets(np.c_[lons, lats])
                self.bus_scatter.set_color(colors)
                self.bus_scatter.set_sizes([BUS_MARKER_SIZE * self.scale_factor] * len(bus_data))
            else:
                self.bus_scatter = self.ax.scatter(lons, lats,
                                                   s=BUS_MARKER_SIZE * self.scale_factor,
                                                   c=colors,
                                                   marker='D',
                                                   edgecolors='white',
                                                   linewidths=0.8,
                                                   zorder=4,
                                                   picker=5,
                                                   gid='bus_scatter')
            self.visible_buses = visible_buses
        else:
            if self.bus_scatter:
                self.bus_scatter.set_offsets(np.empty((0, 2)))
                self.bus_scatter.set_color([])
            self.visible_buses = []

        # 更新 pickable_artists（保留客户点，添加当前可见公交车）
        self.pickable_artists = {k: v for k, v in self.pickable_artists.items() if k.startswith('customer_')}
        for bus_id in visible_buses:
            self.pickable_artists[f'bus_{bus_id}'] = {'type': 'bus', 'id': bus_id}

    def _get_dynamic_bus_color(self, bus_id):
        """
        根据当前时间动态计算公交车颜色
        装货运输：只要还有未完成配送（未附挂）的无人机，显示装货颜色；否则空车颜色。
        附挂运输：只要有已附挂的无人机，显示附挂颜色；否则空车颜色。
        """
        op = self.processor.bus_operation.get(bus_id)
        if not op:
            return BUS_EMPTY_COLOR

        run_type = op['type']
        drone_ids = op.get('drones', [])

        if run_type == '装货运输':
            # 检查是否有未完成配送的无人机（状态不是“已附挂”）
            for did in drone_ids:
                status = self.processor.get_drone_status(did, self.current_time)
                if status != '已附挂':
                    return BUS_LOADED_COLOR
            return BUS_EMPTY_COLOR

        elif run_type == '附挂运输':
            # 检查是否有已经附挂的无人机
            for did in drone_ids:
                status = self.processor.get_drone_status(did, self.current_time)
                if status == '已附挂':
                    return BUS_HITCHED_COLOR
            return BUS_EMPTY_COLOR

        return BUS_EMPTY_COLOR

    def _update_drones(self):
        if not self.processor:
            return
        # 更新无人机路径线（复用或创建）
        for flight in self.processor.drone_flights:
            path = flight['path']
            if not path:
                continue
            if self.current_time < path[0]['time'] or self.current_time > flight['disappear_time']:
                if flight['id'] in self.drone_path_lines:
                    self.drone_path_lines[flight['id']].remove()
                    del self.drone_path_lines[flight['id']]
                continue
            flown = []
            for pt in path:
                if pt['time'] <= self.current_time + 1e-6:
                    flown.append((pt['lon'], pt['lat']))
                else:
                    break
            if len(flown) < len(path):
                pos = self._interpolate_on_path(path, self.current_time)
                if pos:
                    flown.append(pos)
            if len(flown) >= 2:
                lons, lats = zip(*flown)
                color = DRONE_COLORS[flight['id'] % len(DRONE_COLORS)]
                if flight['id'] in self.drone_path_lines:
                    line = self.drone_path_lines[flight['id']]
                    line.set_data(lons, lats)
                else:
                    line, = self.ax.plot(lons, lats, linestyle='--', color=color,
                                         linewidth=1.5 * self.scale_factor, alpha=0.4, zorder=2,
                                         dash_capstyle='round', solid_capstyle='round')
                    self.drone_path_lines[flight['id']] = line
            else:
                if flight['id'] in self.drone_path_lines:
                    self.drone_path_lines[flight['id']].remove()
                    del self.drone_path_lines[flight['id']]

        # 更新无人机当前位置散点
        drone_offsets = []
        drone_colors = []
        visible_drones = []
        for flight in self.processor.drone_flights:
            path = flight['path']
            if not path:
                continue
            if self.current_time < path[0]['time'] or self.current_time > flight['disappear_time']:
                continue
            pos = self._interpolate_on_path(path, self.current_time)
            if pos:
                drone_id = flight['id']
                color = DRONE_COLORS[drone_id % len(DRONE_COLORS)]
                drone_offsets.append(pos)
                drone_colors.append(color)
                visible_drones.append(drone_id)
        if drone_offsets:
            lons = [p[0] for p in drone_offsets]
            lats = [p[1] for p in drone_offsets]
            if self.drone_scatter:
                self.drone_scatter.set_offsets(np.c_[lons, lats])
                self.drone_scatter.set_color(drone_colors)
                self.drone_scatter.set_sizes([DRONE_MARKER_SIZE * self.scale_factor] * len(drone_offsets))
            else:
                self.drone_scatter = self.ax.scatter(lons, lats,
                                                     s=DRONE_MARKER_SIZE * self.scale_factor,
                                                     c=drone_colors,
                                                     marker='^',
                                                     edgecolors='white',
                                                     linewidths=0.8,
                                                     zorder=6,
                                                     picker=5,
                                                     gid='drone_scatter')
            self.visible_drones = visible_drones
        else:
            if self.drone_scatter:
                self.drone_scatter.set_offsets(np.empty((0, 2)))
                self.drone_scatter.set_color([])
            self.visible_drones = []

        # 更新 pickable_artists 中的无人机
        for drone_id in visible_drones:
            self.pickable_artists[f'drone_{drone_id}'] = {'type': 'drone', 'id': drone_id}

    def _update_labels(self):
        if not self.show_names:
            return
        # 公交标签
        for bus_id, schedule in self.processor.bus_schedule.items():
            times = list(schedule.values())
            if not times:
                continue
            if times[0] <= self.current_time <= times[-1]:
                pos = self._get_bus_position(bus_id, self.current_time)
                if pos:
                    lbl = self.ax.annotate(bus_id, (pos[0], pos[1]),
                                           xytext=(8, 8), textcoords='offset points',
                                           color=TEXT_COLOR, fontsize=10, zorder=7)
                    self.bus_labels.append(lbl)
        # 无人机标签
        for flight in self.processor.drone_flights:
            path = flight['path']
            if not path:
                continue
            if flight['disappear_time'] < self.current_time:
                continue
            if path[0]['time'] > self.current_time:
                continue
            pos = self._interpolate_on_path(path, self.current_time)
            if pos:
                lbl = self.ax.annotate(f'D{flight["id"]}', (pos[0], pos[1]),
                                       xytext=(8, -8), textcoords='offset points',
                                       color=TEXT_COLOR, fontsize=10, zorder=7)
                self.drone_labels.append(lbl)
        # 物流中心标签
        if self.depot_fixed_pos is not None:
            x, y = self.depot_fixed_pos
            self.depot_label = self.ax.annotate("物流分拨中心", xy=(x, y),
                                                xytext=(0, -15), textcoords='offset points',
                                                fontsize=12, color=BUS_STATION_COLOR,
                                                ha='center', va='top', fontfamily='Microsoft YaHei')

    def _interpolate_on_path(self, path, current_time):
        for i in range(len(path) - 1):
            if path[i]['time'] <= current_time <= path[i + 1]['time']:
                ratio = (current_time - path[i]['time']) / (path[i + 1]['time'] - path[i]['time'])
                lon = path[i]['lon'] + ratio * (path[i + 1]['lon'] - path[i]['lon'])
                lat = path[i]['lat'] + ratio * (path[i + 1]['lat'] - path[i]['lat'])
                return (lon, lat)
        if current_time >= path[-1]['time']:
            return (path[-1]['lon'], path[-1]['lat'])
        return None

    def _on_pick(self, event):
        artist = event.artist
        gid = artist.get_gid()
        if gid is None:
            return
        if gid in self.pickable_artists:
            info = self.pickable_artists[gid]
            if hasattr(self.window(), 'show_detail_dialog'):
                self.window().show_detail_dialog(info)
            return
        if gid == 'bus_scatter' and event.ind is not None:
            idx = event.ind[0]
            if idx < len(self.visible_buses):
                bus_id = self.visible_buses[idx]
                if hasattr(self.window(), 'show_detail_dialog'):
                    self.window().show_detail_dialog({'type': 'bus', 'id': bus_id})
            return
        if gid == 'drone_scatter' and event.ind is not None:
            idx = event.ind[0]
            if idx < len(self.visible_drones):
                drone_id = self.visible_drones[idx]
                if hasattr(self.window(), 'show_detail_dialog'):
                    self.window().show_detail_dialog({'type': 'drone', 'id': drone_id})
            return

    def set_show_names(self, visible):
        self.show_names = visible
        self.update_frame(self.current_time)

    def _update_static_sizes(self):
        if self.route_line:
            self.route_line.set_linewidth(BUS_ROUTE_WIDTH * self.scale_factor)
        # 站点大小已在 set_view_mode 中更新
        self._draw_depot()

    def _draw_depot(self):
        if self.depot_scatter:
            self.depot_scatter.remove()
            self.depot_scatter = None
        if self.depot_fixed_pos is None:
            return
        x, y = self.depot_fixed_pos
        self.depot_scatter = self.ax.scatter(x, y, color=BUS_STATION_COLOR, marker='*', s=200, zorder=8)

    def _init_depot(self):
        """初始化物流分拨中心位置（使用固定坐标）"""
        # 固定 GCJ-02 坐标（用户指定）
        depot_lon_gcj = 103.909014
        depot_lat_gcj = 30.603393
        # 转换为 WGS84 坐标
        depot_lon_wgs, depot_lat_wgs = gcj02_to_wgs84(depot_lon_gcj, depot_lat_gcj)
        # 直接存储为数据坐标
        self.depot_fixed_pos = (depot_lon_wgs, depot_lat_wgs)

    def _load_osm_roads(self):
        if self.roads_loaded:
            return
        import geopandas as gpd
        import os
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(__file__)
        road_file = os.path.join(base_dir, "chengdu_roads.gpkg")
        if not os.path.exists(road_file):
            print(f"[警告] 未找到路网数据文件: {road_file}")
            self.roads_loaded = False
            return
        try:
            self.roads_gdf = gpd.read_file(road_file)
            if self.roads_gdf.crs is None or self.roads_gdf.crs.to_string() != 'EPSG:4326':
                self.roads_gdf = self.roads_gdf.to_crs('EPSG:4326')
            self.roads_loaded = True
            print(f"[信息] 已加载 OSM 路网，共有 {len(self.roads_gdf)} 条路段")
        except Exception as e:
            print(f"[错误] 加载路网失败: {e}")
            self.roads_loaded = False

    def _draw_osm_roads(self):
        if not self.roads_loaded or self.roads_gdf is None:
            return
        lines = []
        simplify_tolerance = 0.0003
        for idx, row in self.roads_gdf.iterrows():
            geom = row.geometry
            if geom.is_empty:
                continue
            simplified = geom.simplify(simplify_tolerance, preserve_topology=True)
            if simplified.is_empty:
                continue
            if simplified.geom_type == 'LineString':
                coords = list(simplified.coords)
                if len(coords) >= 2:
                    lines.append(coords)
            elif simplified.geom_type == 'MultiLineString':
                for line_geom in simplified.geoms:
                    coords = list(line_geom.coords)
                    if len(coords) >= 2:
                        lines.append(coords)
        if lines:
            lc = LineCollection(lines, colors='#b8b8b8', linewidths=0.8,
                                alpha=0.40, zorder=0)
            self.ax.add_collection(lc)
            self._osm_lines_collection = lc
        print(f"[路网绘制] 使用 LineCollection 绘制了 {len(lines)} 条线段")
