"""第 52 步：每指固定 32 个传感表面采样点，不依赖瞬时接触。"""
from dataclasses import dataclass
import numpy as np


def deterministic_surface_fps(surface_xyz, surface_valid, count=32):
    """在静态有效表面上按三维欧氏距离选点，返回原展平点图索引。

    首点取距有效点质心最近的位置；距离并列时取最小原索引。
    surface_valid 是静态几何覆盖，不得传入逐帧接触 mask。
    这是空间覆盖启发式，不保证覆盖所有微小接触区域。
    """
    xyz = np.asarray(surface_xyz, dtype=np.float64)
    valid = np.asarray(surface_valid)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or valid.shape != xyz.shape[:1] or valid.dtype != np.bool_:
        raise ValueError("expected N,3 coordinates and N boolean surface_valid")
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer")
    candidates = np.flatnonzero(valid & np.isfinite(xyz).all(-1))
    points = xyz[candidates]
    if len(points) < count:
        raise ValueError("not enough valid surface points")
    # 相同三维位置仅保留最早索引，防止用重复位置凑足采样数。
    _, first = np.unique(points, axis=0, return_index=True)
    first.sort()
    points, candidates = points[first], candidates[first]
    if len(points) < count:
        raise ValueError("not enough distinct surface positions")
    current = int(np.argmin(((points - points.mean(0)) ** 2).sum(-1)))
    distance = np.full(len(points), np.inf)
    chosen = []
    for _ in range(count):
        chosen.append(current)
        distance = np.minimum(distance, ((points - points[current]) ** 2).sum(-1))
        distance[chosen] = -np.inf
        current = int(np.argmax(distance))
    return candidates[chosen]


@dataclass(frozen=True)
class FixedFingerSampling:
    """单个传感器/手指模板的固定布局。

    surface_xyz 为完整的真实表面坐标 [N,3]；indices 为固定 32 点索引。
    原点/坐标轴规范化另行处理。选择算法不在本接口中隐式决定。
    """
    indices: np.ndarray
    surface_xyz: np.ndarray

    def __post_init__(self):
        indices = np.asarray(self.indices)
        xyz = np.asarray(self.surface_xyz)
        if indices.shape != (32,) or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("indices must contain exactly 32 integers")
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] < 32:
            raise ValueError("surface_xyz must have shape N,3 with N >= 32")
        if np.unique(indices).size != 32 or (indices < 0).any() or (indices >= len(xyz)).any():
            raise ValueError("indices must be unique and within the sensor surface")
        if not np.isfinite(xyz[indices]).all():
            raise ValueError("selected surface coordinates must be finite")
        # 拷贝并锁定模板，防止调用方改动原数组导致跨帧点位漂移。
        indices = indices.astype(np.int64, copy=True)
        xyz = xyz.copy()
        indices.setflags(write=False)
        xyz.setflags(write=False)
        object.__setattr__(self, 'indices', indices)
        object.__setattr__(self, 'surface_xyz', xyz)

    @property
    def coordinates(self):
        return self.surface_xyz[self.indices].copy()

    def sample(self, values, *, point_axis=-1):
        """values 的点轴须与表面模板同序；时间/批次轴保持不变。

        第 54 步确认直接读取单点，不做邻域均值、最大值或插值。
        接触 mask 若需采样，使用同一接口；绝不据它改变选点位置。
        """
        values = np.asarray(values)
        if values.shape[point_axis] != len(self.surface_xyz):
            raise ValueError("values point axis does not match surface template")
        return np.take(values, self.indices, axis=point_axis)
