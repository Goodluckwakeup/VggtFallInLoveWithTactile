"""第 58 步：Small 使用十六帧历史；起始不足时显式重复本轨迹首帧。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TactileHistoryWindow:
    frames: int = 16
    sample_rate_hz: float = 20.0
    tubelet_size: int = 4

    def __post_init__(self):
        import math
        if type(self.frames) is not int or self.frames <= 0:
            raise ValueError("frames must be a positive integer")
        if not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive and finite")
        if type(self.tubelet_size) is not int or self.tubelet_size <= 0 or self.frames % self.tubelet_size:
            raise ValueError("frames must be divisible by positive tubelet_size")

    @property
    def nominal_time_offsets(self):
        # N 帧对应 N-1 个间隔；16 帧在 20 Hz 下首末跨度为 0.75 秒。
        return tuple(i / self.sample_rate_hz for i in range(1 - self.frames, 1))

    def requested_indices(self, current_index: int):
        """输入索引必须相对于当前 episode；负数是缺失标记，不可直接索引数组。

        返回请求索引及是否位于 episode 起点之后的标志；调用方还须结合
        数据时间戳和有效性检查，不能把该标志当作完整传感数据有效性。
        """
        if type(current_index) is not int or current_index < 0:
            raise ValueError("current_index must be a nonnegative episode-local integer")
        indices = tuple(range(current_index - self.frames + 1, current_index + 1))
        return indices, tuple(i >= 0 for i in indices)

    def padded_indices(self, current_index: int):
        """返回安全的 episode 内索引及填充标志（True 表示复制首帧）。

        训练和推理共用此规则；填充标志不是传感有效性或接触 mask。
        不检查中途丢帧，不把无效首帧修复为有效，也不伪造采集时间戳。
        """
        requested, exists = self.requested_indices(current_index)
        return tuple(max(0, i) for i in requested), tuple(not x for x in exists)
