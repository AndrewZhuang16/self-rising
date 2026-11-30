"""高度实验专用判定；手动回放的原四指标判定保持不变。"""
import math
from manual_experiment.control.success import SuccessDetector


class HeightSuccessDetector(SuccessDetector):
    def __init__(self, target, tolerance, hold_seconds, speed_limits=None):
        super().__init__()
        self.speed_limits = speed_limits or {}
        self.target = target
        self.tolerance = tolerance
        self.config['hold_seconds'] = hold_seconds

    def update(self, metrics, simulation_time):
        if not math.isfinite(simulation_time):
            raise ValueError('仿真时间必须有限')
        if self._last_time is not None and simulation_time < self._last_time:
            raise ValueError('仿真时间倒退，请先重置')
        height = metrics['height_m']
        qualified = math.isfinite(height) and abs(height - self.target) <= self.tolerance + 1e-12
        # 调用方可同时传入倾角与三项速度上限；名称虽为高度判定，也要求这些条件达标。
        qualified = qualified and all(
            math.isfinite(metrics[key]) and 0 <= metrics[key] <= limit
            for key, limit in self.speed_limits.items())
        # 仅累计相邻采样均合格的区间；当前不合格或首次合格时均从零计时。
        if qualified and self._qualified:
            self.stable_seconds += simulation_time - self._last_time
        else:
            self.stable_seconds = 0.
        self._last_time, self._qualified = simulation_time, qualified
        if self.first_success_time is None and self.stable_seconds + 1e-12 >= self.config['hold_seconds']:
            self.first_success_time = simulation_time
        return self.result()
