"""仅使用仿真时间的连续稳定判定，供回放和训练环境共用。"""
import json
import math
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / 'configs/success.json'


class SuccessDetector:
    def __init__(self, config=None):
        self.config = json.loads(CONFIG.read_text()) if config is None else dict(config)
        for key in ('max_tilt_deg', 'min_height_m', 'max_linear_speed_m_s',
                    'max_angular_speed_rad_s', 'hold_seconds'):
            if not math.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f'成功阈值必须为正有限数：{key}')
        self.reset()

    def reset(self):
        self.stable_seconds = 0.
        self.first_success_time = None
        self._last_time = None
        self._qualified = False

    def update(self, metrics, simulation_time):
        if not math.isfinite(simulation_time):
            raise ValueError('仿真时间必须有限')
        if self._last_time is not None and simulation_time < self._last_time:
            raise ValueError('仿真时间倒退，请先重置成功判定器')
        limits = [('tilt_deg', 'max_tilt_deg', False),
                  ('height_m', 'min_height_m', True),
                  ('linear_speed_m_s', 'max_linear_speed_m_s', False),
                  ('angular_speed_rad_s', 'max_angular_speed_rad_s', False)]
        qualified = all(math.isfinite(metrics[key]) and
                        (metrics[key] >= self.config[limit] if minimum else
                         0 <= metrics[key] <= self.config[limit])
                        for key, limit, minimum in limits)
        # 仅累计两端都合格的采样区间；第一次合格时计时从零开始。
        if qualified and self._qualified:
            self.stable_seconds += simulation_time - self._last_time
        else:
            self.stable_seconds = 0.
        self._last_time, self._qualified = simulation_time, qualified
        if (self.first_success_time is None and
                self.stable_seconds + 1e-12 >= self.config['hold_seconds']):
            self.first_success_time = simulation_time
        return self.result()

    def result(self):
        return {'success': self.first_success_time is not None,
                'first_success_time_s': self.first_success_time,
                'stable_seconds': self.stable_seconds,
                'currently_stable': self._qualified}
