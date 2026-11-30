"""按物理步记录执行器目标，使用完整初始物理状态重新仿真。"""
import json
import hashlib
import re
from datetime import datetime
from pathlib import Path
import mujoco
import numpy as np
from manual_experiment.control.metrics import measure
from manual_experiment.control.success import SuccessDetector

DIRECTORY = Path(__file__).resolve().parents[1] / 'data/trajectories'
# 录制完整积分初态供重新仿真；静态姿态存档只保存 qpos/ctrl，不能替代它。
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


class Trajectory:
    def __init__(self, sim):
        self.sim = sim
        self.detector = SuccessDetector()
        self.metrics = None
        # 签名覆盖去除独立注释行的 MJCF 与网格顶点；学习注释不影响已有策略兼容性。
        self.model_signature = hashlib.sha256(
            re.sub(rb'(?m)^[ \t]*<!--[\s\S]*?-->[ \t]*\n?', b'',
                   sim.model_path.read_bytes()) + sim.model.mesh_vert.tobytes()).hexdigest()
        self.recording = None
        self.playback = None
        self.cursor = 0
        files = sorted(DIRECTORY.glob('*.json'))
        self.latest = files[-1] if files else None

    def start(self):
        self.cancel()
        self.sim.reset('fallen')
        state = np.empty(mujoco.mj_stateSize(self.sim.model, STATE))
        mujoco.mj_getState(self.sim.model, self.sim.data, state, STATE)
        self.recording = {'version': 1, 'timestep': self.sim.model.opt.timestep,
                          'model_signature': self.model_signature,
                          'mujoco_version': mujoco.__version__,
                          'initial_state': state.tolist(), 'frames': []}

    def cancel(self):
        self.recording = None
        self.playback = None
        self.detector.reset()
        self.metrics = None

    def save(self):
        if self.recording is None or not self.recording['frames']:
            raise ValueError('没有可保存的录制，请先开始录制并运行仿真')
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        path = DIRECTORY / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
        self.recording['final_qpos'] = self.sim.data.qpos.tolist()
        self.recording['final_qvel'] = self.sim.data.qvel.tolist()
        self.recording['final_status'] = self.sim.status()
        path.write_text(json.dumps(self.recording, indent=2) + '\n')
        self.latest = path
        self.recording = None
        return path

    def replay(self, path=None):
        if self.recording is not None:
            raise ValueError('请先停止并保存录制，或重置取消录制')
        path = Path(path) if path else self.latest
        if path is None:
            raise ValueError('尚无录制，请先录制并保存成功动作')
        value = json.loads(path.read_text())
        size = mujoco.mj_stateSize(self.sim.model, STATE)
        initial = np.asarray(value['initial_state'], dtype=float)
        if value['version'] != 1 or initial.shape != (size,):
            raise ValueError('录制格式或模型状态维度不匹配')
        if (value.get('model_signature') != self.model_signature
                or value.get('mujoco_version') != mujoco.__version__):
            raise ValueError('模型或 MuJoCo 版本已变化，请重新录制')
        if value['timestep'] != self.sim.model.opt.timestep:
            raise ValueError('录制的物理步长与当前模型不匹配')
        if not value['frames'] or not np.isfinite(initial).all():
            raise ValueError('录制为空或状态包含非法数值')
        for frame in value['frames']:
            targets = np.asarray(frame['ctrl'])
            if (targets.shape != (self.sim.model.nu,) or not np.isfinite(targets).all()
                    or type(frame['steps']) is not int or not 1 <= frame['steps'] <= 1000
                    or np.any(targets < self.sim.model.actuator_ctrlrange[:, 0])
                    or np.any(targets > self.sim.model.actuator_ctrlrange[:, 1])):
                raise ValueError('录制包含非法动作')
        mujoco.mj_resetData(self.sim.model, self.sim.data)
        mujoco.mj_setState(self.sim.model, self.sim.data, initial, STATE)
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self.playback = value
        self.cursor = 0
        self.detector.reset()
        self.metrics = measure(self.sim, self.detector.config)
        self.detector.update(self.metrics, self.sim.data.time)

    def step(self, steps=10):
        if self.playback is not None:
            frame = self.playback['frames'][self.cursor]
            self.sim.data.ctrl[:] = frame['ctrl']
            steps = frame['steps']
        # 保存目标及其物理步数，不保存墙钟间隔，因此暂停/慢速不会改变回放时序。
        if self.recording is not None:
            self.recording['frames'].append({'ctrl': self.sim.data.ctrl.tolist(), 'steps': steps})
        for _ in range(steps):
            mujoco.mj_step(self.sim.model, self.sim.data)
            if self.playback is not None:
                mujoco.mj_forward(self.sim.model, self.sim.data)
                self.metrics = measure(self.sim, self.detector.config)
                self.detector.update(self.metrics, self.sim.data.time)
        if self.playback is not None:
            self.cursor += 1
            if self.cursor == len(self.playback['frames']):
                qpos_error = np.max(np.abs(self.sim.data.qpos - self.playback['final_qpos']))
                qvel_error = np.max(np.abs(self.sim.data.qvel - self.playback['final_qvel']))
                self.playback = None
                first = self.detector.first_success_time
                outcome = '未达起身标准' if first is None else f'起身成功，首次成功 {first:.3f}s'
                m = self.metrics
                return (f'回放结束：{outcome}；末尾连续稳定 {self.detector.stable_seconds:.3f}s；'
                        f'倾斜 {m["tilt_deg"]:.2f}°，高度 {m["height_m"]:.4f}m，'
                        f'线速度 {m["linear_speed_m_s"]:.3g}m/s，'
                        f'角速度 {m["angular_speed_rad_s"]:.3g}rad/s；'
                        f'姿态误差 {qpos_error:.2g}，速度误差 {qvel_error:.2g}；已暂停。')
        return None
