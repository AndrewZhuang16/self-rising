"""状态重置通过设置初始状态实现；运行中只通过执行器控制。"""
from pathlib import Path
import json
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/self_rising/robot.xml'
POSE = ROOT / 'manual_experiment/data/poses/manual.json'
FALLEN_POSE = ROOT / 'manual_experiment/data/poses/fallen.json'


class Simulation:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'foot')
        self._prepare_fallen_pose()
        self.reset('fallen')

    def reset(self, pose):
        if pose == 'fallen':
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self._fallen_qpos
            self.data.ctrl[:] = 0
            mujoco.mj_forward(self.model, self.data)
        elif pose == 'upright':
            self._place_reference(pose)
        else:
            raise ValueError(f'未知初始姿态：{pose}')

    def _prepare_fallen_pose(self):
        """每次启动按当前模型重新落稳，缓存姿态并保存可检查的快照。"""
        self._place_reference('fallen')
        dt = self.model.opt.timestep
        quiet_steps = 0
        for _ in range(int(10 / dt)):
            mujoco.mj_step(self.model, self.data)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                raise RuntimeError('生成侧倒初始姿态时物理状态异常')
            # 基座线速度 < 1 mm/s，角速度及关节速度 < 0.001 rad/s，持续 0.5 s。
            quiet = (np.max(np.abs(self.data.qvel[:3])) < .001
                     and np.max(np.abs(self.data.qvel[3:])) < .001
                     and self.data.ncon > 0)
            quiet_steps = quiet_steps + 1 if quiet else 0
            if quiet_steps * dt >= .5:
                break
        else:
            raise RuntimeError('侧倒姿态在 10 秒内未落稳，请检查模型接触与控制参数')
        self._fallen_qpos = self.data.qpos.copy()
        FALLEN_POSE.parent.mkdir(parents=True, exist_ok=True)
        FALLEN_POSE.write_text(json.dumps({
            'description': '当前模型在零目标角度控制下自然落稳；重置时速度清零。',
            'settle_time': float(self.data.time),
            'qpos': self._fallen_qpos.tolist(),
            'ctrl': [0.] * self.model.nu,
        }, indent=2, ensure_ascii=False) + '\n')

    def _place_reference(self, pose):
        mujoco.mj_resetData(self.model, self.data)
        # 模型的局部 Z 轴作为直立参考；侧倒绕 X 轴旋转 90 度。
        self.data.qpos[3:7] = ([1, 0, 0, 0] if pose == 'upright'
                                     else [np.sqrt(.5), np.sqrt(.5), 0, 0])
        mujoco.mj_forward(self.model, self.data)
        # 按实际参与碰撞的网格顶点放置到地面上方，避免重置穿透。
        lowest = float('inf')
        for g in range(self.model.ngeom):
            if not (self.model.geom_contype[g] or self.model.geom_conaffinity[g]):
                continue
            if self.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = self.model.geom_dataid[g]
            start = self.model.mesh_vertadr[mesh]
            count = self.model.mesh_vertnum[mesh]
            vertices = self.model.mesh_vert[start:start + count]
            world = vertices @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]
            lowest = min(lowest, float(world[:, 2].min()))
        if not np.isfinite(lowest):
            raise RuntimeError('没有找到机器人碰撞网格')
        self.data.qpos[2] += .001 - lowest
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def save(self):
        POSE.parent.mkdir(parents=True, exist_ok=True)
        POSE.write_text(json.dumps({'qpos': self.data.qpos.tolist(),
                                   'ctrl': self.data.ctrl.tolist()}, indent=2) + '\n')

    def load(self):
        value = json.loads(POSE.read_text())
        qpos, ctrl = np.asarray(value['qpos']), np.asarray(value['ctrl'])
        if qpos.shape != self.data.qpos.shape or ctrl.shape != self.data.ctrl.shape:
            raise ValueError('保存的姿态与当前模型不匹配')
        if not (np.isfinite(qpos).all() and np.isfinite(ctrl).all()):
            raise ValueError('姿态包含非法数值')
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.ctrl[:] = np.clip(ctrl, *self.model.actuator_ctrlrange.T)
        mujoco.mj_forward(self.model, self.data)

    def status(self):
        joints = self.model.actuator_trnid[:, 0]
        angles = self.data.qpos[self.model.jnt_qposadr[joints]]
        tilt = np.degrees(np.arccos(np.clip(self.data.xmat[self.base, 8], -1, 1)))
        return {'time': float(self.data.time), 'angles': np.degrees(angles).tolist(),
                'targets': np.degrees(self.data.ctrl).tolist(),
                'forces': self.data.actuator_force.tolist(), 'tilt': float(tilt)}
