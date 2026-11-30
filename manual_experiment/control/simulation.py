"""管理手动实验的物理状态、初始姿态和姿态存档。

状态重置通过设置初始状态实现；运行中只通过执行器控制。
当前模型的 qpos 前 7 项是基座位置 xyz 和姿态四元数 wxyz，其余是关节角；
qvel 前 6 项是基座线速度、角速度，其余是关节角速度。
角度和执行器目标在内部使用弧度，status() 输出时转换为度。
"""
from pathlib import Path
import json
import mujoco
import numpy as np

# 从脚本位置定位项目目录，不依赖启动程序时的工作目录。
ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/self_rising/robot.xml'
POSE = ROOT / 'manual_experiment/data/poses/manual.json'
FALLEN_POSE = ROOT / 'manual_experiment/data/poses/fallen.json'


class Simulation:
    """持有模型定义 model 和可变仿真状态 data。"""

    def __init__(self, save_fallen_pose=True, model_path=None):
        self.save_fallen_pose = save_fallen_pose
        self.model_path = Path(model_path).resolve() if model_path else MODEL
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        # foot 是机器人的自由基座，用它的朝向计算整体倾角。
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'foot')
        self._prepare_fallen_pose()
        self.reset('fallen')

    def reset(self, pose):
        """切换到侧倒或直立初态，同时清除时间、速度等运行状态。"""
        if pose == 'fallen':
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self._fallen_qpos
            self.data.ctrl[:] = 0
            # 修改 qpos 后刷新位姿、接触等派生数据，不推进仿真时间。
            mujoco.mj_forward(self.model, self.data)
        elif pose == 'upright':
            self._place_reference(pose)
        else:
            raise ValueError(f'未知初始姿态：{pose}')

    def _prepare_fallen_pose(self, direction='right', angular_tolerance=.001):
        """每次启动按当前模型重新落稳，缓存姿态并保存可检查的快照。"""
        self._place_reference('fallen', direction)
        dt = self.model.opt.timestep
        quiet_steps = 0
        # 零目标角度仍由位置执行器控制，并不代表关闭电机或输出力为零。
        for _ in range(int(10 / dt)):
            mujoco.mj_step(self.model, self.data)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                raise RuntimeError('生成侧倒初始姿态时物理状态异常')
            # 基座线速度 < 1 mm/s，角速度及关节速度低于指定容差，持续 0.5 s。
            quiet = (np.max(np.abs(self.data.qvel[:3])) < .001
                     and np.max(np.abs(self.data.qvel[3:])) < angular_tolerance
                     and self.data.ncon > 0)
            # 必须连续静止；中途再次运动，就重新累计静止时间。
            quiet_steps = quiet_steps + 1 if quiet else 0
            if quiet_steps * dt >= .5:
                break
        else:
            # for 正常耗尽才进入这里；达到静止条件的 break 会跳过此分支。
            raise RuntimeError('侧倒姿态在 10 秒内未落稳，请检查模型接触与控制参数')
        # 拷贝以免后续仿真修改缓存；重置使用内存缓存，文件供人工检查。
        self._fallen_qpos = self.data.qpos.copy()
        if not self.save_fallen_pose:
            return
        FALLEN_POSE.parent.mkdir(parents=True, exist_ok=True)
        FALLEN_POSE.write_text(json.dumps({
            'description': '当前模型在零目标角度控制下自然落稳；重置时速度清零。',
            'settle_time': float(self.data.time),
            'qpos': self._fallen_qpos.tolist(),
            'ctrl': [0.] * self.model.nu,
        }, indent=2, ensure_ascii=False) + '\n')

    def _place_reference(self, pose, direction='right'):
        """设置参考朝向，并按碰撞几何最低点调整基座高度。"""
        mujoco.mj_resetData(self.model, self.data)
        # 模型的局部 Z 轴作为直立参考；侧倒绕 X 轴旋转 90 度。
        # 方向以直立机体坐标定义：前 +X、后 -X、左 +Y、右 -Y。
        c = np.sqrt(.5)
        rotations = {'left': [c, -c, 0, 0], 'right': [c, c, 0, 0],
                     'front': [c, 0, c, 0], 'back': [c, 0, -c, 0]}
        self.data.qpos[3:7] = ([1, 0, 0, 0] if pose == 'upright'
                                     else rotations[direction])
        # 先更新各 geom 的世界坐标变换，后面才能计算旋转后的最低点。
        mujoco.mj_forward(self.model, self.data)
        # 按实际参与碰撞的几何放置到地面上方，避免重置穿透。
        lowest = float('inf')
        for g in range(self.model.ngeom):
            if not (self.model.geom_contype[g] or self.model.geom_conaffinity[g]):
                continue
            kind = self.model.geom_type[g]
            rotation = self.data.geom_xmat[g].reshape(3, 3)
            center = self.data.geom_xpos[g]
            size = self.model.geom_size[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                lowest = min(lowest, float(center[2] - np.abs(rotation[2]) @ size))
                continue
            if kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                radial = size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else size[0] * np.linalg.norm(rotation[2, :2])
                lowest = min(lowest, float(center[2] - radial - abs(rotation[2, 2]) * size[1]))
                continue
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                lowest = min(lowest, float(center[2] - size[0]))
                continue
            if kind != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = self.model.geom_dataid[g]
            # 所有网格顶点共用一个数组，通过起始地址和数量取出当前网格。
            start = self.model.mesh_vertadr[mesh]
            count = self.model.mesh_vertnum[mesh]
            vertices = self.model.mesh_vert[start:start + count]
            # 顶点按行存储：局部坐标乘旋转矩阵的转置，再加世界坐标平移。
            world = vertices @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]
            lowest = min(lowest, float(world[:, 2].min()))
        if not np.isfinite(lowest):
            raise RuntimeError('没有找到机器人碰撞几何')
        # 整体升降，让最低点位于地面 z=0 上方 1 mm。
        self.data.qpos[2] += .001 - lowest
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def save(self):
        """保存当前位姿和执行器目标；不保存速度或仿真时间。"""
        POSE.parent.mkdir(parents=True, exist_ok=True)
        POSE.write_text(json.dumps({'qpos': self.data.qpos.tolist(),
                                   'ctrl': self.data.ctrl.tolist()}, indent=2) + '\n')

    def load(self):
        """读取手动存档，以零速度恢复，并限制目标到当前执行器允许范围。"""
        value = json.loads(POSE.read_text())
        qpos, ctrl = np.asarray(value['qpos']), np.asarray(value['ctrl'])
        if qpos.shape != self.data.qpos.shape or ctrl.shape != self.data.ctrl.shape:
            raise ValueError('保存的姿态与当前模型不匹配')
        if not (np.isfinite(qpos).all() and np.isfinite(ctrl).all()):
            raise ValueError('姿态包含非法数值')
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        # ctrlrange 每行是一个执行器的 [下限, 上限]，转置后供 clip 逐项限幅。
        self.data.ctrl[:] = np.clip(ctrl, *self.model.actuator_ctrlrange.T)
        mujoco.mj_forward(self.model, self.data)

    def status(self):
        """返回界面所需状态：秒、角度制的实际角/目标角/倾角，以及执行器力。"""
        # 执行器关联的关节编号不能直接作为 qpos 下标，需通过地址表转换。
        joints = self.model.actuator_trnid[:, 0]
        angles = self.data.qpos[self.model.jnt_qposadr[joints]]
        # 展平旋转矩阵的第 8 项是基座局部 Z 轴与世界 Z 轴的点积。
        # arccos 得到倾角：0° 直立、90° 侧倒；clip 避免浮点误差导致越界。
        tilt = np.degrees(np.arccos(np.clip(self.data.xmat[self.base, 8], -1, 1)))
        return {'time': float(self.data.time), 'angles': np.degrees(angles).tolist(),
                'targets': np.degrees(self.data.ctrl).tolist(),
                'forces': self.data.actuator_force.tolist(), 'tilt': float(tilt)}
