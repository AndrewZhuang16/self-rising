"""固定侧倒起点、两个位置执行器的最小起身任务。"""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from manual_experiment.control.metrics import measure
from manual_experiment.control.simulation import Simulation
from manual_experiment.control.success import SuccessDetector


class RisingEnv(gym.Env):
    # Gymnasium 是强化学习环境接口；这里没有提供画面渲染模式。
    metadata = {"render_modes": []}  # noqa: RUF012

    def __init__(self, frame_skip=10, max_seconds=10.0,
                 standing_height_m=0.05135463, fallen_height_m=0.02731747):
        # 一次 step 保持同一动作 frame_skip 个物理步；max_seconds 是回合时长上限。
        # 若物理步长为 0.001 秒、frame_skip=10，通常每 0.01 秒决策一次。
        super().__init__()
        if type(frame_skip) is not int or frame_skip < 1:
            raise ValueError("frame_skip 必须为正整数")
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds 必须为正有限数")
        # sim 管理物理仿真，detector 判断是否连续稳定站立了足够长时间。
        if (not np.isfinite(standing_height_m) or not np.isfinite(fallen_height_m)
                or not 0 <= fallen_height_m < standing_height_m):
            raise ValueError("高度参考必须有限且 0 <= 侧倒高度 < 站立高度")
        self.standing_height_m = standing_height_m
        self.fallen_height_m = fallen_height_m
        self.sim = Simulation()
        self.detector = SuccessDetector()
        self.frame_skip = frame_skip
        # 监控位置、速度、加速度的数值异常。
        self.bad_warnings = [
            mujoco.mjtWarning.mjWARN_BADQPOS,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC,
        ]
        # 时间上限换算为物理步数并向上取整；不是智能体调用 step 的次数。
        self.max_steps = int(np.ceil(max_seconds / self.sim.model.opt.timestep))
        # nu 是执行器数量（当前为 2）。每个动作是 [-1, 1] 范围的目标角度编码。
        # 它表示希望关节转到哪里，不是施加多大的力，也不是转动增量。
        self.action_space = spaces.Box(
            -1.0, 1.0, (self.sim.model.nu,), dtype=np.float32
        )
        # 重力方向3、底座速度6、整机质心高度1、关节角/速度4、上一动作2、稳定时间1。
        self.observation_space = spaces.Box(-np.inf, np.inf, (17,), dtype=np.float32)
        # 各执行器目标角度的下限和上限，单位为弧度。
        self.low, self.high = self.sim.model.actuator_ctrlrange.T.copy()
        # 先找执行器驱动的关节，再查关节在 qpos、qvel 中的下标。
        # 基座在 qpos 中占 7 项、在 qvel 中占 6 项，因此两种下标不同。
        joints = self.sim.model.actuator_trnid[:, 0]
        self.qadr = self.sim.model.jnt_qposadr[joints]
        self.vadr = self.sim.model.jnt_dofadr[joints]
        # 环境创建后必须先 reset；回合结束后也必须 reset 才能继续执行动作。
        self._done = True

    def action_from_targets(self, targets):
        """物理关节目标（弧度）转换为环境动作；不改动录制时序。"""
        return (
            2 * (np.asarray(targets, dtype=float) - self.low) / (self.high - self.low)
            - 1
        )

    def _height_reward(self):
        """目标以下按恢复比例给分，超过站立高度则按超出比例扣分。"""
        height = self.metrics["height_m"]
        span = self.standing_height_m - self.fallen_height_m
        if height <= self.standing_height_m:
            return float(np.clip((height - self.fallen_height_m) / span, 0, 1))
        return -float(np.clip((height - self.standing_height_m) / span, 0, 1))

    def _observation(self):
        """生成智能体看到的状态向量，共 17 项。"""
        sim = self.sim
        # 这 6 项依次是角速度 3 项（弧度/秒）、线速度 3 项（米/秒）。
        # mj_objectVelocity 的最后一个参数为 1，表示用基座自身坐标轴描述速度。
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY, sim.base, velocity, 1
        )
        # 将世界坐标中的向下方向转到基座坐标系，让智能体知道基座如何倾斜。
        # 这是单位方向向量，不是大小为 9.81 的重力加速度。
        gravity = sim.data.xmat[sim.base].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        # 拼成 17 个数：0:3 重力方向，3:9 速度，9 质心高度（米），
        # 10:12 关节角（弧度），12:14 关节角速度（弧度/秒），
        # 14:16 上次动作，16 连续稳定时长（秒）；最终转成训练常用的 float32。
        return np.concatenate(
            (
                gravity,
                velocity,
                [self.metrics["height_m"]],
                sim.data.qpos[self.qadr],
                sim.data.qvel[self.vadr],
                self.previous_action,
                [self.detector.stable_seconds],
            )
        ).astype(np.float32)

    def _info(self):
        """整理日志和评估所需的附加信息。"""
        # ** 将字典键值展开合并；这些附加信息用于记录和评估。
        return {
            **self.metrics,
            **self.detector.result(),
            "is_success": self.detector.first_success_time is not None,
            "elapsed_seconds": self.physics_steps * self.sim.model.opt.timestep,
        }

    def reset(self, *, seed=None, options=None):
        """开始新回合，返回（初始观测，附加信息）。"""
        # 按 Gymnasium 约定初始化随机数生成器；本环境的侧倒起点仍然固定。
        super().reset(seed=seed)
        # 清除上一回合的物理状态、成功记录和计数，从侧倒姿态重新开始。
        self.sim.reset("fallen")
        self.detector.reset()
        self.metrics = measure(self.sim, self.detector.config)
        self.detector.update(self.metrics, self.sim.data.time)
        # 物理步数从零开始；初始控制目标也换算成动作，供后续计算动作变化量。
        self.physics_steps = 0
        self.previous_action = self.action_from_targets(self.sim.data.ctrl)
        self._done = False
        self.last_observation = self._observation()
        # 返回副本，避免外部修改观测数组时影响环境内部缓存。
        return self.last_observation.copy(), self._info()

    def step(self, action):
        """执行动作，返回（观测，奖励，任务结束，超时截断，附加信息）。"""
        if self._done:
            raise RuntimeError("请在新回合开始前调用 reset")
        # 检查动作维度及数值有效性；NaN 和正负无穷都不允许。
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("动作维度错误或包含非有限数")
        # 超出 [-1, 1] 的动作截到边界，再映射成实际目标角度。
        action = np.clip(action, -1.0, 1.0)
        # -1 对应角度下限，+1 对应上限，0 对应上下限的中点。
        self.sim.data.ctrl[:] = self.low + (action + 1) * 0.5 * (self.high - self.low)
        # 与上次动作的平均平方差：变化越大，后面的平滑惩罚越大。
        delta = float(np.mean((action - self.previous_action) ** 2))
        reward = 0.0
        terminated = truncated = False
        # 保持同一目标，最多推进 frame_skip 个物理步；成功或超时可提前结束。
        for _ in range(self.frame_skip):
            # 警告数是累计计数，比较步进前后的差异，才能发现本步新出现的异常。
            warnings_before = [
                self.sim.data.warning[w].number for w in self.bad_warnings
            ]
            # 推进一个物理步，仿真时间增加 model.opt.timestep 秒。
            mujoco.mj_step(self.sim.model, self.sim.data)
            self.physics_steps += 1
            # 刷新步进后的位姿等派生数据，供指标计算读取。
            mujoco.mj_forward(self.sim.model, self.sim.data)
            unstable = any(
                self.sim.data.warning[w].number > count
                for w, count in zip(self.bad_warnings, warnings_before)
            )
            if unstable or not (
                np.isfinite(self.sim.data.qpos).all()
                and np.isfinite(self.sim.data.qvel).all()
            ):
                # 计算异常时结束回合，返回上次有效观测和 -10 奖励。
                self._done = True
                return (
                    self.last_observation.copy(),
                    -10.0,
                    True,
                    False,
                    {
                        **self._info(),
                        "is_success": False,
                        "failure_reason": "numerical_instability",
                    },
                )
            # 测量倾角、整机质心高度和速度，并更新连续稳定时长。
            self.metrics = measure(self.sim, self.detector.config)
            self.detector.update(self.metrics, self.sim.data.time)
            # 实验：不再计算朝向分，只奖励整机质心接近站立高度。
            height = self._height_reward()
            # 本步同时满足倾角、高度、速度要求得 1；此处尚不要求持续足够时长。
            stable = float(self.detector.result()["currently_stable"])
            # 加上高度、稳定奖励，减去动作变化惩罚。
            # 乘每步时长，按仿真时间累计；delta 在本次决策的各物理步中不变。
            reward += (
                height + stable - 0.01 * delta
            ) * self.sim.model.opt.timestep
            # terminated 表示连续稳定达到时长要求，任务成功。
            terminated = self.detector.first_success_time is not None
            # truncated 表示时间耗尽；若同一步成功，则优先判成功。
            truncated = self.physics_steps >= self.max_steps and not terminated
            if terminated or truncated:
                break
        if terminated:
            # 成功后额外奖励一次。
            reward += 10.0
        # 缓存本次动作、结束标记和最新观测，为下一次调用做准备。
        self.previous_action = action.copy()
        self._done = terminated or truncated
        self.last_observation = self._observation()
        return (
            self.last_observation.copy(),
            float(reward),
            terminated,
            truncated,
            self._info(),
        )
