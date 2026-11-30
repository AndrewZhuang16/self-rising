"""固定侧倒起点、两个位置执行器的最小起身任务。"""

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from manual_experiment.control.metrics import measure
from manual_experiment.control.simulation import Simulation
from self_rising.envs.height_success import HeightSuccessDetector


DIRECTIONS = ('front', 'back', 'left', 'right')


DEFAULT_STABILITY = {
    'linear_scale': .1, 'angular_scale': 1., 'joint_scale': 2.,
    'max_linear_speed': .01, 'max_angular_speed': .1, 'max_joint_speed': .1,
}


class RisingEnv(gym.Env):
    # Gymnasium 是强化学习环境接口；这里没有提供画面渲染模式。
    metadata = {"render_modes": []}  # noqa: RUF012

    def __init__(self, frame_skip=10, max_seconds=10.0,
                 standing_height_m=0.05135, height_tolerance_m=0.002, hold_seconds=1.0, stability=None,
                 action_mode="target", reward_mode="rising", action_rate=3.0,
                 initial_state_mode="fixed", model_path=None):
        # 一次 step 保持同一动作 frame_skip 个物理步；max_seconds 是回合时长上限。
        # 若物理步长为 0.001 秒、frame_skip=10，通常每 0.01 秒决策一次。
        super().__init__()
        if type(frame_skip) is not int or frame_skip < 1:
            raise ValueError("frame_skip 必须为正整数")
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds 必须为正有限数")
        # sim 管理物理仿真，detector 判断是否连续稳定站立了足够长时间。
        if any(not np.isfinite(v) or v <= 0 for v in
               (standing_height_m, height_tolerance_m, hold_seconds)):
            raise ValueError("目标高度、容差和保持时长必须为正有限数")
        if action_mode not in ('target', 'rate') or reward_mode != 'rising':
            raise ValueError('未知动作或奖励模式')
        if not np.isfinite(action_rate) or action_rate <= 0:
            raise ValueError('动作变化率必须为正有限数')
        self.action_mode, self.reward_mode, self.action_rate = action_mode, reward_mode, action_rate
        self.standing_height_m = standing_height_m
        self.stability = dict(DEFAULT_STABILITY if stability is None else stability)
        # 兼容已保存的 rising 配置；旧高度奖励参数不再使用。
        self.stability.pop('fallen_height_m', None)
        self.stability.pop('coefficient', None)
        if set(self.stability) != set(DEFAULT_STABILITY) or any(
                not np.isfinite(v) or v <= 0 for v in self.stability.values()):
            raise ValueError('稳定奖励配置必须完整且数值为正有限数')
        if initial_state_mode not in ('fixed', 'four_directions'):
            raise ValueError('未知初始状态模式')
        self.initial_state_mode = initial_state_mode
        self.sim = Simulation(save_fallen_pose=False, model_path=model_path)
        self.fallen_poses = {'right': self.sim._fallen_qpos.copy()}
        if initial_state_mode == 'four_directions':
            for direction in DIRECTIONS:
                if direction not in self.fallen_poses:
                    # 多面接触有微小角速度抖动：连续 0.5 秒低于 0.005 rad/s。
                    self.sim._prepare_fallen_pose(direction, angular_tolerance=.005)
                    self.fallen_poses[direction] = self.sim._fallen_qpos.copy()
            self.sim._fallen_qpos = self.fallen_poses['right'].copy()
        self.detector = HeightSuccessDetector(standing_height_m, height_tolerance_m, hold_seconds, {
            'linear_speed_m_s': self.stability['max_linear_speed'],
            'angular_speed_rad_s': self.stability['max_angular_speed'],
            'joint_speed_rad_s': self.stability['max_joint_speed'],
        })
        self.detector.speed_limits['tilt_deg'] = 5.
        self.frame_skip = frame_skip
        # 监控位置、速度、加速度的数值异常。
        self.bad_warnings = [
            mujoco.mjtWarning.mjWARN_BADQPOS,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC,
        ]
        # 时间上限换算为物理步数并向上取整；不是智能体调用 step 的次数。
        self.max_steps = int(np.ceil(max_seconds / self.sim.model.opt.timestep))
        # nu 是执行器数量（当前为 2），动作均归一化到 [-1, 1]。
        # target 编码绝对目标角度；rate 编码目标变化率，不是力矩。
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

    def viewer_state(self):
        """传输第一个子进程的画面状态，避免跨进程共享 MuJoCo 对象。"""
        return (self.sim.data.qpos.copy(), self.sim.data.qvel.copy(),
                self.sim.data.ctrl.copy())

    def action_from_targets(self, targets):
        """物理关节目标（弧度）转换为环境动作；不改动录制时序。"""
        return (
            2 * (np.asarray(targets, dtype=float) - self.low) / (self.high - self.low)
            - 1
        )

    def _measure(self):
        metrics = measure(self.sim, self.detector.config)
        metrics['joint_speed_rad_s'] = float(np.linalg.norm(self.sim.data.qvel[self.vadr]))
        return metrics

    def _reward_terms(self):
        s = self.stability
        penalty = (.4 * np.clip(self.metrics['linear_speed_m_s'] / s['linear_scale'], 0, 1)
                   + .4 * np.clip(self.metrics['angular_speed_rad_s'] / s['angular_scale'], 0, 1)
                   + .2 * np.clip(self.metrics['joint_speed_rad_s'] / s['joint_scale'], 0, 1))
        orientation = (1 + np.cos(np.radians(self.metrics['tilt_deg']))) / 2
        height_error = min(abs(self.metrics['height_m'] - self.standing_height_m) / .03, 2.)
        # 接近直立且达到目标高度时才增强低速惩罚，给起身所需的摆动留出空间。
        gate = orientation ** 4 * np.exp(-height_error ** 2)
        return {
            'motion_penalty': float(penalty),
            'reward_rate': float(-2 * (1 - orientation) - height_error
                                 - .15 * gate * penalty
                                 + float(self.detector.result()['currently_stable'])),
        }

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
            "task": "rising_stable",
            "fallen_direction": self.fallen_direction,
            **self._reward_terms(),
            "elapsed_seconds": self.physics_steps * self.sim.model.opt.timestep,
        }

    def reset(self, *, seed=None, options=None):
        """开始新回合，返回（初始观测，附加信息）。"""
        # 使用环境随机数采样，让相同 seed 重现相同的方向序列。
        super().reset(seed=seed)
        # 清除上一回合的物理状态、成功记录和计数，从侧倒姿态重新开始。
        requested = (options or {}).get('direction')
        available = DIRECTIONS if self.initial_state_mode == 'four_directions' else ('right',)
        if requested is not None and requested not in available:
            raise ValueError(f'当前模式不支持倒地方向：{requested}')
        self.fallen_direction = (requested if requested is not None
                                 else str(self.np_random.choice(available)))
        self.sim._fallen_qpos = self.fallen_poses[self.fallen_direction].copy()
        self.sim.reset("fallen")
        self.detector.reset()
        self.metrics = self._measure()
        self.detector.update(self.metrics, self.sim.data.time)
        # 物理步数从零开始；上一目标归一化后写入观测，表达 rate 积分的初态。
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
        # 超出 [-1, 1] 的动作截到边界，再按所选模式更新目标角度。
        action = np.clip(action, -1.0, 1.0)
        # rate 按控制周期积分一次目标，其余物理步保持该目标；限制的不是实际关节速度。
        # target 才直接映射：-1 为下限，+1 为上限，0 为中点。
        if self.action_mode == 'rate':
            target = self.sim.data.ctrl + action * self.action_rate * self.frame_skip * self.sim.model.opt.timestep
            self.sim.data.ctrl[:] = np.clip(target, self.low, self.high)
        else:
            self.sim.data.ctrl[:] = self.low + (action + 1) * 0.5 * (self.high - self.low)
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
            self.metrics = self._measure()
            self.detector.update(self.metrics, self.sim.data.time)
            # 累计姿态、高度、运动和稳定状态的奖励。
            terms = self._reward_terms()
            reward += terms['reward_rate'] * self.sim.model.opt.timestep
            # terminated 表示姿态、高度与低速条件连续满足保持时长。
            terminated = self.detector.first_success_time is not None
            # truncated 表示时间耗尽；若同一步成功，则优先判成功。
            truncated = self.physics_steps >= self.max_steps and not terminated
            if terminated or truncated:
                break
        if terminated:
            # 成功后额外奖励一次。
            reward += 20.0
        # 缓存本次动作、结束标记和最新观测，为下一次调用做准备。
        # rate 观测保存实际限幅后的目标编码，而不是本次输入的变化率动作。
        self.previous_action = self.action_from_targets(self.sim.data.ctrl) if self.action_mode == "rate" else action.copy()
        self._done = terminated or truncated
        self.last_observation = self._observation()
        return (
            self.last_observation.copy(),
            float(reward),
            terminated,
            truncated,
            self._info(),
        )
