"""以物理步运行的倒地检测、策略恢复和位置目标保持状态机。"""
import numpy as np
import mujoco


class RecoveryController:
    def __init__(self, env, policy, *, fall_angle=60., fall_seconds=.3,
                 settle_speed=1., timeout=10.):
        values = (fall_angle, fall_seconds, settle_speed, timeout)
        if any(not np.isfinite(v) or v <= 0 for v in values) or fall_angle >= 180:
            raise ValueError('控制阈值必须为正有限数，倒地角小于 180 度')
        self.env, self.policy = env, policy
        self.fall_angle, self.fall_seconds = fall_angle, fall_seconds
        self.settle_speed, self.timeout = settle_speed, timeout
        # holding：位置目标保持；recovering：PPO 起身；fault：停止推进仿真。
        self.state = 'holding'
        self.fallen_time = 0.
        self.recovery_steps = 0
        self.events = []
        self.failure_reason = None
        self.hold_target = env.sim.data.ctrl.copy()
        self.env.detector.reset()
        self.env.metrics = env._measure()

    def _transition(self, state, reason):
        self.events.append({'time_s': float(self.env.sim.data.time),
                            'from': self.state, 'to': state, 'reason': reason})
        self.state = state

    def _fault(self, reason):
        self.failure_reason = reason
        self._transition('fault', reason)
        # 故障后调用方停止物理推进，保留现场供检查。
        return False

    def tick(self):
        """推进一个物理步；故障返回 False，不再推进。不会重置物理状态。"""
        if self.state == 'fault':
            return False
        env, sim = self.env, self.env.sim
        dt = sim.model.opt.timestep
        # 1. 读取动作执行前的倾斜、高度、基座速度和关节速度。
        env.metrics = env._measure()
        # 2. 站立保持：执行器保持固定目标，同时检测是否持续倒地。
        if self.state == 'holding':
            # 倾角超限才累加仿真时间；恢复到阈值内立即清零。
            self.fallen_time = (self.fallen_time + dt
                                if env.metrics['tilt_deg'] > self.fall_angle else 0.)
            sim.data.ctrl[:] = self.hold_target
            # 超过持续时间且运动速度低于门槛，才允许开始恢复。
            if (self.fallen_time + 1e-12 >= self.fall_seconds
                    and env.metrics['angular_speed_rad_s'] <= self.settle_speed
                    and env.metrics['linear_speed_m_s'] <= self.settle_speed):
                # 只清零成功计时和策略控制计数，不改变当前物理姿态/速度。
                env.detector.reset()
                env.detector.update(env.metrics, sim.data.time)
                env.previous_action = env.action_from_targets(sim.data.ctrl)
                self.recovery_steps = 0
                self._transition('recovering', 'fallen_and_settled')
        # 3. 自动起身：进入状态时立即推理，此后每 frame_skip 个物理步推理。
        # 当前模型 dt=0.001 s、frame_skip=50，即 20 Hz；其余物理步保持目标。
        # 此处独立使用 if，使上面刚切入 recovering 的本步也能执行策略。
        if self.state == 'recovering' and self.recovery_steps % env.frame_skip == 0:
            env.previous_action = env.action_from_targets(sim.data.ctrl)
            # 复用训练时的 17 维观测，确定性推理只执行模型，不进行学习。
            action, _ = self.policy.predict(env._observation(), deterministic=True)
            action = np.asarray(action, dtype=float)
            if action.shape != env.action_space.shape or not np.isfinite(action).all():
                return self._fault('invalid_policy_action')
            action = np.clip(action, -1., 1.)
            # rate 动作为目标变化率：旧目标 + 动作 × 3 rad/s × 0.05 s。
            # 兼容 target 模式；两种模式最终都限制在执行器允许角度内。
            if env.action_mode == 'rate':
                target = sim.data.ctrl + action * env.action_rate * env.frame_skip * dt
            else:
                target = env.low + (action + 1.) * .5 * (env.high - env.low)
            sim.data.ctrl[:] = np.clip(target, env.low, env.high)
        # 4. 真正推进一个 MuJoCo 物理步，并刷新位置、接触等派生量。
        # 比较警告累计次数，识别本次步进新发生的数值异常。
        warnings = [sim.data.warning[w].number for w in env.bad_warnings]
        mujoco.mj_step(sim.model, sim.data)
        mujoco.mj_forward(sim.model, sim.data)
        if (not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all()
                or any(sim.data.warning[w].number > n for w, n in zip(env.bad_warnings, warnings))):
            return self._fault('numerical_instability')
        # 5. 用步进后的真实状态更新站稳计时；任一成功条件中断会清零计时。
        env.metrics = env._measure()
        env.detector.update(env.metrics, sim.data.time)
        if self.state == 'recovering':
            self.recovery_steps += 1
            # 高度、倾角及三项低速条件连续达标（训练配置默认 1 秒）才完成。
            if env.detector.first_success_time is not None:
                # 冻结成功时的目标，保持控制从同一目标接管，避免突然跳变。
                self.hold_target = sim.data.ctrl.copy()
                self.fallen_time = 0.
                self._transition('holding', 'standing_success')
            # 成功与超时同一步发生时，优先按成功处理；超时不自动重试。
            elif self.recovery_steps * dt + 1e-12 >= self.timeout:
                return self._fault('recovery_timeout')
        return True

    def status(self):
        return {'time_s': float(self.env.sim.data.time), 'state': self.state,
                'failure_reason': self.failure_reason, **self.env.metrics,
                'stable_seconds': self.env.detector.stable_seconds}
