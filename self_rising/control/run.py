"""持续仿真：倒地检测、PPO 自动起身、冻结位置目标保持。"""
import argparse
import json
from pathlib import Path
import time

import mujoco
from stable_baselines3 import PPO

from manual_experiment.control.success import CONFIG
from manual_experiment.control.trajectory import Trajectory
from self_rising.envs.rising import RisingEnv, DIRECTIONS
from self_rising.control.controller import RecoveryController


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=60., help='运行仿真秒数')
    parser.add_argument('--start', choices=('upright', *DIRECTIONS), default='upright')
    parser.add_argument('--output', type=Path, help='独立 JSON 报告路径')
    parser.add_argument('--fall-angle', type=float, default=60.)
    parser.add_argument('--fall-seconds', type=float, default=.3)
    parser.add_argument('--settle-speed', type=float, default=1., help='恢复前线/角速度上限，分别为 m/s、rad/s')
    parser.add_argument('--timeout', type=float, default=10.)
    args = parser.parse_args()
    import math
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('seconds 必须为正有限数')
    if not args.model.is_file():
        parser.error(f'模型不存在：{args.model}')
    directory = args.model.parent.parent if args.model.parent.name == 'checkpoints' else args.model.parent
    config = json.loads((directory / 'config.json').read_text())
    env = RisingEnv(**config['env'])
    viewer = None
    samples = []
    try:
        if (json.loads(CONFIG.read_text()) != config['success']
                or Trajectory(env.sim).model_signature != config['model_signature']
                or mujoco.__version__ != config['versions']['mujoco']):
            raise ValueError('模型、成功配置或 MuJoCo 版本与训练快照不一致')
        policy = PPO.load(args.model, device='cpu')
        if args.start == 'upright':
            env.sim.reset('upright')
        else:
            env.reset(options={'direction': args.start})
        controller = RecoveryController(env, policy, fall_angle=args.fall_angle,
                                        fall_seconds=args.fall_seconds,
                                        settle_speed=args.settle_speed, timeout=args.timeout)
        if not args.headless:
            from mujoco import viewer as mj_viewer
            viewer = mj_viewer.launch_passive(env.sim.model, env.sim.data)
            viewer.cam.distance = .55
            viewer.cam.lookat[:] = env.sim.data.subtree_com[env.sim.base]
            print('可通过查看器 Ctrl + 鼠标右键拖动机体施加外力，观察自动恢复。')
        next_display = 0.
        last_event = 0
        dt = env.sim.model.opt.timestep
        # 外层主循环：运行到指定仿真时长、关闭窗口或控制器故障为止。
        # 每次 tick 内完成状态判断、必要的策略推理及一个物理步。
        while env.sim.data.time < args.seconds:
            if viewer is not None and not viewer.is_running():
                break
            started = time.monotonic()
            if viewer is None:
                running = controller.tick()
            else:
                # 防止查看器线程与控制线程同时修改 MuJoCo 状态。
                with viewer.lock():
                    running = controller.tick()
            # 日志约 10 Hz 采样；状态切换事件单独完整记录。
            if env.sim.data.time >= next_display or not running:
                samples.append(controller.status())
                next_display = env.sim.data.time + .1
            if len(controller.events) > last_event:
                for event in controller.events[last_event:]:
                    print(json.dumps(event, ensure_ascii=False))
                last_event = len(controller.events)
            # tick 返回 False 表示故障，立即停止推进并输出最后状态。
            if not running:
                break
            if viewer is not None:
                # 画面约 30 Hz 刷新，与物理步进及 20 Hz 策略推理解耦。
                if int(env.sim.data.time / dt) % 33 == 0:
                    viewer.sync()
                # 图形模式按现实时间限速；无窗口模式尽快运行。
                time.sleep(max(0., dt - (time.monotonic() - started)))
        report = {'model': str(args.model.resolve()), 'settings': vars(args).copy(),
                  'events': controller.events, 'final': controller.status(), 'samples': samples,
                  'note': '保持为冻结位置目标；不代表已经验证长期稳定或任意跌倒恢复。'}
        report['settings'] = {k: str(v) if isinstance(v, Path) else v for k, v in report['settings'].items()}
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(report['final'], ensure_ascii=False, indent=2))
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == '__main__':
    main()
