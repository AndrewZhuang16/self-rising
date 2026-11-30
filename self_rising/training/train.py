"""最小 PPO 训练、检查点保存及加载后评估。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from manual_experiment.control.simulation import Simulation

from manual_experiment.control.success import CONFIG
from manual_experiment.control.trajectory import Trajectory
from self_rising.envs.rising import RisingEnv, DEFAULT_STABILITY
from self_rising.training.evaluate import evaluate
from self_rising.training.viewer import TrainingViewer
from self_rising.training.validation import ValidationCallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="新训练使用的 MJCF；续训沿用快照")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=1, help="并行采样环境数，默认 1")
    parser.add_argument("--initial-state-mode", choices=('fixed', 'four_directions'),
                        default=None, help="新训练默认四方向；续训沿用原配置")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="从 final.zip 或检查点继续训练；timesteps 为新增步数")
    parser.add_argument("--view", action="store_true", help="显示训练画面；macOS 使用 mjpython")
    args = parser.parse_args()
    if args.timesteps < 1 or args.eval_episodes < 1 or args.n_envs < 1:
        parser.error("timesteps 和 eval-episodes 必须为正整数")
    root = Path(__file__).resolve().parents[2]
    directory = args.output or root / "runs" / datetime.now().strftime(
        "ppo_%Y%m%d_%H%M%S_%f"
    )
    directory.mkdir(parents=True, exist_ok=False)
    # 训练默认值在此定义，与直接构造 RisingEnv() 的 fixed/target/100 Hz 不同。
    env_config = {"frame_skip": 50, "max_seconds": 10.0,
                  "standing_height_m": 0.05135, "height_tolerance_m": 0.002, "hold_seconds": 1.0, "stability": dict(DEFAULT_STABILITY),
                  "initial_state_mode": args.initial_state_mode or "four_directions",
                  "action_mode": "rate", "reward_mode": "rising", "action_rate": 3.0}
    ppo_config = {
        "n_steps": 1024,
        "batch_size": 128,
        "n_epochs": 5,
        "learning_rate": 1e-4,
        "gamma": 0.995,
        "gae_lambda": 0.98,
        "clip_range": 0.15,
        "target_kl": 0.02,
        "ent_coef": 0.005,
        "policy_kwargs": {"net_arch": [64, 64]},
    }
    resume_config = None
    if args.resume is not None:
        args.resume = args.resume.resolve()
        if not args.resume.is_file():
            parser.error(f"模型不存在：{args.resume}")
        source = args.resume.parent
        if source.name == 'checkpoints':
            source = source.parent
        resume_config = json.loads((source / 'config.json').read_text())
        env_config = resume_config['env']
        ppo_config = resume_config['ppo']
        if args.initial_state_mode is not None and args.initial_state_mode != env_config.get('initial_state_mode', 'fixed'):
            parser.error('续训必须沿用原初始状态模式；切换方向模式请从头训练')
    if args.model is not None:
        if args.resume is not None:
            parser.error('续训沿用快照模型，不能同时指定 --model')
        env_config['model_path'] = str(args.model.resolve())
        probe_height = Simulation(save_fallen_pose=False, model_path=args.model)
        probe_height.reset('upright')
        import mujoco
        for _ in range(2000):
            mujoco.mj_step(probe_height.model, probe_height.data)
        mujoco.mj_forward(probe_height.model, probe_height.data)
        from manual_experiment.control.metrics import measure
        reference = measure(probe_height)
        if reference['tilt_deg'] > 5 or reference['linear_speed_m_s'] > .01:
            raise ValueError('新模型直立零位不稳定，不能自动设置训练目标高度')
        env_config['standing_height_m'] = reference['height_m']
    if env_config.get('initial_state_mode') == 'four_directions' and args.eval_episodes < 4:
        parser.error('四方向训练的 eval-episodes 至少为 4')
    # 每个工厂各自创建 MuJoCo 状态；spawn 子进程不共享可变的 model/data。
    def factory(rank):
        def build():
            return Monitor(RisingEnv(**env_config), str(directory / f"episodes_{rank}"),
                           info_keywords=("is_success", "fallen_direction", "tilt_deg", "height_m", "stable_seconds"))
        return build

    factories = [factory(rank) for rank in range(args.n_envs)]
    env = (SubprocVecEnv(factories, start_method='spawn') if args.n_envs > 1
           else DummyVecEnv(factories))
    probe = Simulation(save_fallen_pose=False, model_path=env_config.get('model_path'))
    import mujoco
    import gymnasium
    import stable_baselines3
    import torch

    torch.set_num_threads(1)
    config = {
        "view": args.view,
        "n_envs": args.n_envs,
        "seed": args.seed,
        "requested_timesteps": args.timesteps,
        "env": env_config,
        "ppo": ppo_config,
        "success": json.loads(CONFIG.read_text()),
        "model_signature": Trajectory(probe).model_signature,
        "versions": {
            "mujoco": mujoco.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
        },
        "evaluation": {
            "episodes": args.eval_episodes,
            "seed": args.seed + 1000,
            "required_success_rate": 0.9,
            "deterministic": True,
        },
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    training_viewer = TrainingViewer(probe, vector_env=env) if args.view else None
    try:
        if resume_config is not None:
            for key in ('success', 'model_signature', 'versions'):
                if config[key] != resume_config[key]:
                    raise ValueError(f'续训配置不兼容：{key}')
            model = PPO.load(args.resume, env=env, device='cpu', force_reset=True)
            model.set_random_seed(args.seed)
        else:
            model = PPO(
                "MlpPolicy", env, seed=args.seed, device="cpu", verbose=1, **ppo_config
            )
        starting_steps = model.num_timesteps
        config['resume_from'] = str(args.resume) if args.resume else None
        config['starting_timesteps'] = starting_steps
        (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        model.set_logger(configure(str(directory), ["stdout", "csv"]))
        # SB3 每次向量步进计作一次回调，但 num_timesteps 增加 n_envs，需折算保存频率。
        callback = CheckpointCallback(
            save_freq=max(10_000 // args.n_envs, 1),
            save_path=str(directory / "checkpoints"),
            name_prefix="ppo",
        )
        callbacks = [callback, ValidationCallback(directory, env_config)]
        if training_viewer is not None:
            callbacks.append(training_viewer)
        # 续训保留累计步数；总步数仍可能因 rollout 取整或回调提前停止而变化。
        model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=False)
        model.save(directory / "final.zip")
        # 加载磁盘策略后使用全新环境评估，验证保存/加载链路。
        loaded = PPO.load(directory / "final.zip", device="cpu")
        result = evaluate(
            loaded,
            episodes=args.eval_episodes,
            seed=args.seed + 1000,
            env_config=env_config,
        )
        result["actual_training_timesteps"] = model.num_timesteps
        result["additional_training_timesteps"] = model.num_timesteps - starting_steps
        (directory / "evaluation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"运行目录：{directory}\n评估成功率：{result['success_rate']:.0%}")
    finally:
        if training_viewer is not None:
            training_viewer.close()
        env.close()


if __name__ == "__main__":
    main()
