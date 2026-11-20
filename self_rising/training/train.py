"""最小 PPO 训练、检查点保存及加载后评估。"""

import argparse
from datetime import datetime
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from manual_experiment.control.success import CONFIG
from manual_experiment.control.trajectory import Trajectory
from self_rising.envs.rising import RisingEnv
from self_rising.training.evaluate import evaluate
from self_rising.training.viewer import TrainingViewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--view", action="store_true", help="显示训练画面；macOS 使用 mjpython")
    args = parser.parse_args()
    if args.timesteps < 1 or args.eval_episodes < 1:
        parser.error("timesteps 和 eval-episodes 必须为正整数")
    root = Path(__file__).resolve().parents[2]
    directory = args.output or root / "runs" / datetime.now().strftime(
        "ppo_%Y%m%d_%H%M%S_%f"
    )
    directory.mkdir(parents=True, exist_ok=False)
    env_config = {"frame_skip": 10, "max_seconds": 10.0}
    ppo_config = {
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 10,
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "policy_kwargs": {"net_arch": [64, 64]},
    }
    env = Monitor(
        RisingEnv(**env_config),
        str(directory / "episodes"),
        info_keywords=("is_success", "tilt_deg", "height_m", "stable_seconds"),
    )
    import mujoco
    import gymnasium
    import stable_baselines3
    import torch

    torch.set_num_threads(1)
    config = {
        "view": args.view,
        "seed": args.seed,
        "requested_timesteps": args.timesteps,
        "env": env_config,
        "ppo": ppo_config,
        "success": json.loads(CONFIG.read_text()),
        "model_signature": Trajectory(env.unwrapped.sim).model_signature,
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
    training_viewer = TrainingViewer(env.unwrapped.sim) if args.view else None
    try:
        model = PPO(
            "MlpPolicy", env, seed=args.seed, device="cpu", verbose=1, **ppo_config
        )
        model.set_logger(configure(str(directory), ["stdout", "csv"]))
        callback = CheckpointCallback(
            save_freq=10_000,
            save_path=str(directory / "checkpoints"),
            name_prefix="ppo",
        )
        callbacks = [callback, training_viewer] if training_viewer is not None else [callback]
        model.learn(total_timesteps=args.timesteps, callback=callbacks)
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
