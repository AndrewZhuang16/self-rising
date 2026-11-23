"""加载 PPO 策略并在独立环境中评估。"""

import argparse
import time
import mujoco
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from self_rising.envs.rising import RisingEnv, DIRECTIONS


def evaluate(model, *, episodes=10, seed=1000, env_config=None, view=False):
    if episodes < 1:
        raise ValueError("episodes 必须为正整数")
    env = RisingEnv(**(env_config or {}))
    four_directions = env.initial_state_mode == 'four_directions'
    if four_directions and episodes < 4:
        raise ValueError('四方向评估至少需要 4 回合，确保覆盖所有方向')
    rows = []
    viewer = None
    if view:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(env.sim.model, env.sim.data)
        viewer.cam.distance = 0.55
        viewer.cam.lookat[:] = env.sim.data.subtree_com[env.sim.base]
    try:
        for episode in range(episodes):
            obs, info = env.reset(seed=seed + episode, options=(
                {'direction': DIRECTIONS[episode % 4]} if four_directions else None))
            total_reward = 0.0
            max_contacts = 0
            max_contact_force = 0.0
            done = False
            while not done:
                started = time.monotonic()
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                max_contacts = max(max_contacts, env.sim.data.ncon)
                # 控制采样时刻的接触力峰值；不是完整物理步的碰撞峰值。
                for contact in range(env.sim.data.ncon):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(env.sim.model, env.sim.data, contact, force)
                    max_contact_force = max(
                        max_contact_force, float(np.linalg.norm(force[:3]))
                    )
                done = terminated or truncated
                if viewer is not None:
                    if not viewer.is_running():
                        raise RuntimeError("查看器已关闭，评估未完成")
                    viewer.sync()
                    time.sleep(
                        max(
                            0.0,
                            env.frame_skip * env.sim.model.opt.timestep
                            - (time.monotonic() - started),
                        )
                    )
            rows.append(
                {
                    "episode": episode,
                    "seed": seed + episode,
                    "return": total_reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    **info,
                    "max_contacts_at_control_steps": max_contacts,
                    "max_contact_force_at_control_steps_n": max_contact_force,
                }
            )
    finally:
        if viewer is not None:
            viewer.close()
        env.close()
    successes = [row for row in rows if row["is_success"]]
    by_direction = {}
    for direction in dict.fromkeys(row['fallen_direction'] for row in rows):
        group = [r for r in rows if r['fallen_direction'] == direction]
        by_direction[direction] = {
            'episodes': len(group),
            'success_rate': sum(r['is_success'] for r in group) / len(group),
        }
    return {
        "by_direction": by_direction,
        "episodes": rows,
        "success_rate": len(successes) / episodes,
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_success_time_s": float(
            np.mean([r["first_success_time_s"] for r in successes])
        )
        if successes
        else None,
        "acceptance": {
            "episodes": episodes,
            "required_success_rate": 0.9,
            "passed": all(g["success_rate"] >= 0.9 for g in by_direction.values()),
        },
        "note": "各方向使用固定起点及确定性策略；四方向模式按前后左右循环覆盖，结果不代表扰动鲁棒性。",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--view", action="store_true", help="macOS 使用 mjpython 启动")
    args = parser.parse_args()
    run_directory = args.model.parent.parent if args.model.parent.name == "checkpoints" else args.model.parent
    run_config = json.loads((run_directory / "config.json").read_text())
    from manual_experiment.control.success import CONFIG

    if json.loads(CONFIG.read_text()) != run_config["success"]:
        raise ValueError("当前成功条件与训练快照不同")
    from manual_experiment.control.trajectory import Trajectory

    probe = RisingEnv(**run_config["env"])
    try:
        if (
            Trajectory(probe.sim).model_signature != run_config["model_signature"]
            or mujoco.__version__ != run_config["versions"]["mujoco"]
        ):
            raise ValueError("模型或 MuJoCo 版本与训练快照不同")
    finally:
        probe.close()
    model = PPO.load(args.model, device="cpu")
    result = evaluate(
        model,
        episodes=args.episodes,
        seed=args.seed,
        env_config=run_config["env"],
        view=args.view,
    )
    destination = args.output or args.model.parent / "evaluation.json"
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "episodes"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
