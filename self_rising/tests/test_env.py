import json
import unittest
import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env
from manual_experiment.control.trajectory import DIRECTORY, Trajectory
from manual_experiment.control.simulation import Simulation
from self_rising.envs.rising import RisingEnv


class EnvironmentTest(unittest.TestCase):
    def test_interface_and_random_episodes(self):
        env = RisingEnv(max_seconds=.2)
        check_env(env)
        env.action_space.seed(7)
        for _ in range(3):
            obs, _ = env.reset(seed=7)
            self.assertTrue(env.observation_space.contains(obs))
            done = False
            while not done:
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                self.assertTrue(np.isfinite(obs).all())
                self.assertTrue(np.isfinite(reward))
                done = terminated or truncated
            self.assertLessEqual(info['elapsed_seconds'], .2 + 1e-9)
            with self.assertRaises(RuntimeError):
                env.step(np.zeros(2))

    def test_success_demo_through_normal_action_interface(self):
        path = DIRECTORY / '20261120_165235_965498.json'
        demo = json.loads(path.read_text())
        # 原始录制每帧 10 个物理步，直接映射为 100 Hz 环境动作，无插值。
        self.assertEqual({f['steps'] for f in demo['frames']}, {10})
        env = RisingEnv(frame_skip=10)
        env.reset()
        reference = Simulation()
        trajectory = Trajectory(reference)
        trajectory.replay(path)  # 校验模型、版本和录制格式。
        np.testing.assert_allclose(env.sim.data.qpos, reference.data.qpos, atol=1e-12)
        for frame in demo['frames']:
            before = env.physics_steps
            _, _, terminated, truncated, info = env.step(env.action_from_targets(frame['ctrl']))
            reference.data.ctrl[:] = frame['ctrl']
            for _ in range(env.physics_steps - before):
                mujoco.mj_step(reference.model, reference.data)
                mujoco.mj_forward(reference.model, reference.data)
            np.testing.assert_allclose(env.sim.data.qpos, reference.data.qpos, atol=1e-10, rtol=0)
            np.testing.assert_allclose(env.sim.data.qvel, reference.data.qvel, atol=1e-10, rtol=0)
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info['first_success_time_s'], 5.708, places=6)
        env.reset()
        self.assertEqual(env.detector.stable_seconds, 0.)
        self.assertIsNone(env.detector.first_success_time)

    def test_invalid_actions_and_partial_time_limit(self):
        env = RisingEnv(max_seconds=.015)
        env.reset()
        for bad in ([0.], [np.nan, 0.]):
            with self.assertRaises(ValueError):
                env.step(bad)
        env.step([0., 0.])
        _, _, terminated, truncated, info = env.step([0., 0.])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(env.physics_steps, 15)

    def test_target_height_reward(self):
        env = RisingEnv()
        env.reset()
        low, high = env.fallen_height_m, env.standing_height_m
        for height, expected in [(low, 0), ((low + high) / 2, .5),
                                 (high, 1), (high + (high-low)/2, -.5),
                                 (high + 2*(high-low), -1)]:
            env.metrics['height_m'] = height
            self.assertAlmostEqual(env._height_reward(), expected)
        env.metrics['height_m'] = high
        env.metrics['tilt_deg'] = 90
        self.assertEqual(env._height_reward(), 1.)
