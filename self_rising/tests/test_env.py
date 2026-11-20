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
        self.assertGreaterEqual(info['stable_seconds'], 1. - 1e-9)
        self.assertLess(abs(info['height_m'] - env.standing_height_m), .002)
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

    def test_rising_reward_penalizes_tilt_and_height_error(self):
        env = RisingEnv()
        env.reset()
        env.metrics.update(height_m=env.standing_height_m, tilt_deg=0.,
                           linear_speed_m_s=0., angular_speed_rad_s=0., joint_speed_rad_s=0.)
        self.assertAlmostEqual(env._reward_terms()['reward_rate'], 0.)
        env.metrics['tilt_deg'] = 90.
        self.assertAlmostEqual(env._reward_terms()['reward_rate'], -1.)
        env.metrics.update(tilt_deg=0., height_m=env.standing_height_m + .03)
        self.assertAlmostEqual(env._reward_terms()['reward_rate'], -1.)
        env.metrics['height_m'] = env.standing_height_m
        env.detector.update(env.metrics, 0.)
        self.assertAlmostEqual(env._reward_terms()['reward_rate'], 1.)

    def test_removed_reward_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            RisingEnv(reward_mode='height_stable')

    def test_height_only_hold_and_interruption(self):
        from self_rising.envs.height_success import HeightSuccessDetector
        d = HeightSuccessDetector(.05135, .002, 1.)
        good = {'height_m': .05135, 'tilt_deg': 90.}
        d.update(good, 0.)
        self.assertFalse(d.update(good, .999)['success'])
        d.update({'height_m': .06}, 1.)
        self.assertEqual(d.stable_seconds, 0.)
        d.update(good, 2.)
        self.assertTrue(d.update(good, 3.)['success'])
        d.reset()
        self.assertIsNone(d.first_success_time)

    def test_motion_penalty_is_gated_by_pose(self):
        env = RisingEnv()
        env.reset()
        env.metrics.update(height_m=env.standing_height_m, tilt_deg=0.,
                           linear_speed_m_s=.1, angular_speed_rad_s=1., joint_speed_rad_s=2.)
        self.assertAlmostEqual(env._reward_terms()['reward_rate'], -.15)
        env.metrics['tilt_deg'] = 90.
        self.assertAlmostEqual(env._reward_terms()['reward_rate'], -1. - .15 / 16)
        env.metrics.update(tilt_deg=0., linear_speed_m_s=0.,
                           angular_speed_rad_s=0., joint_speed_rad_s=0.)
        self.assertEqual(env._reward_terms()['reward_rate'], 0.)

    def test_shaking_interrupts_height_success(self):
        env = RisingEnv()
        d = env.detector
        good = dict(height_m=env.standing_height_m, linear_speed_m_s=0.,
                    angular_speed_rad_s=0., joint_speed_rad_s=0., tilt_deg=0.)
        for key in ('linear_speed_m_s', 'angular_speed_rad_s', 'joint_speed_rad_s'):
            d.reset()
            d.update(good, 0.)
            d.update(good, .9)
            d.update(dict(good, **{key: 10.}), 1.)
            self.assertEqual(d.stable_seconds, 0.)
            self.assertIsNone(d.first_success_time)
            d.update(good, 2.)
            self.assertTrue(d.update(good, 3.)['success'])

    def test_rate_actions_are_bounded_and_observation_tracks_target(self):
        env = RisingEnv(frame_skip=50, action_mode='rate', reward_mode='rising')
        obs, _ = env.reset()
        env.step([1., -1.])
        np.testing.assert_allclose(env.sim.data.ctrl, [.15, -.15], atol=1e-12)
        np.testing.assert_allclose(env.previous_action, env.action_from_targets(env.sim.data.ctrl))
        for _ in range(15):
            obs, _, terminated, truncated, _ = env.step([1., -1.])
            if terminated or truncated:
                break
        self.assertTrue(np.all(env.sim.data.ctrl <= env.high))
        self.assertTrue(np.all(env.sim.data.ctrl >= env.low))
        self.assertTrue(np.isfinite(obs).all())

    def test_rising_success_rejects_tilt_even_at_correct_height(self):
        env = RisingEnv(reward_mode='rising')
        d = env.detector
        metrics = dict(height_m=env.standing_height_m, linear_speed_m_s=0.,
                       angular_speed_rad_s=0., joint_speed_rad_s=0., tilt_deg=30.)
        d.update(metrics, 0.)
        self.assertFalse(d.update(metrics, 2.)['success'])
        metrics['tilt_deg'] = 0.
        d.update(metrics, 3.)
        self.assertTrue(d.update(metrics, 4.)['success'])
