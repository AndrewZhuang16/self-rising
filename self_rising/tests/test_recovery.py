import unittest
import numpy as np

from self_rising.envs.rising import RisingEnv
from self_rising.control.controller import RecoveryController


class ZeroPolicy:
    def predict(self, observation, deterministic=True):
        return np.zeros(2), None


class RecoveryTest(unittest.TestCase):
    def test_trigger_preserves_state_and_timeout_stops_simulation(self):
        env = RisingEnv(frame_skip=50, action_mode='rate')
        env.reset()
        c = RecoveryController(env, ZeroPolicy(), fall_seconds=.003, timeout=.005)
        original = env.sim.data.qpos.copy()
        for _ in range(3):
            self.assertTrue(c.tick())
        self.assertEqual(c.state, 'recovering')
        self.assertAlmostEqual(env.sim.data.time, .003)
        np.testing.assert_allclose(original, env.sim.data.qpos, atol=1e-5)
        while c.tick():
            pass
        self.assertEqual(c.failure_reason, 'recovery_timeout')
        stopped = env.sim.data.time
        self.assertFalse(c.tick())
        self.assertEqual(stopped, env.sim.data.time)
        env.close()

    def test_success_holds_target_without_ending_simulation(self):
        env = RisingEnv(frame_skip=50, action_mode='rate')
        env.sim.reset('upright')
        c = RecoveryController(env, ZeroPolicy())
        c._transition('recovering', 'test')
        for _ in range(2000):
            self.assertTrue(c.tick())
            if c.state == 'holding':
                break
        self.assertEqual(c.state, 'holding')
        self.assertEqual(c.events[-1]['reason'], 'standing_success')
        target = env.sim.data.ctrl.copy()
        t = env.sim.data.time
        for _ in range(100):
            self.assertTrue(c.tick())
        np.testing.assert_array_equal(target, env.sim.data.ctrl)
        self.assertGreater(env.sim.data.time, t)
        env.close()

    def test_invalid_action_faults_before_physics_step(self):
        class BadPolicy:
            def predict(self, observation, deterministic=True):
                return [np.nan, 0.], None
        env = RisingEnv()
        env.reset()
        c = RecoveryController(env, BadPolicy())
        c.state = 'recovering'
        self.assertFalse(c.tick())
        self.assertEqual(c.failure_reason, 'invalid_policy_action')
        self.assertEqual(env.sim.data.time, 0.)
        env.close()
