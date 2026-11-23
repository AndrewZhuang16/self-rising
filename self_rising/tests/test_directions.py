import unittest

import mujoco
import numpy as np

from self_rising.envs.rising import DIRECTIONS, RisingEnv
from self_rising.training.evaluate import evaluate


class DirectionTest(unittest.TestCase):
    def test_settled_states_and_seeded_sampling(self):
        env = RisingEnv(initial_state_mode='four_directions', max_seconds=.01)
        try:
            states = []
            for direction in DIRECTIONS:
                obs, info = env.reset(options={'direction': direction})
                states.append(env.sim.data.qpos.copy())
                self.assertEqual(info['fallen_direction'], direction)
                self.assertTrue(np.isfinite(obs).all())
                self.assertGreater(env.sim.data.ncon, 0)
                self.assertGreater(info['tilt_deg'], 45.)
                self.assertEqual(env.sim.data.time, 0.)
                np.testing.assert_array_equal(env.sim.data.qvel, 0.)
                # Restored states remain quiet under the zero targets used to settle them.
                for _ in range(100):
                    mujoco.mj_step(env.sim.model, env.sim.data)
                self.assertLess(np.max(np.abs(env.sim.data.qvel)), .002)
                _, _, _, _, final = env.step([0., 0.])
                self.assertEqual(final['fallen_direction'], direction)
            self.assertEqual(len({tuple(q.round(6)) for q in states}), 4)
            expected_rng = np.random.default_rng(123)
            expected = [str(expected_rng.choice(DIRECTIONS)) for _ in range(100)]
            actual = [env.reset(seed=123 if i == 0 else None)[1]['fallen_direction']
                      for i in range(100)]
            self.assertEqual(actual, expected)
            replay = [env.reset(seed=123 if i == 0 else None)[1]['fallen_direction']
                      for i in range(100)]
            self.assertEqual(actual, replay)
            with self.assertRaises(ValueError):
                env.reset(options={'direction': 'invalid'})
        finally:
            env.close()

    def test_evaluation_covers_every_direction(self):
        class ZeroPolicy:
            def predict(self, observation, deterministic=True):
                return np.zeros(2), None

        config = dict(initial_state_mode='four_directions', max_seconds=.01)
        result = evaluate(ZeroPolicy(), episodes=4, env_config=config)
        self.assertEqual([r['fallen_direction'] for r in result['episodes']], list(DIRECTIONS))
        self.assertEqual(set(result['by_direction']), set(DIRECTIONS))
        self.assertFalse(result['acceptance']['passed'])
        with self.assertRaises(ValueError):
            evaluate(ZeroPolicy(), episodes=1, env_config=config)
