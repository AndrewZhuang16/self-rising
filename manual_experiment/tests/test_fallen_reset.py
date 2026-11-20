"""自然落稳侧倒姿态的重置与静置验证。"""
import unittest
import mujoco
import numpy as np
from manual_experiment.control.simulation import Simulation


class FallenResetTest(unittest.TestCase):
    def test_repeatable_and_stable(self):
        sim = Simulation()
        initial = sim.data.qpos.copy()
        tilt = sim.status()['tilt']
        self.assertGreater(sim.data.ncon, 0)
        for _ in range(1000):
            mujoco.mj_step(sim.model, sim.data)
        self.assertLess(np.linalg.norm(sim.data.qpos[:3] - initial[:3]), .0001)
        self.assertLess(abs(sim.status()['tilt'] - tilt), .1)
        sim.reset('upright')
        sim.data.ctrl[:] = .5
        sim.reset('fallen')
        np.testing.assert_array_equal(sim.data.qpos, initial)
        np.testing.assert_array_equal(sim.data.qvel, 0)
        np.testing.assert_array_equal(sim.data.ctrl, 0)
        self.assertEqual(sim.data.time, 0)
