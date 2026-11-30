"""Physical invariants and reset/action checks for the measured robot."""
import unittest
from pathlib import Path
import mujoco
import numpy as np
from manual_experiment.control.metrics import measure
from manual_experiment.control.simulation import Simulation
from manual_experiment.control.trajectory import Trajectory
from self_rising.envs.rising import RisingEnv

MODEL = Path(__file__).resolve().parents[2] / 'models/stackforce_stl/robot.xml'


class StackforceModelTest(unittest.TestCase):
    def test_mass_limits_and_standing_reference(self):
        sim = Simulation(False, MODEL)
        self.assertAlmostEqual(sim.model.body_mass.sum(), .0697)
        np.testing.assert_allclose(sim.model.jnt_range[1:], [[-np.pi/2, np.pi/2]] * 2)
        np.testing.assert_allclose(sim.model.actuator_forcerange, [[-.1765, .1765]] * 2)
        sim.reset('upright')
        for _ in range(2000):
            mujoco.mj_step(sim.model, sim.data)
        mujoco.mj_forward(sim.model, sim.data)
        metrics = measure(sim)
        self.assertLess(metrics['tilt_deg'], 1)
        self.assertLess(metrics['linear_speed_m_s'], .001)
        self.assertAlmostEqual(metrics['height_m'], .03836, delta=.0005)
        old = Simulation(False)
        self.assertNotEqual(Trajectory(sim).model_signature, Trajectory(old).model_signature)

    def test_four_resets_and_saturated_actions(self):
        env = RisingEnv(model_path=MODEL, standing_height_m=.03836,
                        initial_state_mode='four_directions', max_seconds=.3,
                        frame_skip=50)
        try:
            for direction in ['front', 'back', 'left', 'right']:
                obs, _ = env.reset(options={'direction': direction})
                self.assertTrue(np.isfinite(obs).all())
                self.assertGreater(measure(env.sim)['tilt_deg'], 80)
                for _ in range(6):
                    obs, reward, terminated, truncated, _ = env.step(np.array([1., -1.]))
                    self.assertTrue(np.isfinite(obs).all())
                    self.assertTrue(np.isfinite(reward))
                    self.assertTrue(np.all(np.abs(env.sim.data.actuator_force) <= .1765 + 1e-8))
                    if terminated or truncated:
                        break
        finally:
            env.close()
