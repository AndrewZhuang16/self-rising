import unittest
import mujoco
from manual_experiment.control.success import SuccessDetector
from manual_experiment.control.metrics import measure
from manual_experiment.control.simulation import Simulation
from manual_experiment.control.trajectory import Trajectory, DIRECTORY


class SuccessTest(unittest.TestCase):
    def setUp(self):
        self.detector = SuccessDetector()
        self.good = dict(tilt_deg=5., height_m=.045,
                         linear_speed_m_s=.01, angular_speed_rad_s=.1)

    def test_boundaries_hold_interruption_invalid_and_reset(self):
        d = self.detector
        d.update(self.good, 0.)
        self.assertFalse(d.update(self.good, .999)['success'])
        self.assertTrue(d.update(self.good, 1.)['success'])
        for key in self.good:
            d.reset()
            d.update(self.good, 0.)
            d.update(self.good, .9)
            bad = dict(self.good, **{key: float('nan')})
            self.assertEqual(d.update(bad, .95)['stable_seconds'], 0.)
            d.update(self.good, 1.)
            self.assertFalse(d.update(self.good, 1.99)['success'])
        d.reset()
        self.assertIsNone(d.first_success_time)
        self.assertEqual(d.stable_seconds, 0.)

    def test_pause_and_time_reversal(self):
        d = self.detector
        d.update(self.good, 0.)
        for _ in range(20):
            self.assertFalse(d.update(self.good, 0.)['success'])
        d.update(self.good, .5)
        with self.assertRaises(ValueError):
            d.update(self.good, .1)

    def advance(self, sim, seconds):
        for _ in range(round(seconds / sim.model.opt.timestep)):
            mujoco.mj_step(sim.model, sim.data)
            mujoco.mj_forward(sim.model, sim.data)
            self.detector.update(measure(sim), sim.data.time)

    def test_fallen_physics_never_succeeds(self):
        sim = Simulation()
        self.detector.update(measure(sim), sim.data.time)
        self.advance(sim, 2.)
        self.assertIsNone(self.detector.first_success_time)

    def test_short_upright_then_physical_fall(self):
        sim = Simulation()
        sim.reset('upright')
        mujoco.mj_forward(sim.model, sim.data)
        self.detector.update(measure(sim), sim.data.time)
        self.advance(sim, .4)
        # 对底座施加初始角速度，后续自由物理演化；不是修改指标伪造失败。
        sim.data.qvel[3] = 8.
        mujoco.mj_forward(sim.model, sim.data)
        self.detector.update(measure(sim), sim.data.time)
        self.assertEqual(self.detector.stable_seconds, 0.)
        self.advance(sim, .5)
        self.assertGreater(measure(sim)['tilt_deg'], 5.)
        self.assertIsNone(self.detector.first_success_time)

    def test_user_recording_succeeds(self):
        sim = Simulation()
        trajectory = Trajectory(sim)
        trajectory.replay(DIRECTORY / "20261120_165235_965498.json")
        while trajectory.playback is not None:
            message = trajectory.step()
        self.assertIsNotNone(trajectory.detector.first_success_time)
        self.assertGreaterEqual(trajectory.detector.stable_seconds, 1.)
        self.assertIn('起身成功', message)
        trajectory.cancel()
        self.assertIsNone(trajectory.detector.first_success_time)
