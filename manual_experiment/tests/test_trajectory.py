import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from manual_experiment.control.simulation import Simulation
from manual_experiment.control.trajectory import Trajectory


class TrajectoryTest(unittest.TestCase):
    def test_physics_replay_reproduces_recording(self):
        sim = Simulation()
        trajectory = Trajectory(sim)
        with tempfile.TemporaryDirectory() as folder, patch(
                'manual_experiment.control.trajectory.DIRECTORY', Path(folder)):
            trajectory.start()
            for targets in ([.6, -.4], [-.3, .8], [0., 0.]):
                sim.data.ctrl[:] = targets
                for _ in range(30):
                    trajectory.step()
            expected_qpos, expected_qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
            path = trajectory.save()
            sim.reset('upright')
            trajectory.replay(path)
            while trajectory.playback is not None:
                trajectory.step()
            np.testing.assert_allclose(sim.data.qpos, expected_qpos, atol=1e-10, rtol=0)
            np.testing.assert_allclose(sim.data.qvel, expected_qvel, atol=1e-10, rtol=0)
            trajectory.start()
            trajectory.step()
            trajectory.cancel()
            self.assertIsNone(trajectory.recording)
