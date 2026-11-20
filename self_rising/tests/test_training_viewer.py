import unittest
from unittest.mock import MagicMock, patch

from self_rising.training.viewer import TrainingViewer


class TrainingViewerTest(unittest.TestCase):
    def test_refresh_close_and_early_stop(self):
        sim = MagicMock()
        callback = TrainingViewer(sim)
        window = MagicMock()
        with patch('mujoco.viewer.launch_passive', return_value=window):
            callback._on_training_start()
        with patch('self_rising.training.viewer.time.monotonic', side_effect=[1., 1.001, 1.1]):
            window.is_running.return_value = True
            self.assertTrue(callback._on_step())
            self.assertTrue(callback._on_step())
            self.assertTrue(callback._on_step())
        self.assertEqual(window.sync.call_count, 2)
        window.is_running.return_value = False
        self.assertFalse(callback._on_step())
        callback._on_training_end()
        callback.close()
        window.close.assert_called_once()

    def test_remote_state_only_fetches_first_environment(self):
        import numpy as np
        sim = MagicMock()
        vector = MagicMock()
        vector.env_method.return_value = [(np.zeros(9), np.zeros(8), np.zeros(2))]
        callback = TrainingViewer(sim, vector_env=vector)
        callback.viewer = MagicMock()
        with patch('self_rising.training.viewer.time.monotonic', return_value=1.), patch('mujoco.mj_forward') as forward:
            self.assertTrue(callback._on_step())
        vector.env_method.assert_called_once_with('viewer_state', indices=[0])
        forward.assert_called_once_with(sim.model, sim.data)
