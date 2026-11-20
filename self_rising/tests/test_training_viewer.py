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
