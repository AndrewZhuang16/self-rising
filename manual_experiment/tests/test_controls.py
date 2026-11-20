"""检查滑块对应的实际控制路径和物理响应。"""
import unittest
import mujoco
import numpy as np
from manual_experiment.control.manual import apply_target
from manual_experiment.control.simulation import Simulation


class ManualControlsTest(unittest.TestCase):
    def test_slider_resumes_and_moves_each_joint(self):
        for pose in ('fallen', 'upright'):
            for joint in range(2):
                with self.subTest(pose=pose, joint=joint):
                    sim = Simulation()
                    sim.reset(pose)
                    before = sim.status()['angles'][joint]
                    paused = apply_target(sim, (joint, 45))
                    self.assertFalse(paused, '滑块操作后必须恢复仿真')
                    if not paused:
                        for _ in range(500):
                            mujoco.mj_step(sim.model, sim.data)
                    after = sim.status()['angles'][joint]
                    self.assertGreater(abs(after - before), 5., '实际关节必须产生可见运动')
                    self.assertTrue(np.isfinite(sim.data.qpos).all())
                    print(f'{pose} joint{joint+1}: {before:.1f} -> {after:.1f} deg')

    def test_target_is_clipped(self):
        sim = Simulation()
        apply_target(sim, (0, 200))
        self.assertAlmostEqual(sim.data.ctrl[0], sim.model.actuator_ctrlrange[0, 1])


if __name__ == '__main__':
    unittest.main()
