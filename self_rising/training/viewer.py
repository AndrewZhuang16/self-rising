"""以有限刷新频率显示训练中的物理状态，不限制训练步进速度。"""
import time

from stable_baselines3.common.callbacks import BaseCallback


class TrainingViewer(BaseCallback):
    def __init__(self, sim, vector_env=None):
        super().__init__()
        self.sim = sim
        self.vector_env = vector_env
        self.viewer = None
        self.last_sync = 0.

    def _on_training_start(self):
        from mujoco import viewer
        self.viewer = viewer.launch_passive(self.sim.model, self.sim.data)
        self.viewer.cam.distance = .55
        self.viewer.cam.azimuth = 135
        self.viewer.cam.elevation = -20
        self.viewer.cam.lookat[:] = self.sim.data.subtree_com[self.sim.base]
    def _on_step(self):
        if not self.viewer.is_running():
            return False
        now = time.monotonic()
        if now - self.last_sync >= 1 / 30:
            if self.vector_env is not None:
                import mujoco
                qpos, qvel, ctrl = self.vector_env.env_method('viewer_state', indices=[0])[0]
                with self.viewer.lock():
                    self.sim.data.qpos[:] = qpos
                    self.sim.data.qvel[:] = qvel
                    self.sim.data.ctrl[:] = ctrl
                    mujoco.mj_forward(self.sim.model, self.sim.data)
            self.viewer.cam.lookat[:] = self.sim.data.subtree_com[self.sim.base]
            self.viewer.sync()
            self.last_sync = now
        return True

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def _on_training_end(self):
        self.close()
