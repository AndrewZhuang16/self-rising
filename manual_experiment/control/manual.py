"""手动实验入口，由 mjpython 启动。"""
import multiprocessing as mp
import queue
import time
import numpy as np
import mujoco
from manual_experiment.control.simulation import Simulation
from manual_experiment.ui.panel import run_panel
from manual_experiment.control.trajectory import Trajectory


def apply_target(sim, value):
    """用户拖动滑块时发送电机指令并恢复物理步进。"""
    index, degrees = value
    sim.data.ctrl[index] = np.clip(np.radians(degrees),
                                  *sim.model.actuator_ctrlrange[index])
    return False  # paused


def nudge_target(sim, value):
    """在仿真当前目标上增减角度，避免重置后使用界面旧值。"""
    index, delta = value
    return apply_target(sim, (index, np.degrees(sim.data.ctrl[index]) + delta))


def main():
    from mujoco import viewer as mujoco_viewer
    sim = Simulation()
    trajectory = Trajectory(sim)
    ctx = mp.get_context('spawn')
    commands, updates = ctx.Queue(), ctx.Queue(maxsize=20)
    panel = ctx.Process(target=run_panel, args=(commands, updates), daemon=True)
    panel.start()
    paused, speed, running = True, 1., True
    last_update = 0.
    revision = 0
    def publish(state):
        try:
            updates.put_nowait(state)
        except queue.Full:
            pass
    try:
        with mujoco_viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer.cam.lookat[:] = sim.data.subtree_com[sim.base]
            viewer.cam.distance = .55
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
            while running and viewer.is_running() and panel.is_alive():
                start = time.monotonic()
                with viewer.lock():
                    try:
                        while True:
                            action, value = commands.get_nowait()
                            revision += 1
                            try:
                                if action == 'quit':
                                    running = False
                                elif action == 'target':
                                    if trajectory.playback is not None:
                                        raise ValueError('回放中不能手动控制，请先重置')
                                    paused = apply_target(sim, value)
                                elif action == 'nudge':
                                    if trajectory.playback is not None:
                                        raise ValueError('回放中不能手动控制，请先重置')
                                    paused = nudge_target(sim, value)
                                elif action == 'reset':
                                    trajectory.cancel()
                                    sim.reset(value)
                                    paused = True
                                elif action == 'record':
                                    trajectory.start()
                                    paused = False
                                    publish({'message': '录制中：已恢复侧倒起点，请操作起身，站稳后停止保存。'})
                                elif action == 'stop_record':
                                    path = trajectory.save()
                                    paused = True
                                    publish({'message': f'录制已保存：{path.name}；已暂停。'})
                                elif action == 'replay':
                                    trajectory.replay()
                                    paused = False
                                    publish({'message': '正在重新仿真最近录制；结束后自动暂停。'})
                                elif action == 'pause':
                                    paused = value
                                elif action == 'speed':
                                    speed = value
                                elif action == 'save':
                                    sim.save()
                                    publish({'message': '姿态已保存到 manual_experiment/data/poses/manual.json（不包含速度）。'})
                                elif action == 'load':
                                    trajectory.cancel()
                                    sim.load()
                                    paused = True
                                    publish({'message': '姿态已加载，速度清零，当前暂停。'})
                            except (OSError, ValueError, KeyError, TypeError) as error:
                                publish({'message': str(error)})
                    except queue.Empty:
                        pass
                    if not paused:
                        result = trajectory.step()
                        if result:
                            paused = True
                            publish({'message': result})
                        if not (np.isfinite(sim.data.qpos).all() and np.isfinite(sim.data.qvel).all()):
                            paused = True
                            publish({'message': '物理状态异常，已暂停，请重置。'})
                    if start - last_update > .1:
                        publish({**sim.status(), 'paused': paused, 'revision': revision,
                                 'mode': '录制中' if trajectory.recording is not None else
                                         ('回放中' if trajectory.playback is not None else '手动')})
                        last_update = start
                viewer.sync()
                time.sleep(max(0., .01 / speed - (time.monotonic() - start)))
    finally:
        publish({'close': True})
        panel.join(timeout=2)
        if panel.is_alive():
            panel.terminate()
            panel.join(timeout=2)
        commands.close()
        updates.cancel_join_thread()
        updates.close()
