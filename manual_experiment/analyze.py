"""无窗口回放：python -m manual_experiment.analyze [录制路径]。"""
import argparse
import json
import mujoco
import numpy as np
from manual_experiment.control.simulation import Simulation
from manual_experiment.control.trajectory import Trajectory
from manual_experiment.control.metrics import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?')
    args = parser.parse_args()
    sim = Simulation()
    trajectory = Trajectory(sim)
    trajectory.replay(args.path)
    recording = trajectory.playback
    samples = []

    def sample():
        # mj_step 后刷新派生位置和速度，使各指标属于同一个物理时刻。
        mujoco.mj_forward(sim.model, sim.data)
        samples.append({'time_s': float(sim.data.time),
                        **measure(sim, trajectory.detector.config)})

    sample()
    trajectory.detector.reset()
    trajectory.detector.update(samples[0], sim.data.time)
    for frame in recording['frames']:
        sim.data.ctrl[:] = frame['ctrl']
        for _ in range(frame['steps']):
            mujoco.mj_step(sim.model, sim.data)
            sample()
            trajectory.detector.update(samples[-1], sim.data.time)
    duration = samples[-1]['time_s'] - samples[0]['time_s']
    tail = [row for row in samples if row['time_s'] >= samples[-1]['time_s'] - 1 - 1e-9]
    summary = {key: {'min': min(row[key] for row in tail),
                     'max': max(row[key] for row in tail)}
               for key in samples[0] if key != 'time_s'}
    print(json.dumps({'success_result': trajectory.detector.result(), 'duration_s': duration, 'initial': samples[0],
                      'tail_window_s': min(1., duration), 'tail_range': summary,
                      'final_qpos_error': float(np.max(np.abs(sim.data.qpos - recording['final_qpos']))),
                      'final_qvel_error': float(np.max(np.abs(sim.data.qvel - recording['final_qvel'])))},
                     indent=2))


if __name__ == '__main__':
    main()
