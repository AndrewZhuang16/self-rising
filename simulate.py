"""最小 MuJoCo 仿真入口，不使用上游运行器或策略。"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parent / "models/self_rising/robot.xml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL, help="MJCF 模型路径")
    parser.add_argument("--headless", action="store_true", help="无窗口运行")
    parser.add_argument("--steps", type=int, default=2000, help="无窗口仿真步数")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps 必须为非负整数")

    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"MuJoCo {mujoco.__version__}: nq={model.nq}, nv={model.nv}, nu={model.nu}")

    # 两路位置执行器的目标角度（弧度）；后续在这里接入自己的控制器。
    data.ctrl[:] = 0.0
    if args.headless:
        for _ in range(args.steps):
            mujoco.mj_step(model, data)
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            raise RuntimeError("仿真状态出现非有限值")
        print(f"完成 {args.steps} 步，仿真时间 {data.time:.3f} 秒")
        return

    from mujoco import viewer as mujoco_viewer

    with mujoco_viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = data.subtree_com[1]
        viewer.cam.distance = 0.55
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
