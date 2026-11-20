# MuJoCo 从零搭建

独立的 Python 3.12 + MuJoCo 3.17.0 环境，仅复用上游机器人的 MJCF 和六个 STL 网格。没有使用上游仿真运行器、训练环境或策略。

## 运行

在终端执行：

```sh
cd /Users/zhuanghao/workspace/mujoco
./run.command
```

也可以双击 `run.command` 打开窗口。macOS 的被动查看器使用虚拟环境中的 `mjpython` 启动。

无窗口验证：

```sh
.venv/bin/python simulate.py --headless --steps 5000
```

## 文件

- [PLAN.md](PLAN.md)：机器人倒地自主起身的学习路线、实施阶段和验收标准。
- [第二步.md](第二步.md)：手动成功后的动作采集、成功标准、环境和 PPO 实施顺序。
- `models/self_rising/robot.xml`：原始模型，包含自由基座、两个关节和地面。
- `models/self_rising/assets/`：六个 STL 网格。
- `models/self_rising/SOURCE.md`：模型出处及版本。
- `simulate.py`：自行编写的最小加载、物理步进和查看器入口。
- `requirements.txt`：直接依赖；`requirements.lock.txt`：本机安装版本快照。

模型的两个位置执行器依次控制 `servo1_joint` 和 `servo2_joint`，`data.ctrl` 是目标角度，单位为弧度。当前目标角度为零，没有平衡或自动起立逻辑；控制器、任务定义、奖励和训练流程均可从这里自行实现。

保留上游原始模型的惯量、碰撞和执行器参数。已验证模型加载及 5,000 步有限状态物理仿真；未验证这些参数与实物的一致性，也未验证自动起立效果。

## 手动起身实验

执行 `./manual_experiment/run.command`（或双击此文件），打开 MuJoCo 查看器和独立控制面板。原有 `./run.command` 仍运行最小仿真。

1. 初始为侧倒状态，默认暂停。拖动任意关节滑块会自动继续仿真，通过电机尝试撑地起身；也可以手动取消勾选“暂停”。
2. 使用“重置直立参考状态”了解关节运动方向，再使用“重置侧倒状态”开始重复实验。重置后默认暂停。
3. 勾选慢速，以 0.2 倍速度观察接触；查看实际角度、底座倾斜和电机力矩。
4. 保存有用的中间姿态，使用加载按钮恢复。保存位置为 `manual_experiment/data/poses/manual.json`，每次保存覆盖此文件；加载时速度清零，不是完整动态回放。
5. 关闭任意窗口即可结束实验。

侧倒初始状态会在每次启动时按当前模型重新生成：零目标角度控制下自然落地，速度足够小且连续保持 0.5 秒后，保存到 `manual_experiment/data/poses/fallen.json` 并缓存。之后点击侧倒重置或按 `R`，直接恢复缓存姿态，清零速度和仿真时间，保持暂停，不再从悬空位置跌落。若 10 秒仿真时间内未落稳，程序会报错。该文件是自动生成的参考快照，不覆盖手动保存的 `manual.json`。

倾斜角以底座局部 Z 轴与世界竖直方向的夹角定义：直立参考为 0°，侧倒从 90° 自然落稳后可能略有变化。直立参考尚不等同于已经定义好的强化学习成功标准。

滑块通过现有位置执行器驱动关节，保留模型中的角度和力矩限制。重置和加载才直接设置初始物理状态；正式验证起身时不要使用查看器的鼠标外力拖动功能。

代码按职责组织：

```text
manual_experiment/
  run.command / __main__.py         手动实验启动入口
  control/
    simulation.py                  模型加载、重置、姿态保存与状态读取
    manual.py                      查看器、物理步进与面板消息处理
  ui/
    panel.py                       独立进程的 Tk 控制面板
  data/poses/                      实验保存的姿态
  tests/                           控制响应回归检查
```

回归检查：`.venv/bin/python -m unittest discover -s manual_experiment/tests -v`。

控制面板需要 Python 的 Tk 支持（`tkinter`）。支持手动控制、静态姿态保存和动作序列录制/回放。

### 采集成功起身动作

1. 点击“开始录制”：自动重置到落稳侧倒状态并开始运行。
2. 使用滑块或键盘完成起身；站稳后继续运行至少 1 秒，再点击“停止录制并保存”。
3. 点击“回放最近录制”，确认能重复站起。回放结束自动暂停，并显示末状态误差；误差小只表示回放一致，不能代替起身成功判定。

每次录制保存为 `manual_experiment/data/trajectories/` 下独立的 JSON 文件。重置或加载静态姿态会取消当前未保存录制；暂停和慢速不会改变录制使用的仿真时序。回放期间手动关节指令会被拒绝，可重置退出回放。录制期间请只通过控制面板操作，不使用查看器外力拖动或修改物理参数；这类额外干预不在动作序列中。模型或 MuJoCo 版本变化后需要重新录制。

键盘控制：先点击控制面板，切换到英文输入法。`A / D` 减小/增大关节 1 目标，`J / L` 减小/增大关节 2 目标，每次 5°，按住可连续调整；配合 `Shift` 每次调整 1°。调整角度自动继续仿真，并保留 ±90° 限制。`空格` 暂停/继续，`R` 重置侧倒，`U` 重置直立。键盘操作以实际电机目标为基准，数值查看面板的“目标角度”；快捷键在控制面板获得焦点时有效。

## 重建环境

```sh
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python requirements.lock.txt
```

仅根据直接依赖安装时，使用 `uv pip install --python .venv/bin/python -r requirements.txt`。

### 最小强化学习环境

已实现 `self_rising.envs.rising.RisingEnv`：固定侧倒起点、两个归一化关节目标动作、100 Hz 控制、连续站稳 1 秒成功终止、10 秒超时截断。当前尚未接入 PPO 训练，详细观测、奖励和验证结果见 [第二步.md](第二步.md)。

```sh
.venv/bin/python -m unittest discover -s self_rising/tests
```
