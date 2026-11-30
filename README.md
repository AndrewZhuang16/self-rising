# MuJoCo 两关节机器人自主起身

这个项目用于学习：如何让一个带自由基座、两个关节的机器人，从倒地状态通过关节与地面的支撑自主起身。项目自行实现了手动实验、Gymnasium 环境、PPO 训练与评估，以及持续仿真的恢复控制器；仅复用上游 MJCF 模型和六个 STL 网格。

## 从这里开始

| 想做什么 | 阅读入口 |
| --- | --- |
| 理解状态、动作、成功条件和训练过程 | [学习指南](docs/学习指南.md) |
| 安装环境、手动实验、训练、评估和自动恢复 | [操作手册](docs/操作手册.md) |
| 查看模型出处和使用许可 | [模型来源](models/self_rising/SOURCE.md)、[许可](models/self_rising/LICENSE.md)、[第三方声明](models/self_rising/THIRD-PARTY-NOTICES.md) |

建议按“最小仿真 → 手动实验 → 环境 reset/step → PPO → 持续恢复”的顺序学习。第一次不必训练，先看已有策略的动作。

## 快速体验

项目通过 `pyproject.toml` 和 `uv.lock` 管理依赖，在项目根目录执行 `uv sync --locked` 即可准备环境。

以下命令在项目根目录执行，假设已按[操作手册](docs/操作手册.md#1-准备环境)安装依赖。

```sh
# 无窗口检查模型能否正常运行
.venv/bin/python simulate.py --headless --steps 5000

# 手动控制机器人（macOS 图形桌面）
./manual_experiment/run.command

# 观看已有四方向策略；需要本地保留对应 runs 目录
.venv/bin/mjpython -m self_rising.training.evaluate \
  runs/ppo_20261123_165536_601757/best.zip --episodes 4 --view \
  --output /tmp/rising_visual_evaluation.json
```

## 使用实测 StackForce 结构重新训练

新模型使用 `models/stackforce_stl` 的四个打印件及两只 MG90S，总质量 69.7 g，
两关节直立零位、行程 ±90°。装配、质量来源及尚待校准的碰撞/驱动参数见
[新模型说明](models/stackforce_stl/README.md#本地动力学模型2026-11-30)。

```sh
.venv/bin/python simulate.py --model models/stackforce_stl/robot.xml --headless --steps 5000
.venv/bin/python -m self_rising.training.train \
  --model models/stackforce_stl/robot.xml --timesteps 100000 --eval-episodes 4
```

新训练自动测量新模型的直立质心高度；评估及续训沿用运行目录保存的配置。
未指定 `--model` 时仍使用原模型，原有演示命令不变。

## 项目结构

```text
simulate.py                 最小模型加载与物理步进
models/self_rising/         MJCF、网格、来源和许可
manual_experiment/
  control/simulation.py     模型状态、直立/倒地重置、静态姿态存档
  control/manual.py         手动实验主循环与面板消息处理
  control/trajectory.py     动作录制和物理回放
  control/metrics.py        高度、倾角、基座速度
  control/success.py        手动回放的成功判定
  ui/panel.py               Tk 控制面板
  analyze.py                无窗口回放分析
  data/                     姿态与动作录制
  tests/                    手动实验测试
self_rising/
  envs/rising.py            17 维观测、动作转换、奖励、回合管理
  envs/height_success.py    训练用高度容差及姿态/低速判定
  training/train.py        PPO、续训、并行采样、保存
  training/validation.py   周期评估、最佳策略和提前停止
  training/evaluate.py     独立加载与分方向评估
  training/viewer.py       训练画面回调
  control/controller.py    保持 → 倒地检测 → 起身 → 保持状态机
  control/run.py           持续仿真入口
  tests/                   环境、训练画面及恢复控制测试
configs/success.json        手动回放判定配置（不等同于训练全部阈值）
runs/                       各次训练的策略、配置和日志
```

## 当前进展与边界

已实现手动录制/回放、固定及四方向起点、PPO 训练/续训/评估、持续恢复控制。当前新训练默认使用四方向固定倒地姿态、20 Hz 目标变化率动作。

本地 `runs/ppo_20261123_165536_601757/` 的 `best_evaluation.json` 和 `evaluation.json` 均记录前、后、左、右各 1 回合成功，平均首次成功时间约 3.970 秒（包含 1 秒站稳）。这是已有结果，本次整理文档没有重训或重新评估。

此前实验记录还包含四方向持续恢复后的保持，以及一次有限外力矩扰动恢复；这类记录不能代表任意动态跌倒均可恢复。固定起点、确定性策略的重复评估也不能证明扰动鲁棒性。图形交互、长期稳定范围与实物参数一致性仍需验证。

旧的阶段计划、step 专题和训练后建议已合并到上述两份指南；当前行为以代码和每次运行保存的 `config.json` 为准。
