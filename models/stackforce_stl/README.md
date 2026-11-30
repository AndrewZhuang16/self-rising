# SelfRising 90S - 四件打印结构 / Four-part structure

本版本包含四个打印分件：底座、底盖、中间连杆、上部连杆。
以毫米为单位、100% 比例打印 01-04 号分件。整机参考仅用于查看装配位置，含四个结构件与两只舵机参考几何。

This version contains four printable parts: base, bottom cover, middle link and upper link.
Print parts 01-04 in millimetres at 100% scale. The assembled reference contains four structural parts and two servo reference geometries.

<table align="center">
<thead>
<tr>
<th align="center">编号 / No.</th>
<th align="center">零件 / Part</th>
<th align="center">文件 / File</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">1</td>
<td align="center">底座 / Base</td>
<td align="center"><a href="01-base.stl">01-base.stl</a></td>
</tr>
<tr>
<td align="center">2</td>
<td align="center">底盖 / Bottom cover</td>
<td align="center"><a href="02-bottom-cover.stl">02-bottom-cover.stl</a></td>
</tr>
<tr>
<td align="center">3</td>
<td align="center">中间连杆 / Middle link</td>
<td align="center"><a href="03-middle-link.stl">03-middle-link.stl</a></td>
</tr>
<tr>
<td align="center">4</td>
<td align="center">上部连杆 / Upper link</td>
<td align="center"><a href="04-upper-link.stl">04-upper-link.stl</a></td>
</tr>
</tbody>
</table>

打印设计采用 GPL-3.0-only，见 COPYING。外购舵机参考几何保留原有来源说明。
The modified printable designs use GPL-3.0-only; see COPYING. Purchased servo reference geometry retains its original provenance.

[查看整机装配参考 / Open assembled reference](https://github.com/Deng-ge-open-source/RL_SelfRisingRobot_StackForce/blob/main/hardware/stl/SelfRising-90S-assembled.stl)

## 本地动力学模型（2026-11-30）

`robot.xml` 由 `tools/build_stackforce_model.py` 生成，四个 STL 保持原文件。
装配参考为上游 `hardware/step/SelfRising-90S-assembled.stp` 和
`docs/images/selfrising-assembled.png`。参考文件的 Git blob 分别为
`1ddc2d6b77516b4eb205ba1b149edaed09e19976`、
`4492d609859f90dee92c7f297514520246637dbb`。装配时保留毫米到米的 0.001 缩放，
底盖绕 X 轴旋转 90°，放置在 Z=-6.1 mm。上部连杆绕 Z 轴旋转 90°，
上移 41 mm；去除整机参考约 0.56° 的轻微倾斜，并对齐关节中心。
两轴分别沿整机 X、Y 方向，中心高度为 26.3 mm、67.3 mm（相对底座 STL 原点）。
这是按装配参考拟合的仿真装配，实物轴心与零位尚未测量校准。

用户确认的参数：

| 部分 | 质量 | 说明 |
| --- | --- | --- |
| 底座及底盖 | 28.4 g | 按网格实体体积分配到两个固定零件 |
| 中间连杆 | 8.0 g | 不含另计的舵机 |
| 上部空心连杆 | 5.5 g | 保留 STL 空心结构计算惯量 |
| 两只 MG90S | 各 13.9 g | 一只固定于底座，另一只随中间连杆运动 |
| 总计 | 69.7 g | 无电池、主控附加质量 |

两轴直立为 0 rad，对应舵机控制中点 90°；可用目标范围暂定 ±90°。
打印件惯量由三角网格有符号四面体积分计算，再按实测重量归一化，
假定每个打印件材料分布均匀。舵机用简化盒体外形和均匀盒体惯量。

5 V 供电暂用 [TowerPro 的 4.8 V 规格](https://towerpro.com.tw/product/mg90s-3/)近似：
堵转扭矩 1.8 kgf·cm（约 0.1765 N·m），空载速度 0.10 s/60°。
模型采用带扭矩限幅的 PD 位置驱动：kp=0.25 N·m/rad、kv=0.0239 N·m·s/rad，
kp/kv 约为 10.47 rad/s。PD 增益、关节阻尼和转子等效惯量是初始估计，
不能视为实测的舵机响应、持续扭矩或准确的扭矩—速度曲线。

接触采用桌面平面和摩擦系数 0.6（估计值）。外观使用原 STL，碰撞使用
底板、安装架和空心杆的盒体/胶囊分解，避免把整段空心结构的凸包当实体。
当前机器人内部自碰撞关闭，安装架局部采用简化包络；因此 ±90° 是用户设定的
关节行程，并非已经证明整段实物行程无干涉。螺丝、舵盘附加质量、线缆牵拉、
齿隙、供电跌落和热限制暂未单独建模。

运行与重新训练（在项目根目录）：

```sh
.venv/bin/python tools/build_stackforce_model.py
.venv/bin/python simulate.py --model models/stackforce_stl/robot.xml --headless --steps 5000
.venv/bin/python -m self_rising.training.train \
  --model models/stackforce_stl/robot.xml --timesteps 100000 --eval-episodes 4
```

`--model` 为新训练独立选择模型，旧模型及旧策略配置继续保留。
新模型的目标高度由直立零目标落稳后重新测量，约为整机质心距桌面 38.36 mm，
不沿用旧模型 51.35 mm。运行配置记录模型路径、签名及目标高度，评估时检查签名。
训练产物在 `runs/`，应结合对应的四方向评估结果判断是否学会起身。

## 首轮本地训练结果

2026-11-30，运行目录 `runs/stackforce_20261130_first/`。请求 100,000 步，
在 90,000 步周期评估四方向全部通过后提前停止。`final.zip` 保存后重新加载，
前、后、左、右各 1 个固定倒地起点均成功，平均首次成功时间
5.002 秒（包含连续 1 秒站稳）。具体结果见运行目录的
`evaluation.json`，策略为 `best.zip` 和 `final.zip`。

这是当前简化动力学与接触模型下的固定起点评估，不代表随机跌倒、
实物迁移或结构全行程无干涉已经验证。
