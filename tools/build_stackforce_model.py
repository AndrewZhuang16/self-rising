"""Build the measured StackForce model; all geometry calculations use SI units."""
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'models/stackforce_stl'


def triangles(path):
    raw = path.read_bytes()
    count = struct.unpack_from('<I', raw, 80)[0]
    if len(raw) == 84 + 50 * count:
        dtype = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
        return np.frombuffer(raw[84:], dtype=dtype)['vertices'].astype(float) * .001
    return np.array([[float(x) for x in line.split()[1:]]
                     for line in raw.decode().splitlines()
                     if line.strip().startswith('vertex')]).reshape(-1, 3, 3) * .001


def mass_properties(vertices):
    """Signed tetrahedron integrals, retaining the hollow printed geometry."""
    a, b, c = vertices.transpose(1, 0, 2)
    volume = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6
    total = volume.sum()
    sums = a + b + c
    center = np.einsum('i,ij->j', volume, sums) / (4 * total)
    second = sum(np.einsum('ni,nj->nij', v, v) for v in (a, b, c))
    second += np.einsum('ni,nj->nij', sums, sums)
    second = np.einsum('n,nij->ij', volume, second) / (20 * total)
    covariance = second - np.outer(center, center)
    inertia = np.eye(3) * np.trace(covariance) - covariance
    if np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError('Invalid mesh mass properties')
    return abs(total), center, inertia


def numbers(value):
    return ' '.join(f'{x:.10g}' for x in np.asarray(value).ravel())


def annotate_xml(xml):
    """为生成的 MJCF 添加学习注释，不改变任何元素、属性或物理参数。"""
    notes = {
        '<mujoco ': """阅读顺序：全局设置 → 默认参数 → 网格资源 → 刚体装配树 → 舵机执行器。
本文件描述机器人和桌面的物理模型；训练奖励、观测和 PPO 参数在 Python 代码中。
单位：长度 m，质量 kg，时间 s，角度 rad，力矩 N·m，惯量 kg·m²。
例如 0.001 m = 1 mm，0.0139 kg = 13.9 g，π/2 rad ≈ 90°。
坐标：Z 向上；pos 的三个数依次是 x、y、z，一般相对所属或父 body 的局部坐标系。
quat 是姿态四元数，顺序 w x y z；1 0 0 0 表示不旋转。
装配树：世界 → foot（底座、底盖、下舵机）→ arm1（中间件、上舵机）→ arm2（上部空心杆）。
关节角均为 0 时是直立装配姿态；对应实物两只舵机的控制中点 90°。
由 tools/build_stackforce_model.py 生成；长期修改请同步到生成脚本。""",
        '<compiler ': '编译设置：角度使用弧度；autolimits 自动根据 range 等范围属性启用相应限幅。',
        '<option ': """物理步长 0.001 s，即每秒 1000 个物理步；这不是策略的决策频率。
implicitfast 是积分算法，适合此处带阻尼的位置驱动；重力沿世界 -Z，大小 9.81 m/s²。""",
        '<default>': '默认参数会被后续同类元素继承；某个元素显式写出的同名属性会覆盖默认值。',
        '<joint type=': """普通关节默认是 hinge（单轴转动），行程 -π/2 到 +π/2，即两边各 90°。
damping 是关节粘性阻尼，阻力矩约为 -damping × 角速度，单位 N·m·s/rad。
armature 是额外等效转动惯量，单位 kg·m²；这里是估计值，不是舵机质量。""",
        '<geom contype=': """碰撞默认值：contype/conaffinity 是位掩码，不是碰撞强度。
机器人为 1/2，桌面为 2/1，因此机器人能碰桌面，机器人各几何之间不发生自碰撞。
friction 依次为滑动、扭转、滚动摩擦参数；0.6 是桌面滑动摩擦的初始估计。
solref 的 0.01 和 1 分别是接触约束的时间常数（s）和阻尼比，控制接触软硬与耗散。""",
        '<position kp=': """位置舵机默认值：ctrl 是目标角度（rad），不是直接输入的力矩。
此处近似为 力矩 = kp ×（目标角度 - 实际角度）- kv × 角速度，再做力矩限幅。
kp 是位置增益（N·m/rad），kv 是速度阻尼（N·m·s/rad）；两者均为初始估计。
ctrlrange 限制目标角度 ±90°；forcerange 限制输出力矩 ±0.1765 N·m。
上限参考 MG90S 的 4.8 V 堵转扭矩，近似用于 5 V；不是持续可用力矩。
没有建模完整的电机电气、齿隙、温升和实测响应。""",
        '<asset>': """资源区只加载网格，不会自动把零件放进世界；后面 geom 的 mesh 属性才引用它。
STL 原始单位为 mm，scale 的 0.001 把三个方向都换算成 m。""",
        '<worldbody>': '世界坐标系中的固定物体和机器人；嵌套 body 表示随父刚体一起运动的装配关系。',
        '<light ': '灯光只影响显示：放在世界坐标 (0, -0.5, 1) m，朝 -Z 照射。',
        '<geom name="ground_collision"': """桌面是 z=0 的无限碰撞平面；plane 的 size 主要控制显示范围，不限制物理平面大小。
rgba 是红、绿、蓝、透明度，范围 0～1；最后一项 1 表示不透明。""",
        '<body name="foot"': """第一段刚体：底座 + 底盖 + 下方舵机外壳，合计 28.4 + 13.9 = 42.3 g。
这些零件之间没有关节，合为一个刚体；名称 foot 保留给现有控制与指标代码使用。
pos 给出模型初始基座位置；运行时自由关节允许它移动、翻倒，重置代码会重新贴地放置。""",
        '<freejoint': '自由基座：3 个平移自由度 + 3 个旋转自由度，不把底座固定在桌面上。',
        '<geom type="mesh" mesh="base"': """geom 是几何形状。此类 mesh 只负责外观：contype=conaffinity=0 禁止碰撞。
group=2 是查看器显示分组，不决定碰撞；mass=0 避免从外观几何重复推算质量。
实际质量和惯量由该 body 的 inertial 明确给出，碰撞由后面的简化几何承担。""",
        '<geom type="mesh" mesh="cover"': '底盖的装配变换：下移 6.1 mm，并绕 X 轴旋转 +90°，将打印坐标转为装配坐标。',
        '<geom name="servo1_case"': """下舵机的简化碰撞盒；pos 是盒体中心，box 的 size 是三个方向的半尺寸。
例如 size=0.01095 0.00595 0.0114，对应全尺寸 21.9 × 11.9 × 22.8 mm。
透明度为 0 只是看不见，仍可参与碰撞。紧随其后的深色盒只负责显示。""",
        '<geom name="base_plate"': '底座/底盖/安装架的简化碰撞盒；不直接使用整个 STL 的凸包，避免把空隙当作实心。',
        '<body name="arm1"': """第二段刚体：中间打印件 8 g + 上方舵机 13.9 g = 21.9 g。
未写 body 的 pos/quat，默认相对父坐标不平移、不旋转；关节轴心在 joint 的 pos 单独指定。
下舵机转动时，这一段及其子 body（上部杆）都会运动。""",
        '<joint name="servo1_joint"': """第一根转轴：在 arm1 局部坐标 z=26.3 mm，沿局部 X 轴旋转。
axis 是轴方向，pos 是轴线上一点；它们不是整个零件的平移量。
正转方向按右手定则，行程和阻尼继承 default 中的 joint。""",
        '<geom name="servo2_case"': '上舵机固定在 arm1 上，随中间件一起运动；透明盒负责碰撞，后面的深色盒负责外观。',
        '<geom name="middle_left"': '中间件 U 形支架：两侧壁和顶部横梁，分别用三个盒体近似，保留中间空隙。',
        '<geom name="upper_servo_mount"': '上舵机安装座与背部支撑的碰撞近似。',
        '<body name="arm2"': """第三段刚体：上部空心打印杆，质量 5.5 g。
相对 arm1 上移 41 mm、X 偏移 -0.05 mm，并绕 Z 轴旋转 +90°。
注意：这个固定装配旋转用于对齐零件，不是第二关节当前转了 90°。""",
        '<joint name="servo2_joint"': """第二根转轴：沿 arm2 的局部 X 轴；由于上面的装配旋转，它对应 arm1 的 Y 方向。
所以两个关节虽然都写 axis=1 0 0，实际装配后两轴互相垂直。
零关节角时轴心高度为 41 + 26.3 = 67.3 mm（相对底座原点），行程仍为 ±90°。""",
        '<geom name="upper_left"': '上部件的 U 形连接支架，碰撞近似同样拆成两侧壁和横梁。',
        '<geom name="rod_0_0"': """四根细杆分别建碰撞胶囊，避免用实心长盒填满空心框架。
capsule 是圆柱加两端半球；fromto 的前 3 个数和后 3 个数是杆中心线两端坐标。
这里 size=0.001 仅表示半径 1 mm；长度由 fromto 决定。""",
        '<geom name="top_y_-0.008"': '上端框架的四条边，使用薄盒表示；所有碰撞盒的 size 都是半尺寸。',
        '<actuator>': """执行器区：把控制输入绑定到两个关节；增益、目标范围和力矩范围继承 default/position。
data.ctrl[0] 控制下舵机，data.ctrl[1] 控制上舵机，单位都是 rad。
例如 ctrl=[0, 0] 表示两关节回直立零位；π/4 表示对应关节目标 +45°。
给目标角度不代表关节立即到位，它仍受惯量、重力、接触、阻尼和力矩上限影响。""",
    }
    inertial_notes = {
        'foot': '本刚体质量 0.0423 kg，已经包含底座、底盖和下舵机；不包含子 body 的质量。',
        'arm1': '本刚体质量 0.0219 kg，已经包含中间件和上舵机；不包含上部杆的质量。',
        'arm2': '本刚体质量 0.0055 kg，只包含上部打印件；全机器人总质量为 0.0697 kg。',
    }
    output = []
    body_name = None
    for line in xml.splitlines():
        text = line.lstrip()
        indent = line[:len(line) - len(text)]
        for name in inertial_notes:
            if text.startswith(f'<body name="{name}"'):
                body_name = name
        note = next((value for prefix, value in notes.items() if text.startswith(prefix)), None)
        if text.startswith('<inertial '):
            note = inertial_notes[body_name] + """
inertial 的 pos 是该刚体重心，相对当前 body 坐标；不是关节位置，也不是整机重心。
fullinertia 的顺序是 Ixx Iyy Izz Ixy Ixz Iyz，是重心处、按 body 轴表达的惯量张量。
前三项描述绕各轴转动的惯性，后三项描述不同轴之间的耦合；交叉项可以为负。
这些数由网格体积分与实测质量估算，再合并舵机盒体惯量，不建议逐项凭感觉修改。"""
        if note:
            output.append(indent + '<!--')
            output.extend(indent + '  ' + part for part in note.splitlines())
            output.append(indent + '-->')
        output.append(line)
    return '\n'.join(output)


def main():
    model = ET.Element('mujoco', model='stackforce_90s_measured')
    ET.SubElement(model, 'compiler', angle='radian', autolimits='true')
    ET.SubElement(model, 'option', timestep='0.001', integrator='implicitfast', gravity='0 0 -9.81')
    default = ET.SubElement(model, 'default')
    ET.SubElement(default, 'joint', type='hinge', range='-1.57079632679 1.57079632679', damping='.0003', armature='.000001')
    # Robot/ground only: simplified neighbouring mounting parts intentionally overlap.
    ET.SubElement(default, 'geom', contype='1', conaffinity='2', friction='.6 .005 .0001', solref='.01 1')
    # kp / kv = 10.47 rad/s: approx 4.8 V no-load speed. Force cap is stall torque.
    ET.SubElement(default, 'position', kp='.25', kv='.0239', ctrlrange='-1.57079632679 1.57079632679', forcerange='-.1765 .1765')
    assets = ET.SubElement(model, 'asset')
    files = ['01-base.stl', '02-bottom-cover.stl', '03-middle-link.stl', '04-upper-link.stl']
    for name, file in zip(['base', 'cover', 'middle', 'upper'], files):
        ET.SubElement(assets, 'mesh', name=name, file=file, scale='.001 .001 .001')
    world = ET.SubElement(model, 'worldbody')
    ET.SubElement(world, 'light', pos='0 -0.5 1', dir='0 0 -1')
    ET.SubElement(world, 'geom', name='ground_collision', type='plane', size='1 1 .1', contype='2', conaffinity='1', rgba='.78 .76 .7 1')
    base = ET.SubElement(world, 'body', name='foot', pos='0 0 .0071')
    ET.SubElement(base, 'freejoint')

    def visual(body, mesh, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
        ET.SubElement(body, 'geom', type='mesh', mesh=mesh, pos=numbers(pos), quat=numbers(quat), contype='0', conaffinity='0', group='2', rgba='.8 .25 .18 1', mass='0')

    def box(body, name, center, half, rgba='.8 .25 .18 0'):
        ET.SubElement(body, 'geom', name=name, type='box', pos=numbers(center), size=numbers(half), rgba=rgba, group='3', mass='0')

    def inertial(body, components):
        mass = sum(c[0] for c in components)
        center = sum(m * p for m, p, _ in components) / mass
        inertia = sum(i + m * (np.eye(3) * np.dot(p-center, p-center) - np.outer(p-center, p-center)) for m, p, i in components)
        ET.SubElement(body, 'inertial', mass=str(mass), pos=numbers(center), fullinertia=numbers([inertia[0,0], inertia[1,1], inertia[2,2], inertia[0,1], inertia[0,2], inertia[1,2]]))

    def mesh_component(file, mass, rotation=np.eye(3), translation=np.zeros(3)):
        _, center, inertia = mass_properties(triangles(DIRECTORY / file))
        return mass, rotation @ center + translation, mass * rotation @ inertia @ rotation.T

    def servo(body, name, center, half):
        center, half = np.array(center), np.array(half)
        box(body, name, center, half)
        ET.SubElement(body, 'geom', type='box', pos=numbers(center), size=numbers(half), rgba='.18 .19 .21 1', contype='0', conaffinity='0', group='2', mass='0')
        return .0139, center, np.diag(.0139 / 3 * np.array([half[1]**2 + half[2]**2, half[0]**2 + half[2]**2, half[0]**2 + half[1]**2]))

    # Bottom cover STEP placement: rotate +90 degrees around X, translate Z=-6.1 mm.
    cover_r = np.array([[1,0,0], [0,0,-1], [0,1,0]])
    volumes = [mass_properties(triangles(DIRECTORY / f))[0] for f in files[:2]]
    masses = .0284 * np.array(volumes) / sum(volumes)
    visual(base, 'base')
    visual(base, 'cover', (0,0,-.0061), (np.sqrt(.5),np.sqrt(.5),0,0))
    s1 = servo(base, 'servo1_case', (.00385,0,.025925), (.01095,.00595,.0114))
    inertial(base, [mesh_component(files[0], masses[0]), mesh_component(files[1], masses[1], cover_r, np.array([0,0,-.0061])), s1])
    box(base, 'base_plate', (0,0,-.0018), (.03,.03,.0018))
    box(base, 'cover_plate', (0,0,-.00485), (.03,.03,.00125))
    box(base, 'base_mount', (.00755,0,.00415), (.00925,.006,.00085))
    box(base, 'base_mount_end', (.0178,0,.024), (.001,.006,.013))

    middle = ET.SubElement(base, 'body', name='arm1')
    ET.SubElement(middle, 'joint', name='servo1_joint', axis='1 0 0', pos='0 0 .0263')
    visual(middle, 'middle')
    s2 = servo(middle, 'servo2_case', (-.00005,.00055,.066925), (.00595,.01095,.0114))
    inertial(middle, [mesh_component(files[2], .008), s2])

    def bracket(body, prefix):
        box(body, prefix+'_left', (-.01338,0,.0305), (.001,.009,.0135))
        box(body, prefix+'_right', (.0208,0,.0305), (.001,.009,.0135))
        box(body, prefix+'_bridge', (.00371,0,.042), (.01809,.009,.002))
    bracket(middle, 'middle')
    box(middle, 'upper_servo_mount', (0,.00325,.047), (.006,.00825,.001))
    box(middle, 'upper_servo_back', (0,.0125,.062), (.006,.001,.016))

    # STEP #31: upper rotates approximately 90 degrees around Z and translates 41 mm.
    # Remove the reference's 0.56 degree lean; align its pivot with the middle shaft.
    upper_pos = np.array([-.00005,0,.041])
    upper = ET.SubElement(middle, 'body', name='arm2', pos=numbers(upper_pos), quat=numbers([np.sqrt(.5),0,0,np.sqrt(.5)]))
    ET.SubElement(upper, 'joint', name='servo2_joint', axis='1 0 0', pos='0 0 .0263')
    visual(upper, 'upper')
    inertial(upper, [mesh_component(files[3], .0055)])
    bracket(upper, 'upper')
    for i,x in enumerate([-.00429,.01171]):
        for j,y in enumerate([-.008,.008]):
            ET.SubElement(upper, 'geom', name=f'rod_{i}_{j}', type='capsule', fromto=numbers([x,y,.044,x,y,.132]), size='.001', rgba='.8 .25 .18 0', group='3', mass='0')
    for y in [-.008,.008]:
        box(upper, f'top_y_{y}', (.00371,y,.132), (.008,.001,.001))
    for x in [-.00429,.01171]:
        box(upper, f'top_x_{x}', (x,0,.132), (.001,.008,.001))
    actuators = ET.SubElement(model, 'actuator')
    for i in [1,2]:
        ET.SubElement(actuators, 'position', name=f'servo{i}_pos', joint=f'servo{i}_joint')
    ET.indent(model)
    # 注释作为独立行插入；移除注释后字节与原始生成结果一致。
    xml = ET.tostring(model, encoding='unicode')
    (DIRECTORY / 'robot.xml').write_text(annotate_xml(xml))
    print('Wrote', DIRECTORY / 'robot.xml')


if __name__ == '__main__':
    main()
