"""起身指标：整机质心高度，以及底座质心的线速度和底座角速度。"""
import mujoco
import numpy as np


def measure(sim, config=None):
    """在 mj_forward 后读取；高度相对水平碰撞地面，单位为 m、m/s、rad/s。"""
    config = config or {'base_body': 'foot', 'ground_geom': 'ground_collision',
                        'height_reference': 'base_subtree_com'}
    if config['height_reference'] != 'base_subtree_com':
        raise ValueError('不支持的高度参考点')
    base = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, config['base_body'])
    ground = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, config['ground_geom'])
    if base <= 0 or ground < 0:
        raise ValueError('成功判定配置中的身体或地面不存在')
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY,
                            base, velocity, 0)
    # 高度取基座子树（整机）的质心；速度取基座身体，两者参考对象不同。
    # xmat[base, 8] 是局部 Z 轴与世界竖直轴的点积，裁剪避免 arccos 浮点越界。
    return {
        'tilt_deg': float(np.degrees(np.arccos(np.clip(sim.data.xmat[base, 8], -1, 1)))),
        'height_m': float(sim.data.subtree_com[base, 2] - sim.data.geom_xpos[ground, 2]),
        'linear_speed_m_s': float(np.linalg.norm(velocity[3:])),
        'angular_speed_rad_s': float(np.linalg.norm(velocity[:3])),
    }
