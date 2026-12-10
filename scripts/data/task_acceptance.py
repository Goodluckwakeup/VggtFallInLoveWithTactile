"""独立物理末态检查；结果与人工验收/训练准入分开。
实体包含使用原始资产全部顶点，稳定性使用连续物理步而非末帧截图。
"""
import numpy as np
from scipy.spatial.transform import Rotation


def bottle_acceptance(rows,geometry,dt):
    cfg=geometry['task_config']['acceptance'];n=round(cfg['settle_duration_s']/dt)
    if len(rows)<n:return {'success':False,'reason':'insufficient settling samples'}
    tail=rows[-n:];poses=np.array([r['object_pose'] for r in tail])
    R=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
    world=np.einsum('nij,vj->nvi',R,geometry['target_vertices'])+poses[:,None,:3]
    fixture_R=Rotation.from_euler('z',geometry['fixture_yaw']).as_matrix()
    local=(world-geometry['fixture_position'])@fixture_R
    lower=np.asarray(cfg['interior_min_local_m']);upper=np.asarray(cfg['interior_max_local_m']);tol=cfg['geometry_tolerance_m']
    floor_gap=local[:,:,2].min(1)-lower[2]
    velocities=np.array([r['object_velocity'] for r in tail]);counts=np.array([r['contact_count'] for r in tail])
    checks={'whole_mesh_inside_cavity':bool(np.all(local>=lower-tol) and np.all(local<=upper+tol)),
      'floor_clearance_consistent_with_support':bool(floor_gap.min()>=-tol and floor_gap.max()<cfg['support_clearance_max_m']),
      'upright':bool(np.min(R[:,2,2])>=cfg['upright_dot_min']),
      'settled_velocity':bool(np.linalg.norm(velocities[:,:3],axis=-1).max()<cfg['linear_speed_max_m_s'] and np.linalg.norm(velocities[:,3:],axis=-1).max()<cfg['angular_speed_max_rad_s']),
      'fingers_released':bool(not counts.any()),'settle_phase':all(r['phase']=='settle' for r in tail)}
    return {'success':all(checks.values()),'checks':checks,'settle_duration_s':n*dt,
      'floor_clearance_range_m':[float(floor_gap.min()),float(floor_gap.max())],
      'minimum_upright_dot':float(R[:,2,2].min()),'final_object_pose':poses[-1].tolist(),
      'support_method':'whole mesh inside cavity, floor clearance and stability under gravity after finger release; not a measured shelf reaction force',
      'scope':'geometry/stability checks; collision-event and human review gates remain separate'}
