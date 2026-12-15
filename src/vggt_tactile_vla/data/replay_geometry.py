"""回放几何契约解析：旧采集元数据与回放相机配置分离，严格验证整轨迹。"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .bench2dex_geometry import base_from_camera_raw
from .bench2dex_dataset import effective_definitions


class GeometryAlignmentError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__('No camera/FK geometry contract passes: '+json.dumps(report))


def _angle(a, b):
    return float(Rotation.from_matrix(a[:3,:3].T @ b[:3,:3]).magnitude())


def resolve_replay_geometry(f, robot, joint_names, *, profiles_path=None,
                            translation_tolerance_m=1e-3, rotation_tolerance_rad=1e-3):
    """返回固定世界基座、与图像外参配对的关节状态及证书。

    仅选择有来源的挂载参数及当前/前一帧 qpos；不拟合相机外参。
    先筛选候选，再对获选候选逐帧验证；失败明确拒绝，不放宽阈值。
    原始 state、action 与 tactile 标签不由此函数改写。
    """
    q=np.asarray(f['robot/qpos'][:]); n=len(q)
    if n<2: raise ValueError('At least two frames required for geometry validation')
    valid=np.asarray(f['frame_valid'][:],bool)&np.isfinite(q).all(-1)
    views=robot.spec['cameras'][1:]
    extrinsics={view:np.asarray(f['cameras/'+view+'/extrinsic_world_from_cam'][:]) for view in views}
    for values in extrinsics.values():
        if values.shape!=(n,4,4): raise ValueError('Camera/state frame counts differ')
        valid &= np.isfinite(values).all((1,2))
    indices=np.flatnonzero(valid)
    if len(indices)<2: raise ValueError('Insufficient valid camera/state frames')
    recorded={d['camera_id']:d for d in json.loads(f['meta/camera_definitions'][()])}
    definitions=effective_definitions(f)
    candidates=[('recorded_collection_metadata',definitions,None)]
    profiles_path=Path(profiles_path or Path(__file__).resolve().parents[3]/'configs/bench2dex/replay_camera_profiles.json')
    profile_document=json.loads(profiles_path.read_text())
    if robot.key in profile_document['profiles']:
        alternative=copy.deepcopy(definitions)
        for view in views:
            profile=profile_document['profiles'][robot.key][view]
            alternative[view]['parent_link']=profile['parent_link']
            for field in ('offset_xyz','offset_rpy'):
                # 保留本 episode 随机化增量，替换有版本来源的基础挂载参数。
                alternative[view][field]=np.asarray(profile[field])+np.asarray(definitions[view][field])-np.asarray(recorded[view][field])
        candidates.append(('official_replay_profile',alternative,profile_document['revision']))
    for variant in profile_document.get('profile_variants',{}).get(robot.key,[]):
        alternative=copy.deepcopy(definitions)
        for view in views:
            profile=variant['profile'][view]
            alternative[view]['parent_link']=profile['parent_link']
            for field in ('offset_xyz','offset_rpy'):
                alternative[view][field]=np.asarray(profile[field])+np.asarray(definitions[view][field])-np.asarray(recorded[view][field])
        candidates.append(('recovered_replay_profile:'+variant['id'],alternative,None))
    sampled=indices[np.unique(np.linspace(0,len(indices)-1,min(12,len(indices)),dtype=int))]
    reference_index=int(indices[0])
    reports=[]

    def assess(defs, offset, frames):
        aligned=np.maximum(np.arange(n)+offset,0)
        worst=dict(wrist_translation_m=0.,wrist_rotation_rad=0.,base_drift_translation_m=0.,base_drift_rotation_rad=0.)
        reference=None
        for t in np.unique(np.r_[reference_index,frames]):
            source=int(aligned[t])
            if not valid[source]: return None,None
            names,values=robot.urdf_states(joint_names,q[source]);tf=robot.fk(names,values)
            roots=[extrinsics[view][t]@np.linalg.inv(base_from_camera_raw(tf,defs[view])) for view in views]
            if reference is None: reference=roots[0]
            metrics=dict(wrist_translation_m=float(np.linalg.norm(roots[0][:3,3]-roots[1][:3,3])),
                         wrist_rotation_rad=_angle(roots[0],roots[1]),
                         base_drift_translation_m=float(np.linalg.norm(roots[0][:3,3]-reference[:3,3])),
                         base_drift_rotation_rad=_angle(reference,roots[0]))
            worst={k:max(worst[k],metrics[k]) for k in worst}
        return reference,worst

    def passes(metrics):
        return metrics is not None and all(v<=(translation_tolerance_m if k.endswith('_m') else rotation_tolerance_rad) for k,v in metrics.items())

    for source,defs,revision in candidates:
        for offset in (0,-1):
            base,metrics=assess(defs,offset,sampled)
            reports.append(dict(mount_source=source,qpos_frame_offset=offset,sampled_metrics=metrics))
            if not passes(metrics): continue
            base,full=assess(defs,offset,indices)
            if not passes(full):
                reports[-1]['full_metrics']=full
                continue
            aligned=np.maximum(np.arange(n)+offset,0)
            certificate=dict(status='full_valid_trajectory_passed',mount_source=source,profile_revision=revision,
                qpos_frame_offset=offset,initial_padding='repeat_first_qpos',validated_frames=len(indices),
                translation_tolerance_m=translation_tolerance_m,rotation_tolerance_rad=rotation_tolerance_rad,
                metrics=full,action_label_offset_changed=False,tactile_label_offset_changed=False,
                tactile_time_alignment_verified=False,rgb_exposure_alignment_verified=False,
                profile_manifest_sha256=hashlib.sha256(profiles_path.read_bytes()).hexdigest())
            return base,q[aligned].copy(),certificate
    raise GeometryAlignmentError(dict(robot=robot.key,status='rejected_geometry',candidates=reports))
