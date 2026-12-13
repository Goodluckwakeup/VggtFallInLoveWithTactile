"""验证跨机器人接口的关键语义：关节顺序、缺指、任务平衡和掩码。"""
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from vggt_tactile_vla.data.bench2dex_interfaces import select_names,QuantileNormalizer,load_interfaces,RobotInterface
from vggt_tactile_vla.data.bench2dex_multitask import TaskBalancedBatchSampler
from vggt_tactile_vla.models.robot_action_interface import RobotActionProjection
ROOT=Path(__file__).resolve().parents[1]


def test_registry_has_all_twelve_and_missing_fingers():
    robots=load_interfaces(ROOT/'configs/bench2dex/embodiments.json','/unused')
    assert len(robots)==12
    assert {r.action_dim for r in robots.values()}=={24,26,30,38,46,48,52,58,60}
    for key in ['multi_panda_with_allegro','multi_xarm7_with_leap']:
        assert robots[key].finger_valid[:,:4].all()
        assert not robots[key].finger_valid[:,4].any()


def test_joint_order_not_array_position_and_collision_rejected():
    assert select_names(['joint_1_0','elbow','joint_0_0'],['joint_0.0','elbow'])==[2,1]
    with pytest.raises(ValueError):select_names(['joint.0','joint_0'],['joint_0'])
    with pytest.raises(ValueError):select_names(['a'],['missing'])


def test_normalization_is_robot_specific_and_reversible():
    one=QuantileNormalizer(np.array([0.,2.]),np.array([1.,2.]))
    x=np.array([[.3,2.],[1.5,2.]],np.float32)
    assert np.allclose(one.unnormalize(one.normalize(x)),x,atol=1e-6)
    assert one.normalize(x)[1,0]>1 # 不偷偷裁剪动作标签。
    with pytest.raises(ValueError):QuantileNormalizer(np.ones(2),np.zeros(2))


def test_expand_runtime_order_and_mimic_chain(tmp_path):
    (tmp_path/'robot.urdf').write_text('''<robot name="x">
      <joint name="m2" type="revolute"><mimic joint="m1" multiplier="2"/></joint>
      <joint name="m1" type="revolute"><mimic joint="a" multiplier="3" offset="1"/></joint>
    </robot>''')
    robot=RobotInterface('r',dict(action_dim=1,active_joint_names=['a'],urdf='robot.urdf',sites=[[None]*5]*2),tmp_path)
    output=robot.expand_action(np.array([[2.]]),['m2','passive','a','m1'],np.array([0.,7.,0.,0.]))
    assert np.array_equal(output,[[14.,7.,2.,7.]])


def test_sampler_homogeneous_and_task_balanced_with_resume():
    groups={('taskA','robot1'):{'g1':[0,1],'g2':[2]},('taskB','robot2'):{'g3':list(range(3,1003))},('taskB','robot3'):{'g4':[1003]}}
    batches=list(TaskBalancedBatchSampler(groups,4,1000))
    a=sum(max(x)<=2 for x in batches)
    assert 440<a<560 # 任务 B 多示范/多机器人也不能淹没任务 A。
    assert all(max(x)<=2 or min(x)>=3 and max(x)<1003 or set(x)=={1003} for x in batches)
    assert list(TaskBalancedBatchSampler(groups,4,1000,start_batch=973))==batches[973:]


def test_robot_heads_ignore_padding_and_only_selected_head_gets_grad():
    incoming=RobotActionProjection({'r1':2,'r2':4},8,'input');outgoing=RobotActionProjection({'r1':2,'r2':4},8,'output')
    incoming.select('r1');outgoing.select('r1')
    x=torch.randn(2,3,4);changed=x.clone();changed[...,2:]=10000
    assert torch.equal(incoming(x),incoming(changed))
    y=outgoing(incoming(x));assert y.shape==(2,3,4);assert y[...,2:].count_nonzero()==0
    y.sum().backward();assert incoming.heads['r1'].weight.grad is not None;assert incoming.heads['r2'].weight.grad is None
    with pytest.raises(ValueError):incoming.select('unknown')
