"""共享动作专家，机器人独立的输入/输出投影；padding 不参与物理动作。"""
import torch
from torch import nn


class RobotActionProjection(nn.Module):
    def __init__(self,dimensions,width,direction):
        super().__init__()
        if direction not in ('input','output') or not dimensions or min(dimensions.values())<=0:raise ValueError('invalid action interfaces')
        self.dimensions=dict(dimensions);self.max_dim=max(dimensions.values());self.direction=direction;self.robot=None
        self.heads=nn.ModuleDict({key:nn.Linear(d,width) if direction=='input' else nn.Linear(width,d) for key,d in dimensions.items()})
        self.out_features=width if direction=='input' else self.max_dim
    def select(self,key):
        if key not in self.heads:raise ValueError('explicit registered robot_key required')
        self.robot=key
    @property
    def weight(self):
        if self.robot is None:raise ValueError('select robot before reading action projection')
        return self.heads[self.robot].weight
    def forward(self,x):
        if self.robot is None:raise ValueError('select robot before projecting actions')
        head=self.heads[self.robot];dim=self.dimensions[self.robot]
        if self.direction=='input':return head(x[...,:dim])
        return torch.nn.functional.pad(head(x),(0,self.max_dim-dim))


def install_robot_interfaces(base,dimensions):
    width=base.action_in_proj.out_features
    base.action_in_proj=RobotActionProjection(dimensions,width,'input')
    base.action_out_proj=RobotActionProjection(dimensions,width,'output')
