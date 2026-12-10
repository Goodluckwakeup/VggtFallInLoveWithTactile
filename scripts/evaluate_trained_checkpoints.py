"""固定测试轨迹上的离线检查；动作误差不等同于闭环任务成功率。"""
import json,dataclasses,argparse,time
from pathlib import Path
import train_bimanual_stage1 as runtime
import torch,numpy as np
from torch.utils.data import DataLoader,Subset

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    data=runtime.Bench2DexDataset('test')
    indices=np.linspace(0,len(data)-1,min(256,len(data)),dtype=int).tolist()
    loader=DataLoader(Subset(data,indices),batch_size=8,num_workers=2,pin_memory=True,worker_init_fn=runtime.worker_init,multiprocessing_context="spawn")
    cfg=json.loads((runtime.ROOT/'configs/bimanual_pi05.json').read_text())
    model=runtime.build_from_local_weights(**{k:cfg[k] for k in ('pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads')},feature_layers=tuple(cfg['feature_layers']),device='cuda',training_strategy='frozen_expert_warmup',stage=2)
    # 训练中的专家为 FP32 参数；保持相同精度恢复，再由 autocast 加速计算。
    expected={name for name,p in model.named_parameters() if p.requires_grad}
    for p in model.parameters():
        if p.requires_grad:p.data=p.data.float()
    model.eval().requires_grad_(False)
    tokenizer=runtime.PaligemmaTokenizer(max_len=256)
    coords=torch.as_tensor(data.coordinates,device='cuda')
    results=[]
    for checkpoint in args.checkpoints:
        saved=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        if set(saved['trainable_state_dict'])!=expected:raise ValueError('checkpoint parameter set mismatch')
        model.load_state_dict(saved['trainable_state_dict'],strict=False)
        step=saved['step'];del saved
        torch.manual_seed(43);torch.cuda.manual_seed_all(43)
        totals={'normal':0.,'zero':0.,'shuffle':0.};mse=0.;prefix_mse=0.;count=0;action_count=0
        with torch.no_grad():
            for item in loader:
                actions=item['actions'].cuda();n=len(actions)
                images=tuple(item['vlm_images'][:,i].cuda() for i in range(3))
                obs=runtime.tokenize_policy_observation(tokenizer,item['instruction'],item['state'],images,tuple(torch.ones(n,dtype=torch.bool,device='cuda') for _ in range(3)))
                for field in dataclasses.fields(obs):
                    value=getattr(obs,field.name)
                    if torch.is_tensor(value):setattr(obs,field.name,value.cuda())
                batch={k:item[k].cuda() for k in ('vggt_images','feature_valid','tactile_signal','fingertip_positions','fingertip_valid','intrinsics','camera_from_base')}
                batch.update(tactile_coordinates=coords,tactile_coverage=torch.ones(2,5,32,dtype=torch.bool,device='cuda'),tactile_modalities=('visuotactile','visuotactile'))
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    conditions=model.encode_conditions(batch);tokens=conditions['tokens'];valid=conditions['token_valid']
                    noise=torch.randn_like(actions);flow_time=model.action_policy.base.sample_time(n,actions.device)
                    for name,token,mask in [('normal',tokens,valid),('zero',torch.zeros_like(tokens),valid),('shuffle',tokens.roll(1,0),valid.roll(1,0))]:
                        loss=model.action_policy(obs,token,mask,actions,noise,flow_time).mean()
                        totals[name]+=float(loss)*n
                    # 固定前 64 个测试窗口评估实际 10 步 flow 采样，避免只检查带噪训练目标。
                    if count<64:
                        prediction=model.action_policy.sample_actions(obs,tokens,valid,noise=noise,num_steps=10)
                        mse+=float((prediction-actions).square().mean())*n
                        prefix_mse+=float((prediction[:,:5]-actions[:,:5]).square().mean())*n
                        action_count+=n
                count+=n
        row=dict(checkpoint=checkpoint,step=step,test_windows=count,flow_loss={k:v/count for k,v in totals.items()},sampled_action_windows=action_count,normalized_action_mse=mse/action_count,normalized_executed_prefix_mse=prefix_mse/action_count)
        results.append(row)
        Path(args.output).write_text(json.dumps(dict(status='running',results=results,note='Offline held-out diagnostics, not closed-loop success; zero/shuffle conditions are distribution-shift probes.'),indent=2)+'\n')
        print(json.dumps(row),flush=True)
    Path(args.output).write_text(json.dumps(dict(status='completed',results=results,note='Offline held-out diagnostics; not closed-loop success.'),indent=2)+'\n')

if __name__=='__main__':main()
