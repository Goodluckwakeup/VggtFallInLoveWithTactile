"""Stage 1 容量与吞吐测量：内存形状夹具，无参数更新，不是数据集训练。"""
import gc, json, time
from dataclasses import fields
from types import SimpleNamespace
from pathlib import Path
from test_full_pretrained_model import ROOT
import torch
import torch.nn.functional as F
from openpi.models.tokenizer import PaligemmaTokenizer
from vggt_tactile_vla.models.build import build_from_local_weights
from vggt_tactile_vla.models.pi05_conditioned import tokenize_policy_observation, PolicyObservation


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    config=json.loads((ROOT/'configs/bimanual_pi05.json').read_text())
    model=build_from_local_weights(**{k:config[k] for k in ('pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads')},
        feature_layers=tuple(config['feature_layers']),device='cuda',training_strategy='frozen_expert_warmup',stage=1)
    model.train()
    trainable=[p for p in model.parameters() if p.requires_grad]
    # 显式用 FP32 新参数，并预留 Adam 两组状态；不调用 optimizer.step。
    for p in trainable:p.data=p.data.float()
    states=[(torch.zeros_like(p),torch.zeros_like(p)) for p in trainable]
    before=[p.detach().clone() for p in trainable]
    args=SimpleNamespace(image_size=518)
    size=args.image_size
    images=torch.rand(1,3,3,size,size,device='cuda')
    tip=torch.zeros(1,2,5,3,device='cuda')
    tip[...,2]=1
    tip[...,0]=torch.linspace(-0.08,0.08,5,device='cuda')
    k=torch.eye(3,device='cuda').expand(1,3,3,3).clone()
    k[...,0,0]=k[...,1,1]=300
    k[...,:2,2]=(size-1)/2
    frames=config['tactile_history_frames']
    signal=torch.zeros(1,2,frames,5,32,3,device='cuda')
    signal[...,2]=torch.rand(1,2,frames,5,32,device='cuda')
    batch=dict(vggt_images=images,tactile_signal=signal,
        tactile_coordinates=torch.rand(2,5,32,3,device='cuda'),
        tactile_coverage=torch.ones(2,5,32,dtype=torch.bool,device='cuda'),
        tactile_modalities=('visuotactile','visuotactile'),
        feature_valid=torch.ones(1,3,(size//14)**2,dtype=torch.bool,device='cuda'),
        fingertip_positions=tip, fingertip_valid=torch.ones(1,2,5,dtype=torch.bool,device='cuda'),
        intrinsics=k,camera_from_base=torch.eye(4,device='cuda').expand(1,3,4,4).clone())
    vlm_images=tuple(F.interpolate(images[:,i],(224,224),mode='bilinear',align_corners=False)*2-1
                     for i in range(3))
    obs=tokenize_policy_observation(PaligemmaTokenizer(max_len=200),
        ['Pour wine into the glass.'],torch.zeros(1,38,device='cuda'),vlm_images,
        tuple(torch.ones(1,dtype=torch.bool,device='cuda') for _ in range(3)))
    actions=torch.zeros(1,50,38,device='cuda')
    noise=torch.randn_like(actions)
    flow_time=torch.tensor([0.5],device='cuda')

    static={'tactile_coordinates','tactile_coverage','tactile_modalities'}
    rows=[]
    for n in (1,2,4,8,16,32,64):
        item,ob,output=None,None,None
        try:
            item={key:value if key in static else value.repeat((n,)+(1,)*(value.ndim-1)) for key,value in batch.items()}
            ob=PolicyObservation(**{field.name:tuple(x.repeat((n,)+(1,)*(x.ndim-1)) for x in getattr(obs,field.name)) if field.name in ('images','image_masks') else getattr(obs,field.name).repeat((n,)+(1,)*(getattr(obs,field.name).ndim-1)) for field in fields(obs)})
            label=actions.repeat(n,1,1)
            timings=[]
            torch.cuda.reset_peak_memory_stats()
            for iteration in range(13):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize();start=time.perf_counter()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    output=model(item,ob,label)
                output['loss'].backward()
                torch.nn.utils.clip_grad_norm_(trainable,1.0)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                if iteration>=3:timings.append(elapsed)
                del output;output=None
            peak=torch.cuda.max_memory_reserved()/2**30
            row=dict(microbatch=n,seconds_per_microbatch=sum(timings)/len(timings),samples_per_second=n/(sum(timings)/len(timings)),peak_reserved_gib=peak,safe=peak<torch.cuda.get_device_properties(0).total_memory/2**30*.9)
        except torch.cuda.OutOfMemoryError:
            row=dict(microbatch=n,oom=True)
        rows.append(row);print(json.dumps(row),flush=True)
        del item,ob,output
        model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        (ROOT/'logs/stage1_capacity_profile.json').write_text(json.dumps(dict(input_kind='numerical_fixture_not_real_data',optimizer_steps=0,adam_state_reserved=True,rows=rows),indent=2)+'\n')
        if row.get('oom') or not row.get('safe'):break
    assert all(torch.equal(p,s) for p,s in zip(trainable,before))
    print('parameters_unchanged=true',flush=True)


if __name__=='__main__': main()
