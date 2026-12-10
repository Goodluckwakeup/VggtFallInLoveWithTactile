"""全尺寸三主干验证：仅内存测试输入与前向/反向，不训练、不生成数据集。"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
for path in ('src', 'third_party/openpi/src', 'third_party/vggt', 'third_party/lingbot-touch'):
    sys.path.insert(0, str(ROOT/path))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OPENPI_DATA_HOME', '/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/tokenizer_cache')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', choices=('frozen_expert_warmup', 'legacy_vlm_mask'), default='frozen_expert_warmup')
    parser.add_argument('--image-size', type=int, default=518)
    parser.add_argument('--denoise-steps', type=int, default=10)
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    from openpi.models.tokenizer import PaligemmaTokenizer
    from vggt_tactile_vla.models.build import build_from_local_weights
    from vggt_tactile_vla.models.pi05_conditioned import tokenize_policy_observation
    if args.image_size <= 0 or args.image_size % 14 or args.denoise_steps < 1:
        raise ValueError('image size must be a multiple of 14 and steps positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for full pretrained verification')
    torch.manual_seed(20261203)
    torch.set_num_threads(4)
    config = json.loads((ROOT/'configs/bimanual_pi05.json').read_text())
    report = dict(status='running', date='2026-12-04', training_strategy=args.strategy, input_kind='in_memory_numerical_fixture',
                  real_robot_data=False, pretrained_backbones=True, optimizer_steps=0,
                  batch_size=1, vggt_image_size=args.image_size, vlm_image_size=224,
                  precision='CUDA BF16 autocast; pretrained mixed storage', tests=[])
    report['weight_paths']={key:config[key] for key in ('pi05_weights','vggt_weights','lingbot_bundle')}
    report['lingbot_variant']=config['lingbot_variant']
    report['tactile_history_frames']=config['tactile_history_frames']
    report_path = ROOT/f'logs/full_pretrained_{args.strategy}_verification.json'
    def save():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    def event(name, **values):
        report['tests'].append(dict(name=name, **values))
        print(json.dumps(report['tests'][-1], ensure_ascii=False), flush=True)
        save()
    def sync_time():
        torch.cuda.synchronize()
        return time.perf_counter()
    def memory():
        return dict(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    try:
        start=time.perf_counter()
        model=build_from_local_weights(pi05_weights=config['pi05_weights'],
            lingbot_bundle=config['lingbot_bundle'], vggt_weights=config['vggt_weights'],
            hidden_dim=config['hidden_dim'], heads=config['heads'],
            feature_layers=tuple(config['feature_layers']),device='cuda',
            lingbot_variant=config['lingbot_variant'],history_frames=config['tactile_history_frames'], training_strategy=args.strategy, stage=1)
        base=model.action_policy.base
        assert len(base.paligemma_with_expert.gemma_expert.model.layers)==18
        assert base.action_in_proj.out_features==1024
        report['parameters']=sum(p.numel() for p in model.parameters())
        report['trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        report['gpu']=torch.cuda.get_device_name()
        event('strict_pretrained_load', seconds=sync_time()-start,
              action_expert_layers=18, expert_width=1024, **memory())
        # 只验证数值路径，不把下面的测试坐标当作真实相机标定或 canonical 传感器几何。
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
        groups=model.optimizer_groups(1e-5,1e-4)
        ids=[id(p) for g in groups for p in g['params']]
        assert len(ids)==len(set(ids))
        assert set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
        event('optimizer_parameter_groups',passed=True, parameter_tensors=len(ids))
        for stage in (1,2):
            model.train()
            model.set_stage(stage)
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            start=sync_time()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=model(batch,obs,actions,noise=noise,time=flow_time)
            assert result['conditions']['tokens'].shape==(1,20,1024)
            assert result['conditions']['token_valid'].all()
            assert torch.isfinite(result['loss'])
            forward_seconds=sync_time()-start
            result['loss'].backward()
            elapsed=sync_time()-start
            for module in (model.vggt,model.tactile,base.paligemma_with_expert.paligemma):
                assert all(not p.requires_grad and p.grad is None for p in module.parameters())
            finite=all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
            assert finite
            modules=dict(readout=model.condition_encoder.readout,
                tactile_adapter=model.condition_encoder.adapters.tactile_adapter,
                interaction_adapter=model.condition_encoder.adapters.interaction_adapter,
                local_reader=model.condition_encoder.reader,
                five_finger_fusion=model.condition_encoder.fusion,
                expert=base.paligemma_with_expert.gemma_expert,
                action_input=base.action_in_proj,action_output=base.action_out_proj)
            gradients={name:sum(p.grad.float().abs().sum().item() for p in module.parameters()
                               if p.grad is not None) for name,module in modules.items()}
            frozen_expert = args.strategy == 'frozen_expert_warmup' and stage == 1
            assert all(value > 0 for name, value in gradients.items() if name != 'expert'), gradients
            assert (gradients['expert'] == 0) if frozen_expert else (gradients['expert'] > 0)
            if frozen_expert:
                assert all(p.grad is None and not p.requires_grad for p in base.paligemma_with_expert.gemma_expert.parameters())
                assert not base.time_mlp_in.weight.requires_grad
            event(f'stage{stage}_forward_backward',passed=True,loss=result['loss'].item(),
                  forward_seconds=forward_seconds,total_seconds=elapsed,
                  gradients_l1=gradients,**memory())
            del result
        model.zero_grad(set_to_none=True)
        model.eval()
        model.set_stage(2)
        torch.cuda.reset_peak_memory_stats()
        start=sync_time()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=model.predict(batch,obs,noise=noise,num_steps=args.denoise_steps)
        elapsed=sync_time()-start
        assert prediction['actions'].shape==(1,50,38)
        assert prediction['execute_actions'].shape==(1,5,38)
        assert torch.isfinite(prediction['actions']).all()
        event('stage2_action_sampling',passed=True,denoise_steps=args.denoise_steps,
              seconds=elapsed,actions_shape=list(prediction['actions'].shape),
              execute_shape=list(prediction['execute_actions'].shape),**memory())
        report['status']='passed'
        report['limits']=['No optimizer update or task success evaluation',
            'New 38D action projections and added modules remain untrained',
            'Numerical fixture does not validate dataset calibration/normalization',
            'Single batch measurement, not a production latency benchmark']
        save()
    except Exception:
        report['status']='failed'
        report['error']=traceback.format_exc()
        save()
        raise


if __name__=='__main__':
    main()
