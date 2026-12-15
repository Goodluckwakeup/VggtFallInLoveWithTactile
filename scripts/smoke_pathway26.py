"""真实26任务/12本体训练冒烟检查；不报告验证集性能或任务成功率。"""
import argparse,dataclasses,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','third_party/openpi/src','third_party/openpi/packages/openpi-client/src','third_party/lingbot-touch','third_party/vggt'):
    sys.path.insert(0,str(ROOT/p))
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'weights/tokenizer_cache'))
import numpy as np
import torch
from torch.utils.data import default_collate
from openpi.models.tokenizer import PaligemmaTokenizer
from vggt_tactile_vla.data.bench2dex_multitask import MultiTaskBench2Dex
from vggt_tactile_vla.training_config import DEFAULT, load_training_config, optimizer_kwargs
from vggt_tactile_vla.models.build import build_from_local_weights
from vggt_tactile_vla.models.pi05_conditioned import tokenize_policy_observation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-config',type=Path,default=DEFAULT)
    p.add_argument('--stage',type=int,choices=[1,2],required=True)
    p.add_argument('--initialize-from',type=Path)
    p.add_argument('--checkpoint-root',type=Path,default=None)
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--run-name',default=None)
    a=p.parse_args();settings=load_training_config(a.training_config);runtime=settings['runtime'];smoke=settings['smoke'];cfg=settings['model']
    a.checkpoint_root=a.checkpoint_root or Path(smoke['checkpoint_root']);a.run_name=a.run_name or smoke['run_name'];a.limit=smoke['limit'] if a.limit is None else a.limit
    if a.limit<0:raise ValueError('limit must be nonnegative')
    torch.set_num_threads(runtime['threads']);torch.manual_seed(runtime['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for full model smoke test')
    registry=Path(settings['data']['registry'])
    dataset=MultiTaskBench2Dex(settings['data']['smoke_manifest'],registry,settings['data']['assets'],'train')
    if dataset.manifest.get('purpose')!='pathway_smoke_only_no_validation_split':raise ValueError('Explicit smoke-only data required')
    dims={k:v['action_dim'] for k,v in json.loads(registry.read_text())['robots'].items()}
    out=Path(smoke['log_root'])/a.run_name/f'stage{a.stage}';out.mkdir(parents=True,exist_ok=True)
    (out/'resolved_config.yaml').write_text(__import__('yaml').safe_dump(dict(settings=settings,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}),sort_keys=False))
    model=build_from_local_weights(**{k:cfg[k] for k in ('pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads')},feature_layers=tuple(cfg['feature_layers']),lingbot_variant=cfg['lingbot_variant'],history_frames=cfg['history_frames'],training_strategy=cfg['training_strategy'],robot_action_dims=dims,device='cuda',stage=a.stage)
    for parameter in model.parameters():
        if parameter.requires_grad:parameter.data=parameter.data.float()
    if a.initialize_from:
        saved=torch.load(a.initialize_from,map_location='cpu',weights_only=False)
        if saved.get('stage')!=1:raise ValueError('Stage2 initialization requires Stage1 checkpoint')
        model.load_state_dict(saved['trainable_state_dict'],strict=False)
        del saved
    elif a.stage==2:raise ValueError('Stage2 requires Stage1 smoke checkpoint')
    tokenizer=PaligemmaTokenizer(max_len=settings['full']['max_token_len'])
    def make_optimizer():
        return torch.optim.AdamW([g for g in model.optimizer_groups(settings['optimizer']['expert_lr'],settings['stages'][a.stage]['new_lr']) if g['params']],**optimizer_kwargs(settings))
    optimizer=make_optimizer()
    selected=sorted(dataset.groups)
    if a.limit:selected=selected[:a.limit]
    model.train();results=[]
    for task,key in selected:
        groups=dataset.groups[(task,key)];indices=next(iter(groups.values()));index=indices[len(indices)//2]
        item=default_collate([dataset[index]])
        gpu=lambda x:torch.as_tensor(x,device='cuda')
        obs=tokenize_policy_observation(tokenizer,item['instruction'],item['state'],tuple(item['vlm_images'][:,v].cuda() for v in range(3)),tuple(torch.ones(1,dtype=torch.bool,device='cuda') for _ in range(3)))
        obs.robot_key=key
        for field in dataclasses.fields(obs):
            value=getattr(obs,field.name)
            if torch.is_tensor(value):setattr(obs,field.name,value.cuda())
        batch={k:item[k].cuda() for k in ('vggt_images','feature_valid','tactile_signal','fingertip_positions','fingertip_valid','intrinsics','camera_from_base')}
        layout=dataset.layouts[key];batch.update(tactile_coordinates=gpu(layout['coordinates']),tactile_coverage=gpu(layout['coverage']),tactile_modalities=('visuotactile','visuotactile'))
        actions=item['actions'].cuda();mask=item['action_mask'].cuda();optimizer.zero_grad(set_to_none=True)
        head=model.action_policy.base.action_out_proj.heads[key];before=head.weight.detach().clone();tick=time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16):result=model(batch,obs,actions,action_mask=mask)
        loss=result['loss']
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],settings['optimizer']['grad_clip'],error_if_nonfinite=True)
        readout_grad=model.condition_encoder.readout.queries.grad
        if readout_grad is None or not torch.isfinite(readout_grad).all():raise RuntimeError('tactile gradient missing or nonfinite')
        if any(x.grad is not None for trunk in (model.vggt,model.tactile,model.action_policy.base.paligemma_with_expert.paligemma) for x in trunk.parameters()):raise RuntimeError('Frozen backbone received gradient')
        optimizer.step()
        if torch.equal(before,head.weight):raise RuntimeError('Selected action head did not update')
        row=dict(task=task,robot=key,loss=float(loss.detach()),grad_norm=float(grad),tactile_grad_abs=float(readout_grad.abs().sum()),seconds=time.monotonic()-tick,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
        results.append(row);(out/'steps.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)
        last_inputs=(batch,obs,actions,mask,key)
        del result,loss,batch,obs,actions,mask,item,before
    optimizer.zero_grad(set_to_none=True)
    a.checkpoint_root.mkdir(parents=True,exist_ok=True);checkpoint=a.checkpoint_root/f'stage{a.stage}.pt'
    weights={n:x.detach().cpu() for n,x in model.named_parameters() if x.requires_grad}
    torch.save(dict(stage=a.stage,step=len(results),training_settings=settings,trainable_state_dict=weights,optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if set(saved['trainable_state_dict'])!=set(weights):raise RuntimeError('Checkpoint parameter set mismatch')
    for name,value in weights.items():
        if not torch.equal(saved['trainable_state_dict'][name],value):raise RuntimeError('Checkpoint values changed')
    model.load_state_dict(saved['trainable_state_dict'],strict=False)
    del optimizer
    gc.collect();torch.cuda.empty_cache()
    optimizer=make_optimizer()
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
    batch,obs,actions,mask,key=last_inputs
    head=model.action_policy.base.action_out_proj.heads[key];before=head.weight.detach().clone()
    with torch.autocast('cuda',dtype=torch.bfloat16):resumed=model(batch,obs,actions,action_mask=mask)['loss']
    if not torch.isfinite(resumed):raise FloatingPointError('Restored optimizer produced nonfinite loss')
    resumed.backward();torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],settings['optimizer']['grad_clip'],error_if_nonfinite=True);optimizer.step()
    if torch.equal(before,head.weight):raise RuntimeError('Restored optimizer did not update parameters')
    report=dict(status='passed_for_accepted_tasks',stage=a.stage,updates_before_checkpoint=len(results),resumed_updates=1,resumed_loss=float(resumed.detach()),resume_exact_equivalence_verified=False,tasks=len({x['task'] for x in results}),robots=len({x['robot'] for x in results}),rejected_tasks=[r['task'] for r in dataset.manifest.get('rejected_tasks',[])],checkpoint_saved_and_loaded=True,checkpoint_bytes=checkpoint.stat().st_size,heldout_validation=False,closed_loop_evaluation=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);dataset.close()


if __name__=='__main__':main()
