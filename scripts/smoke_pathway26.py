"""真实26任务/12本体训练冒烟检查；不报告验证集性能或任务成功率。"""
import argparse,dataclasses,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('runtime/python_deps','src','third_party/openpi/src','third_party/openpi/packages/openpi-client/src','third_party/lingbot-touch','third_party/vggt'):
    sys.path.insert(0,str(ROOT/p))
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'weights/tokenizer_cache'))
import numpy as np
import torch
from torch.utils.data import default_collate
from openpi.models.tokenizer import PaligemmaTokenizer
from vggt_tactile_vla.data.bench2dex_multitask import MultiTaskBench2Dex
from vggt_tactile_vla.models.build import build_from_local_weights
from vggt_tactile_vla.models.pi05_conditioned import tokenize_policy_observation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=int,choices=[1,2],required=True)
    p.add_argument('--initialize-from',type=Path)
    p.add_argument('--checkpoint-root',type=Path,default=ROOT/'checkpoints/pathway26_smoke')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--run-name',default='geometry_fixed26')
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for full model smoke test')
    base=ROOT/'data/bench2dex_pathway26';registry=ROOT/'configs/bench2dex/embodiments.json'
    dataset=MultiTaskBench2Dex(base/'prepared_geometry_v3/manifest.json',registry,base/'assets','train')
    if dataset.manifest.get('purpose')!='pathway_smoke_only_no_validation_split':raise ValueError('Explicit smoke-only data required')
    dims={k:v['action_dim'] for k,v in json.loads(registry.read_text())['robots'].items()}
    cfg=json.loads((ROOT/'configs/bimanual_pi05.local.json').read_text());out=ROOT/'logs/pathway26'/a.run_name/f'stage{a.stage}';out.mkdir(parents=True,exist_ok=True)
    model=build_from_local_weights(**{k:cfg[k] for k in ('pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads')},feature_layers=(23,),robot_action_dims=dims,device='cuda',stage=a.stage)
    if a.initialize_from:
        saved=torch.load(a.initialize_from,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['trainable_state_dict'],strict=False)
        del saved
    elif a.stage==2:raise ValueError('Stage2 requires Stage1 smoke checkpoint')
    for parameter in model.parameters():
        if parameter.requires_grad:parameter.data=parameter.data.float()
    tokenizer=PaligemmaTokenizer(max_len=512)
    def make_optimizer():
        return torch.optim.AdamW([g for g in model.optimizer_groups(1e-5,1e-4 if a.stage==1 else 5e-5) if g['params']],betas=(.9,.95),weight_decay=1e-10,foreach=False)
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
        grad=torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],1,error_if_nonfinite=True)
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
    torch.save(dict(stage=a.stage,step=len(results),trainable_state_dict=weights,optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),checkpoint)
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
    resumed.backward();torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad],1,error_if_nonfinite=True);optimizer.step()
    if torch.equal(before,head.weight):raise RuntimeError('Restored optimizer did not update parameters')
    report=dict(status='passed_for_accepted_tasks',stage=a.stage,updates_before_checkpoint=len(results),resumed_updates=1,resumed_loss=float(resumed.detach()),resume_exact_equivalence_verified=False,tasks=len({x['task'] for x in results}),robots=len({x['robot'] for x in results}),rejected_tasks=[r['task'] for r in dataset.manifest.get('rejected_tasks',[])],checkpoint_saved_and_loaded=True,checkpoint_bytes=checkpoint.stat().st_size,heldout_validation=False,closed_loop_evaluation=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);dataset.close()


if __name__=='__main__':main()
