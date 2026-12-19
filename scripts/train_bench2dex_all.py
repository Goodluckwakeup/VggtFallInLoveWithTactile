"""全集共享模型训练入口；一个 microbatch 一种机器人，按任务平衡累积梯度。"""
import argparse,dataclasses,hashlib,json,math,os,random,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for path in ['src','third_party/openpi/src','third_party/openpi/packages/openpi-client/src','third_party/vggt','third_party/lingbot-touch']:sys.path.insert(0,str(ROOT/path))
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'weights/tokenizer_cache'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from vggt_tactile_vla.data.tactile_catalog import validate_manifest
from vggt_tactile_vla.data.bench2dex_multitask import MultiTaskBench2Dex,TaskBalancedBatchSampler
from vggt_tactile_vla.training_config import DEFAULT, load_training_config, optimizer_kwargs, resume_settings_match
from vggt_tactile_vla.models.build import build_from_local_weights
from vggt_tactile_vla.models.pi05_conditioned import tokenize_policy_observation
from openpi.models.tokenizer import PaligemmaTokenizer


def worker_init(_):
    import cv2
    cv2.setNumThreads(1);torch.set_num_threads(2)


def main():
    preliminary=argparse.ArgumentParser(add_help=False);preliminary.add_argument('--training-config',type=Path,default=DEFAULT)
    known,_=preliminary.parse_known_args();settings=load_training_config(known.training_config);full=settings['full'];runtime=settings['runtime']
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--training-config',type=Path,default=known.training_config)
    p.add_argument('--manifest',type=Path,default=Path(settings['data']['full_manifest']));p.add_argument('--registry',type=Path,default=Path(settings['data']['registry']));p.add_argument('--assets',type=Path,default=Path(settings['data']['assets']));p.add_argument('--config',type=Path,default=None);p.add_argument('--stage',type=int,choices=[1,2],required=True);p.add_argument('--updates',type=int,default=None);p.add_argument('--microbatch',type=int,default=full['microbatch']);p.add_argument('--effective-batch',type=int,default=full['effective_batch']);p.add_argument('--workers',type=int,default=full['workers']);p.add_argument('--run-name',default=None);p.add_argument('--initialize-from',type=Path);p.add_argument('--resume',type=Path);p.add_argument('--checkpoint-root',type=Path,default=Path(full['checkpoint_root']));p.add_argument('--data-check-only',action='store_true');p.add_argument('--max-token-len',type=int,default=full['max_token_len']);a=p.parse_args();stage_settings=settings['stages'][a.stage];a.updates=stage_settings['updates'] if a.updates is None else a.updates;a.run_name=a.run_name or full['run_name']+f'_stage{a.stage}'
    if a.updates<1 or a.microbatch<1 or a.effective_batch%a.microbatch:raise ValueError('invalid update or batch sizes')
    if a.resume and a.initialize_from:raise ValueError('resume and initialize-from are mutually exclusive')
    if a.stage==2 and not (a.resume or a.initialize_from):raise ValueError('Stage 2 requires Stage 1 initialization or exact resume')
    registry=json.loads(a.registry.read_text());dimensions={k:v['action_dim'] for k,v in registry['robots'].items()}
    reg_hash=hashlib.sha256(a.registry.read_bytes()).hexdigest()
    validate_manifest(json.loads(a.manifest.read_text()))
    train=MultiTaskBench2Dex(a.manifest,a.registry,a.assets,'train');val=MultiTaskBench2Dex(a.manifest,a.registry,a.assets,'val')
    if train.manifest.get('purpose')=='pathway_smoke_only_no_validation_split':
        raise ValueError('Smoke-only single-episode data has no held-out split; use scripts/smoke_pathway26.py')
    if not len(train) or not len(val):raise ValueError('Training and held-out validation sets must both be nonempty')
    if train.manifest['registry_sha256']!=reg_hash:raise ValueError('registry differs from preprocessing')
    if train.manifest['task_count']!=26 or train.manifest['robot_count']!=12:raise ValueError('full training requires all 26 tasks and 12 robots')
    # CPU 检查每个 task/robot 的真实输入；缺少任何模态直接报错。
    for key,groups in train.groups.items():
        sample=train[next(iter(groups.values()))[0]]
        for name,value in sample.items():
            if isinstance(value,np.ndarray) and not np.isfinite(value).all():raise ValueError((key,name))
    train.close();val.close()
    if a.data_check_only:print('all task/robot data checks passed');return
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(runtime['threads']);random.seed(runtime['seed']);np.random.seed(runtime['seed']);torch.manual_seed(runtime['seed'])
    cfg=json.loads(a.config.read_text()) if a.config else settings['model'];strategy=settings['model']['training_strategy'];model=build_from_local_weights(**{k:cfg[k] for k in ['pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads']},feature_layers=tuple(cfg['feature_layers']),lingbot_variant=cfg.get('lingbot_variant','small_clip16'),history_frames=cfg.get('history_frames',cfg.get('tactile_history_frames',16)),device='cuda',stage=a.stage,training_strategy=strategy,robot_action_dims=dimensions)
    # 先转 FP32 再恢复训练权重，避免经过 BF16 复制丢失精度。
    params=[p for p in model.parameters() if p.requires_grad]
    for parameter in params:parameter.data=parameter.data.float()
    new_lr=stage_settings['new_lr'];warmup=stage_settings['warmup_updates']
    optimizer=torch.optim.AdamW(model.optimizer_groups(settings['optimizer']['expert_lr'],new_lr),**optimizer_kwargs(settings))
    for group in optimizer.param_groups:group['peak_lr']=group['lr']
    fingerprint=hashlib.sha256(a.manifest.read_bytes()+a.registry.read_bytes()+(a.manifest.parent/'norm_stats.json').read_bytes()).hexdigest()
    for file in sorted((a.manifest.parent/'layouts').glob('*')):fingerprint=hashlib.sha256((fingerprint+hashlib.sha256(file.read_bytes()).hexdigest()).encode()).hexdigest()
    start=0;best=float('inf');path=a.resume or a.initialize_from
    if path:
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        if checkpoint['data_fingerprint']!=fingerprint:raise ValueError('checkpoint/data interface fingerprint differs')
        saved=checkpoint['trainable_state_dict'];available=dict(model.named_parameters())
        expected={n for n,p in available.items() if p.requires_grad} if a.resume else {n for n in available if n.startswith(('condition_encoder.','action_policy.base.action_in_proj.','action_policy.base.action_out_proj.'))}
        if set(saved)!=expected:raise ValueError('checkpoint parameter set mismatch; legacy single-robot checkpoints need explicit migration')
        model.load_state_dict(saved,strict=False)
        if a.resume:
            if not resume_settings_match(checkpoint.get('training_settings'),settings):raise ValueError('resume YAML settings differ or legacy checkpoint lacks YAML settings')
            for key in ['stage','updates','microbatch','effective_batch','max_token_len']:
                if checkpoint['args'][key]!=getattr(a,key):raise ValueError('resume setting differs: '+key)
            optimizer.load_state_dict(checkpoint['optimizer']);start=checkpoint['step'];best=checkpoint['best_validation']
            torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng']);random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
        elif checkpoint['args']['stage']!=1:raise ValueError('initialize-from must be a full-dataset Stage 1 checkpoint')
    logdir=Path(full['log_root'])/a.run_name;out=a.checkpoint_root/a.run_name
    if (out/'latest.pt').exists() and not a.resume:raise FileExistsError('choose a fresh run name')
    logdir.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    (logdir/'run_config.json').write_text(json.dumps(dict(args=vars(a),model=cfg,robot_dimensions=dimensions,data_fingerprint=fingerprint),default=str,indent=2))
    (logdir/'resolved_config.yaml').write_text(__import__('yaml').safe_dump(dict(settings=settings,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}),sort_keys=False))
    accumulate=a.effective_batch//a.microbatch
    sampler=TaskBalancedBatchSampler(train.groups,a.microbatch,a.updates*accumulate,start_batch=start*accumulate,seed=runtime['seed'])
    options=dict(num_workers=a.workers,worker_init_fn=worker_init,pin_memory=True)
    if a.workers:options.update(persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn')
    # DataLoader 使用独立随机数生成器，精确恢复不额外消耗模型噪声 RNG。
    loader=DataLoader(train,batch_sampler=sampler,generator=torch.Generator().manual_seed(runtime['loader_seed']),**options)
    tokenizer=PaligemmaTokenizer(max_len=a.max_token_len)
    def inputs(item):
        keys=set(item['robot_key'])
        if len(keys)!=1:raise ValueError('mixed robot microbatch is forbidden')
        key=next(iter(keys));layout=train.layouts[key];gpu=lambda x:torch.as_tensor(x,device='cuda')
        images=tuple(item['vlm_images'][:,i].cuda(non_blocking=True) for i in range(3));obs=tokenize_policy_observation(tokenizer,item['instruction'],item['state'],images,tuple(torch.ones(len(item['state']),dtype=torch.bool,device='cuda') for _ in range(3)))
        obs.robot_key=key
        for field in dataclasses.fields(obs):
            value=getattr(obs,field.name)
            if torch.is_tensor(value):setattr(obs,field.name,value.cuda(non_blocking=True))
        batch={k:item[k].cuda(non_blocking=True) for k in ['vggt_images','feature_valid','tactile_signal','fingertip_positions','fingertip_valid','intrinsics','camera_from_base']}
        batch.update(tactile_coordinates=gpu(layout['coordinates']),tactile_coverage=gpu(layout['coverage']),tactile_modalities=('visuotactile','visuotactile'))
        return batch,obs,item['actions'].cuda(non_blocking=True),item['action_mask'].cuda(non_blocking=True)
    def log(row):
        with (logdir/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def save(step,name):
        temp=out/(name+'.tmp');torch.save(dict(step=step,training_settings=settings,trainable_state_dict={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},optimizer=optimizer.state_dict(),args=vars(a),model_config=cfg,robot_dimensions=dimensions,data_fingerprint=fingerprint,best_validation=best,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),temp);temp.replace(out/name)
    @torch.no_grad()
    def validate(step):
        model.eval();by_task={}
        from torch.utils.data import default_collate
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(runtime['validation_seed']);torch.cuda.manual_seed_all(runtime['validation_seed'])
            for key,groups in sorted(val.groups.items()):
                indices=[v[0] for _,v in sorted(groups.items())];losses=[]
                for i in range(0,len(indices),a.microbatch):
                    item=default_collate([val[j] for j in indices[i:i+a.microbatch]]);batch,obs,actions,mask=inputs(item)
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(batch,obs,actions,action_mask=mask)['loss']
                    losses.extend([float(loss)]*len(item['state']))
                by_task['/'.join(key)]=float(np.mean(losses))
        val.close();model.train();value=float(np.mean(list(by_task.values())));log(dict(event='validation',step=step,loss=value,per_task_robot=by_task));return value
    model.train();optimizer.zero_grad(set_to_none=True);total=0.;tick=time.monotonic()
    for micro,item in enumerate(loader,start=start*accumulate):
        batch,obs,actions,mask=inputs(item)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(batch,obs,actions,action_mask=mask)['loss']
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        (loss/accumulate).backward();total+=float(loss.detach())/accumulate
        if (micro+1)%accumulate:continue
        step=(micro+1)//accumulate;factor=(step+1)/(warmup+1) if step<=warmup else full['end_lr_ratio']+(1-full['end_lr_ratio'])*.5*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,a.updates-warmup))))
        for group in optimizer.param_groups:group['lr']=group['peak_lr']*factor
        norm=torch.nn.utils.clip_grad_norm_(params,settings['optimizer']['grad_clip'],error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
        log(dict(event='train',step=step,loss=total,grad_norm=float(norm),seconds_per_update=time.monotonic()-tick));total=0
        if step%full['validation_interval']==0 or step==a.updates:
            score=validate(step)
            if score<best:best=score;save(step,'best.pt')
        if step%full['checkpoint_interval']==0 or step==a.updates:save(step,'latest.pt')
        if a.stage==2 and step%full['stage2_snapshot_interval']==0:
            save(step,f'step_{step:06d}.pt')
            log(dict(event='checkpoint_snapshot',step=step,path=str(out/f'step_{step:06d}.pt')))
        tick=time.monotonic()
    log(dict(event='completed',step=a.updates));train.close()
if __name__=='__main__':main()
