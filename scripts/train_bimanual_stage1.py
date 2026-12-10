"""首次真实数据 Stage 1：冻结预训练专家；新增模块 flow matching 监督训练。"""
import argparse,dataclasses,json,math,os,random,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for entry in ('src','third_party/openpi/src','third_party/vggt','third_party/lingbot-touch'):
    sys.path.insert(0,str(ROOT/entry))
sys.path.insert(0,'/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/python_deps')
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('OPENPI_DATA_HOME','/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/tokenizer_cache')
import numpy as np
import torch
from torch.utils.data import DataLoader,WeightedRandomSampler,Subset
from vggt_tactile_vla.data.bench2dex_dataset import Bench2DexDataset,DATA,LAYOUT
from vggt_tactile_vla.models.build import build_from_local_weights
from vggt_tactile_vla.models.pi05_conditioned import tokenize_policy_observation
from openpi.models.tokenizer import PaligemmaTokenizer


def worker_init(_):
    import cv2
    cv2.setNumThreads(1);torch.set_num_threads(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=int,choices=(1,2),default=1)
    parser.add_argument('--initialize-from',type=Path)
    parser.add_argument('--validation-windows',type=int,default=128)
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--microbatch',type=int,default=8)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--run-name',default='stage1_first_2026-12-04')
    parser.add_argument('--data-check-only',action='store_true')
    args=parser.parse_args()
    if args.updates<1 or 64%args.microbatch:raise ValueError('microbatch must divide 64')
    torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    train=Bench2DexDataset('train');val=Bench2DexDataset('val')
    example=train[0]
    for key,value in example.items():
        if isinstance(value,np.ndarray) and not np.isfinite(value).all():raise ValueError(f'nonfinite {key}')
    assert example['actions'].shape==(50,38) and example['tactile_signal'].shape==(2,16,5,32,3)
    print(json.dumps(dict(data_check='passed',train_windows=len(train),val_windows=len(val),example_episode=example['episode'],example_frame=example['frame'],max_abs_action=float(abs(example['actions']).max()),touch_nonzero=float(np.mean(example['tactile_signal'][...,2]>0)))),flush=True)
    if args.data_check_only:return
    # spawn worker 无法序列化 h5py 句柄；清理上方单样本检查产生的主进程句柄。
    for handle in train.handles.values():handle.close()
    train.handles.clear();train.rectifiers.clear()
    if not torch.cuda.is_available():raise RuntimeError('use with_project_cuda.sh')
    logdir=ROOT/'logs'/args.run_name;logdir.mkdir(exist_ok=True)
    ckpt=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/checkpoints')/args.run_name;ckpt.mkdir(exist_ok=True)
    if (ckpt/'latest.pt').exists():raise FileExistsError('existing run checkpoint; choose a new run-name to avoid overwrite')
    cfg=json.loads((ROOT/'configs/bimanual_pi05.json').read_text())
    warmup=100 if args.stage==1 else 1000
    new_peak=1e-4 if args.stage==1 else 5e-5
    run=dict(vars(args),strategy='frozen_expert_warmup',effective_batch=64,gradient_accumulation=64//args.microbatch,seed=42,peak_lr=new_peak,expert_peak_lr=0 if args.stage==1 else 1e-5,warmup_updates=warmup,end_lr=new_peak*.1,train_windows=len(train),val_windows=len(val),expected_window_passes=args.updates*64/len(train),model_config=cfg,data_manifest=json.loads((DATA/'manifest.json').read_text()),calibration_path=str(LAYOUT),max_token_len=256,precision='BF16 autocast, FP32 trainable parameters/Adam states',note='geometry adapter is experimental; task success not yet evaluated')
    (logdir/'run_config.json').write_text(json.dumps(run,indent=2,default=str)+'\n')
    # 每个原始轨迹组等概率，组内视觉变体及窗口均匀抽样。
    audit=json.loads(Path('/ET3DLAB/revo_tactlie/bench2dex/metadata/replay_audit.json').read_text())
    file_group={f:g for g in train.manifest['trajectory_groups']['train'] for f in audit['trajectory_groups'][g]}
    from collections import Counter
    counts=Counter(file_group[f] for f,t in train.windows)
    weights=torch.tensor([1/counts[file_group[f]] for f,t in train.windows],dtype=torch.double)
    sampler=WeightedRandomSampler(weights,args.updates*64,replacement=True,generator=torch.Generator().manual_seed(42))
    options=dict(num_workers=args.workers,pin_memory=True,worker_init_fn=worker_init)
    if args.workers:options.update(prefetch_factor=2,persistent_workers=True,multiprocessing_context='spawn')
    loader=DataLoader(train,batch_size=args.microbatch,sampler=sampler,**options)
    # 验证固定覆盖多个轨迹位置；噪声和流时间在每次验证时重置。
    val_indices=np.linspace(0,len(val)-1,min(args.validation_windows,len(val)),dtype=int).tolist()
    val_loader=DataLoader(Subset(val,val_indices),batch_size=args.microbatch,shuffle=False,**options)
    tokenizer=PaligemmaTokenizer(max_len=256)
    model=build_from_local_weights(**{k:cfg[k] for k in ('pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads')},feature_layers=tuple(cfg['feature_layers']),device='cuda',training_strategy='frozen_expert_warmup',stage=args.stage)
    if args.initialize_from:
        checkpoint=torch.load(args.initialize_from,map_location='cpu',weights_only=False)
        saved=checkpoint['trainable_state_dict']
        available=dict(model.named_parameters())
        expected={name for name in available if name.startswith('condition_encoder.') or name.startswith(('action_policy.base.action_in_proj.','action_policy.base.action_out_proj.'))}
        if set(saved)!=expected:raise ValueError('Stage 2 requires a complete Stage 1 added-module checkpoint')
        with torch.no_grad():
            for name,value in saved.items():
                if available[name].shape!=value.shape:raise ValueError(name)
                available[name].copy_(value)
        del checkpoint,saved
    elif args.stage==2:raise ValueError('Stage 2 requires --initialize-from')
    params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    optimizer=torch.optim.AdamW([g for g in model.optimizer_groups(1e-5,new_peak) if g['params']],lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=1e-10,fused=True)
    for group in optimizer.param_groups:group['peak_lr']=group['lr']
    coordinates=torch.as_tensor(train.coordinates,device='cuda')
    coverage=torch.ones(2,5,32,dtype=torch.bool,device='cuda')
    def inputs(item):
        # 先用 CPU 当前状态形成官方 prompt，避免 tokenizer 反复从 GPU 同步拷回。
        images=tuple(item['vlm_images'][:,i].to('cuda',non_blocking=True) for i in range(3))
        obs=tokenize_policy_observation(tokenizer,item['instruction'],item['state'],images,tuple(torch.ones(len(item['state']),dtype=torch.bool,device='cuda') for _ in range(3)))
        for field in dataclasses.fields(obs):
            value=getattr(obs,field.name)
            if torch.is_tensor(value):setattr(obs,field.name,value.to('cuda',non_blocking=True))
        batch={k:item[k].to('cuda',non_blocking=True) for k in ('vggt_images','feature_valid','tactile_signal','fingertip_positions','fingertip_valid','intrinsics','camera_from_base')}
        batch.update(tactile_coordinates=coordinates,tactile_coverage=coverage,tactile_modalities=('visuotactile','visuotactile'))
        return batch,obs,item['actions'].to('cuda',non_blocking=True)
    started=time.time();best=float('inf')
    def log(row):
        row.update(elapsed_seconds=time.time()-started,wall_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        with (logdir/'metrics.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def save(step,name):
        # 只保存可训练权重，冻结骨干由固定 config/路径恢复；不复制数 GiB 主干。
        weights={name:p.detach().cpu() for name,p in model.named_parameters() if p.requires_grad}
        target=ckpt/name;temp=ckpt/(name+'.tmp')
        torch.save(dict(step=step,trainable_state_dict=weights,optimizer=optimizer.state_dict(),config=run,best_validation=best,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate()),temp)
        temp.replace(target)
    @torch.no_grad()
    def validate(step):
        model.eval();sums=0.;count=0
        # 独立 RNG 上下文，不干扰后续训练噪声；每窗口两组固定随机流目标。
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(43);torch.cuda.manual_seed_all(43)
            for item in val_loader:
                batch,obs,actions=inputs(item)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    conditions=model.encode_conditions(batch)
                    for _ in range(2):
                        loss=model.action_policy(obs,conditions['tokens'],conditions['token_valid'],actions).mean()
                        sums+=float(loss)*len(actions);count+=len(actions)
        value=sums/count
        log(dict(event='validation',step=step,loss=value,windows=count))
        model.train();return value
    try:
        best=validate(0)
        model.train();optimizer.zero_grad(set_to_none=True)
        accumulated=0.;step=0;block_start=time.time()
        for micro,item in enumerate(loader):
            batch,obs,actions=inputs(item)
            with torch.autocast('cuda',dtype=torch.bfloat16):result=model(batch,obs,actions)
            if not torch.isfinite(result['loss']):raise FloatingPointError('nonfinite training loss')
            (result['loss']/run['gradient_accumulation']).backward()
            accumulated+=float(result['loss'].detach())/run['gradient_accumulation']
            if (micro+1)%run['gradient_accumulation']:continue
            step+=1
            if step<=warmup:factor=1/(warmup+1)+(1-1/(warmup+1))*step/warmup
            else:factor=.1+.45*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,args.updates-warmup))))
            for group in optimizer.param_groups:group['lr']=group['peak_lr']*factor
            lr=new_peak*factor
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            elapsed=time.time()-block_start
            log(dict(event='train',step=step,loss=accumulated,lr=lr,grad_norm=float(norm),seconds_per_update=elapsed,samples_per_second=64/elapsed,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
            accumulated=0.
            if step in (1,5) or step%250==0 or step==args.updates:save(step,'latest.pt')
            if step%100==0 or step==args.updates:
                value=validate(step)
                if value<best:best=value;save(step,'best.pt')
            block_start=time.time()
        save(step,'latest.pt');log(dict(event='completed',step=step,best_validation=best))
    except BaseException:
        (logdir/'failure.txt').write_text(traceback.format_exc());raise

if __name__=='__main__':main()
