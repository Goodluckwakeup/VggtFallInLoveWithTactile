"""本地官方 RPC 协议策略服务：训练一致预处理、16 帧历史、执行 5 步。"""
import argparse,sys,json,socket,dataclasses
from pathlib import Path
from collections import deque
import train_bimanual_stage1 as runtime
sys.path.insert(0,'/ET3DLAB/revo_tactlie/bench2dex/Bench2Dex')
from script.policy_rpc import recv_message,send_message
from vggt_tactile_vla.data.bench2dex_dataset import resize_pad,VIEWS,LAYOUT,URDF
from vggt_tactile_vla.geometry.wrist_rectification import WristRectifier
import torch,numpy as np
import xml.etree.ElementTree as ET

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--port',type=int,default=9017);args=parser.parse_args()
    torch.set_num_threads(4)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',mmap=True,weights_only=False)
    # 按存档训练阶段重建可训练参数集合；Stage 1 使用原始冻结动作专家。
    stage=int(checkpoint['config']['stage'])
    cfg=checkpoint['config']['model_config']
    model=runtime.build_from_local_weights(**{k:cfg[k] for k in ('pi05_weights','lingbot_bundle','vggt_weights','hidden_dim','heads')},feature_layers=tuple(cfg['feature_layers']),device='cuda',training_strategy='frozen_expert_warmup',stage=stage)
    expected={n for n,p in model.named_parameters() if p.requires_grad}
    for p in model.parameters():
        if p.requires_grad:p.data=p.data.float()
    if set(checkpoint['trainable_state_dict'])!=expected:raise ValueError(f'checkpoint does not match full Stage {stage} parameter set')
    model.load_state_dict(checkpoint['trainable_state_dict'],strict=False);step=checkpoint['step'];del checkpoint
    model.eval().requires_grad_(False)
    tokenizer=runtime.PaligemmaTokenizer(max_len=256)
    layout=np.load(LAYOUT);coords=torch.as_tensor(layout['coordinates'],device='cuda')
    stats=np.load(runtime.DATA/'norm_stats.npz')
    active=json.loads(Path('/ET3DLAB/revo_tactlie/bench2dex/metadata/action_mapping_audit.json').read_text())['active_joint_names']
    mimics=[]
    for j in ET.parse(URDF).getroot().findall('joint'):
        m=j.find('mimic')
        if m is not None:mimics.append((j.get('name'),m.get('joint'),float(m.get('multiplier','1')),float(m.get('offset','0'))))
    history=deque(maxlen=16);last_frame=None
    def update(obs):
        nonlocal last_frame
        data=obs['vggt_tactile']
        if data['frame']!=last_frame:
            history.append(data['tactile']);last_frame=data['frame']
        return data
    @torch.no_grad()
    def predict(obs):
        d=update(obs);frames=list(history)
        frames=[frames[0]]*(16-len(frames))+frames
        signal=np.zeros((1,2,16,5,32,3),np.float32);signal[0,...,2]=np.stack(frames).transpose(1,0,2,3)
        images=[];vlm=[];masks=[];ks=[];transforms=[]
        for name in VIEWS:
            c=d['cameras'][name];im=c['rgb'];k=c['intrinsic'];valid=np.ones(im.shape[:2],bool)
            if name in VIEWS[1:]:
                k=np.array([[240.,0,320],[0,240.,240],[0,0,1]])
                rectify=WristRectifier(c['fisheye_camera_matrix'],c['distortion_coefficients'],k,(640,480),distortion_model='opencv_fisheye_kannala_brandt')
                rectified=rectify(im,c['fisheye_valid_mask'].astype(bool));im=rectified['rgb'];valid=rectified['valid_pixels']
            image,mask,intrinsic=resize_pad(im,valid,k,518)
            images.append(image.transpose(2,0,1)/255.);masks.append(mask.reshape(37,14,37,14).all((1,3)).reshape(-1));ks.append(intrinsic)
            v,_,_=resize_pad(im,valid,k,224);vlm.append(v.transpose(2,0,1)/127.5-1);transforms.append(c['camera_from_base'])
        names=d['joint_names'];state=d['qpos'][[names.index(n) for n in active]]
        state=torch.tensor((2*(state-stats['state_q01'])/(stats['state_q99']-stats['state_q01']+1e-6)-1)[None],dtype=torch.float32)
        def gpu(x):return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)
        visual=tuple(gpu(v[None]) for v in vlm)
        observation=runtime.tokenize_policy_observation(tokenizer,[obs['language']],state,visual,tuple(torch.ones(1,dtype=torch.bool,device='cuda') for _ in range(3)))
        for field in dataclasses.fields(observation):
            value=getattr(observation,field.name)
            if torch.is_tensor(value):setattr(observation,field.name,value.cuda())
        batch=dict(vggt_images=gpu(np.array(images)[None]),feature_valid=torch.tensor(np.array(masks)[None],device='cuda'),tactile_signal=gpu(signal),tactile_coordinates=coords,tactile_coverage=torch.ones(2,5,32,dtype=torch.bool,device='cuda'),tactile_modalities=('visuotactile','visuotactile'),fingertip_positions=gpu(d['tips'][None]),fingertip_valid=torch.ones(1,2,5,dtype=torch.bool,device='cuda'),intrinsics=gpu(np.array(ks)[None]),camera_from_base=gpu(np.array(transforms)[None]))
        with torch.autocast('cuda',dtype=torch.bfloat16):result=model.predict(batch,observation,num_steps=10)['execute_actions'][0].float().cpu().numpy()
        result=(result+1)/2*(stats['action_q99']-stats['action_q01']+1e-6)+stats['action_q01']
        full=np.tile(d['qpos'],(5,1)).astype(np.float32)
        for i,n in enumerate(active):full[:,names.index(n)]=result[:,i]
        for child,parent,mult,offset in mimics:full[:,names.index(child)]=full[:,names.index(parent)]*mult+offset
        if not np.isfinite(full).all():raise ValueError('nonfinite predicted actions')
        return full
    server=socket.socket();server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);server.bind(('127.0.0.1',args.port));server.listen(1)
    print(json.dumps(dict(status='ready',checkpoint=args.checkpoint,step=step,port=args.port)),flush=True)
    conn,_=server.accept()
    with conn:
        while True:
            request=recv_message(conn)
            if request is None:break
            try:
                command=request['command']
                if command=='reset':
                    history.clear();last_frame=None;torch.manual_seed(request.get('seed') or 42);result=None
                elif command=='get_action_chunk':result=predict(request['observation'])
                elif command=='update_after_action':update(request['observation']);result=None
                elif command=='close':send_message(conn,{'result':None});break
                else:raise ValueError(command)
                send_message(conn,{'result':result})
            except Exception as error:
                import traceback;traceback.print_exc();send_message(conn,{'error':str(error)})
    server.close()
if __name__=='__main__':main()
