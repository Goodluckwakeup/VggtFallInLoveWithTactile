"""多任务按需读取、同机器人 microbatch、任务/轨迹两级平衡抽样。"""
from collections import OrderedDict,defaultdict
from pathlib import Path
import json
import h5py
import numpy as np
from torch.utils.data import Dataset,Sampler
from .bench2dex_interfaces import CameraInterface,QuantileNormalizer,load_interfaces


class MultiTaskBench2Dex(Dataset):
    def __init__(self,manifest,registry,asset_root,split,cache_size=4):
        self.manifest_path=Path(manifest);self.root=self.manifest_path.parent
        self.manifest=json.loads(self.manifest_path.read_text())
        if self.manifest.get('status')!='ready':raise ValueError('manifest has not passed full-dataset preparation')
        self.interfaces=load_interfaces(registry,asset_root);self.max_dim=max(x.action_dim for x in self.interfaces.values());self.cache_size=cache_size;self.cache=OrderedDict()
        self.rows=[r for r in self.manifest['episodes'] if r['split']==split]
        self.windows=[];self.groups=defaultdict(lambda:defaultdict(list))
        # 只将索引常驻内存；轨迹低维数据用 mmap，RGB/HDF5 保持有界句柄。
        for i,row in enumerate(self.rows):
            starts=np.load(self.root/row['cache']/'starts.npy',mmap_mode='r')
            for t in starts:
                index=len(self.windows);self.windows.append((i,int(t)))
                self.groups[(row['task'],row['robot'])][row['group']].append(index)
        self.norms=json.loads((self.root/'norm_stats.json').read_text())
        self.layouts={k:dict(np.load(self.root/'layouts'/(k+'.npz'))) for k in {r['robot'] for r in self.rows}}

    def __getstate__(self):
        state=self.__dict__.copy();state['cache']=OrderedDict()
        # defaultdict 的局部 lambda 不能被 spawn pickle。
        state['groups']={k:dict(v) for k,v in self.groups.items()}
        return state

    def close(self):
        for f,_,_ in self.cache.values():f.close()
        self.cache.clear()

    def __len__(self):return len(self.windows)

    def _episode(self,i):
        if i not in self.cache:
            if len(self.cache)>=self.cache_size:
                _,(old,_,_)=self.cache.popitem(last=False);old.close()
            row=self.rows[i];directory=self.root/row['cache']
            arrays={p.stem:np.load(p,mmap_mode='r') for p in directory.glob('*.npy')}
            self.cache[i]=(h5py.File(row['source'],'r'),arrays,CameraInterface())
        self.cache.move_to_end(i)
        return self.cache[i]

    def __getitem__(self,index):
        i,t=self.windows[index];row=self.rows[i];f,e,camera=self._episode(i);robot=self.interfaces[row['robot']];layout=self.layouts[row['robot']]
        image=camera.read(f,robot.spec['cameras'],t);norm=self.norms[row['robot']]
        state=QuantileNormalizer(**norm['state']).normalize(e['state'][t]);active=QuantileNormalizer(**norm['action']).normalize(e['action'][t:t+50])
        actions=np.zeros((50,self.max_dim),np.float32);actions[:,:robot.action_dim]=active
        mask=np.arange(self.max_dim)<robot.action_dim
        history=np.maximum(np.arange(t-15,t+1),0)
        signal=np.zeros((2,16,5,32,3),np.float32);signal[...,2]=e['tactile'][history].transpose(1,0,2,3)
        return dict(**image,state=state,actions=actions,action_mask=mask,tactile_signal=signal,
            fingertip_positions=np.array(e['tips'][t]),fingertip_valid=robot.finger_valid.copy(),camera_from_base=np.array(e['camera'][t]),
            instruction=f"Robot: {row['robot']}. {row['instruction']}",robot_key=row['robot'],task=row['task'],episode=row['id'],frame=t)


class TaskBalancedBatchSampler(Sampler):
    """一个 batch 一个 task/robot；每个 task 等概率，任务内机器人和轨迹组等概率。"""
    def __init__(self,groups,batch_size,batches,seed=42,start_batch=0):
        self.groups={k:{g:tuple(v) for g,v in gs.items()} for k,gs in groups.items()}
        self.tasks={task:sorted(k for k in self.groups if k[0]==task) for task,_ in self.groups}
        self.batch_size=batch_size;self.batches=batches;self.seed=seed;self.start_batch=start_batch
        if not self.tasks or batch_size<1:raise ValueError('empty task set or invalid batch')
    def __len__(self):return self.batches-self.start_batch
    def __iter__(self):
        tasks=sorted(self.tasks)
        for index in range(self.start_batch,self.batches):
            # 每个 microbatch 独立种子；恢复不依赖 DataLoader 预取进度。
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,index]))
            task=tasks[int(rng.integers(len(tasks)))];keys=self.tasks[task];key=keys[int(rng.integers(len(keys)))];groups=self.groups[key];ids=sorted(groups)
            yield [int(rng.choice(groups[ids[int(rng.integers(len(ids)))]])) for _ in range(self.batch_size)]
