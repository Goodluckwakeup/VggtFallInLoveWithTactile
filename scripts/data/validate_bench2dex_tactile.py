"""CPU 验证真实表面布局和冻结 LingBot 的数值接口；不等同任务性能验证。"""
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'third_party/lingbot-touch'))
from tactile_jepa_inference import load_encoder

def main():
    torch.set_num_threads(4)
    registry=json.loads((ROOT/'configs/bench2dex/embodiments.json').read_text())
    layouts=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/bench2dex_all/layouts')
    encoder=load_encoder('/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights/lingbot_touch_small_clip16')
    report={}
    with torch.inference_mode():
        for key,r in registry['robots'].items():
            z=np.load(layouts/(key+'.npz'));cov=torch.from_numpy(z['coverage']);coords=torch.from_numpy(z['coordinates'])
            expected=np.array([[s is not None for s in h] for h in r['sites']])
            assert np.array_equal(cov.any(-1).numpy(),expected)
            assert np.isfinite(coords).all() and coords.abs().max()<2
            for h in range(2):
                for i in range(5):
                    if expected[h,i]:assert len(np.unique(z['indices'][h,i]))==32
            measures=[]
            for h in range(2):
                # 零接触与受控压力脉冲分别通过真实预训练编码器，检查可辨性与缺指地址。
                signal=torch.zeros(2,16,5,32,3);signal[1,8:,:,:,2]=.5
                signal*=cov[h][None,None,:,:,None]
                out=encoder(signal,coords[h],cov[h],modality='visuotactile')
                features=out.latent
                assert torch.isfinite(features).all()
                delta=float((features[1]-features[0]).abs().mean());assert delta>1e-8
                measures.append({'shape':list(features.shape),'pulse_feature_delta':delta})
            report[key]={'geometry_and_encoder_numeric_pass':True,'hands':measures,'task_transfer_validated':False}
            print(key,measures,flush=True)
    (ROOT/'logs/interface_validation_2026-12-13/tactile_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
