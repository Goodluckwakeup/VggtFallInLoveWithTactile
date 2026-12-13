"""从官方动作表和 TacMap 注册表生成可审计的逐机器人接口配置。"""
import argparse,dataclasses,json,sys,subprocess
from pathlib import Path
import yaml


def finger_slot(site):
    suffix=site.split('_',1)[1].lower()
    exact={'ffj1':1,'mfj1':2,'rfj1':3,'lfj1':4,'thj1':0}
    if suffix in exact:return exact[suffix]
    for i,words in enumerate([('thumb',),('index',),('middle',),('ring',),('little','pinky')]):
        if any(w in suffix for w in words):return i
    raise ValueError('Unmapped finger site: '+site)


def main():
    p=argparse.ArgumentParser();p.add_argument('--bench',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('configs/bench2dex/embodiments.json'));a=p.parse_args()
    sys.path.insert(0,str(a.bench))
    from collector.tacmap_configs import ROBOT_KEY_TO_TACMAP_CFG,resolve_tacmap_site_body_name
    maps=yaml.safe_load((a.bench/'robots/active_dof_maps.yml').read_text())['robots'];robots={}
    for key,m in maps.items():
        if key not in ROBOT_KEY_TO_TACMAP_CFG:raise ValueError(key)
        cfg=ROBOT_KEY_TO_TACMAP_CFG[key];sites=[[None]*5 for _ in range(2)]
        for site in cfg.site_names:
            h=0 if site.startswith('left_') else 1;i=finger_slot(site)
            if sites[h][i] is not None:raise ValueError('duplicate slot')
            group=next(g for g in cfg.npy_groups if site in g.site_names)
            sites[h][i]=dict(name=site,body=resolve_tacmap_site_body_name(key,site),points=group.points_npy,normals=group.normals_npy)
        urdf=m['urdf_path'].split('Robots_p/',1)[1]
        robots[key]=dict(active_joint_names=m['active_joint_names'],full_joint_names=m['full_joint_names'],action_dim=m['active_dof'],urdf='Robots_p/'+urdf,name_sanitize=m.get('name_sanitize',{}),tactile_asset_dir='Robots_p/'+cfg.dataset_key+'/tactile_sensor',native_resolution=cfg.native_resolution,correction_scale=cfg.correction_scale,flip_normals=cfg.flip_normals,sites=sites,cameras=['cam_stereo_left','cam_wrist_left','cam_wrist_right'])
    # 从本项目审计证据恢复非 mimic 的驱动集合，避免重新生成时退回冲突旧表。
    audit_path=Path(__file__).resolve().parents[2]/'docs/audits/bench2dex_joint_mapping_2026-12-12.json'
    audit=json.loads(audit_path.read_text())
    for key,spec in robots.items():
        evidence=audit['robots'][key]
        spec['legacy_active_joint_names']=spec['active_joint_names']
        spec['active_joint_names']=[j['name'] for j in evidence['joints'] if j['independent_candidate']]
        spec['action_dim']=len(spec['active_joint_names'])
        spec['action_mapping_basis']='URDF_nonfixed_nonmimic_actuator_regex'
        spec['runtime_validation_status']='pending_USD_crosscheck'
        spec['urdf_sha256']=evidence['urdf_sha256']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(source='https://github.com/Bench2Dex/Bench2Dex',revision=subprocess.check_output(['git','-C',str(a.bench),'rev-parse','HEAD'],text=True).strip(),finger_order=['thumb','index','middle','ring','pinky'],hand_order=['left','right'],max_action_dim=max(v['action_dim'] for v in robots.values()),robots=robots),indent=2))
    print('registered',len(robots),'robots')
if __name__=='__main__':main()
