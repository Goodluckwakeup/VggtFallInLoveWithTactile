#!/usr/bin/env python3
"""UniVTAC 双任务环境、诊断专家、原始记录和物理回放（正式数据须单独验收）。
使用现有 Isaac Python:
  python scripts/data/preview_univtac.py --task put_bottle_in_shelf
  python scripts/data/preview_univtac.py --task pull_out_key
WebRTC: 100.86.110.122 / Signal 49100 / Stream 47998，等待 UNIVTAC_REVIEW_READY。
面板: Run/Pause 推进物理；Reset fixed/random 重置；滑条设置 6 臂+6 手主动关节(rad)。
Snapshot 保存三路图像及当前状态。--self-test 为有限 reset/step/图像检查，关闭串流。
物体不会被焊在手上；仅 reset 时设置初始位姿。此入口不宣称完成任务成功验收。
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
ROOT=Path(os.environ.get('UNIVTAC_PROJECT_ROOT',str(Path(__file__).resolve().parents[2])))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(k,'1')

def main():
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task',choices=['put_bottle_in_shelf','pull_out_key'],required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/sim/univtac_review.json')
    p.add_argument('--public-ip',default='100.86.110.122')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--assembly-offset-mm',nargs=2,type=float,default=[0.,0.],metavar=('DX','DY'),help='Translate object and fixture together in world XY')
    p.add_argument('--object-offset-mm',nargs=2,type=float,default=[0.,0.],metavar=('DX','DY'),help='Bottle-only displacement relative to fixture')
    p.add_argument('--fixture-offset-mm',nargs=2,type=float,default=[0.,0.],metavar=('DX','DY'),help='Shelf-only displacement; expert recomputes placement')
    p.add_argument('--fixture-yaw-deg',type=float,default=0.)
    p.add_argument('--key-relative-yaw-deg',type=float,default=-60.)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--mechanism-test',action='store_true',help='Independent key geometry force/torque experiment; no training data')
    p.add_argument('--replay',type=Path,help='Physical replay of episode.h5, source read-only')
    p.add_argument('--replay-once',action='store_true',help='Finite replay regression; use --livestream 0 headlessly')
    p.add_argument('--record',action='store_true',help='Save synchronized RGB/state/action/tactile episode.h5')
    p.add_argument('--full-task',action='store_true',help='Extend diagnostic to full task; requires --grasp-probe')
    p.add_argument('--grasp-probe',action='store_true',help='Diagnostic physical grasp trajectory; not accepted training data')
    p.add_argument('--frames',type=int,default=0)
    p.add_argument('--output',type=Path)
    AppLauncher.add_app_launcher_args(p)
    p.set_defaults(device='cpu',headless=True,livestream=1)
    args=p.parse_args()
    if args.replay and (args.record or args.grasp_probe or args.self_test):p.error('--replay is exclusive with generation/self-test')
    if args.task=='pull_out_key' and any(args.object_offset_mm+args.fixture_offset_mm):p.error('Key/slot assembly must stay consistent; use --assembly-offset-mm')
    if args.replay and any(args.assembly_offset_mm+args.object_offset_mm+args.fixture_offset_mm):p.error('Replay uses the recorded placement')
    if args.replay_once and not args.replay:p.error('--replay-once requires --replay')
    if args.record and not args.grasp_probe:p.error('--record requires --grasp-probe')
    if args.full_task and not args.grasp_probe:p.error('--full-task requires --grasp-probe')
    if args.mechanism_test and args.task!='pull_out_key':p.error('--mechanism-test requires pull_out_key')
    if args.self_test or args.grasp_probe or args.mechanism_test:args.livestream=0
    args.enable_cameras=True
    os.environ['PUBLIC_IP']=args.public_ip
    args.kit_args=(args.kit_args or '')+f' --portable-root {ROOT}/logs/data_generation/kit_review'
    data_root=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/univtac_two_tasks_v2/diagnostics') if args.grasp_probe else ROOT/'logs/data_generation'
    out=args.output or data_root/f"{args.task}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    if args.record and (out/'episode.h5').exists():p.error('Refusing to overwrite existing episode.h5')
    out.mkdir(parents=True,exist_ok=True)
    # 冻结本次采集用的辅助代码，避免长回合期间修改源码造成版本记录不实。
    import shutil
    frozen=out/'source_snapshot';frozen.mkdir(exist_ok=True)
    for source in Path(__file__).parent.glob('*.py'):shutil.copy2(source,frozen/source.name)
    os.environ['UNIVTAC_PROJECT_ROOT']=str(ROOT)
    sys.path.insert(0,str(frozen))
    cfg=json.loads(args.config.read_text());legacy=Path(cfg['legacy_project'])
    if args.replay:
        import h5py
        with h5py.File(args.replay) as replay_file:
            if replay_file.attrs['task']!=args.task:p.error('Replay task mismatch')
            if 'run_config' in replay_file.attrs:
                cfg=json.loads(replay_file.attrs['run_config'])['config'];legacy=Path(cfg['legacy_project'])
    if not args.replay:
        task_cfg=cfg['tasks'][args.task]
        for kind,extra in [('object',args.object_offset_mm),('fixture',args.fixture_offset_mm)]:
            for axis in (0,1):task_cfg[kind+'_xyz'][axis]+=(args.assembly_offset_mm[axis]+extra[axis])*.001
        task_cfg['sampling']={'assembly_offset_mm':args.assembly_offset_mm,'object_offset_mm':args.object_offset_mm,'fixture_offset_mm':args.fixture_offset_mm,'seed':args.seed,'angular_randomization':False}
        task_cfg['fixture_yaw_deg']=args.fixture_yaw_deg
        task_cfg['key_relative_yaw_deg']=args.key_relative_yaw_deg
        task_cfg['sampling'].update(fixture_yaw_deg=args.fixture_yaw_deg,key_relative_yaw_deg=args.key_relative_yaw_deg,angular_randomization=args.fixture_yaw_deg!=0 or args.key_relative_yaw_deg!=-60)
    (out/'run_config.json').write_text(json.dumps({'config':cfg,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}},indent=2))
    sys.path.insert(0,str(legacy/'src'))
    app=AppLauncher(args).app
    try:
        import numpy as np
        import torch
        from PIL import Image
        from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
        import isaaclab.sim as su
        from isaaclab.assets import RigidObject,RigidObjectCfg
        from isaaclab.sensors import Camera,CameraCfg
        from robot_scene import TableScene
        from surface_region import surface_sensor_config
        from adapter import ForceProxy
        task=cfg['tasks'][args.task];rng=np.random.default_rng(args.seed)
        rc=json.loads((legacy/cfg['robot_config']).read_text())
        rc['arm_home_rad']=cfg['review_arm_home_rad']
        rc['ground_usd_path']=str(ROOT/'assets/vendor/isaac51_grid/default_environment.usd')
        rc.update({k:cfg[k] for k in ('physics_dt','control_decimation','camera_eye','camera_target')})
        sensors=surface_sensor_config(json.loads((legacy/cfg['sensor_config']).read_text()))
        sensors['contact_filter_prim_paths']=['/World/Target','/World/Fixture']
        if args.task=='pull_out_key':sensors['contact_capacity_per_prim']=1024
        objects={};cameras={}
        offset=np.array(cfg['task_translation_world_m'])
        def factory(scene):
            # 完整保留上游视觉网格/尺寸；静态夹具用三角网格保留槽孔，动态物体用凸分解。
            for role,name,pos in [('Fixture',task['fixture'],task['fixture_xyz']),('Target',task['object'],task['object_xyz'])]:
                path='/World/'+role
                spawn=su.UsdFileCfg(usd_path=str(ROOT/'assets/univtac/assets/objects'/f'{name}.usd'))
                spawn.func(path,spawn,translation=tuple(np.array(pos)+offset))
                prim=scene.sim.stage.GetPrimAtPath(path)
                cache=UsdGeom.XformCache();root_inv=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(prim)))
                vertices=[];faces=[];vertex_offset=0
                for child in Usd.PrimRange(prim):
                    if child.IsA(UsdGeom.Mesh):
                        v=np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
                        local=np.asarray(cache.GetLocalToWorldTransform(child))@root_inv
                        vertices.append((np.c_[v,np.ones(len(v))]@local)[:,:3])
                        mesh=UsdGeom.Mesh(child);indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());start=0
                        for count in mesh.GetFaceVertexCountsAttr().Get():
                            poly=indices[start:start+count];start+=count
                            for j in range(1,count-1):faces.append((poly[[0,j,j+1]]+vertex_offset).tolist())
                        vertex_offset+=len(v)
                objects[role.lower()+'_vertices']=np.concatenate(vertices)
                objects[role.lower()+'_faces']=np.asarray(faces)
                for child in Usd.PrimRange(prim):
                    if child.IsA(UsdGeom.Mesh):
                        UsdPhysics.CollisionAPI.Apply(child)
                        UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr('none' if role=='Fixture' else 'convexDecomposition')
                        pc=PhysxSchema.PhysxCollisionAPI.Apply(child)
                        pc.CreateContactOffsetAttr(.0001);pc.CreateRestOffsetAttr(0.)
                        if role=='Target' and task.get('precise_convex_decomposition',False):
                            decomp=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(child)
                            decomp.CreateMaxConvexHullsAttr(128);decomp.CreateHullVertexLimitAttr(64)
                            decomp.CreateMinThicknessAttr(.0001);decomp.CreateVoxelResolutionAttr(2000000)
                            decomp.CreateErrorPercentageAttr(.1);decomp.CreateShrinkWrapAttr(True)
                su.RigidBodyMaterialCfg(static_friction=task['friction'],dynamic_friction=task['friction']).func(path+'/ContactMaterial',su.RigidBodyMaterialCfg(static_friction=task['friction'],dynamic_friction=task['friction']))
                from pxr import UsdShade
                mat=UsdShade.Material(scene.sim.stage.GetPrimAtPath(path+'/ContactMaterial'))
                for child in Usd.PrimRange(prim):
                    if child.HasAPI(UsdPhysics.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(child).Bind(mat,materialPurpose='physics')
                if role=='Target':
                    UsdPhysics.RigidBodyAPI.Apply(prim)
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(task['object_density_kg_m3'])
                    # 小物体/多凸块接触统一提高迭代；质量仍来自任务配置，不注入外力。
                    rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                    rb.CreateSolverPositionIterationCountAttr(64)
                    rb.CreateSolverVelocityIterationCountAttr(16)
                    objects['target']=RigidObject(RigidObjectCfg(prim_path=path,spawn=None,init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(np.array(pos)+offset))))
            cameras['side']=Camera(CameraCfg(prim_path='/World/SideCamera',width=960,height=720,data_types=['rgb'],update_period=0.,spawn=su.PinholeCameraCfg(focal_length=24.,clipping_range=(.02,10.))))
            return objects['target']
        scene=TableScene(legacy/cfg['robot_asset'],rc,args.device,True,sensors,factory)
        target=objects['target'];side=cameras['side'];adapter=ForceProxy(sensors,args.device)
        side.set_world_poses_from_view(torch.tensor([[.45,-1.1,1.35]],device=args.device),torch.tensor([[.5,0.,.94]],device=args.device))
        scene.task_geometry={'target_vertices':objects['target_vertices'],'fixture_vertices':objects['fixture_vertices'],'fixture_faces':objects['fixture_faces'],'task_config':task}
        state={'running':False,'reset':None,'snapshot':False,'steps':0,'episode':0}
        sliders=[]
        def reset(random=False):
            scene.reset();target.reset()
            xyz=np.array(task['object_xyz'])+offset;fix=np.array(task['fixture_xyz'])+offset;yaw=0.;baseyaw=np.deg2rad(task.get('fixture_yaw_deg',0.))
            if args.task=='pull_out_key':
                yaw=float(rng.uniform(-np.pi/2,-np.pi/4)) if random else np.deg2rad(task.get('key_relative_yaw_deg',-60.))
                if random:
                    fix[:2]+=rng.uniform(-.005,.005,2);baseyaw=float(rng.uniform(-np.pi/4,np.pi/4))
                xyz=fix+np.array([-.0025*np.cos(baseyaw),-.0025*np.sin(baseyaw),.0785]);yaw+=baseyaw
            elif random:
                xyz[1]+=rng.uniform(-.03,.03);fix[0]+=rng.uniform(-.05,.05)
            scene.task_geometry.update(fixture_position=fix.copy(),fixture_yaw=baseyaw)
            # 仅回合重置写状态；运行中的运动与接触完全由 PhysX 推进。
            xf=UsdGeom.Xformable(scene.sim.stage.GetPrimAtPath('/World/Fixture'))
            from pxr import Gf
            xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*fix));xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(np.cos(baseyaw/2)),Gf.Vec3d(0,0,float(np.sin(baseyaw/2)))))
            pose=torch.tensor([[*xyz,np.cos(yaw/2),0.,0.,np.sin(yaw/2)]],dtype=torch.float32,device=args.device)
            target.write_root_pose_to_sim(pose);target.write_root_velocity_to_sim(torch.zeros((1,6),device=args.device));target.update(scene.dt)
            for s in scene.sensors:s.reset()
            state.update(steps=0,episode=state['episode']+1,running=False)
            for model,j in sliders:model.set_value(float(scene.target[0,j]))
        def step():
            target.write_data_to_sim();scene.step(render=False);target.update(scene.dt)
            for s in scene.sensors:s.update(scene.dt,force_recompute=True)
            state['steps']+=1
        def snapshot(label):
            scene.sync_wrist_camera()
            for _ in range(4):scene.sim.render()
            images={}
            for name,cam in [('global',scene.camera),('side',side),('wrist',scene.wrist_camera)]:
                if cam is None:raise RuntimeError('Missing '+name+' camera')
                cam.update(scene.dt,force_recompute=True)
                rgb=cam.data.output['rgb'][0,...,:3].cpu().numpy().astype(np.uint8)
                Image.fromarray(rgb).save(out/f'{label}_{name}.png')
                images[name]={'std':float(rgb.std()),'shape':list(rgb.shape)}
                assert rgb.std()>5,(name,'blank image')
            center,rotation=scene.sensor_frames();force=adapter.read(scene.sensors,center,rotation,scene.dt)
            assert torch.isfinite(target.data.root_state_w).all()
            assert torch.isfinite(force['proxy']).all()
            report={'task':args.task,'seed':args.seed,'episode':state['episode'],'physics_steps':state['steps'],'physics_dt':scene.dt,'images':images,'robot':scene.metrics(),'object_pose_world_wxyz':target.data.root_pose_w.tolist(),'force_proxy_N_N_deg':force['proxy'].tolist(),'contact_count':force['contact_count'].tolist(),'sensor_config_hash':adapter.config_hash,'adaptation':cfg['adaptation'],'validation_scope':'Environment reset/step/render only; NOT task completion, expert demonstration or calibrated tactile validation.','task_success':None}
            (out/f'{label}.json').write_text(json.dumps(report,indent=2))
            return report
        reset()
        if args.mechanism_test:
            from key_mechanism_check import check
            check(scene,target,reset,step,snapshot,out)
        elif args.replay:
            from replay_episode import replay
            replay(scene,target,step,snapshot,app,args.replay,out,once=args.replay_once)
        elif args.grasp_probe:
            from tactile_expert import probe
            probe(scene,target,adapter,args.task,step,snapshot,out,full_task=args.full_task,record_side=side if args.record else None)
        elif args.self_test:
            for i,random in enumerate([False,True,False]):
                reset(random)
                for _ in range(240):step()
                report=snapshot(f'check_{i}')
                assert report['robot']['arm_error_rad']<.015, 'Initial robot pose obstructed'
                assert report['robot']['max_joint_speed_rad_s']<.02, 'Robot did not settle'
            print('UNIVTAC_ENV_SMOKE_PASSED',out,flush=True)
        else:
            import omni.ui as ui
            window=ui.Window('UniVTAC / PiPER-X + Revo2 review',width=440,height=620)
            with window.frame:
                with ui.VStack(spacing=5):
                    ui.Label(args.task)
                    ui.Label('Environment only / no automatic expert',height=20)
                    with ui.HStack(height=30):
                        ui.Button('Run / Pause',clicked_fn=lambda:state.update(running=not state['running']))
                        ui.Button('Reset fixed',clicked_fn=lambda:state.update(reset=False))
                        ui.Button('Reset random',clicked_fn=lambda:state.update(reset=True))
                    ui.Button('Snapshot 3 cameras',height=30,clicked_fn=lambda:state.update(snapshot=True))
                    for j in scene.arm_ids+scene.hand_ids:
                        name=scene.robot.joint_names[j];limits=scene.specs[name]['limits']
                        ui.Label(name+' (rad)',height=18)
                        slider=ui.FloatSlider(min=limits['lower'],max=limits['upper'],height=22)
                        slider.model.set_value(float(scene.target[0,j]));sliders.append((slider.model,j))
                        slider.model.add_value_changed_fn(lambda m,j=j:scene.target.__setitem__((0,j),m.as_float))
            snapshot('initial')
            print('UNIVTAC_REVIEW_READY',args.task,out,flush=True)
            frame=0
            while app.is_running():
                if state['reset'] is not None:
                    choice=state['reset'];state['reset']=None;reset(choice)
                if state['running']:
                    for _ in range(rc['control_decimation']):step()
                scene.sim.render()
                if state['snapshot']:snapshot(f"snapshot_{state['episode']}_{state['steps']}");state['snapshot']=False
                frame+=1
                if args.frames and frame>=args.frames:break
                time.sleep(.01)
    except BaseException:
        import traceback
        error=traceback.format_exc()
        (out/'error.txt').write_text(error)
        print(error,flush=True)
        sys.stdout.flush();sys.stderr.flush()
        # Kit 的异常清理可能挂起；错误已落盘，以非零码结束诊断进程。
        os._exit(1)
    else:
        sys.stdout.flush();sys.stderr.flush()
        app.close(wait_for_replicator=False,skip_cleanup=True)

if __name__=='__main__':main()
