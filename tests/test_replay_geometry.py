"""几何修复必须恢复真实变换，并拒绝采样点之间的错误或共同漂移。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import h5py
import numpy as np
from vggt_tactile_vla.data.bench2dex_geometry import pose,base_from_camera_raw
from vggt_tactile_vla.data.replay_geometry import resolve_replay_geometry,GeometryAlignmentError


class ReplayGeometryTest(unittest.TestCase):
    def fixture(self,root,*,lag=0,stale_mount=False,drift=False,bad_middle=False):
        n=30;q=np.stack([np.sin(np.arange(n)*.17),np.cos(np.arange(n)*.23)],axis=-1)
        views=['cam_stereo_left','cam_wrist_left','cam_wrist_right']
        def fk(names,angles):
            return {side+'_link':pose([sign*.5,0,0],[0,0,angles[i]])
                    for i,(side,sign) in enumerate([('left',-1),('right',1)])}
        robot=SimpleNamespace(key='r',spec=dict(cameras=views),fk=fk,
                              urdf_states=lambda names,q:(names,q))
        definitions=[dict(camera_id=v,parent_link=side+'_link',offset_xyz=[0,0,0],offset_rpy=[0,0,0])
                     for v,side in zip(views[1:],['left','right'])]
        actual=json.loads(json.dumps(definitions))
        profile=dict(profiles={'r':{v:{k:val for k,val in d.items() if k!='camera_id'}
                            for v,d in zip(views[1:],actual)}},revision='fixture')
        profiles=root/'profiles.json';profiles.write_text(json.dumps(profile))
        if stale_mount:
            definitions[0]['offset_rpy']=[0,.3,0];definitions[1]['offset_rpy']=[0,-.3,0]
        world=pose([.1,.2,.3],[0,0,.4]);f=h5py.File(root/'episode.hdf5','w')
        f['robot/qpos']=q;f['frame_valid']=np.ones(n,bool)
        f['meta/camera_definitions']=json.dumps(definitions)
        f['meta/scene_generalization_sample']='{}'
        for v,d in zip(views[1:],actual):
            matrices=[]
            for t in range(n):
                matrix=world@base_from_camera_raw(fk(['a','b'],q[max(0,t+lag)]),d)
                if drift:matrix[0,3]+=.01*t
                if bad_middle and t==1 and v==views[1]:matrix[0,3]+=.1
                matrices.append(matrix)
            f['cameras/'+v+'/extrinsic_world_from_cam']=np.array(matrices)
        return f,robot,profiles,q,world

    def test_recorded_mount_with_current_frame_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            f,robot,p,q,world=self.fixture(Path(d))
            with f:
                base,aligned,cert=resolve_replay_geometry(f,robot,['a','b'],profiles_path=p)
            np.testing.assert_allclose(base,world,atol=1e-12)
            np.testing.assert_array_equal(aligned,q)
            self.assertEqual(cert['qpos_frame_offset'],0)
            self.assertEqual(cert['mount_source'],'recorded_collection_metadata')

    def test_stale_mount_and_delayed_camera_are_resolved_together(self):
        with tempfile.TemporaryDirectory() as d:
            f,robot,p,q,world=self.fixture(Path(d),lag=-1,stale_mount=True)
            with f:
                base,aligned,cert=resolve_replay_geometry(f,robot,['a','b'],profiles_path=p)
                np.testing.assert_array_equal(f['robot/qpos'][:],q)
            np.testing.assert_allclose(base,world,atol=1e-12)
            np.testing.assert_array_equal(aligned,q[np.maximum(np.arange(len(q))-1,0)])
            self.assertEqual(cert['mount_source'],'official_replay_profile')
            self.assertEqual(cert['validated_frames'],len(q))
            self.assertFalse(cert['action_label_offset_changed'])

    def test_common_base_drift_is_rejected_even_when_wrists_agree(self):
        with tempfile.TemporaryDirectory() as d:
            f,robot,p,_,_=self.fixture(Path(d),drift=True)
            with f,self.assertRaises(GeometryAlignmentError):
                resolve_replay_geometry(f,robot,['a','b'],profiles_path=p)

    def test_recovered_profile_is_explicit_and_independently_checked(self):
        with tempfile.TemporaryDirectory() as d:
            f,robot,p,q,world=self.fixture(Path(d),stale_mount=True)
            doc=json.loads(p.read_text());actual=json.loads(json.dumps(doc['profiles']['r']))
            for mount in doc['profiles']['r'].values():mount['offset_xyz']=[.2,.1,0]
            doc['profile_variants']={'r':[dict(id='fixture_recovered',profile=actual)]}
            p.write_text(json.dumps(doc))
            with f:
                base,aligned,cert=resolve_replay_geometry(f,robot,['a','b'],profiles_path=p)
            np.testing.assert_allclose(base,world,atol=1e-12)
            self.assertEqual(cert['mount_source'],'recovered_replay_profile:fixture_recovered')
            self.assertIsNone(cert['profile_revision'])

    def test_error_between_screening_frames_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f,robot,p,_,_=self.fixture(Path(d),bad_middle=True)
            with f,self.assertRaises(GeometryAlignmentError):
                resolve_replay_geometry(f,robot,['a','b'],profiles_path=p)


if __name__=='__main__':unittest.main()
