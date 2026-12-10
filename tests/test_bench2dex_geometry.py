"""真实几何适配的结构约束；数据资产缺失时明确跳过。"""
from pathlib import Path
import json
import numpy as np
import pytest


def test_calibration_invertible_and_static_sampling():
    root=Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/data/rh5dg2_lingbot_calibration_v1')
    if not root.exists():pytest.skip('real RH5DG2 calibration assets unavailable')
    calibration=json.loads((root/'calibration.json').read_text())
    layout=np.load(root/'layout.npz')
    assert layout['coordinates'].shape==(2,5,32,3)
    for i,row in enumerate(calibration['records']):
        r=np.array(row['rotation']);m=np.array(row['reflection'])
        np.testing.assert_allclose(r@r.T,np.eye(3),atol=1e-10)
        assert np.linalg.det(r)>0.999999
        assert np.linalg.det(m)==(-1 if row['hand']=='left' else 1)
        assert row['roundtrip_max_error_mm']<1e-9
        assert len(np.unique(layout['indices'][i//5,i%5]))==32
    assert calibration['status']=='engineering_geometry_adapter_not_official_sensor_calibration'


def test_resize_keeps_projection_and_padding_consistent():
    pytest.importorskip('cv2')
    from vggt_tactile_vla.data.bench2dex_dataset import resize_pad
    image=np.ones((480,640,3),np.uint8)*255
    k=np.array([[300.,0,319.5],[0,300,239.5],[0,0,1]])
    out,valid,scaled=resize_pad(image,np.ones((480,640),bool),k,518)
    np.testing.assert_allclose(scaled[:2,2],[258.5,258.5],atol=1e-6)
    assert out.shape==(518,518,3) and valid.sum()==388*518
    assert not valid[:65].any() and not valid[-65:].any()
