import numpy as np
import pytest
from vggt_tactile_vla.data.tactile_sampling import deterministic_surface_fps, FixedFingerSampling


def test_fps_is_deterministic_and_ignores_invalid_points():
    xyz = np.stack((np.arange(100), np.zeros(100), np.zeros(100)), axis=-1)
    valid = np.ones(100, dtype=bool)
    valid[0] = False
    a = deterministic_surface_fps(xyz, valid)
    np.testing.assert_array_equal(a, deterministic_surface_fps(xyz, valid))
    assert len(set(a)) == 32 and valid[a].all()
    assert 1 in a and 99 in a  # 线段端点应被覆盖
    moved = xyz.copy(); moved[0] = 1e9
    np.testing.assert_array_equal(a, deterministic_surface_fps(moved, valid))
    # 平移和统一尺度变化不应改变这个样例的选点。
    np.testing.assert_array_equal(a, deterministic_surface_fps(xyz * 2 + 10, valid))


def test_fps_rejects_insufficient_distinct_geometry():
    with pytest.raises(ValueError, match='distinct'):
        deterministic_surface_fps(np.zeros((100, 3)), np.ones(100, dtype=bool))


def test_single_point_readout_never_aggregates_neighbor_contact():
    xyz = np.arange(192, dtype=float).reshape(64, 3)
    layout = FixedFingerSampling(np.arange(0, 64, 2), xyz)
    values = np.zeros((10, 64), dtype=np.float32)
    values[:, 1] = 100  # 邻近但未选中的接触不能泄入采样点。
    values[:, 2] = np.arange(10)
    result = layout.sample(values)
    assert (result[:, 0] == 0).all()
    np.testing.assert_array_equal(result[:, 1], np.arange(10))
    np.testing.assert_array_equal(layout.sample(values > 0), result > 0)
    np.testing.assert_array_equal(layout.coordinates, xyz[::2])
