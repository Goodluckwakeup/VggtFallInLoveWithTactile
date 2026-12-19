import h5py
import pytest

from vggt_tactile_vla.data.tactile_catalog import POLICY, direct, screen, validate_manifest


@pytest.mark.parametrize('task', ['08_frypan_stand_pour', '27_ball_box_loading'])
def test_only_current_direct_replays(task):
    base = f'dataset/{task}/replay-generalization'
    assert direct(base + '/episode_000001_1.hdf5')
    for suffix in ('-old/episode_0.hdf5', '/multi_ur5/episode_0.hdf5',
                   '/other/episode_0.hdf5', '/notes.hdf5', '/episode_1.hdf5.tmp'):
        assert not direct(base + suffix)


def test_preflight_skips_missing_tactile_and_broken_files(tmp_path):
    robots = {'hand': {'sites': [[{'name': 'index'}]]}}
    directory = tmp_path / 'dataset/task/replay-generalization'
    directory.mkdir(parents=True)
    entries = []
    for i, missing in enumerate(['contact_mask', 'tacmap', 'distance_along_normal_m',
                                 'broken', 'absent', 'valid']):
        path = directory / f'episode_{i}.hdf5'
        if missing == 'broken':
            path.write_bytes(b'broken')
        elif missing != 'absent':
            with h5py.File(path, 'w') as f:
                f['meta/robot_key'] = 'hand'
                f['robot/qpos'] = [[0]]
                for field in ['contact_mask', 'tacmap', 'distance_along_normal_m']:
                    if field != missing:
                        f[f'robot/tactile/{field}/index'] = [[[1]]]
        entries.append(dict(path=str(path.relative_to(tmp_path)), size=path.stat().st_size if path.exists() else 1))
    catalog, bad = screen(dict(files=entries), tmp_path, robots)
    assert [x['path'] for x in catalog['files']] == [entries[-1]['path']]
    assert [x['path'] for x in bad] == [x['path'] for x in entries[:-1]]


def test_full_training_refuses_stale_or_nested_manifest():
    row = dict(task='08', source='/mnt/teleopdata/dataset/08/replay-generalization/episode_1.hdf5')
    with pytest.raises(ValueError, match='rerun'):
        validate_manifest(dict(episodes=[row]))
    validate_manifest(dict(policy=POLICY, episodes=[row]))
    row['source'] = row['source'].replace('/episode_', '/multi_other/episode_')
    with pytest.raises(ValueError, match='Non-direct'):
        validate_manifest(dict(policy=POLICY, episodes=[row]))
