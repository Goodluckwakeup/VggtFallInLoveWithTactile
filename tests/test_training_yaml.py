from pathlib import Path

import pytest
import yaml

from vggt_tactile_vla.training_config import DEFAULT, ROOT, load_training_config, optimizer_kwargs


def config_file(tmp_path, change):
    config = yaml.safe_load(DEFAULT.read_text())
    change(config)
    path = tmp_path / 'training.yaml'
    path.write_text(yaml.safe_dump(config))
    return path


def test_yaml_resolves_paths_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_training_config(DEFAULT)
    assert Path(config['model']['pi05_weights']) == ROOT / 'weights/pi05_base_pytorch/model.safetensors'
    assert config['stages'][1]['new_lr'] == 1e-4
    assert config['stages'][2]['new_lr'] == 5e-5
    assert optimizer_kwargs(config)['foreach'] is False


@pytest.mark.parametrize('change, message', [
    (lambda c: c['optimizer'].update(learning_rate=0.1), 'unknown'),
    (lambda c: c['full'].update(microbatch=3, effective_batch=64), 'divisible'),
    (lambda c: c['model'].update(history_frames=10), '16 history'),
    (lambda c: c['optimizer'].update(foreach=True, fused=True), 'cannot both'),
    (lambda c: c['stages'][1].update(new_lr=float('nan')), 'finite'),
    (lambda c: c['runtime'].update(threads=True), 'finite numeric'),
])
def test_yaml_rejects_incompatible_or_misspelled_settings(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_training_config(config_file(tmp_path, change))


def test_launcher_bootstrap_does_not_import_torch():
    import subprocess
    import sys
    code = ("import runpy,sys;runpy.run_path(" + repr(str(ROOT / 'scripts/train.py'))
            + ");assert 'torch' not in sys.modules, 'Torch imported before runtime environment setup'")
    subprocess.run([sys.executable, '-I', '-c', code], check=True)


def test_snapshot_policy_supports_old_yaml_and_resume(tmp_path):
    import copy
    from vggt_tactile_vla.training_config import resume_settings_match

    path = config_file(tmp_path, lambda c: c['full'].pop('stage2_snapshot_interval'))
    current = load_training_config(path)
    assert current['full']['stage2_snapshot_interval'] == 5000
    old = copy.deepcopy(current)
    del old['full']['stage2_snapshot_interval']
    assert resume_settings_match(old, current)
    current['full']['stage2_snapshot_interval'] = 10000
    assert resume_settings_match(old, current)
    current['full']['microbatch'] *= 2
    assert not resume_settings_match(old, current)
    assert not resume_settings_match(None, current)
    assert 'stage2_snapshot_interval' not in old['full']


@pytest.mark.parametrize('interval', [0, -1, True, 1.5])
def test_snapshot_interval_rejects_invalid_values(tmp_path, interval):
    path = config_file(tmp_path, lambda c: c['full'].update(stage2_snapshot_interval=interval))
    with pytest.raises(ValueError):
        load_training_config(path)
