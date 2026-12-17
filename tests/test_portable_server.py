import runpy
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]

def test_server_bootstrap_rejects_invalid_dataset_before_mutation(monkeypatch):
    module=runpy.run_path(str(ROOT/'scripts/portable_server.py'))
    calls=[]
    def capture(*args,**kwargs):
        calls.append(tuple(str(a) for a in args))
        raise RuntimeError('captured')
    module['main'].__globals__['run']=capture
    monkeypatch.setattr(sys,'argv',['portable_server.py','bootstrap','--dataset',str(ROOT/'data/bench2dex_pathway26')])
    # Invalid data root is rejected before changing any environment.
    with pytest.raises(SystemExit):module['main']()
    assert not calls


def make_server(tmp_path, monkeypatch, command):
    import shutil
    import yaml
    root = tmp_path / 'project'
    (root / 'configs/training').mkdir(parents=True)
    (root / 'src/vggt_tactile_vla').mkdir(parents=True)
    shutil.copyfile(ROOT / 'src/vggt_tactile_vla/training_config.py', root / 'src/vggt_tactile_vla/training_config.py')
    config = yaml.safe_load((ROOT / 'configs/training/bench2dex.yaml').read_text())
    config['data']['raw_root'] = '../raw data'
    config['full']['microbatch'] = config['full']['effective_batch'] = 128
    config['stages'][1]['updates'] = 5000
    cfg = root / 'configs/training/server.local.yaml'
    cfg.write_text(yaml.safe_dump(config))
    dataset = tmp_path / 'raw data'
    (dataset / 'teleopdata/dataset').mkdir(parents=True)
    (dataset / 'download_manifest.json').write_text('[{"name":"teleopdata"}]')
    module = runpy.run_path(str(ROOT / 'scripts/portable_server.py'))
    globals_ = module['main'].__globals__
    globals_['ROOT'] = root
    calls = []
    globals_['run'] = lambda *args, **kwargs: calls.append(tuple(str(x) for x in args))
    monkeypatch.setattr(sys, 'argv', ['portable_server.py', command])
    monkeypatch.chdir(tmp_path)
    return module['main'], root, dataset, cfg, calls


def test_prepare_reads_yaml_without_legacy_path_file(tmp_path, monkeypatch):
    import yaml
    main, root, dataset, cfg, calls = make_server(tmp_path, monkeypatch, 'prepare')
    (root / 'data/bench2dex_samples12/layouts').mkdir(parents=True)
    c = yaml.safe_load(cfg.read_text())
    c['data']['full_manifest'] = 'custom/prepared/manifest.json'
    cfg.write_text(yaml.safe_dump(c))
    main()
    cmd = calls[-1]
    assert cmd[cmd.index('--raw-root') + 1] == str(dataset / 'teleopdata')
    assert cmd[cmd.index('--output') + 1] == str(root / 'custom/prepared')
    assert not (root / 'runtime/server_paths.json').exists()


def test_bootstrap_preserves_yaml_settings(tmp_path, monkeypatch):
    main, root, dataset, cfg, calls = make_server(tmp_path, monkeypatch, 'bootstrap')
    (root / '.venv/lib/python3.11/site-packages').mkdir(parents=True)
    before = cfg.read_bytes()
    main()
    assert cfg.read_bytes() == before
    assert calls[-1][-1] == 'check'


def test_absolute_yaml_root(tmp_path, monkeypatch):
    import yaml
    main, root, dataset, cfg, calls = make_server(tmp_path, monkeypatch, 'check')
    c = yaml.safe_load(cfg.read_text()); c['data']['raw_root'] = str(dataset)
    cfg.write_text(yaml.safe_dump(c))
    main()
    assert len(calls) == 3
