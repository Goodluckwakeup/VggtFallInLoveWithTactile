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
