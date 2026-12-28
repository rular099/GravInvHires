from gravity_bayes.data.audit import read_index,require,controls,one
import os,json
from pathlib import Path
import pytest


def test_unavailable():
    with pytest.raises(ValueError):
        require(False,'missing')


def test_indexed():
    if not os.getenv('DATA_ROOT'): pytest.skip('indexed arrays required')
    root=Path(os.environ['DATA_ROOT'])
    source=Path(os.environ.get('GENERATOR_ROOT',root))
    pools={k:set(v) for k,v in json.loads((source/'station_split.json').read_text()).items()}
    row=next(r for r in read_index(root) if r['scenario']=='1')
    c,types,energy=one(root,row,pools,True)
    assert c['compact_dim']==2*len(c['groups']['Series'])+4 and 'unit_id' in types
