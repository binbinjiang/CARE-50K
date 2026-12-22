import random
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fusion_rank import fuse

def row(items):
    return dict(idx=0,query='>>C',rxn_class=1,answer=items,prob=[-i for i in range(len(items))])

def test_protected_sets():
    gen=random.Random(2026)
    for n in range(11):
        for m in range(11):
            a,b=[row(gen.sample(range(15),i)) for i in (n,m)]
            for w in (0,.35,.65):
                r=fuse(a,b,w,.25)
                for k in (3,5):
                    assert set(a['answer'][:k])<=set(r['answer'][:k])
                assert len(set(r['answer']))==len(r['answer'])==len(r['prob'])<=10
                if not w:
                    assert a['answer'][:5]==r['answer'][:min(n,5)]

def test_wrong_index():
    with pytest.raises(ValueError):
        fuse(row([1]),dict(row([2]),idx=1),.5,.2)

def test_real_contribution():
    a=row(list('abcdefghij'))
    b=row(list('bkl'))
    r=fuse(a,b,.65,.5)
    assert r['answer'][0]=='b' and 'k' in r['answer'][5:]
    assert a==row(list('abcdefghij'))

