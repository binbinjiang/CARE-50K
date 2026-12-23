"""Prediction and post-hoc WASM audit are separate CLI operations."""
import csv, json, sys
from center_risk import root, reports, verify, sha, ranked, metrics, lock
from center_validate import views, key, data, evaluate, write_csv
from run_official_eval import canonicalize_many
from smiles_canon import wasm_version

target = root/'predictions/center/heldout.json'
third = root/'work/center_test_joint.json'
test = data/'canonicalized_raw_test.csv'

def predictions(cfg):
    old = json.loads((root/'predictions/fusion/0-5007.json').read_text())
    for m,h in old['args']['branches'].items():
        assert sha(root/f'work/fusion_test_{m}.json')==h
    assert old['args']['data']==sha(test)
    branches = views('test','joint')
    assert len(branches)==len(old['answer'])==5007
    rows = []
    for i,v in enumerate(branches):
        assert v[0]['idx']==i
        assert old['answer'][i]['answer']==ranked(v,None,'old')
        strict = ranked(v,cfg['models']['joint'],'strict')
        assert set(old['answer'][i]['answer'][:3])<=set(strict[:3])
        main = ranked(v,cfg['models']['joint'],cfg['selected'])
        assert len(set(strict[:3])-set(main[:3]))<=1
        rows.append(dict(idx=i,query=v[0]['query'],rxn_class=v[0]['rxn_class'],answer=main,strict=strict))
    return dict(lock=sha(lock),third=sha(third),selected=cfg['selected'],answer=rows)

def audit(cfg):
    doc = json.loads(target.read_text())
    assert doc==predictions(cfg)
    old = json.loads((root/'predictions/fusion/0-5007.json').read_text())['answer']
    with test.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==5007
    gold = []
    for i,(r,a) in enumerate(zip(rows,doc['answer'])):
        g,p = r[key].split('>>')
        assert a['idx']==i and a['query']=='>>'+p and a['rxn_class']==int(r['class'])
        gold.append(g)
    lists = dict(old=[r['answer'] for r in old],strict=[r['strict'] for r in doc['answer']],
                 selected=[r['answer'] for r in doc['answer']])
    pool = sorted(set(gold).union(s for ls in lists.values() for row in ls for s in row))
    lookup = dict(zip(pool,canonicalize_many(pool,backend='wasm')))
    truth = [lookup[g] for g in gold]
    assert all(truth)
    with (root/'reports/fusion_test.csv').open() as f:
        prev = [int(r['fusion']) for r in csv.DictReader(f)]
    ranks,results = evaluate(range(5007),lists,lookup,truth,prev)
    assert results['old']['3']['hits']==4367
    assert results['strict']['3']['loss']==0
    omit = set(json.loads((root/'reports/split_overlap.json').read_text())['overlap_indices'])
    clean = {name:[x for i,x in enumerate(rr) if i not in omit] for name,rr in ranks.items()}
    write_csv(reports/'test.csv',range(len(rows)),ranks)
    summary = dict(lock=sha(lock),test=sha(test),predictions=sha(target),third=sha(third),
                   selected=cfg['selected'],wasm=wasm_version(),results=results,
                   outside_overlap={n:metrics(x,clean['old']) for n,x in clean.items()})
    (reports/'test.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    cfg = verify()
    if sys.argv[1]=='predict':
        target.parent.mkdir(parents=True,exist_ok=True)
        result = predictions(cfg)
        with target.open('x') as file: json.dump(result,file)
    elif sys.argv[1]=='score':
        audit(cfg)
    else:
        raise ValueError(sys.argv[1])
