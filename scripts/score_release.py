"""Separate post-inference audit. Write new evidence only after all rows match."""
from pathlib import Path
import json,csv,io
from center_risk import sha,root,metrics
from run_official_eval import canonicalize_many
from smiles_canon import wasm_version

def main():
    target=root/'predictions/release/0-5007.json'
    pred=json.loads(target.read_bytes())
    cfg=root/'models/release.json'
    assert sha(cfg)==pred['lock']
    assert all(sha(root/k)==v for k,v in json.loads(cfg.read_bytes())['files'].items())
    test=root/'data/upstream/ualign/drive/Data/USPTO-50K/canonicalized_raw_test.csv'
    assert sha(test)==json.loads((root/'reports/center/test.json').read_bytes())['test']
    with test.open() as f: data=list(csv.DictReader(f))
    historical=json.loads((root/'predictions/site/final.json').read_bytes())
    prev=json.loads((root/'predictions/center/heldout.json').read_bytes())['answer']
    old=json.loads((root/'predictions/fusion/0-5007.json').read_bytes())['answer']
    rows=pred['answer']
    assert len(data)==len(rows)==len(historical)==len(old)==len(prev)==5007
    buf=io.StringIO(newline='')
    w=csv.writer(buf)
    w.writerow(['product','class'])
    gold=[]
    for i,(r,a) in enumerate(zip(data,rows)):
        g,p=r['reactants>reagents>production'].split('>>')
        w.writerow([p,r['class']])
        assert a['idx']==i and a['query']=='>>'+p and a['rxn_class']==int(r['class'])
        assert 0<len(a['answer'])<=10
        gold.append(g)
    import hashlib
    assert pred['input_sha']==hashlib.sha256(buf.getvalue().encode()).hexdigest()
    pool=sorted(set(gold).union(s for group in [old,prev,rows] for r in group for s in r['answer']))
    canon=dict(zip(pool,canonicalize_many(pool,backend='wasm'),strict=True))
    assert all(canon[g] for g in gold)
    def ranking(group,dedup=False):
        out=[]
        for i,r in enumerate(group):
            assert r['idx']==i and r['query']==rows[i]['query'] and r['rxn_class']==rows[i]['rxn_class']
            items=[canon[s] for s in r['answer']]
            if dedup: items=list(dict.fromkeys(v for v in items if v))
            out.append(next((k for k,x in enumerate(items,1) if x==canon[gold[i]]),0))
        return out
    a,b,c=map(ranking,[old,prev,rows])
    idx=ranking(rows,True)
    with (root/'reports/site/test_conservative.csv').open() as f:
        before=[int(r['site']) for r in csv.DictReader(f)]
    assert len(before)==len(c)
    overlap=set(json.loads((root/'reports/split_overlap.json').read_bytes())['overlap_indices'])
    non=lambda r:[v for i,v in enumerate(r) if i not in overlap]
    score=metrics(c,a)
    n=score['3']['hits']
    exact=sum(r['idx']==i and r['conservative']==rows[i]['answer'] for i,r in enumerate(historical))
    rel={k:100*(n/5007/v-1) for k,v in [('MEGAN',.82),('GraphRetro',.815)]}
    stats=dict(n=5007,aligned=5007,identical_lists=exact,identical_ranks=sum(i==j for i,j in zip(before,c)),
               vs_original=score,vs_risk=metrics(c,b),outside_overlap=metrics(non(c),non(a)),
               dedup=sum(0<t<=3 for t in idx),relative_pct=rel,margin=n-4229,numerical_pass=n>=4229 and min(rel.values())>3,
               accuracy={k:score[k]['hits']/5007 for k in ['1','3','5','10']},wasm=wasm_version(),
               prediction=sha(target),lock=sha(cfg),test=sha(test),scorer=sha(Path(__file__)),seconds=pred['seconds'],gpu=pred['gpu'])
    print(json.dumps(stats,indent=2))
    folder=root/'reports/release'
    folder.mkdir(exist_ok=True)
    with (folder/'test.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['idx','original','risk','release','deduplicated','overlap'])
        w.writerows(zip(range(5007),a,b,c,idx,[int(i in overlap) for i in range(5007)]))
    (folder/'metrics.json').write_bytes(json.dumps(stats,indent=2).encode())
    assert n==4423 and stats['numerical_pass'] and before==c and exact==5007
if __name__=='__main__': main()
